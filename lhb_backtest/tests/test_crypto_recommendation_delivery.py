import io
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.cryptoresearch.delivery import make_server
from src.cryptoresearch.ledger import Ledger, LedgerError
from src.cryptoresearch.mcp_server import PROTOCOL_VERSION, Protocol, serve_stdio


ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-11-16T12:00:00Z"


@pytest.fixture
def published(tmp_path):
    with tempfile.TemporaryDirectory(prefix="delivery-", dir=tmp_path) as folder:
        ledger = Ledger(Path(folder) / "ledger.sqlite", clock=lambda: NOW)
        ledger.record_source(dict(id="source-1", source="fixture", external_id="event-1", revision=1, kind="market",
                                 occurred_at="2026-11-15T11:00:00Z", available_at="2026-11-15T11:01:00Z",
                                 recorded_at="2026-11-15T11:02:00Z", payload={"PRIVATE_RAW_MARKER": "secret-test-data"}))
        rec = dict(id="rec-1", version=1, research_id="task-fixture", issued_at="2026-11-15T12:00:00Z",
                   recorded_at="2026-11-15T12:01:00Z", data_as_of="2026-11-15T11:00:00Z",
                   valid_from="2026-11-15T12:00:00Z", expires_at="2026-11-17T12:00:00Z", state="active", mode="simulation",
                   symbols=["ETHUSDT"], action="cash", summary="Simulated recommendation fixture", contract_hash="a" * 64,
                   evidence_refs=["fixture-report"], source_ids=["source-1"])
        ledger.record_recommendation(rec)
        ledger.publish("pub-1", "rec-1", 1, classification="simulation")
        yield ledger, rec


@pytest.fixture
def server(published):
    ledger, rec = published
    server = make_server(ledger.path, port=0, clock=lambda: NOW)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, ledger, rec
    server.shutdown(); server.server_close(); thread.join(timeout=5)


def request(server, path, *, method="GET", value=None, headers=None, raw=None):
    url = f"http://127.0.0.1:{server.server_port}{path}"
    headers = dict(headers or {})
    if value is not None:
        raw = json.dumps(value).encode()
    if raw is not None:
        headers.setdefault("Content-Type", "application/json")
        headers.setdefault("Accept", "application/json, text/event-stream")
        headers.setdefault("MCP-Protocol-Version", PROTOCOL_VERSION)
    req = Request(url, data=raw, method=method, headers=headers)
    try:
        response = urlopen(req, timeout=5)
    except HTTPError as exc:
        response = exc
    with response:
        body = response.read()
        return response.status, json.loads(body) if body else None


def rpc(method, params=None, request_id=1):
    value = dict(jsonrpc="2.0", id=request_id, method=method)
    if params is not None:
        value["params"] = params
    return value


def initialize():
    return rpc("initialize", dict(protocolVersion=PROTOCOL_VERSION, capabilities={}, clientInfo={"name": "test-reader", "version": "1"}))


def test_http_versions_no_writes_private_data_or_file_reads(server):
    live, ledger, rec = server
    before = ledger.path.read_bytes()
    for path in ("/health", "/v1/manifest", "/v1/changes", "/v1/recommendations/rec-1", "/v1/recommendations/rec-1/versions/1"):
        status, body = request(live, path)
        assert status == 200
        assert "PRIVATE_RAW_MARKER" not in json.dumps(body)
    assert before == ledger.path.read_bytes()
    for path in ("/v1/actual_fills", "/docs/RESEARCH_STATE.json", "/../../AGENTS.md", "/v1/recommendations/%72ec-1", "/v1/changes?after=0&after=1"):
        assert request(live, path)[0] in {400, 404}
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert request(live, "/v1/place_order", method=method, value={"mode": "live"})[0] == 405
    assert before == ledger.path.read_bytes()


def test_host_origin_and_transport_guardrails(server):
    live, _, _ = server
    assert request(live, "/health", headers={"Host": "evil.example"})[0] == 403
    assert request(live, "/health", headers={"Origin": "https://evil.example"})[0] == 403
    assert request(live, "/mcp")[0] == 405
    assert request(live, "/mcp", method="POST", value=initialize(), headers={"Accept": "application/json"})[0] == 406
    assert request(live, "/mcp", method="POST", value=initialize(), headers={"Content-Type": "text/plain"})[0] == 415
    assert request(live, "/mcp", method="POST", value=rpc("tools/list"), headers={"MCP-Protocol-Version": "unsupported"})[0] == 400
    assert request(live, "/mcp", method="POST", raw=b'{"id":1,"id":2}')[0] == 400
    assert request(live, "/mcp", method="POST", raw=b"x" * 65537)[0] == 413


def test_real_mcp_initialize_list_call_withdrawal_and_resume(server):
    live, ledger, rec = server
    status, result = request(live, "/mcp", method="POST", value=initialize())
    assert status == 200 and result["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert request(live, "/mcp", method="POST", value={"jsonrpc": "2.0", "method": "notifications/initialized"}) == (202, None)
    _, listed = request(live, "/mcp", method="POST", value=rpc("tools/list"))
    tools = listed["result"]["tools"]
    assert {x["name"] for x in tools} == {"list_recommendations", "fetch_recommendation", "read_changes", "recommendation_health"}
    assert all(x["annotations"]["readOnlyHint"] and x["inputSchema"]["additionalProperties"] is False for x in tools)
    before = ledger.path.read_bytes()
    _, response = request(live, "/mcp", method="POST", value=rpc("tools/call", {"name": "read_changes", "arguments": {"after": 0, "limit": 1}}))
    page = response["result"]["structuredContent"]
    assert not response["result"]["isError"] and page["items"][0]["recommendation"]["version"] == 1
    assert before == ledger.path.read_bytes()
    ledger.record_recommendation(dict(rec, version=2, state="withdrawn", action="withdraw", withdrawal_reason="test withdrawal",
                                      issued_at="2026-11-16T10:00:00Z", recorded_at="2026-11-16T10:01:00Z", valid_from="2026-11-16T10:00:00Z"))
    ledger.publish("pub-2", "rec-1", 2, classification="simulation")
    _, response = request(live, "/mcp", method="POST", value=rpc("tools/call", {"name": "read_changes", "arguments": {"after": page["next_after"]}}))
    assert response["result"]["structuredContent"]["items"][0]["effective_state"] == "withdrawn"
    _, response = request(live, "/mcp", method="POST", value=rpc("tools/call", {"name": "fetch_recommendation", "arguments": {"recommendation_id": "rec-1"}}))
    assert response["result"]["structuredContent"]["recommendation"]["version"] == 2


@pytest.mark.parametrize("name,args", [("place_order", {}), ("publish", {}), ("record_local_approval", {}), ("fetch_recommendation", {"recommendation_id": "rec-1", "live": True}), ("read_changes", {"limit": True}), ("read_changes", {"limit": 101})])
def test_mcp_write_names_and_invalid_arguments_fail(server, name, args):
    live, ledger, _ = server
    before = ledger.path.read_bytes()
    _, response = request(live, "/mcp", method="POST", value=rpc("tools/call", {"name": name, "arguments": args}))
    assert response["error"]["code"] == -32602
    assert ledger.path.read_bytes() == before


def test_stdio_and_process_restart_use_same_persisted_feed(published):
    ledger, _ = published
    messages = [initialize(), {"jsonrpc": "2.0", "method": "notifications/initialized"},
                rpc("tools/list", request_id=2), rpc("tools/call", {"name": "fetch_recommendation", "arguments": {"recommendation_id": "rec-1"}}, 3)]
    text = "\n".join(json.dumps(x) for x in messages) + "\n"
    output = io.StringIO()
    serve_stdio(Ledger(ledger.path, readonly=True, clock=lambda: NOW), io.StringIO(text), output)
    values = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(values) == 3 and values[-1]["result"]["structuredContent"]["recommendation"]["version"] == 1
    for _ in range(2):
        run = subprocess.run([sys.executable, "-m", "src.cryptoresearch.mcp_server", "--database", str(ledger.path)],
                             input=text, text=True, encoding="utf-8", capture_output=True, cwd=ROOT, timeout=20)
        assert run.returncode == 0, run.stderr
        responses = [json.loads(line) for line in run.stdout.splitlines()]
        assert responses[-1]["result"]["structuredContent"]["publication_id"] == "pub-1"


def test_mcp_requires_readonly_ledger_and_stdio_initialization(published):
    ledger, _ = published
    with pytest.raises(LedgerError):
        Protocol(ledger)
    protocol = Protocol(Ledger(ledger.path, readonly=True))
    assert protocol.handle(rpc("tools/list"))["error"]["code"] == -32000
    assert protocol.handle(rpc("live/trade"))["error"]["code"] == -32000
    assert protocol.handle([initialize()])["error"]["code"] == -32600
    with pytest.raises(LedgerError):
        make_server(ledger.path, host="0.0.0.0")


def test_http_tampered_publication_is_not_served(server):
    live, ledger, _ = server
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute("DROP TRIGGER publications_no_update")
        db.execute("UPDATE publications SET content_hash=?", ("f" * 64,))
    assert request(live, "/v1/changes")[0] == 409
    _, response = request(live, "/mcp", method="POST", value=rpc("tools/call", {"name": "read_changes", "arguments": {}}))
    assert response["result"]["isError"]
