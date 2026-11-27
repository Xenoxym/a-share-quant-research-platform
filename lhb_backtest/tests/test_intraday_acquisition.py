"""Offline acquisition contracts: immutable evidence, bounded attempts, safe resume."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion import fetch_intraday as acquisition
from src.technical.artifacts import digest, write_json


START, END = "2024-01-02", "2024-01-03"
SYMBOLS = ["600000.SH", "000001.SZ"]
FACTOR_COLUMNS = ["code", "dividOperateDate", "foreAdjustFactor",
                  "backAdjustFactor", "adjustFactor"]


def factor_frame(code="600000.SH"):
    return pd.DataFrame([[code[-2:].lower() + "." + code[:6], START, "1.01", "0.99", "1.01"]],
                        columns=FACTOR_COLUMNS)


class FakeClient:
    """A complete flat-price market with identical daily volume at every frequency."""

    def __init__(self, *, fail=None, factors=None):
        self.calls = []
        self.closed = 0
        self.fail = fail
        self.factors = factors

    def _record(self, method, code=None):
        self.calls.append((method, code))
        if self.fail and (method, code) == self.fail[:2]:
            raise self.fail[2]

    def fetch_calendar(self, start, end):
        self._record("calendar")
        dates = pd.date_range(start, end)
        return pd.DataFrame({"calendar_date": dates.strftime("%Y-%m-%d"),
                             "is_trading_day": [str(int(d.weekday() < 5)) for d in dates]})

    def fetch_bars(self, code, start, end, frequency):
        self._record("bars", code)
        records = []
        for day in pd.bdate_range(start, end):
            for opening in (9 * 60 + 30, 13 * 60):
                for minute in range(opening + frequency, opening + 121, frequency):
                    records.append({"date": day.strftime("%Y-%m-%d"),
                                    "time": day.strftime("%Y%m%d") + f"{minute // 60:02}{minute % 60:02}00000",
                                    "code": code[-2:].lower() + "." + code[:6],
                                    **dict.fromkeys(["open", "high", "low", "close"], "10.0"),
                                    "volume": str(frequency * 10), "amount": str(frequency * 100),
                                    "adjustflag": "3"})
        return pd.DataFrame(records)

    def fetch_daily_reference(self, code, start, end):
        self._record("daily", code)
        return pd.DataFrame([{"date": day.strftime("%Y-%m-%d"),
                              "code": code[-2:].lower() + "." + code[:6],
                              **dict.fromkeys(["open", "high", "low", "close"], "10.0"),
                              "volume": "2400", "amount": "24000", "adjustflag": "3",
                              "tradestatus": "1"} for day in pd.bdate_range(start, end)])

    def fetch_adjust_factors(self, code, start, end):
        self._record("factors", code)
        return factor_frame(code) if self.factors is None else self.factors.copy()

    def logout(self):
        self.closed += 1


@pytest.fixture(autouse=True)
def stable_implementation(monkeypatch):
    # Keep this suite independent of concurrent source edits and installed versions.
    implementation = acquisition.implementation()
    monkeypatch.setattr(acquisition, "implementation", lambda: implementation)


def acquire(tmp_path, client=None, symbols=None, **kwargs):
    client = client if client is not None else FakeClient()
    return acquisition.acquire_intraday(symbols or SYMBOLS[:1], START, END,
                                        output_root=tmp_path, client_factory=lambda: client, **kwargs)


def forbidden_client():
    pytest.fail("A completed, failed, or unknown-outcome batch must not contact its source")


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pending_batch(root, *, status="started"):
    request = acquisition.make_request(SYMBOLS[:1], START, END)
    folder = root / "60min" / acquisition._request_key(request)
    write_json(folder / "request.json", request)
    write_json(folder / "progress.json", {"status": "running", "started_at": "2024-01-04T00:00:00Z",
               "implementation": acquisition.implementation(), "attempted_requests": 1,
               "steps": {"calendar": {"status": status}}})
    for relative in acquisition.implementation()["files"]:
        frozen = folder / "implementation" / relative
        frozen.parent.mkdir(parents=True, exist_ok=True)
        frozen.write_bytes((acquisition.PROJECT / relative).read_bytes())
    return folder


def test_complete_small_batch_roundtrip_and_read_only_load(tmp_path):
    client = FakeClient()
    result = acquire(tmp_path, client, SYMBOLS, factors=True, max_requests=7)
    folder = Path(result["path"])
    assert result["status"] == "complete" and not result["reused"]
    assert result["attempted_requests"] == len(client.calls) == 7
    assert client.closed == 1
    assert all(a["status"] == "pass" and a["factor_rows"] == 1 for a in result["audits"].values())
    assert read_json(folder / "progress.json")["status"] == "complete"
    assert result["bytes"] == sum((folder / p).stat().st_size for p in result["artifacts"])
    before = snapshot(folder)
    loaded = acquisition.load_intraday(folder)
    assert snapshot(folder) == before
    assert len(loaded) == 16
    assert set(loaded.stock_code) == set(SYMBOLS)
    assert str(loaded.bar_end.dt.tz) == "Asia/Shanghai"
    assert set(loaded.bar_end.dt.strftime("%H:%M")) == {"10:30", "11:30", "14:00", "15:00"}
    assert loaded.groupby(["stock_code", "trade_date"]).volume.sum().eq(2400).all()
    assert loaded.quote_contract.eq("raw-shares-cny-v1").all()
    assert pd.read_parquet(folder / "600000.SH.bars.raw.parquet").adjustflag.eq("3").all()


def test_identical_request_reuses_success_without_new_calls(tmp_path):
    result = acquire(tmp_path)
    before = snapshot(tmp_path)
    reused = acquisition.acquire_intraday(SYMBOLS[:1], START, END, output_root=tmp_path,
                                          client_factory=forbidden_client)
    assert reused["path"] == result["path"] and reused["reused"]
    assert reused["verification"] == "content-bound-audit"
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("name,mode", [("600000.SH.bars.raw.parquet", "bytes"),
                                       ("600000.SH.parquet", "content")])
def test_corruption_is_rejected_even_when_mtime_is_preserved(tmp_path, name, mode):
    folder = Path(acquire(tmp_path)["path"])
    path = folder / name
    stat = path.stat()
    if mode == "bytes":
        damaged = bytearray(path.read_bytes())
        damaged[len(damaged) // 2] ^= 1
        path.write_bytes(damaged)
    else:
        frame = pd.read_parquet(path)
        frame.loc[0, "amount"] += 1
        frame.to_parquet(path, index=False, compression="zstd")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="Content changed or missing"):
        acquisition.load_intraday(folder)


@pytest.mark.parametrize("error", [ConnectionError("HTTP 503"), RuntimeError("source paging failed")])
def test_partial_source_failure_preserves_evidence_and_refuses_retry(tmp_path, error):
    client = FakeClient(fail=("bars", "600000.SH", error))
    with pytest.raises(type(error), match=str(error)):
        acquire(tmp_path, client, SYMBOLS)
    folder = next((tmp_path / "60min").iterdir())
    assert (folder / "000001.SZ.bars.raw.parquet").exists()
    assert (folder / "000001.SZ.parquet").exists()
    assert not (folder / "receipt.json").exists()
    progress = read_json(folder / "progress.json")
    assert progress["status"] == "failed" and progress["attempted_requests"] == 4
    assert progress["steps"]["600000.SH.bars"]["status"] == "started"
    assert client.closed == 1
    before = snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="Failed batch retained"):
        acquisition.acquire_intraday(SYMBOLS, START, END, output_root=tmp_path,
                                      client_factory=forbidden_client)
    assert snapshot(tmp_path) == before
    with pytest.raises(FileNotFoundError):
        acquisition.load_intraday(folder)


def test_started_unknown_outcome_refuses_restart_without_mutation(tmp_path):
    pending_batch(tmp_path)
    before = snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="outcome unknown"):
        acquisition.acquire_intraday(SYMBOLS[:1], START, END, output_root=tmp_path,
                                      client_factory=forbidden_client)
    assert snapshot(tmp_path) == before


def test_completed_raw_steps_can_finish_without_refetch(tmp_path):
    original = acquire(tmp_path)
    folder = Path(original["path"])
    (folder / "receipt.json").unlink()
    progress = read_json(folder / "progress.json")
    progress["status"] = "running"
    write_json(folder / "progress.json", progress)
    raw_hashes = {p.name: digest(p) for p in folder.glob("*.raw.parquet")}
    result = acquisition.acquire_intraday(SYMBOLS[:1], START, END, output_root=tmp_path,
                                          client_factory=forbidden_client)
    assert result["status"] == "complete" and result["attempted_requests"] == 3
    assert raw_hashes == {p.name: digest(p) for p in folder.glob("*.raw.parquet")}


@pytest.mark.parametrize("field,value", [("max_requests", 99), ("max_bytes", 999),
                                         ("frequency", 30), ("symbols", ["000002.SZ"])])
def test_completed_request_content_and_budget_tampering_is_detected(tmp_path, field, value):
    folder = Path(acquire(tmp_path)["path"])
    request = read_json(folder / "request.json")
    request[field] = value
    write_json(folder / "request.json", request)
    with pytest.raises(ValueError, match="Request content changed"):
        acquisition.load_intraday(folder)


def test_partial_request_budget_cannot_be_rewritten(tmp_path):
    folder = pending_batch(tmp_path)
    request = read_json(folder / "request.json")
    request["max_requests"] += 1
    write_json(folder / "request.json", request)
    with pytest.raises(ValueError, match="Stored request differs"):
        acquisition.acquire_intraday(SYMBOLS[:1], START, END, output_root=tmp_path,
                                      client_factory=forbidden_client)


def test_different_frequency_is_separate_but_budget_cannot_refresh_identity(tmp_path):
    first = acquire(tmp_path, frequency=60, max_requests=3)
    original = snapshot(Path(first["path"]))
    second = acquire(tmp_path, frequency=30, max_requests=3)
    with pytest.raises(ValueError, match="request|Request|budget|Budget"):
        acquire(tmp_path, frequency=60, max_requests=4)
    assert first["path"] != second["path"]
    assert len(list((tmp_path / "60min").iterdir())) == 1
    assert len(acquisition.load_intraday(second["path"])) == 16
    assert snapshot(Path(first["path"])) == original


def test_request_budget_is_checked_before_any_source_or_directory(tmp_path):
    root = tmp_path / "not_created"
    with pytest.raises(ValueError, match="Request budget"):
        acquisition.acquire_intraday(SYMBOLS[:1], START, END, output_root=root,
                                      max_requests=2, client_factory=forbidden_client)
    assert not root.exists()


def test_byte_budget_exhaustion_retains_raw_and_failed_attempt(tmp_path):
    client = FakeClient()
    with pytest.raises(RuntimeError, match="byte budget exceeded"):
        acquire(tmp_path, client, max_bytes=1)
    folder = next((tmp_path / "60min").iterdir())
    assert (folder / "calendar.raw.parquet").stat().st_size > 1
    progress = read_json(folder / "progress.json")
    assert progress["status"] == "failed" and progress["attempted_requests"] == 1
    assert len(client.calls) == 1 and not (folder / "receipt.json").exists()


@pytest.mark.parametrize("empty", [False, True])
def test_factor_snapshot_requires_schema_even_if_empty_and_keeps_raw(tmp_path, empty):
    factors = factor_frame().drop(columns="adjustFactor")
    if empty:
        factors = factors.iloc[:0]
    with pytest.raises(ValueError, match="factor schema"):
        acquire(tmp_path, FakeClient(factors=factors), factors=True)
    folder = next((tmp_path / "60min").iterdir())
    pd.testing.assert_frame_equal(pd.read_parquet(folder / "600000.SH.factors.raw.parquet"), factors)
    assert not (folder / "receipt.json").exists()


@pytest.mark.parametrize("field,value", [("foreAdjustFactor", "nan"), ("backAdjustFactor", "0"),
                                         ("adjustFactor", "-1"), ("code", "sz.000001"),
                                         ("dividOperateDate", "2024-01-04")])
def test_factor_snapshot_rejects_bad_values_code_and_dates(field, value):
    frame = factor_frame()
    frame.loc[0, field] = value
    with pytest.raises(ValueError):
        acquisition._validate_factors(frame, SYMBOLS[0], START, END)


def test_empty_schema_valid_factors_and_duplicate_dates(tmp_path):
    result = acquire(tmp_path, FakeClient(factors=factor_frame().iloc[:0]), factors=True)
    assert result["audits"][SYMBOLS[0]]["factor_rows"] == 0
    with pytest.raises(ValueError, match="factor values"):
        acquisition._validate_factors(pd.concat([factor_frame()] * 2), SYMBOLS[0], START, END)


def test_noncomplete_receipt_is_not_readable(tmp_path):
    folder = Path(acquire(tmp_path)["path"])
    receipt = read_json(folder / "receipt.json")
    receipt["status"] = "running"
    write_json(folder / "receipt.json", receipt)
    with pytest.raises(ValueError, match="not complete"):
        acquisition.load_intraday(folder)


def test_partial_recovery_rejects_missing_frozen_source(tmp_path):
    result = acquire(tmp_path)
    folder = Path(result["path"])
    (folder / "receipt.json").unlink()
    progress = read_json(folder / "progress.json")
    progress["status"] = "running"
    write_json(folder / "progress.json", progress)
    relative = next(iter(progress["implementation"]["files"]))
    (folder / "implementation" / relative).unlink()
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="Frozen implementation missing or changed"):
        acquisition.acquire_intraday(SYMBOLS[:1], START, END, output_root=tmp_path,
                                      client_factory=forbidden_client)
    assert snapshot(tmp_path) == before


def test_implementation_change_during_collection_cannot_publish(tmp_path, monkeypatch):
    initial = acquisition.implementation()
    changed = {**initial, "packages": {**initial["packages"], "pandas": "changed-during-run"}}

    class ChangingClient(FakeClient):
        def fetch_daily_reference(self, *args):
            frame = super().fetch_daily_reference(*args)
            monkeypatch.setattr(acquisition, "implementation", lambda: changed)
            return frame

    client = ChangingClient()
    with pytest.raises(ValueError, match="Implementation changed during acquisition"):
        acquire(tmp_path, client)
    folder = next((tmp_path / "60min").iterdir())
    assert not (folder / "receipt.json").exists()
    assert (folder / "600000.SH.bars.raw.parquet").exists()
    progress = read_json(folder / "progress.json")
    assert progress["status"] == "failed" and progress["attempted_requests"] == 3
    assert progress["implementation"] == initial and client.closed == 1


class DifferentDailyClient(FakeClient):
    def fetch_daily_reference(self, *args):
        frame = super().fetch_daily_reference(*args)
        frame["low"], frame["volume"], frame["amount"] = "9.99", "2401", "24010"
        return frame


def test_default_strict_mode_keeps_source_disagreement_unpublished(tmp_path):
    with pytest.raises(ValueError, match="Minute/daily.*mismatch"):
        acquire(tmp_path, DifferentDailyClient())
    folder = next((tmp_path / "60min").iterdir())
    assert read_json(folder / "request.json")["strict_daily"] is True
    assert read_json(folder / "progress.json")["status"] == "failed"
    assert (folder / "600000.SH.daily.raw.parquet").exists()
    assert not (folder / "receipt.json").exists()


def test_report_only_difference_gate_survives_explicit_and_automatic_reaudit(tmp_path, monkeypatch):
    result = acquire(tmp_path, DifferentDailyClient(), strict_daily=False)
    folder = Path(result["path"])
    assert result["status"] == "complete"
    assert result["quality_status"] == "source-differences"
    audit = result["audits"][SYMBOLS[0]]
    assert audit["status"] == "source-differences" and audit["difference_days"] == 2
    assert len(audit["daily_differences"]) == 2
    before = snapshot(folder)
    with pytest.raises(ValueError, match="source differences"):
        acquisition.load_intraday(folder)
    assert len(acquisition.load_intraday(folder, allow_source_differences=True)) == 8
    verified = acquisition.verify_batch(folder, reaudit=True)
    assert verified["verification"] == "reaudited"
    assert verified["quality_status"] == "source-differences"
    initial = acquisition.implementation()
    monkeypatch.setattr(acquisition, "implementation", lambda: {
        **initial, "packages": {**initial["packages"], "pandas": "new-audit-version"}})
    with pytest.raises(ValueError, match="source differences"):
        acquisition.load_intraday(folder)
    assert len(acquisition.load_intraday(folder, allow_source_differences=True)) == 8
    assert snapshot(folder) == before


@pytest.mark.parametrize("source_status", ["failed", "complete"])
def test_archive_subset_reuses_terminal_raw_without_network_or_rewriting_source(tmp_path, monkeypatch,
                                                                             source_status):
    class LastStockDisagrees(FakeClient):
        def fetch_daily_reference(self, code, *args):
            frame = super().fetch_daily_reference(code, *args)
            if code == "600000.SH":
                frame["low"] = "9.99"
            return frame

    source_root = tmp_path / "source"
    client = LastStockDisagrees() if source_status == "failed" else FakeClient()
    if source_status == "failed":
        with pytest.raises(ValueError, match="Minute/daily.*mismatch"):
            acquire(source_root, client, SYMBOLS)
        folder = next((source_root / "60min").iterdir())
    else:
        folder = Path(acquire(source_root, client, SYMBOLS)["path"])
    original = read_json(folder / "progress.json")
    assert original["status"] == source_status
    assert all(step["status"] == "complete" for step in original["steps"].values())
    selected_steps = ["calendar", "000001.SZ.bars", "000001.SZ.daily"]
    known_at = max(original["steps"][name]["finished_at"] for name in selected_steps)
    before = snapshot(source_root)
    calls = list(client.calls)
    monkeypatch.setattr(acquisition.IntradayClient, "__init__", lambda *a, **k: forbidden_client())
    result = acquisition.audit_archive(folder, symbols=["000001.SZ"], output_root=tmp_path / "local")
    assert result["status"] == "complete" and result["quality_status"] == "pass"
    assert result["network_queries_started"] == 0
    assert result["known_at"] == known_at
    provenance = result["request"]["source_archive"]
    assert provenance["original_status"] == source_status
    assert set(provenance["raw_sha256"]) == set(selected_steps)
    assert provenance["progress_sha256"] == digest(folder / "progress.json")
    assert result["request"]["symbols"] == ["000001.SZ"]
    assert len(acquisition.load_intraday(result["path"])) == 8
    assert snapshot(source_root) == before and client.calls == calls


@pytest.mark.parametrize("unknown", ["running", "started"])
def test_archive_refuses_unknown_batch_or_response_outcome(tmp_path, monkeypatch, unknown):
    source_root = tmp_path / "source"
    folder = Path(acquire(source_root)["path"])
    (folder / "receipt.json").unlink()
    progress = read_json(folder / "progress.json")
    progress["status"] = "running" if unknown == "running" else "failed"
    if unknown == "started":
        progress["steps"]["calendar"]["status"] = "started"
    write_json(folder / "progress.json", progress)
    before = snapshot(source_root)
    monkeypatch.setattr(acquisition.IntradayClient, "__init__", lambda *a, **k: forbidden_client())
    output = tmp_path / "local"
    with pytest.raises(ValueError, match="terminated batch|verified completed source response"):
        acquisition.audit_archive(folder, symbols=SYMBOLS[:1], output_root=output)
    assert not output.exists() and snapshot(source_root) == before


def test_archive_refuses_damaged_original_raw_hash(tmp_path, monkeypatch):
    source_root = tmp_path / "source"
    folder = Path(acquire(source_root)["path"])
    raw = folder / "600000.SH.bars.raw.parquet"
    damaged = bytearray(raw.read_bytes())
    damaged[len(damaged) // 2] ^= 1
    raw.write_bytes(damaged)
    before = snapshot(source_root)
    monkeypatch.setattr(acquisition.IntradayClient, "__init__", lambda *a, **k: forbidden_client())
    output = tmp_path / "local"
    with pytest.raises(ValueError, match="verified completed source response"):
        acquisition.audit_archive(folder, symbols=SYMBOLS[:1], output_root=output)
    assert not output.exists() and snapshot(source_root) == before


def test_raw_archive_missing_factor_never_falls_back_to_network(tmp_path):
    source_root = tmp_path / "source"
    folder = Path(acquire(source_root)["path"])
    before = snapshot(source_root)
    output = tmp_path / "local"
    with pytest.raises(ValueError, match="verified completed source response.*factors"):
        acquisition.acquire_intraday(SYMBOLS[:1], START, END, factors=True, output_root=output,
                                      raw_archive=folder, client_factory=forbidden_client)
    assert not output.exists() and snapshot(source_root) == before


def test_archive_parent_progress_change_during_audit_cannot_publish(tmp_path, monkeypatch):
    source_root = tmp_path / "source"
    folder = Path(acquire(source_root)["path"])
    original_audit = acquisition.audit_bars

    def change_source_after_local_audit(*args, **kwargs):
        audit = original_audit(*args, **kwargs)
        progress = read_json(folder / "progress.json")
        progress["external_change"] = "simulated concurrent source progress update"
        write_json(folder / "progress.json", progress)
        return audit

    monkeypatch.setattr(acquisition, "audit_bars", change_source_after_local_audit)
    monkeypatch.setattr(acquisition.IntradayClient, "__init__", lambda *a, **k: forbidden_client())
    output = tmp_path / "local"
    with pytest.raises(ValueError, match="[Aa]rchive.*changed|[Ss]ource.*changed"):
        acquisition.audit_archive(folder, symbols=SYMBOLS[:1], output_root=output)
    child = next((output / "60min").iterdir())
    assert not (child / "receipt.json").exists()
    assert (child / "600000.SH.bars.raw.parquet").exists()
    assert read_json(child / "progress.json")["status"] == "failed"
