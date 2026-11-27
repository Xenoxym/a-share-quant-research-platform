from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd
import pytest

from src.cryptoresearch.contracts import example_design, iso, timestamp
from src.cryptoresearch.engine import replay
from src.cryptoresearch.ledger import LedgerError
from src.cryptoresearch.paper import PaperReplay, _owner, file_hash


NOW = "2026-11-17T00:00:00Z"


@pytest.fixture
def folder(tmp_path):
    with tempfile.TemporaryDirectory(prefix="paper-", dir=tmp_path) as directory:
        yield Path(directory)


def inputs(folder, *, name="input", extension=".json", altered_future=False, missing=False):
    folder.mkdir(parents=True, exist_ok=True)
    design = example_design()
    design["accounts"][0]["family"] = "buy_hold"
    design["evaluation"]["end"] = "2026-11-10T00:20:00Z"
    start = timestamp(design["evaluation"]["start"])
    bars = []
    for index in range(20):
        if missing and index == 10:
            continue
        price = 100 + index * .1 + (20 if altered_future and index >= 10 else 0)
        bars.append(dict(symbol="BTC", venue="binance_spot", instrument="BTCUSDT", quote_currency="USDT",
                         open_time=iso(start + index * 60), close_time=iso(start + (index + 1) * 60),
                         available_at=iso(start + (index + 2) * 60), retrieved_at="2026-11-11T00:00:00Z",
                         available_at_basis="historical_close_plus_latency", open=price, high=price + .5,
                         low=price - .5, close=price, volume=1000., quote_volume=1000. * price,
                         taker_buy_quote_volume=500. * price))
    design_path, bars_path, receipt_path = folder / f"{name}-design.json", folder / f"{name}-bars{extension}", folder / f"{name}-receipt.json"
    design_path.write_text(json.dumps(design), encoding="utf-8")
    if extension == ".parquet":
        pd.DataFrame(bars).to_parquet(bars_path, index=False)
    else:
        bars_path.write_text(json.dumps(bars), encoding="utf-8")
    receipt_path.write_text(json.dumps(dict(schema="fixture-source-v1", status="complete", bars_sha256=file_hash(bars_path), rows=len(bars))), encoding="utf-8")
    return design, bars, design_path, bars_path, receipt_path


def runner(folder, paths, *, session="session-1", clock=lambda: NOW):
    _, _, design, bars, receipt = paths
    return PaperReplay(folder / session, folder / "domain.sqlite", design, bars, receipt,
                       "breakout-fixed", "task-fixture", session, clock=clock)


def counts(path):
    with closing(sqlite3.connect(path)) as db:
        return {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("simulation_events", "actual_fills", "publications", "local_approvals")}


@pytest.mark.parametrize("extension", [".json", ".parquet"])
def test_paper_completed_result_equals_same_engine_replay_and_no_real_fills(folder, extension):
    paths = inputs(folder, extension=extension)
    paper = runner(folder, paths)
    status = paper.run(batch_size=5)
    assert status["completed"] and status["cursor"] == 20 and status["simulated_fills"] > 0
    assert paper.result()["output"] == replay(paths[1], paths[0], "breakout-fixed")
    saved = counts(paper.ledger_path)
    assert saved["actual_fills"] == saved["publications"] == saved["local_approvals"] == 0
    original = paper.ledger_path.read_bytes()
    restarted = runner(folder, paths)
    assert restarted.run(batch_size=3) == status
    assert counts(paper.ledger_path) == saved and original == paper.ledger_path.read_bytes()


@pytest.mark.parametrize("stage", ["after_intent", "after_event", "after_ledger", "after_checkpoint"])
def test_batch_crash_restart_is_equivalent_and_no_duplicate_fill(folder, stage):
    paths = inputs(folder)
    paper = runner(folder, paths)
    def interrupt(at, details):
        if at == stage:
            raise RuntimeError("injected deterministic interruption")
    with pytest.raises(RuntimeError, match="injected"):
        paper.run(batch_size=5, fault_hook=interrupt)
    # A later wall clock and different requested batch size must reuse a pending
    # batch's original timestamp and boundaries, preserving event byte identity.
    restarted = runner(folder, paths, clock=lambda: "2026-11-18T00:00:00Z")
    assert restarted.run(batch_size=3)["completed"]
    assert restarted.result()["output"] == replay(paths[1], paths[0], "breakout-fixed")
    with restarted.ledger.connection() as db:
        events = [restarted.ledger._decode(row) for row in db.execute("SELECT * FROM simulation_events")]
    fills = [x for x in events if x["kind"] == "fill"]
    assert len(fills) == len(restarted.result()["output"]["fills"])
    assert len({x["id"] for x in events}) == len(events)
    assert any(event["recorded_at"] == NOW for event in events)
    assert counts(restarted.ledger_path)["actual_fills"] == 0


def test_future_changes_cannot_change_prefix_state(folder):
    normal = inputs(folder, name="normal")
    modified = inputs(folder, name="modified", altered_future=True)
    a, b = runner(folder, normal, session="prefix-a"), runner(folder, modified, session="prefix-b")
    a.run(batch_size=5, max_batches=1)
    b.run(batch_size=5, max_batches=1)
    assert a.result()["output"] == b.result()["output"]


@pytest.mark.parametrize("changed", ["design", "bars", "receipt"])
def test_changed_input_bytes_refuse_resume_without_overwrite(folder, changed):
    paths = inputs(folder)
    paper = runner(folder, paths)
    paper.run(batch_size=5, max_batches=1)
    checkpoint = (paper.folder / "checkpoint.json").read_bytes()
    source = dict(zip(("design", "bars", "receipt"), paths[2:]))[changed]
    source.write_bytes(source.read_bytes() + b" \n")
    with pytest.raises(LedgerError):
        runner(folder, paths)
    with pytest.raises(LedgerError):
        paper.run()
    assert (paper.folder / "checkpoint.json").read_bytes() == checkpoint


def test_missing_evaluation_data_is_refused_before_ledger_creation(folder):
    paths = inputs(folder, missing=True)
    with pytest.raises(LedgerError, match="missing market bars"):
        runner(folder, paths)
    assert not (folder / "domain.sqlite").exists()


def test_receipt_mismatch_future_data_and_checkpoint_tamper_rejected(folder):
    paths = inputs(folder)
    receipt = json.loads(paths[4].read_text())
    paths[4].write_text(json.dumps(dict(receipt, bars_sha256="f" * 64)), encoding="utf-8")
    with pytest.raises(LedgerError, match="exact bars"):
        runner(folder, paths)
    paths[4].write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(LedgerError, match="not yet available"):
        runner(folder, paths, clock=lambda: "2026-11-10T00:10:00Z")
    paper = runner(folder, paths)
    paper.run(batch_size=5, max_batches=1)
    target = paper.folder / "checkpoint.json"
    checkpoint = json.loads(target.read_text())
    checkpoint["state"]["cash"] += 10
    target.write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(LedgerError, match="content binding"):
        paper.run()


def test_missing_committed_ledger_and_ownership_never_guess_success(folder):
    paths = inputs(folder)
    paper = runner(folder, paths)
    paper.run(batch_size=5, max_batches=1)
    with _owner(paper.folder):
        with pytest.raises(RuntimeError, match="live owner"):
            paper.run()
    with closing(sqlite3.connect(paper.ledger_path)) as db, db:
        db.execute("DROP TRIGGER simulation_events_no_delete")
        db.execute("DELETE FROM simulation_events")
    with pytest.raises(LedgerError, match="missing from the ledger"):
        paper.run()


def test_changed_pending_intent_blocks_resume(folder):
    paths = inputs(folder)
    paper = runner(folder, paths)
    def fail(stage, _):
        if stage == "after_ledger":
            raise RuntimeError("test crash")
    with pytest.raises(RuntimeError):
        paper.run(batch_size=5, fault_hook=fail)
    intent_path = next((paper.folder / "batches").glob("*.json"))
    intent = json.loads(intent_path.read_text())
    intent["post_state_hash"] = "f" * 64
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    with pytest.raises(LedgerError, match="differs from durable intent"):
        runner(folder, paths).run()
