"""Additional observed-stream checks; separate from the original 46 checks."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd
import pytest

from src.cryptoresearch import engine
from src.cryptoresearch.contracts import example_design, iso, timestamp
from src.cryptoresearch.ledger import LedgerError
from src.cryptoresearch.paper import ObservedPaperStream, PaperReplay, file_hash


NOW = "2026-11-20T00:00:00Z"
START = timestamp("2026-11-10T00:00:00Z")


@pytest.fixture
def folder(tmp_path):
    with tempfile.TemporaryDirectory(prefix="observed-", dir=tmp_path) as directory:
        yield Path(directory)


def setup(folder):
    source = folder / "shared_source"
    source.mkdir()
    design = example_design()
    design["accounts"][0]["family"] = "buy_hold"
    design["study_scope"] = "forward_simulation"
    design["evaluation"] = dict(start=iso(START + 10 * 60), end=iso(START + 16 * 60))
    design["data_policy"]["available_at_basis"] = "observed_arrival"
    path = folder / "design.json"
    path.write_text(json.dumps(design), encoding="utf-8")
    return source, path, design


def part(source, name, indices, observed_minute, *, role="new_closed_bars", bump=0):
    observed = iso(START + observed_minute * 60 + 5)
    rows = []
    for index in indices:
        price = 100 + index * .1 + bump
        rows.append(dict(symbol="BTC", venue="binance_spot", instrument="BTCUSDT", quote_currency="USDT",
                         open_time=iso(START + index * 60), close_time=iso(START + (index + 1) * 60),
                         available_at=observed, retrieved_at=observed, available_at_basis="observed_arrival",
                         open=price, high=price + .5, low=price - .5, close=price, volume=1000.,
                         quote_volume=None, taker_buy_quote_volume=None))
    path = source / (name + ".parquet")
    # Keep a declared schema for empty observations, too.
    pd.DataFrame(rows, columns=sorted(engine.BAR_FIELDS)).to_parquet(path, index=False)
    return dict(path=path.name, sha256=file_hash(path), bytes=path.stat().st_size, rows=len(rows), role=role, observed_at=observed), rows


def manifest(source, parts, version, previous=None):
    value = dict(schema="crypto-observed-increment-manifest-v1", version=version,
                 previous_manifest_sha256=file_hash(previous) if previous else None,
                 created_at=parts[-1]["observed_at"], parts=parts)
    path = source / f"manifest_v{version}.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def observer(folder, design, source_manifest, *, session="observed", max_rows=100, clock=lambda: NOW):
    return ObservedPaperStream(folder / session, folder / "domain.sqlite", design, source_manifest,
                               "breakout-fixed", "task-observed-fixture", session, max_rows=max_rows,
                               max_bytes=2 * 1024 * 1024, max_parts=8, clock=clock)


def test_observed_warmup_waits_new_parts_process_once_and_end_stays_fixed(folder):
    source, design_path, design = setup(folder)
    warmup, warmup_rows = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1)
    status = stream.run(batch_size=4)
    assert status["status"] == "waiting_for_data" and not status["completed"]
    assert status["cursor"] == 10 and status["simulated_fills"] == status["order_events"] == 0
    checkpoint = (stream.folder / "checkpoint.json").read_bytes()
    assert stream.run() == status
    assert (stream.folder / "checkpoint.json").read_bytes() == checkpoint
    increment, increment_rows = part(source, "increment", range(10, 12), 12)
    v2 = manifest(source, [warmup, increment], 2, v1)
    stream.accept_manifest(v2)
    partial = stream.run()
    assert partial["status"] == "waiting_for_data" and partial["cursor"] == 12
    assert partial["simulated_fills"] > 0
    tail, tail_rows = part(source, "tail", range(12, 16), 16)
    v3 = manifest(source, [warmup, increment, tail], 3, v2)
    restarted = observer(folder, design_path, v3)
    assert restarted.run()["completed"]
    assert restarted.result()["output"] == engine.replay(warmup_rows + increment_rows + tail_rows, design, "breakout-fixed")
    with closing(sqlite3.connect(restarted.ledger_path)) as db:
        assert db.execute("SELECT COUNT(*) FROM actual_fills").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM publications").fetchone()[0] == 0
        before = db.execute("SELECT COUNT(*) FROM simulation_events").fetchone()[0]
    assert observer(folder, design_path, v3).run()["completed"]
    with closing(sqlite3.connect(restarted.ledger_path)) as db:
        assert db.execute("SELECT COUNT(*) FROM simulation_events").fetchone()[0] == before
    assert not list(restarted.folder.rglob("*.parquet"))


@pytest.mark.parametrize("stage", ["after_intent", "after_event", "after_ledger", "after_checkpoint"])
def test_observed_batch_crash_reuses_prior_intent_after_new_manifest(folder, stage):
    source, design_path, design = setup(folder)
    warmup, a = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1)
    stream.run()
    increment, b = part(source, "increment", range(10, 12), 12)
    v2 = manifest(source, [warmup, increment], 2, v1)
    stream.accept_manifest(v2)
    def crash(at, intent):
        if at == stage and intent["event_count"]:
            raise RuntimeError("observed crash fixture")
    with pytest.raises(RuntimeError, match="observed crash"):
        stream.run(fault_hook=crash)
    tail, c = part(source, "tail", range(12, 16), 16)
    v3 = manifest(source, [warmup, increment, tail], 3, v2)
    restarted = observer(folder, design_path, v3, clock=lambda: "2026-11-21T00:00:00Z")
    assert restarted.run(batch_size=1)["completed"]
    assert restarted.result()["output"] == engine.replay(a + b + c, design, "breakout-fixed")
    with restarted.ledger.connection() as db:
        records = [restarted.ledger._decode(row) for row in db.execute("SELECT * FROM simulation_events")]
    assert len({row["id"] for row in records}) == len(records)
    assert len([row for row in records if row["kind"] == "fill"]) == len(restarted.result()["output"]["fills"])
    assert any(row["recorded_at"] == NOW for row in records)


def test_empty_observation_does_not_finalize_or_create_trades(folder):
    source, design_path, _ = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1)
    stream.run()
    old_state = stream.result()["output"]
    empty, _ = part(source, "empty", [], 20)
    v2 = manifest(source, [warmup, empty], 2, v1)
    stream.accept_manifest(v2)
    status = stream.run()
    assert status["status"] == "waiting_for_data" and not status["completed"]
    assert status["manifest_version"] == 2 and stream.result()["output"] == old_state


@pytest.mark.parametrize("violation", ["previous_hash", "old_prefix", "overlap", "changed_parent", "fake_arrival"])
def test_observed_revisions_and_invalid_source_chain_rejected(folder, violation):
    source, design_path, _ = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1)
    stream.run()
    increment, _ = part(source, "increment", [9] if violation == "overlap" else [10], 11)
    v2 = manifest(source, [warmup, increment], 2, v1)
    if violation in {"previous_hash", "old_prefix", "fake_arrival"}:
        body = json.loads(v2.read_text())
        if violation == "previous_hash":
            body["previous_manifest_sha256"] = "f" * 64
        elif violation == "old_prefix":
            body["parts"][0]["rows"] += 1
        else:
            body["parts"][1]["observed_at"] = iso(START + 11 * 60)
        v2.write_text(json.dumps(body), encoding="utf-8")
    elif violation == "changed_parent":
        parent = source / warmup["path"]
        parent.write_bytes(parent.read_bytes() + b"x")
    checkpoint = (stream.folder / "checkpoint.json").read_bytes()
    with pytest.raises((LedgerError, ValueError)):
        stream.accept_manifest(v2)
    assert (stream.folder / "checkpoint.json").read_bytes() == checkpoint


def test_original_source_caps_cannot_be_reset_by_new_manifest_or_restart(folder):
    source, design_path, _ = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1, max_rows=11)
    stream.run()
    increment, _ = part(source, "increment", range(10, 12), 12)
    v2 = manifest(source, [warmup, increment], 2, v1)
    with pytest.raises(LedgerError, match="original row/byte budget"):
        stream.accept_manifest(v2)
    with pytest.raises(LedgerError, match="caps"):
        observer(folder, design_path, v1, max_rows=100)
    assert stream.status()["source_rows"] == 10 and stream.status()["manifest_version"] == 1


def test_missing_interval_does_not_finish_and_late_backfill_is_rejected(folder):
    source, design_path, _ = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1)
    stream.run()
    skipped, _ = part(source, "skipped", range(11, 16), 16)
    v2 = manifest(source, [warmup, skipped], 2, v1)
    stream.accept_manifest(v2)
    assert stream.run()["status"] == "waiting_for_data"
    backfill, _ = part(source, "backfill", [10], 20)
    v3 = manifest(source, [warmup, skipped, backfill], 3, v2)
    with pytest.raises(LedgerError, match="overlapping or revised"):
        stream.accept_manifest(v3)


def test_future_part_content_cannot_change_consumed_prefix(folder):
    source, design_path, _ = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    a = observer(folder, design_path, v1, session="a")
    b = observer(folder, design_path, v1, session="b")
    a.run(); b.run()
    before = a.result()["output"]
    changed_future, _ = part(source, "future", [10, 11], 12, bump=20)
    v2 = manifest(source, [warmup, changed_future], 2, v1)
    b.accept_manifest(v2)
    assert a.result()["output"] == b.result()["output"] == before


def test_original_design_and_evaluation_end_cannot_change(folder):
    source, design_path, design = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    v1 = manifest(source, [warmup], 1)
    stream = observer(folder, design_path, v1)
    stream.run()
    design["evaluation"]["end"] = iso(START + 60 * 60)
    design_path.write_text(json.dumps(design), encoding="utf-8")
    with pytest.raises(LedgerError, match="design"):
        observer(folder, design_path, v1)
    with pytest.raises(LedgerError, match="design"):
        stream.run()


def test_actual_manifest_metadata_and_observation_hash_contract(folder):
    source, design_path, _ = setup(folder)
    warmup, _ = part(source, "warmup", range(10), 10, role="warmup")
    observation = source / "observation_01.json"
    observation.write_text('{"fixture":true}', encoding="utf-8")
    v1 = manifest(source, [warmup], 1)
    metadata = dict(symbol="BTC", venue="binance_spot", instrument="BTCUSDT", quote_currency="USDT",
                    available_at_basis="observed_arrival", missing_fields=["quote_volume", "taker_buy_quote_volume"],
                    source_intent_sha256="a" * 64, usage="bounded_forward_paper_validation_not_live_trading",
                    observations=[dict(path=observation.name, sha256=file_hash(observation))])
    value = json.loads(v1.read_text())
    v1.write_text(json.dumps(dict(value, **metadata)), encoding="utf-8")
    stream = observer(folder, design_path, v1)
    assert stream.run()["status"] == "waiting_for_data"
    increment, _ = part(source, "increment", [10], 11)
    v2 = manifest(source, [warmup, increment], 2, v1)
    value = json.loads(v2.read_text())
    v2.write_text(json.dumps(dict(value, **metadata)), encoding="utf-8")
    stream.accept_manifest(v2)
    assert stream.run()["cursor"] == 11
    observation.write_text('{"fixture":false}', encoding="utf-8")
    with pytest.raises(LedgerError, match="receipt content"):
        stream.run()


def test_frozen_paper_accepts_core_selected_account_state_identity(folder):
    source, design_path, design = setup(folder)
    second = deepcopy(design["accounts"][0])
    second["id"] = "second-account"
    design["accounts"].append(second)
    design_path.write_text(json.dumps(design), encoding="utf-8")
    full, _ = part(source, "all-bars", range(16), 16, role="warmup")
    receipt = folder / "receipt.json"
    receipt.write_text(json.dumps(dict(bars_sha256=full["sha256"], rows=16)), encoding="utf-8")
    paper = PaperReplay(folder / "frozen", folder / "domain.sqlite", design_path, source / full["path"], receipt,
                        "breakout-fixed", "task-fixture", "frozen-multi-account", clock=lambda: NOW)
    assert paper.run()["completed"]
    state = paper.result()["output"]["state"]
    assert len(state["design"]["accounts"]) == 1 and state["source_design_hash"] != state["design_hash"]
