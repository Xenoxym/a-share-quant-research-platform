import copy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.cryptoresearch.ledger import Conflict, IntegrityError, Ledger, LedgerError, content_hash


NOW = "2026-11-16T12:00:00Z"


@pytest.fixture
def ledger(tmp_path):
    with tempfile.TemporaryDirectory(prefix="ledger-", dir=tmp_path) as folder:
        yield Ledger(Path(folder) / "ledger.sqlite", clock=lambda: NOW)


def source(**changes):
    return dict(id="source-1", source="fixture", external_id="event-1", revision=1,
                kind="market", occurred_at="2026-11-15T11:00:00Z", available_at="2026-11-15T11:01:00Z",
                recorded_at="2026-11-15T11:02:00Z", payload={"close": 10.0}, **changes)


def recommendation(mode="simulation"):
    return dict(id="rec-1", version=1, research_id="task-fixture", issued_at="2026-11-15T12:00:00Z",
                recorded_at="2026-11-15T12:01:00Z", data_as_of="2026-11-15T11:00:00Z",
                valid_from="2026-11-15T12:00:00Z", expires_at="2026-11-17T12:00:00Z",
                state="active", mode=mode, symbols=["ETHUSDT"], action="cash", summary="Synthetic contract; no live order.",
                contract_hash="a" * 64, evidence_refs=["fixture-evidence-1"], source_ids=["source-1"])


def stored_recommendation(ledger, mode="simulation"):
    ledger.record_source(source())
    rec = recommendation(mode)
    ledger.record_recommendation(rec)
    return rec


def withdrawal(rec):
    return dict(rec, version=2, state="withdrawn", action="withdraw", withdrawal_reason="Synthetic retraction",
                issued_at="2026-11-16T10:00:00Z", recorded_at="2026-11-16T10:01:00Z",
                valid_from="2026-11-16T10:00:00Z")


def test_source_revision_visibility_and_idempotency(ledger):
    first = source()
    assert ledger.record_source(first)["duplicate"] is False
    assert ledger.record_source(first)["duplicate"] is True
    changed = dict(first, payload={"close": 11})
    with pytest.raises(Conflict):
        ledger.record_source(changed)
    changed.update(id="source-2", revision=2, available_at="2026-11-15T11:03:00Z", recorded_at="2026-11-15T11:04:00Z")
    ledger.record_source(changed)
    changed.update(id="source-3", revision=3, available_at="2026-11-15T11:02:00Z")
    with pytest.raises(LedgerError):
        ledger.record_source(changed)
    invalid = dict(first, id="source-bad", external_id="bad", available_at="2026-11-15T10:00:00Z")
    with pytest.raises(LedgerError):
        ledger.record_source(invalid)


def test_future_announced_event_is_allowed_but_future_visibility_is_not(ledger):
    announcement = dict(source(), kind="announcement", occurred_at="2026-12-01T12:00:00Z")
    ledger.record_source(announcement)
    rec = recommendation()
    ledger.record_recommendation(rec)
    future = dict(announcement, id="future", external_id="future", available_at="2026-11-16T10:00:00Z", recorded_at="2026-11-16T11:00:00Z")
    ledger.record_source(future)
    rec.update(id="future-rec", source_ids=["future"])
    with pytest.raises(LedgerError, match="unavailable"):
        ledger.record_recommendation(rec)


@pytest.mark.parametrize("patch", [
    {"issued_at": "2026-11-15T10:00:00Z"}, {"recorded_at": "2027-01-01T00:00:00Z"},
    {"issued_at": "2026-11-15T12:00:00"}, {"expires_at": "2026-11-15T11:00:00Z"},
    {"mode": "live"}, {"action": "withdraw_funds"}, {"version": True}, {"contract_hash": "fake"},
])
def test_recommendation_invalid_time_and_live_contract_rejected(ledger, patch):
    ledger.record_source(source())
    with pytest.raises(LedgerError):
        ledger.record_recommendation(dict(recommendation(), **patch))


def test_recommendation_duplicates_conflicts_withdrawal_expiry_and_restart(ledger):
    rec = stored_recommendation(ledger)
    assert ledger.record_recommendation(rec)["duplicate"]
    with pytest.raises(Conflict):
        ledger.record_recommendation(dict(rec, summary="different"))
    with pytest.raises(Conflict):
        ledger.record_recommendation(dict(rec, version=3))
    first = ledger.publish("pub-1", rec["id"], 1, classification="simulation")
    assert ledger.publish("pub-1", rec["id"], 1, classification="simulation")["sequence"] == first["sequence"]
    with pytest.raises(Conflict):
        ledger.publish("pub-duplicate", rec["id"], 1, classification="simulation")
    ledger.record_recommendation(withdrawal(rec))
    ledger.publish("pub-2", rec["id"], 2, classification="simulation")
    reopened = Ledger(ledger.path, readonly=True, clock=lambda: NOW)
    assert reopened.fetch_recommendation("rec-1")["effective_state"] == "withdrawn"
    assert reopened.fetch_recommendation("rec-1", 1)["recommendation"]["version"] == 1
    expired = Ledger(ledger.path, readonly=True, clock=lambda: "2026-11-18T00:00:00Z")
    assert expired.fetch_recommendation("rec-1", 1)["version_state"] == "expired"
    assert expired.fetch_recommendation("rec-1", 1)["effective_state"] == "superseded"
    assert expired.fetch_recommendation("rec-1")["effective_state"] == "withdrawn"
    with pytest.raises(LedgerError):
        reopened.record_source(source())


def test_snapshot_pages_resume_with_new_concurrent_publication(ledger):
    rec = stored_recommendation(ledger)
    ledger.publish("pub-1", "rec-1", 1, classification="simulation")
    second = dict(rec, id="rec-2")
    ledger.record_recommendation(second)
    ledger.publish("pub-2", "rec-2", 1, classification="simulation")
    first_page = ledger.read_changes(limit=1)
    assert first_page["through_sequence"] == 2 and first_page["has_more"]
    ledger.record_recommendation(withdrawal(rec))
    ledger.publish("pub-3", "rec-1", 2, classification="simulation")
    second_page = ledger.read_changes(after=first_page["next_after"], through=first_page["through_sequence"], limit=1)
    assert [x["publication_id"] for x in second_page["items"]] == ["pub-2"]
    assert not second_page["has_more"]
    assert [x["publication_id"] for x in ledger.read_changes(after=2)["items"]] == ["pub-3"]
    with pytest.raises(LedgerError):
        ledger.read_changes(after=99)
    with pytest.raises(LedgerError):
        ledger.read_changes(limit=101)
    with pytest.raises(LedgerError):
        ledger.read_changes(through=999)


def test_actual_fills_require_independent_confirmation_and_never_publish(ledger):
    rec = stored_recommendation(ledger)
    event = dict(id="sim-order", research_id="task-fixture", run_id="run-fixture", account_id="sim-account", kind="order",
                 order_id="order-1", occurred_at="2026-11-15T13:00:00Z", recorded_at="2026-11-15T14:00:00Z", payload={"quantity": 2})
    with pytest.raises(LedgerError):
        ledger.append_simulation_event(dict(event, id="sim-fill", kind="fill"))
    ledger.append_simulation_event(event)
    ledger.append_simulation_event(dict(event, id="sim-fill", kind="fill"))
    with ledger.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM actual_fills").fetchone()[0] == 0
    actual = dict(id="actual-1", research_id="task-fixture", venue="fixture", account_ref="PRIVATE-ACCOUNT",
                  external_id="trade-1", order_id="real-order-1", occurred_at="2026-11-15T13:00:00Z", recorded_at="2026-11-15T14:00:00Z",
                  symbol="ETHUSDT", side="buy", quantity=12345, price=100, fee=1, fee_currency="USDT",
                  confirmation={"kind": "human_confirmation", "reference": "TEST-ONLY-confirmation", "confirmed_at": "2026-11-15T13:30:00Z"})
    invalid = copy.deepcopy(actual)
    invalid["confirmation"]["kind"] = "simulation_inference"
    with pytest.raises(LedgerError):
        ledger.record_actual_fill(invalid)
    ledger.record_actual_fill(actual)
    assert ledger.record_actual_fill(actual)["duplicate"]
    with pytest.raises(Conflict):
        ledger.record_actual_fill(dict(actual, id="actual-2"))
    ledger.publish("pub-1", rec["id"], 1, classification="simulation")
    exposed = json.dumps(ledger.read_changes()) + json.dumps(ledger.health())
    assert "PRIVATE-ACCOUNT" not in exposed and "12345" not in exposed and "real-order-1" not in exposed


def test_approval_requires_exact_version_and_cannot_relabel_simulation(ledger):
    rec = stored_recommendation(ledger, "research")
    with pytest.raises(LedgerError):
        ledger.publish("pub-1", "rec-1", 1, classification="approved")
    stored = ledger.get_recommendation("rec-1", 1)
    approval = dict(id="approval-fixture", recommendation_id="rec-1", version=1, recommendation_hash=content_hash(stored),
                    recorded_at="2026-11-16T10:00:00Z", actor="TEST-ONLY-operator", source_reference="TEST-ONLY-user-message",
                    statement="Fixture explicit approval of this exact version; not real authorization.")
    with pytest.raises(LedgerError):
        ledger.record_local_approval(dict(approval, recommendation_hash="b" * 64))
    ledger.record_local_approval(approval)
    ledger.publish("pub-1", "rec-1", 1, classification="approved", approval_id=approval["id"])
    assert "TEST-ONLY-operator" not in json.dumps(ledger.read_changes())
    ledger.record_recommendation(withdrawal(rec))
    with pytest.raises(LedgerError):
        ledger.publish("pub-2", "rec-1", 2, classification="approved", approval_id=approval["id"])
    simulation = dict(rec, id="sim-rec", mode="simulation")
    ledger.record_recommendation(simulation)
    with pytest.raises(LedgerError):
        ledger.publish("pub-sim", "sim-rec", 1, classification="research")


def test_append_only_and_content_tamper_detection(ledger):
    stored_recommendation(ledger)
    ledger.publish("pub-1", "rec-1", 1, classification="simulation")
    with closing(sqlite3.connect(ledger.path)) as db, db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE recommendations SET body='{}'")
        db.execute("DROP TRIGGER recommendations_no_update")
        value = json.loads(db.execute("SELECT body FROM recommendations").fetchone()[0])
        value["summary"] = "tampered"
        db.execute("UPDATE recommendations SET body=?", (json.dumps(value),))
    with pytest.raises(IntegrityError):
        ledger.fetch_recommendation("rec-1")


def test_bound_source_hash_detects_source_body_and_hash_rewrite(ledger):
    stored_recommendation(ledger)
    ledger.publish("pub-1", "rec-1", 1, classification="simulation")
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute("DROP TRIGGER sources_no_update")
        value = json.loads(db.execute("SELECT body FROM sources").fetchone()[0])
        value["payload"]["close"] = 999
        db.execute("UPDATE sources SET body=?,content_hash=?", (json.dumps(value), content_hash(value)))
    with pytest.raises(IntegrityError):
        ledger.read_changes()


def test_nonfinite_amounts_and_unknown_fields_are_rejected(ledger):
    for bad in (float("nan"), float("inf")):
        with pytest.raises(LedgerError):
            ledger.record_source(dict(source(), payload={"bad": bad}))
    with pytest.raises(LedgerError):
        ledger.record_source(dict(source(), live=True))


def test_health_reports_published_freshness_only(ledger):
    assert ledger.health()["stale"] and ledger.health()["latest_source_as_of"] is None
    stored_recommendation(ledger)
    assert ledger.health()["published_events"] == 0
    ledger.publish("pub-1", "rec-1", 1, classification="simulation")
    health = ledger.health()
    assert health["simulation_only"] and health["source_age_seconds"] == 90000
    assert health["stale"]


def test_concurrent_duplicate_publication_has_one_sequence(ledger):
    stored_recommendation(ledger)
    def publish(_):
        return Ledger(ledger.path, clock=lambda: NOW).publish("pub-shared", "rec-1", 1, classification="simulation")
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(publish, range(2)))
    assert {x["sequence"] for x in receipts} == {1}
    assert sum(not x["duplicate"] for x in receipts) == 1
    assert ledger.health()["published_events"] == 1


def test_publication_payload_cannot_diverge_even_if_its_hash_is_rewritten(ledger):
    stored_recommendation(ledger)
    ledger.publish("pub-1", "rec-1", 1, classification="simulation")
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute("DROP TRIGGER publications_no_update")
        value = json.loads(db.execute("SELECT body FROM publications").fetchone()[0])
        value["recommendation"]["summary"] = "unbound replacement"
        db.execute("UPDATE publications SET body=?,content_hash=?", (json.dumps(value), content_hash(value)))
    with pytest.raises(IntegrityError, match="published fields"):
        ledger.fetch_recommendation("rec-1")
