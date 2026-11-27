"""Append-only research domain records, separate from experiment execution/budget.

The hashes detect accidental changes, not a privileged operator rewriting both
data and hashes. Local approval/confirmation records preserve asserted evidence;
they do not authenticate a human or attest to an exchange by themselves.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3


class LedgerError(ValueError):
    pass


class Conflict(LedgerError):
    pass


class IntegrityError(LedgerError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def timestamp(value):
    if not isinstance(value, str):
        raise LedgerError("timestamp must be an explicit timezone-aware string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise LedgerError("invalid timestamp") from exc
    if parsed.tzinfo is None:
        raise LedgerError("timestamp requires timezone")
    return parsed.astimezone(timezone.utc)


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        raise LedgerError("record must contain finite JSON values") from exc


def content_hash(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,179}", value):
        raise LedgerError("invalid identifier")
    return value


def _fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        raise LedgerError("record fields do not match the declared contract")
    value = json.loads(canonical(value))
    if len(canonical(value).encode("utf-8")) > 1024 * 1024:
        raise LedgerError("record exceeds 1 MiB")
    return value


def _text(value, maximum=2000):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise LedgerError("invalid text")


def _positive(value, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise LedgerError("invalid numeric amount")


TABLES = ("sources", "recommendations", "simulation_events", "actual_fills", "local_approvals", "publications")
PUBLIC_FIELDS = ("id", "version", "research_id", "issued_at", "recorded_at", "data_as_of",
                 "valid_from", "expires_at", "state", "mode", "symbols", "action", "summary",
                 "contract_hash", "evidence_refs", "withdrawal_reason")


class Ledger:
    def __init__(self, path, *, readonly=False, clock=utc_now):
        self.path = Path(path).resolve()
        self.readonly = readonly
        self.clock = clock
        if readonly:
            if not self.path.is_file():
                raise LedgerError("ledger is absent")
            with self.connection() as db:
                if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                    raise LedgerError("unsupported ledger schema")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.connection(write=True) as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise LedgerError("unsupported ledger schema")
                if version == 0:
                    for table in TABLES:
                        sequence = "sequence INTEGER PRIMARY KEY AUTOINCREMENT," if table == "publications" else ""
                        primary = "UNIQUE" if sequence else "PRIMARY KEY"
                        db.execute(f"CREATE TABLE {table} ({sequence} id TEXT {primary}, body TEXT NOT NULL, content_hash TEXT NOT NULL, ingested_at TEXT NOT NULL)")
                        for verb in ("UPDATE", "DELETE"):
                            db.execute(f"CREATE TRIGGER {table}_no_{verb.lower()} BEFORE {verb} ON {table} BEGIN SELECT RAISE(ABORT, 'append-only ledger'); END")
                    db.execute("PRAGMA user_version=1")
                else:
                    present = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if not set(TABLES) <= present:
                        raise IntegrityError("ledger schema is incomplete")

    @contextmanager
    def connection(self, *, write=False):
        if write and self.readonly:
            raise LedgerError("read-only ledger")
        db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=10) if self.readonly else sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout=10000")
            if self.readonly:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _now(self):
        return timestamp(self.clock()).isoformat().replace("+00:00", "Z")

    def _recorded(self, value):
        if timestamp(value["recorded_at"]) > timestamp(self._now()):
            raise LedgerError("recorded_at cannot be in the future")

    @staticmethod
    def _decode(row):
        if row is None:
            raise KeyError("record not found")
        try:
            body = json.loads(row["body"])
            if content_hash(body) != row["content_hash"]:
                raise IntegrityError("stored content hash mismatch")
            timestamp(row["ingested_at"])
            if not isinstance(body, dict) or body["id"] != row["id"]:
                raise IntegrityError("stored record identity mismatch")
            return body
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("invalid stored record") from exc

    def _all(self, db, table):
        return [self._decode(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")]

    def _get(self, db, table, key):
        return self._decode(db.execute(f"SELECT * FROM {table} WHERE id=?", (key,)).fetchone())

    def _append(self, db, table, value):
        identifier(value["id"])
        body, digest = canonical(value), content_hash(value)
        row = db.execute(f"SELECT * FROM {table} WHERE id=?", (value["id"],)).fetchone()
        if row:
            self._decode(row)
            if row["body"] != body:
                raise Conflict("same identity has different content")
            return dict(id=value["id"], content_hash=digest, ingested_at=row["ingested_at"], duplicate=True,
                        **({"sequence": row["sequence"]} if table == "publications" else {}))
        now = self._now()
        cursor = db.execute(f"INSERT INTO {table}(id,body,content_hash,ingested_at) VALUES(?,?,?,?)", (value["id"], body, digest, now))
        return dict(id=value["id"], content_hash=digest, ingested_at=now, duplicate=False,
                    **({"sequence": cursor.lastrowid} if table == "publications" else {}))

    def record_source(self, value):
        value = _fields(value, ("id", "source", "external_id", "revision", "kind", "occurred_at", "available_at", "recorded_at", "payload"))
        self._recorded(value)
        for key in ("id", "source", "external_id"):
            identifier(value[key])
        if type(value["revision"]) is not int or value["revision"] < 1 or value["kind"] not in {"market", "announcement"} or not isinstance(value["payload"], dict):
            raise LedgerError("invalid source record")
        occurred, available, recorded = (timestamp(value[k]) for k in ("occurred_at", "available_at", "recorded_at"))
        if available > recorded or (value["kind"] == "market" and occurred > available):
            raise LedgerError("source visibility time is inconsistent")
        with self.connection(write=True) as db:
            prior = [x for x in self._all(db, "sources") if (x["source"], x["external_id"]) == (value["source"], value["external_id"])]
            existing = [x for x in prior if x["revision"] == value["revision"]]
            if existing and existing[0] != value:
                raise Conflict("source revision is immutable")
            if not existing and value["revision"] != max((x["revision"] for x in prior), default=0) + 1:
                raise Conflict("source revisions must be consecutive")
            if not existing and prior and available < max(timestamp(x["available_at"]) for x in prior):
                raise LedgerError("a revision cannot become visible before its predecessor")
            return self._append(db, "sources", value)

    def record_recommendation(self, value):
        value = _fields(value, ("id", "version", "research_id", "issued_at", "recorded_at", "data_as_of", "valid_from", "expires_at", "state", "mode", "symbols", "action", "summary", "contract_hash", "evidence_refs", "source_ids"), ("withdrawal_reason",))
        identifier(value["id"]); identifier(value["research_id"])
        self._recorded(value)
        if type(value["version"]) is not int or value["version"] < 1 or value["state"] not in {"active", "withdrawn"} or value["mode"] not in {"simulation", "research"}:
            raise LedgerError("invalid recommendation version, state or mode")
        if value["action"] not in {"long", "short", "hold", "cash", "reduce", "exit", "withdraw"}:
            raise LedgerError("unknown recommendation action")
        if not isinstance(value["symbols"], list) or not 1 <= len(value["symbols"]) <= 30:
            raise LedgerError("symbols must be a bounded nonempty list")
        for symbol in value["symbols"]:
            identifier(symbol)
        _text(value["summary"])
        if not re.fullmatch(r"[0-9a-f]{64}", value["contract_hash"]):
            raise LedgerError("contract_hash must be SHA256")
        for key in ("evidence_refs", "source_ids"):
            if not isinstance(value[key], list) or len(value[key]) > 100 or not all(isinstance(x, str) for x in value[key]) or len(set(value[key])) != len(value[key]):
                raise LedgerError("invalid evidence list")
            for item in value[key]:
                _text(item, 300)
        times = {k: timestamp(value[k]) for k in ("issued_at", "recorded_at", "data_as_of", "valid_from", "expires_at")}
        if not times["data_as_of"] <= times["issued_at"] <= times["recorded_at"] or not times["issued_at"] <= times["valid_from"] < times["expires_at"]:
            raise LedgerError("recommendation time ordering is invalid")
        if value["state"] == "withdrawn":
            _text(value.get("withdrawal_reason"))
            if value["action"] != "withdraw" or value["version"] == 1:
                raise LedgerError("withdrawal needs an earlier version and withdraw action")
        elif value["action"] == "withdraw" or "withdrawal_reason" in value:
            raise LedgerError("active recommendation cannot be a withdrawal")
        with self.connection(write=True) as db:
            prior = [x for x in self._all(db, "recommendations") if x["recommendation_id"] == value["id"]]
            existing = [x for x in prior if x["version"] == value["version"]]
            if not existing and value["version"] != max((x["version"] for x in prior), default=0) + 1:
                raise Conflict("recommendation versions must be consecutive")
            if not existing and prior:
                last = prior[-1]
                if times["issued_at"] < timestamp(last["issued_at"]) or value["mode"] != last["mode"]:
                    raise LedgerError("version may not backdate or change simulation/research mode")
            sources = {key: self._get(db, "sources", key) for key in value["source_ids"]}
            if any(timestamp(s["available_at"]) > times["issued_at"] for s in sources.values()):
                raise LedgerError("source was unavailable at recommendation time")
            stored = dict(value, recommendation_id=value["id"], id=f'{value["id"]}:v{value["version"]}', source_hashes={key: content_hash(s) for key, s in sources.items()})
            return self._append(db, "recommendations", stored)

    def _recommendation(self, db, key, version):
        value = self._get(db, "recommendations", f"{identifier(key)}:v{version}")
        for source_id, expected in value["source_hashes"].items():
            if content_hash(self._get(db, "sources", source_id)) != expected:
                raise IntegrityError("recommendation source binding changed")
        return value

    def get_recommendation(self, key, version):
        with self.connection() as db:
            return self._recommendation(db, key, version)

    def append_simulation_event(self, value):
        value = _fields(value, ("id", "research_id", "run_id", "account_id", "kind", "order_id", "occurred_at", "recorded_at", "payload"))
        self._recorded(value)
        for key in ("id", "research_id", "run_id", "account_id", "order_id"):
            identifier(value[key])
        if value["kind"] not in {"order", "fill"} or not isinstance(value["payload"], dict) or timestamp(value["occurred_at"]) > timestamp(value["recorded_at"]):
            raise LedgerError("invalid simulation event")
        with self.connection(write=True) as db:
            if value["kind"] == "fill":
                orders = [x for x in self._all(db, "simulation_events") if x["kind"] == "order" and all(x[k] == value[k] for k in ("run_id", "account_id", "order_id", "research_id"))]
                if not orders or min(timestamp(x["occurred_at"]) for x in orders) > timestamp(value["occurred_at"]):
                    raise LedgerError("simulated fill needs its preceding simulated order")
            return self._append(db, "simulation_events", value)

    def record_actual_fill(self, value):
        value = _fields(value, ("id", "research_id", "venue", "account_ref", "external_id", "order_id", "occurred_at", "recorded_at", "symbol", "side", "quantity", "price", "fee", "fee_currency", "confirmation"))
        self._recorded(value)
        for key in ("id", "research_id", "venue", "account_ref", "external_id", "order_id", "symbol", "fee_currency"):
            identifier(value[key])
        for key in ("quantity", "price"):
            _positive(value[key])
        _positive(value["fee"], zero=True)
        confirmation = _fields(value["confirmation"], ("kind", "reference", "confirmed_at"))
        if confirmation["kind"] not in {"human_confirmation", "exchange_record"} or value["side"] not in {"buy", "sell"}:
            raise LedgerError("actual fill needs an explicit independent confirmation")
        _text(confirmation["reference"], 500)
        if not timestamp(value["occurred_at"]) <= timestamp(confirmation["confirmed_at"]) <= timestamp(value["recorded_at"]):
            raise LedgerError("actual fill confirmation time is inconsistent")
        with self.connection(write=True) as db:
            matches = [x for x in self._all(db, "actual_fills") if all(x[k] == value[k] for k in ("venue", "account_ref", "external_id"))]
            if matches and matches[0] != value:
                raise Conflict("exchange/account/trade identity already recorded")
            return self._append(db, "actual_fills", value)

    def record_local_approval(self, value):
        """Trusted local ingestion only; records evidence, NOT authenticated identity."""
        value = _fields(value, ("id", "recommendation_id", "version", "recommendation_hash", "recorded_at", "actor", "source_reference", "statement"))
        self._recorded(value)
        for key in ("actor", "source_reference", "statement"):
            _text(value[key])
        with self.connection(write=True) as db:
            rec = self._recommendation(db, value["recommendation_id"], value["version"])
            if rec["mode"] != "research" or content_hash(rec) != value["recommendation_hash"] or timestamp(value["recorded_at"]) < timestamp(rec["recorded_at"]):
                raise LedgerError("approval must bind an exact research version and hash")
            return self._append(db, "local_approvals", value)

    def publish(self, publication_id, recommendation_id, version, *, classification, approval_id=None):
        if classification not in {"simulation", "research", "approved"}:
            raise LedgerError("invalid publication classification")
        with self.connection(write=True) as db:
            rec = self._recommendation(db, recommendation_id, version)
            if (rec["mode"] == "simulation") != (classification == "simulation"):
                raise LedgerError("simulation and research cannot be relabelled")
            if classification == "approved":
                if not approval_id:
                    raise LedgerError("approved publication requires an explicit local approval record")
                approval = self._get(db, "local_approvals", approval_id)
                if approval["recommendation_hash"] != content_hash(rec) or approval["recommendation_id"] != recommendation_id or approval["version"] != version:
                    raise LedgerError("approval belongs to another version")
            elif approval_id is not None:
                raise LedgerError("approval_id is only used for approved publications")
            old = db.execute("SELECT * FROM publications WHERE id=?", (publication_id,)).fetchone()
            requested = dict(recommendation_id=recommendation_id, version=version, classification=classification, approval_id=approval_id)
            if old:
                value = self._decode(old)
                if any(value[k] != v for k, v in requested.items()):
                    raise Conflict("publication id already has a different binding")
                return self._append(db, "publications", value)
            prior = self._all(db, "publications")
            for previous in prior:
                if all(previous[k] == requested[k] for k in ("recommendation_id", "version", "classification")):
                    raise Conflict("version/classification was already published under another id")
            same = [x for x in prior if x["recommendation_id"] == recommendation_id]
            if same and version < max(x["version"] for x in same):
                raise Conflict("cannot republish a superseded version as current")
            public = {key: rec[key] for key in PUBLIC_FIELDS if key in rec}
            public["id"] = recommendation_id
            value = dict(id=identifier(publication_id), **requested, recommendation_hash=content_hash(rec),
                         approval_hash=content_hash(approval) if classification == "approved" else None,
                         published_at=self._now(), recommendation=public)
            return self._append(db, "publications", value)

    def _public(self, db, row, now):
        value = self._decode(row)
        rec = self._recommendation(db, value["recommendation_id"], value["version"])
        if content_hash(rec) != value["recommendation_hash"]:
            raise IntegrityError("published recommendation binding changed")
        expected = {key: rec[key] for key in PUBLIC_FIELDS if key in rec}
        expected["id"] = rec["recommendation_id"]
        if value["recommendation"] != expected:
            raise IntegrityError("published fields differ from bound recommendation")
        if value["classification"] == "approved":
            if content_hash(self._get(db, "local_approvals", value["approval_id"])) != value["approval_hash"]:
                raise IntegrityError("local approval binding changed")
        status = "withdrawn" if rec["state"] == "withdrawn" else "scheduled" if now < timestamp(rec["valid_from"]) else "expired" if now >= timestamp(rec["expires_at"]) else "active"
        latest = self._decode(db.execute("SELECT * FROM publications WHERE json_extract(body,'$.recommendation_id')=? ORDER BY sequence DESC LIMIT 1", (value["recommendation_id"],)).fetchone())
        current = latest["version"] == value["version"]
        # Do not expose approval actor/statement, private payloads or actual fills.
        return {"publication_id": value["id"], "sequence": row["sequence"], "publication_hash": row["content_hash"],
                "recommendation_hash": value["recommendation_hash"], "published_at": value["published_at"],
                "classification": value["classification"], "simulation_only": True,
                "version_state": status, "effective_state": status if current else "superseded",
                "is_current_version": current, "current_version": latest["version"],
                "current_publication_id": latest["id"], "is_current_publication": latest["id"] == value["id"],
                "recommendation": value["recommendation"]}

    def read_changes(self, *, after=0, through=None, limit=50):
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 100 or (through is not None and (type(through) is not int or through < after)):
            raise LedgerError("invalid page boundary")
        now = timestamp(self._now())
        with self.connection() as db:
            maximum = db.execute("SELECT COALESCE(MAX(sequence),0) FROM publications").fetchone()[0]
            bound = maximum if through is None else through
            if bound > maximum or after > bound:
                raise LedgerError("cursor is beyond retained publication history")
            rows = db.execute("SELECT * FROM publications WHERE sequence>? AND sequence<=? ORDER BY sequence LIMIT ?", (after, bound, limit + 1)).fetchall()
            items = [self._public(db, row, now) for row in rows[:limit]]
            return dict(items=items, next_after=items[-1]["sequence"] if items else after, through_sequence=bound,
                        has_more=len(rows) > limit, read_at=now.isoformat().replace("+00:00", "Z"))

    def fetch_recommendation(self, recommendation_id, version=None):
        identifier(recommendation_id)
        if version is not None and (type(version) is not int or version < 1):
            raise LedgerError("invalid version")
        with self.connection() as db:
            rows = db.execute("SELECT * FROM publications ORDER BY sequence DESC").fetchall()
            for row in rows:
                value = self._decode(row)
                if value["recommendation_id"] == recommendation_id and (version is None or value["version"] == version):
                    return self._public(db, row, timestamp(self._now()))
            raise KeyError("published recommendation not found")

    def health(self, *, stale_after_seconds=86400):
        if type(stale_after_seconds) is not int or stale_after_seconds < 1:
            raise LedgerError("invalid staleness threshold")
        with self.connection() as db:
            rows = db.execute("SELECT * FROM publications ORDER BY sequence DESC").fetchall()
            now = timestamp(self._now())
            items = [self._public(db, row, now) for row in rows]
            latest_source = max((timestamp(x["recommendation"]["data_as_of"]) for x in items), default=None)
            latest_record = max((timestamp(x["recommendation"]["recorded_at"]) for x in items), default=None)
            latest_publication = max((timestamp(x["published_at"]) for x in items), default=None)
            age = (now - latest_source).total_seconds() if latest_source else None
            fmt = lambda x: x.isoformat().replace("+00:00", "Z") if x else None
            return dict(service="crypto-recommendations", schema="crypto-publications-v1", simulation_only=True,
                        latest_sequence=rows[0]["sequence"] if rows else 0, published_events=len(rows),
                        latest_source_as_of=fmt(latest_source), latest_recorded_at=fmt(latest_record),
                        latest_publication_at=fmt(latest_publication), source_age_seconds=age,
                        stale_after_seconds=stale_after_seconds, stale=age is None or age > stale_after_seconds,
                        freshness_scope="explicitly published data; not a live collector heartbeat")
