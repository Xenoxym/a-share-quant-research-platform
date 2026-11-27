"""Bounded deterministic paper replay with immutable batch intents and recovery.

Only simulated order/fill records are written. This module never calls an
exchange, a model, an approval publisher or an experiment registration API.
The calling registered operation remains responsible for numerical budgets.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path

from . import contracts, engine, ledger as ledger_module
from .contracts import identity, timestamp, validate_design
from .ledger import Ledger, LedgerError, canonical, identifier, utc_now
from .mcp_server import strict_json
from ..technical.artifacts import write_json


MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_ROWS = 1000000


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    return strict_json(Path(path).read_text(encoding="utf-8-sig"))


@contextmanager
def _owner(folder):
    """Kernel ownership is released on process death; deterministic work only."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "owner.lock").open("a+b") as stream:
        stream.seek(0)
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b"0"); stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("paper session has a live owner; do not start another") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _identity_files(paths):
    records = {}
    for name, path in paths.items():
        path = Path(path).resolve()
        if not path.is_file() or path.stat().st_size > MAX_INPUT_BYTES:
            raise LedgerError("paper input is absent or exceeds 256 MiB")
        records[name] = dict(path=str(path), sha256=file_hash(path), bytes=path.stat().st_size)
    return records


def _bars(path, design):
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        import pandas as pd
        import pyarrow.parquet as pq
        metadata = pq.ParquetFile(path)
        if metadata.metadata.num_rows > MAX_ROWS:
            raise LedgerError("paper source row cap exceeded")
        columns = sorted(engine.BAR_FIELDS | ({"source_interval_complete"} & set(metadata.schema.names)))
        raw = pd.read_parquet(path, columns=columns).to_dict("records")
    elif suffix == ".jsonl":
        with Path(path).open(encoding="utf-8-sig") as stream:
            raw = []
            for line in stream:
                if line.strip():
                    raw.append(strict_json(line))
                if len(raw) > MAX_ROWS:
                    raise LedgerError("paper source row cap exceeded")
    elif suffix == ".json":
        raw = _read_json(path)
    else:
        raise LedgerError("paper bars must be Parquet, JSON or JSONL")
    if not isinstance(raw, list) or not raw or len(raw) > MAX_ROWS:
        raise LedgerError("paper source requires bounded nonempty bars")
    end = timestamp(design["evaluation"]["end"])
    normalized = []
    for row in raw:
        if not isinstance(row, dict):
            raise LedgerError("market rows must be objects")
        if row.get("symbol") not in design["market"]["symbols"]:
            continue
        bar = engine.normalize_bar(row, design)
        if timestamp(bar["close_time"]) <= end:
            normalized.append(bar)
    normalized.sort(key=lambda row: (timestamp(row["open_time"]), row["symbol"]))
    seen = set()
    for row in normalized:
        key = (row["symbol"], row["open_time"])
        if key in seen:
            raise LedgerError("paper source has duplicate market intervals")
        seen.add(key)
    # Partial source downloads may contain a complete explicitly selected window.
    # Require full coverage of that design window, regardless of receipt status.
    start = timestamp(design["evaluation"]["start"])
    interval = design["data_policy"]["interval_seconds"]
    expected = int((end - start) / interval)
    if end - start != expected * interval or expected < 1:
        raise LedgerError("evaluation boundaries must align with the bar interval")
    for symbol in design["market"]["symbols"]:
        times = [timestamp(row["open_time"]) for row in normalized if row["symbol"] == symbol and timestamp(row["open_time"]) >= start]
        if len(times) != expected or any(time != start + i * interval for i, time in enumerate(times)):
            raise LedgerError("paper evaluation window has missing market bars")
    return normalized, len(raw)


class PaperReplay:
    def __init__(self, session_dir, ledger_path, design_path, bars_path, receipt_path,
                 account_id, research_id, session_id, *, clock=utc_now):
        self.folder = Path(session_dir).resolve()
        self.ledger_path = Path(ledger_path).resolve()
        self.clock = clock
        for key in (account_id, research_id, session_id):
            identifier(key)
        paths = dict(design=design_path, bars=bars_path, receipt=receipt_path)
        identities = _identity_files(paths)
        self.design = validate_design(_read_json(design_path))
        receipt = _read_json(receipt_path)
        if not isinstance(receipt, dict):
            raise LedgerError("source receipt must be an object")
        declared = receipt.get("bars_sha256", receipt.get("processed_sha256"))
        if declared != identities["bars"]["sha256"]:
            raise LedgerError("source receipt does not bind the exact bars bytes")
        self.bars, source_rows = _bars(bars_path, self.design)
        if "rows" in receipt and receipt["rows"] != source_rows:
            raise LedgerError("source receipt row count differs")
        if not self.bars:
            raise LedgerError("no paper bars in the selected design")
        now = timestamp(clock())
        if any(max(timestamp(row[k]) for k in ("close_time", "available_at", "retrieved_at")) > now for row in self.bars):
            raise LedgerError("paper input contains data not yet available")
        # Check the exact bytes again after parsing; never rely on mtime.
        if _identity_files(paths) != identities:
            raise LedgerError("paper input changed while reading")
        initial = engine.new_state(self.design, account_id)
        implementation = _identity_files(dict(engine=engine.__file__, contracts=contracts.__file__, paper=__file__))
        self.manifest = dict(schema="crypto-paper-session-v1", mode="simulation_only", session_id=session_id,
                             account_id=account_id, research_id=research_id, ledger_path=str(self.ledger_path),
                             inputs=identities, implementation=implementation, design_hash=identity(self.design),
                             normalized_bars_hash=identity(self.bars), total_bars=len(self.bars),
                             source_receipt_status=receipt.get("status", "unspecified"),
                             scope="fixed_complete_window_replay_not_live_exchange_execution")
        self.binding_hash = identity(self.manifest)
        with _owner(self.folder):
            manifest_path = self.folder / "session.json"
            checkpoint_path = self.folder / "checkpoint.json"
            if manifest_path.exists():
                if _read_json(manifest_path) != self.manifest:
                    raise LedgerError("paper session input, implementation or identity changed")
                if not checkpoint_path.is_file():
                    raise LedgerError("existing paper session is missing its checkpoint; no guessed restart")
                if not self.ledger_path.is_file():
                    raise LedgerError("paper session ledger is missing; no empty replacement")
                self.ledger = Ledger(self.ledger_path, clock=clock)
            else:
                if checkpoint_path.exists() or (self.folder / "batches").exists():
                    raise LedgerError("unbound paper state exists; no overwrite")
                self.ledger = Ledger(self.ledger_path, clock=clock)
                write_json(manifest_path, self.manifest)
                write_json(checkpoint_path, dict(schema="crypto-paper-checkpoint-v1", binding_hash=self.binding_hash,
                           cursor=0, completed=False, state=initial, state_hash=identity(initial), last_batch=None))
            self._checkpoint()

    def _verify_inputs(self):
        for group in ("inputs", "implementation"):
            for entry in self.manifest[group].values():
                if file_hash(entry["path"]) != entry["sha256"]:
                    raise LedgerError("frozen paper input or implementation changed")
        if _read_json(self.folder / "session.json") != self.manifest:
            raise LedgerError("paper session manifest changed")

    def _checkpoint(self):
        value = _read_json(self.folder / "checkpoint.json")
        if value.get("schema") != "crypto-paper-checkpoint-v1" or value.get("binding_hash") != self.binding_hash or value.get("state_hash") != identity(value.get("state")):
            raise LedgerError("paper checkpoint content binding failed")
        if type(value.get("cursor")) is not int or not 0 <= value["cursor"] <= len(self.bars):
            raise LedgerError("paper checkpoint cursor is invalid")
        if value["state"].get("source_design_hash", value["state"]["design_hash"]) != self.manifest["design_hash"] or value["state"]["account"]["id"] != self.manifest["account_id"] or value["state"]["seen_rows"] != value["cursor"]:
            raise LedgerError("paper checkpoint state identity differs")
        if value["completed"] != (value["cursor"] == len(self.bars) and value["state"]["finalized"]):
            raise LedgerError("paper checkpoint completion differs")
        if value["last_batch"] is not None:
            intent = _read_json(self.folder / "batches" / value["last_batch"])
            if intent["post_state_hash"] != value["state_hash"] or intent["end"] != value["cursor"] or intent["binding_hash"] != self.binding_hash:
                raise LedgerError("checkpoint does not match its durable batch intent")
        return value

    def status(self):
        value = self._checkpoint()
        self._verify_committed_ledger(value)
        return self._status(value)

    def _status(self, value):
        return dict(session_id=self.manifest["session_id"], account_id=self.manifest["account_id"],
                    cursor=value["cursor"], total_bars=len(self.bars), completed=value["completed"],
                    state_hash=value["state_hash"], simulation_only=True,
                    order_events=len(value["state"]["orders"]), simulated_fills=len(value["state"]["fills"]))

    def _verify_committed_ledger(self, checkpoint):
        with self.ledger.connection() as db:
            for path in sorted((self.folder / "batches").glob("batch-*.json")):
                intent = _read_json(path)
                if intent["end"] <= checkpoint["cursor"]:
                    try:
                        events = [self.ledger._get(db, "simulation_events", event_id) for event_id in intent["event_ids"]]
                    except KeyError as exc:
                        raise LedgerError("committed paper events are missing from the ledger") from exc
                    if intent["binding_hash"] != self.binding_hash or identity(events) != intent["events_hash"]:
                        raise LedgerError("committed paper ledger differs from its batch intent")

    def result(self):
        checkpoint = self._checkpoint()
        self._verify_committed_ledger(checkpoint)
        return dict(paper_status=self._status(checkpoint), output=engine.result(checkpoint["state"]))

    def _events(self, before, after, recorded_at):
        namespace = identity(dict(session=self.manifest["session_id"], account=self.manifest["account_id"]))[:24]
        events = []
        for kind, field in (("order", "orders"), ("fill", "fills")):
            for index in range(len(before[field]), len(after[field])):
                item = after[field][index]
                events.append(dict(id=f"paper-{namespace}-{kind}-{index + 1:09d}", research_id=self.manifest["research_id"],
                                   run_id=self.manifest["session_id"], account_id=self.manifest["account_id"], kind=kind,
                                   order_id=item["order_id"], occurred_at=item["timestamp"], recorded_at=recorded_at,
                                   payload=dict(engine_event=item, mode="simulation_only")))
        return events

    def run(self, *, batch_size=1000, max_batches=100, fault_hook=None):
        """Run a bounded number of batches; fault_hook is for deterministic tests."""
        if type(batch_size) is not int or not 1 <= batch_size <= 10000 or type(max_batches) is not int or not 1 <= max_batches <= 10000:
            raise LedgerError("paper batches must have finite bounds")
        with _owner(self.folder):
            self._verify_inputs()
            self._verify_committed_ledger(self._checkpoint())
            for _ in range(max_batches):
                checkpoint = self._checkpoint()
                if checkpoint["completed"]:
                    break
                start = checkpoint["cursor"]
                batch_name = f"batch-{start:09d}.json"
                intent_path = self.folder / "batches" / batch_name
                saved = _read_json(intent_path) if intent_path.exists() else None
                end = saved["end"] if saved else min(len(self.bars), start + batch_size)
                if type(end) is not int or not start < end <= min(len(self.bars), start + 10000):
                    raise LedgerError("invalid original paper batch boundary")
                recorded_at = saved["recorded_at"] if saved else self.clock()
                state = deepcopy(checkpoint["state"])
                for bar in self.bars[start:end]:
                    engine.reduce_bar(state, bar)
                if end == len(self.bars):
                    engine.finalize(state)
                events = self._events(checkpoint["state"], state, recorded_at)
                intent = dict(schema="crypto-paper-batch-v1", binding_hash=self.binding_hash, start=start, end=end,
                              recorded_at=recorded_at, pre_state_hash=checkpoint["state_hash"], post_state_hash=identity(state),
                              bars_hash=identity(self.bars[start:end]), events_hash=identity(events), event_count=len(events),
                              event_ids=[event["id"] for event in events])
                if saved is not None:
                    if saved != intent:
                        raise LedgerError("recomputed paper batch differs from durable intent; no retry")
                else:
                    write_json(intent_path, intent)
                if fault_hook:
                    fault_hook("after_intent", intent)
                for index, event in enumerate(events):
                    self.ledger.append_simulation_event(event)
                    if fault_hook:
                        fault_hook("after_event", dict(intent, event_index=index))
                if fault_hook:
                    fault_hook("after_ledger", intent)
                write_json(self.folder / "checkpoint.json", dict(schema="crypto-paper-checkpoint-v1", binding_hash=self.binding_hash,
                           cursor=end, completed=state["finalized"], state=state, state_hash=identity(state), last_batch=batch_name))
                if fault_hook:
                    fault_hook("after_checkpoint", intent)
            status = self.status()
            if status["completed"]:
                checkpoint = self._checkpoint()
                completion = dict(schema="crypto-paper-completion-v1", binding_hash=self.binding_hash, **status,
                                  summary=engine.result(checkpoint["state"])["summary"],
                                  actual_fills_created=0, approvals_created=0, publication_events_created=0)
                path = self.folder / "completion.json"
                if path.exists() and _read_json(path) != completion:
                    raise LedgerError("paper completion receipt changed")
                if not path.exists():
                    write_json(path, completion)
            return status


def _immutable_bytes(path, raw):
    """Retain small source manifests exactly; shared Parquet parents stay in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise LedgerError("immutable source manifest changed")
        return
    with path.open("xb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())


class ObservedPaperStream(PaperReplay):
    """Replay an append-only, bounded sequence of already captured observations.

    The source's actual available_at is retained, but records are written now:
    this is not a claim that recommendations were emitted at past source times.
    The same engine delays signals until a subsequent supplied market opening
    reaches available_at. Missing ticks/quotes are never invented.
    """

    def __init__(self, session_dir, ledger_path, design_path, manifest_path,
                 account_id, research_id, session_id, *, max_rows=10000,
                 max_bytes=64 * 1024 * 1024, max_parts=32, clock=utc_now):
        self.folder = Path(session_dir).resolve()
        self.ledger_path = Path(ledger_path).resolve()
        self.clock = clock
        self.source_root = Path(manifest_path).resolve().parent
        for key in (account_id, research_id, session_id):
            identifier(key)
        for value, cap in ((max_rows, MAX_ROWS), (max_bytes, MAX_INPUT_BYTES), (max_parts, 256)):
            if type(value) is not int or not 1 <= value <= cap:
                raise LedgerError("observed stream requires bounded source limits")
        design_identity = _identity_files({"design": design_path})["design"]
        self.design = validate_design(_read_json(design_path))
        if self.design["data_policy"]["available_at_basis"] != "observed_arrival" or self.design["study_scope"] != "forward_simulation":
            raise LedgerError("observed stream requires forward_simulation with observed_arrival")
        self.initial = engine.new_state(self.design, account_id)
        self.manifest = dict(schema="crypto-observed-paper-session-v1", mode="simulation_only", session_id=session_id,
                             account_id=account_id, research_id=research_id, ledger_path=str(self.ledger_path),
                             design=design_identity, design_hash=identity(self.design), source_root=str(self.source_root),
                             max_rows=max_rows, max_bytes=max_bytes, max_parts=max_parts,
                             implementation=_identity_files(dict(engine=engine.__file__, contracts=contracts.__file__,
                                                                ledger=ledger_module.__file__, paper=__file__)),
                             scope="captured_observed_stream_replay_not_contemporaneous_recommendations")
        self.binding_hash = identity(self.manifest)
        with _owner(self.folder):
            config_path = self.folder / "session.json"
            checkpoint_path = self.folder / "checkpoint.json"
            if config_path.exists():
                if _read_json(config_path) != self.manifest:
                    raise LedgerError("observed session design, caps, implementation or identity changed")
                if not checkpoint_path.is_file() or not self.ledger_path.is_file():
                    raise LedgerError("observed session checkpoint or ledger missing; no guessed restart")
            else:
                if checkpoint_path.exists() or (self.folder / "source_head.json").exists() or (self.folder / "batches").exists():
                    raise LedgerError("unbound observed session data exists")
                self.ledger = Ledger(self.ledger_path, clock=clock)
                write_json(config_path, self.manifest)
                write_json(checkpoint_path, dict(schema="crypto-observed-paper-checkpoint-v1", binding_hash=self.binding_hash,
                           cursor=0, completed=False, state=self.initial, state_hash=identity(self.initial),
                           consumed_bars_hash=hashlib.sha256(b"").hexdigest(), last_batch=None))
            self.ledger = Ledger(self.ledger_path, clock=clock)
            self._accept_manifest(manifest_path)
            self._checkpoint()
            self._verify_committed_ledger(self._checkpoint())

    def _manifest_file(self, digest):
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise LedgerError("invalid source manifest hash")
        return self.folder / "source_manifests" / (digest + ".json")

    def _read_manifest(self, path):
        path = Path(path).resolve()
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise LedgerError("source manifest missing or too large")
        raw = path.read_bytes()
        value = strict_json(raw.decode("utf-8-sig"))
        required = {"schema", "version", "previous_manifest_sha256", "created_at", "parts"}
        optional = {"symbol", "venue", "instrument", "quote_currency", "available_at_basis", "missing_fields",
                    "source_intent_sha256", "usage", "observations"}
        if not isinstance(value, dict) or not required <= set(value) or set(value) - required - optional or value["schema"] != "crypto-observed-increment-manifest-v1":
            raise LedgerError("invalid observed manifest contract")
        market = self.design["market"]
        for key in ("venue", "quote_currency"):
            if key in value and value[key] != market[key]:
                raise LedgerError("observed manifest market identity differs")
        if "symbol" in value and (market["symbols"] != [value["symbol"]] or value.get("instrument") != market["instrument"][value["symbol"]]):
            raise LedgerError("observed manifest symbol/instrument differs")
        if "available_at_basis" in value and value["available_at_basis"] != "observed_arrival":
            raise LedgerError("observed manifest cannot relabel historical availability")
        if "missing_fields" in value and (not isinstance(value["missing_fields"], list) or any(key not in {"quote_volume", "taker_buy_quote_volume"} for key in value["missing_fields"])):
            raise LedgerError("unknown missing observed field")
        if "source_intent_sha256" in value:
            self._manifest_file(value["source_intent_sha256"])
        if type(value["version"]) is not int or not 1 <= value["version"] <= self.manifest["max_parts"]:
            raise LedgerError("observed manifest version exceeds its fixed cap")
        if timestamp(value["created_at"]) > timestamp(self.clock()):
            raise LedgerError("observed manifest is from the future")
        if not isinstance(value["parts"], list) or not 1 <= len(value["parts"]) <= self.manifest["max_parts"]:
            raise LedgerError("observed manifest requires a bounded part list")
        if value["version"] == 1:
            if value["previous_manifest_sha256"] is not None:
                raise LedgerError("first observed manifest must have no predecessor")
        else:
            self._manifest_file(value["previous_manifest_sha256"])
        return value, raw, hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _unchanged_prefix(previous, current):
        mutable = {"version", "previous_manifest_sha256", "created_at", "parts", "observations"}
        if {k: v for k, v in previous.items() if k not in mutable} != {k: v for k, v in current.items() if k not in mutable}:
            return False
        prior_observations = previous.get("observations", [])
        return timestamp(current["created_at"]) >= timestamp(previous["created_at"]) and current["parts"][:len(previous["parts"])] == previous["parts"] and current.get("observations", [])[:len(prior_observations)] == prior_observations

    def _load_parts(self, value):
        import pandas as pd
        import pyarrow.parquet as pq
        bars, part_ends, last_keys, seen_paths = [], [], {}, set()
        total_rows = total_bytes = 0
        previous_observed = None
        maximum_close = {}
        required = {"path", "sha256", "bytes", "rows", "role", "observed_at"}
        observations = value.get("observations", [])
        if not isinstance(observations, list) or len(observations) > self.manifest["max_parts"]:
            raise LedgerError("invalid bounded observation receipts")
        for observation in observations:
            if not isinstance(observation, dict) or set(observation) != {"path", "sha256"}:
                raise LedgerError("invalid observation receipt identity")
            relative = Path(observation["path"])
            path = (self.source_root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(self.source_root) or not path.is_file() or path.stat().st_size > 1024 * 1024 or file_hash(path) != observation["sha256"]:
                raise LedgerError("observed receipt content or path changed")
        for number, part in enumerate(value["parts"]):
            if not isinstance(part, dict) or set(part) != required:
                raise LedgerError("observed part fields differ from contract")
            relative = Path(part["path"])
            path = (self.source_root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(self.source_root) or path in seen_paths or path.suffix.lower() != ".parquet":
                raise LedgerError("observed part path is not a unique local Parquet reference")
            seen_paths.add(path)
            if part["role"] != ("warmup" if number == 0 else "new_closed_bars"):
                raise LedgerError("only the first observed part can be warmup")
            for key in ("rows", "bytes"):
                if type(part[key]) is not int or part[key] < 0:
                    raise LedgerError("observed part counts must be nonnegative integers")
            total_rows += part["rows"]; total_bytes += part["bytes"]
            if total_rows > self.manifest["max_rows"] or total_bytes > self.manifest["max_bytes"]:
                raise LedgerError("observed source exceeded original row/byte budget")
            observed = timestamp(part["observed_at"])
            if observed > timestamp(value["created_at"]) or observed > timestamp(self.clock()) or (previous_observed is not None and observed < previous_observed):
                raise LedgerError("observation times must preserve actual arrival order")
            previous_observed = observed
            if not path.is_file() or path.stat().st_size != part["bytes"] or file_hash(path) != part["sha256"]:
                raise LedgerError("shared observed part content changed")
            metadata = pq.ParquetFile(path)
            if metadata.metadata.num_rows != part["rows"]:
                raise LedgerError("observed part row count changed")
            columns = sorted(engine.BAR_FIELDS | ({"source_interval_complete"} & set(metadata.schema.names)))
            frame = pd.read_parquet(path, columns=columns)
            selected = []
            for raw in frame.to_dict("records"):
                if raw.get("symbol") not in self.design["market"]["symbols"]:
                    raise LedgerError("observed source contains an undeclared symbol")
                bar = engine.normalize_bar(raw, self.initial["design"])
                if timestamp(bar["available_at"]) != observed or timestamp(bar["retrieved_at"]) != observed:
                    raise LedgerError("part rows must retain the exact actual observed arrival")
                symbol, opening = bar["symbol"], timestamp(bar["open_time"])
                if opening <= last_keys.get(symbol, float("-inf")):
                    raise LedgerError("overlapping or revised observed bars cannot rewrite prior decisions")
                last_keys[symbol] = opening
                maximum_close[symbol] = max(maximum_close.get(symbol, float("-inf")), timestamp(bar["close_time"]))
                if timestamp(bar["close_time"]) <= timestamp(self.design["evaluation"]["end"]):
                    selected.append(bar)
            selected.sort(key=lambda row: (timestamp(row["open_time"]), row["symbol"]))
            if bars and selected and (timestamp(selected[0]["open_time"]), selected[0]["symbol"]) <= (timestamp(bars[-1]["open_time"]), bars[-1]["symbol"]):
                raise LedgerError("late observed market intervals require separate investigation, not backfill")
            bars.extend(selected)
            part_ends.append(len(bars))
            if file_hash(path) != part["sha256"]:
                raise LedgerError("observed part changed during reading")
        prefix = [hashlib.sha256(b"").hexdigest()]
        for bar in bars:
            prefix.append(hashlib.sha256(bytes.fromhex(prefix[-1]) + canonical(bar).encode("utf-8")).hexdigest())
        return dict(bars=bars, part_ends=part_ends, prefix=prefix, total_rows=total_rows,
                    total_bytes=total_bytes, maximum_close=maximum_close,
                    latest_observed_at=value["parts"][-1]["observed_at"])

    def _load_head(self):
        head = _read_json(self.folder / "source_head.json")
        path = self._manifest_file(head["sha256"])
        value, _, digest = self._read_manifest(path)
        if digest != head["sha256"] or head["version"] != value["version"]:
            raise LedgerError("observed source head binding changed")
        current = value
        while current["version"] > 1:
            previous, _, previous_hash = self._read_manifest(self._manifest_file(current["previous_manifest_sha256"]))
            if previous_hash != current["previous_manifest_sha256"] or previous["version"] != current["version"] - 1 or not self._unchanged_prefix(previous, current) or len(current["parts"]) <= len(previous["parts"]):
                raise LedgerError("observed manifest chain or immutable part prefix changed")
            current = previous
        loaded = self._load_parts(value)
        self.source_head, self.source_manifest = head, value
        self.bars, self.part_ends, self.prefix = loaded["bars"], loaded["part_ends"], loaded["prefix"]
        self.source_facts = loaded

    def _accept_manifest(self, manifest_path):
        manifest_path = Path(manifest_path).resolve()
        if manifest_path.parent != self.source_root:
            raise LedgerError("new observed manifests must retain the original source directory")
        value, raw, digest = self._read_manifest(manifest_path)
        head_path = self.folder / "source_head.json"
        if head_path.exists():
            self._load_head()
            if digest == self.source_head["sha256"]:
                return
            if value["version"] != self.source_head["version"] + 1 or value["previous_manifest_sha256"] != self.source_head["sha256"]:
                raise LedgerError("new manifest must link to the exact prior accepted manifest")
            old_parts = self.source_manifest["parts"]
            if not self._unchanged_prefix(self.source_manifest, value) or len(value["parts"]) <= len(old_parts):
                raise LedgerError("new source must append immutable parts without replacing history")
            if _read_json(self.folder / "checkpoint.json")["completed"]:
                raise LedgerError("completed observed evaluation cannot add more source parts")
        elif value["version"] != 1:
            raise LedgerError("start from observed manifest version 1, then accept successors")
        self._load_parts(value)  # Validate contents and total original caps before accepting.
        _immutable_bytes(self._manifest_file(digest), raw)
        write_json(head_path, dict(sha256=digest, version=value["version"]))
        self._load_head()

    def accept_manifest(self, manifest_path):
        with _owner(self.folder):
            self._verify_inputs()
            self._accept_manifest(manifest_path)
            self._checkpoint()
            return self.status()

    def _verify_inputs(self):
        if _read_json(self.folder / "session.json") != self.manifest:
            raise LedgerError("observed session fixed configuration changed")
        for entry in [self.manifest["design"], *self.manifest["implementation"].values()]:
            if file_hash(entry["path"]) != entry["sha256"]:
                raise LedgerError("observed design or implementation changed")
        self._load_head()

    def _checkpoint(self):
        value = _read_json(self.folder / "checkpoint.json")
        if value.get("schema") != "crypto-observed-paper-checkpoint-v1" or value.get("binding_hash") != self.binding_hash or value.get("state_hash") != identity(value.get("state")):
            raise LedgerError("observed checkpoint content binding failed")
        cursor = value.get("cursor")
        if type(cursor) is not int or not 0 <= cursor <= len(self.bars) or value.get("consumed_bars_hash") != self.prefix[cursor]:
            raise LedgerError("observed consumed market prefix changed")
        state = value["state"]
        if state.get("source_design_hash", state["design_hash"]) != self.manifest["design_hash"] or state["account"]["id"] != self.manifest["account_id"] or state["seen_rows"] != cursor or state["finalized"] != value["completed"]:
            raise LedgerError("observed checkpoint identity or completion differs")
        if value["completed"] and (cursor != len(self.bars) or not self._can_finalize()):
            raise LedgerError("observed completion lacks data through the original end")
        if value["last_batch"] is not None:
            intent = _read_json(self.folder / "batches" / value["last_batch"])
            if intent["post_state_hash"] != value["state_hash"] or intent["end"] != cursor or intent["binding_hash"] != self.binding_hash:
                raise LedgerError("observed checkpoint differs from its original batch")
        return value

    def _can_finalize(self):
        start, end = (timestamp(self.design["evaluation"][key]) for key in ("start", "end"))
        interval = self.design["data_policy"]["interval_seconds"]
        if timestamp(self.source_facts["latest_observed_at"]) < end or any(self.source_facts["maximum_close"].get(symbol, 0) < end for symbol in self.design["market"]["symbols"]):
            return False
        # Do not label a disconnected stream complete when required full bars are absent.
        first_open = math.ceil(start / interval) * interval
        expected = list(range(first_open, int(end) - interval + 1, interval))
        for symbol in self.design["market"]["symbols"]:
            actual = [int(timestamp(bar["open_time"])) for bar in self.bars if bar["symbol"] == symbol and timestamp(bar["open_time"]) >= first_open]
            if actual != expected:
                return False
        return True

    def _status(self, checkpoint):
        status = super()._status(checkpoint)
        status.update(status="completed" if checkpoint["completed"] else "ready" if checkpoint["cursor"] < len(self.bars) else "waiting_for_data",
                      manifest_version=self.source_head["version"], source_manifest_sha256=self.source_head["sha256"],
                      accepted_parts=len(self.source_manifest["parts"]), source_rows=self.source_facts["total_rows"],
                      source_bytes=self.source_facts["total_bytes"], max_source_rows=self.manifest["max_rows"],
                      max_source_bytes=self.manifest["max_bytes"], original_evaluation_end=self.design["evaluation"]["end"],
                      latest_observed_at=self.source_facts["latest_observed_at"], source_dependency_root=str(self.source_root),
                      scope=self.manifest["scope"], historical_warmup_is_not_execution=True,
                      publication_rule="release when a subsequently supplied market open reaches actual available_at")
        return status

    def run(self, *, batch_size=1000, max_batches=100, fault_hook=None):
        if type(batch_size) is not int or not 1 <= batch_size <= 10000 or type(max_batches) is not int or not 1 <= max_batches <= 10000:
            raise LedgerError("observed batches require finite bounds")
        with _owner(self.folder):
            self._verify_inputs()
            self._verify_committed_ledger(self._checkpoint())
            for _ in range(max_batches):
                checkpoint = self._checkpoint()
                if checkpoint["completed"] or checkpoint["cursor"] == len(self.bars):
                    break
                start = checkpoint["cursor"]
                name = f"batch-{start:09d}.json"
                path = self.folder / "batches" / name
                saved = _read_json(path) if path.exists() else None
                part_end = next(end for end in self.part_ends if end > start)
                end = saved["end"] if saved else min(start + batch_size, part_end)
                if type(end) is not int or not start < end <= min(part_end, start + 10000):
                    raise LedgerError("observed pending batch boundary changed")
                source_hash = saved["source_manifest_sha256"] if saved else self.source_head["sha256"]
                if not self._manifest_file(source_hash).is_file():
                    raise LedgerError("pending batch source manifest was lost")
                recorded_at = saved["recorded_at"] if saved else self.clock()
                state = deepcopy(checkpoint["state"])
                for bar in self.bars[start:end]:
                    engine.reduce_bar(state, bar)
                finalize = saved["finalize"] if saved else end == len(self.bars) and self._can_finalize()
                if finalize:
                    if end != len(self.bars) or not self._can_finalize():
                        raise LedgerError("pending batch no longer has its original completion evidence")
                    engine.finalize(state)
                events = self._events(checkpoint["state"], state, recorded_at)
                intent = dict(schema="crypto-observed-paper-batch-v1", binding_hash=self.binding_hash,
                              source_manifest_sha256=source_hash, start=start, end=end, finalize=finalize,
                              recorded_at=recorded_at, pre_state_hash=checkpoint["state_hash"], post_state_hash=identity(state),
                              bars_hash=identity(self.bars[start:end]), events_hash=identity(events),
                              event_count=len(events), event_ids=[event["id"] for event in events])
                if saved is not None and saved != intent:
                    raise LedgerError("observed replay differs from original batch intent")
                if saved is None:
                    write_json(path, intent)
                if fault_hook:
                    fault_hook("after_intent", intent)
                for index, event in enumerate(events):
                    self.ledger.append_simulation_event(event)
                    if fault_hook:
                        fault_hook("after_event", dict(intent, event_index=index))
                if fault_hook:
                    fault_hook("after_ledger", intent)
                write_json(self.folder / "checkpoint.json", dict(schema="crypto-observed-paper-checkpoint-v1", binding_hash=self.binding_hash,
                           cursor=end, completed=state["finalized"], state=state, state_hash=identity(state),
                           consumed_bars_hash=self.prefix[end], last_batch=name))
                if fault_hook:
                    fault_hook("after_checkpoint", intent)
            status = self.status()
            if status["completed"]:
                completion = dict(schema="crypto-observed-paper-completion-v1", binding_hash=self.binding_hash,
                                  **status, summary=self.result()["output"]["summary"], actual_fills_created=0,
                                  approvals_created=0, publication_events_created=0)
                path = self.folder / "completion.json"
                if path.exists() and _read_json(path) != completion:
                    raise LedgerError("observed completion receipt changed")
                if not path.exists():
                    write_json(path, completion)
            return status
