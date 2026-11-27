"""Bounded, serial intraday acquisition with immutable raw evidence and safe resume.

This is a data acquisition entry point, not a model experiment runner. A batch
becomes readable only after every stock passes its calendar and daily audit.
"""
from __future__ import annotations

import importlib.metadata
import json
import shutil
from pathlib import Path

import pandas as pd

from src.data_sources.intraday import IntradayClient, audit_bars, normalize_bars
from src.technical.artifacts import content_id, digest, exclusive_run, utc_now, write_json
from src.utils.io import _resolve_path

DEFAULT_ROOT = Path("data/raw/intraday/baostock")
PROJECT = Path(__file__).resolve().parents[2]


def implementation() -> dict:
    files = [Path(__file__), PROJECT / "src/data_sources/intraday.py",
             PROJECT / "src/data_sources/baostock_client.py",
             PROJECT / "compat/sitecustomize.py", PROJECT / "src/technical/artifacts.py"]
    return {"files": {str(p.relative_to(PROJECT)): digest(p) for p in files},
            "packages": {p: importlib.metadata.version(p)
                         for p in ("baostock", "pandas", "numpy", "pyarrow")}}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_request(symbols, start, end, frequency=60, *, factors=False,
                 max_requests=30, max_bytes=100 * 1024**2, strict_daily=True):
    # Validate before touching the network or writing a request directory.
    from src.data_sources.intraday import validate_request
    symbols = sorted(set(symbols))
    if not symbols:
        raise ValueError("Explicit nonempty stock list required")
    for code in symbols:
        validate_request(code, start, end, frequency)
    start, end = pd.Timestamp(start).strftime("%Y-%m-%d"), pd.Timestamp(end).strftime("%Y-%m-%d")
    if pd.Timestamp(end).date() >= pd.Timestamp.now(tz="Asia/Shanghai").date():
        raise ValueError("Use completed historical days; end must be before today in Shanghai")
    cost = 1 + len(symbols) * (3 if factors else 2)
    if isinstance(max_requests, bool) or not 1 <= max_requests <= 1000 or cost > max_requests:
        raise ValueError(f"Request budget insufficient or invalid: need {cost}, maximum 1000")
    if isinstance(max_bytes, bool) or not 1 <= max_bytes <= 1024**3:
        raise ValueError("Byte budget must be within 1 byte and 1 GiB")
    return {"schema": "intraday-acquisition-v1", "source": "baostock", "symbols": symbols,
            "start": start, "end": end, "frequency": int(frequency), "factors": bool(factors),
            "strict_daily": bool(strict_daily),
            "max_requests": int(max_requests), "max_bytes": int(max_bytes),
            "logical_requests": cost, "external_cost_usd": 0}


def _request_key(request):
    # Budget changes cannot provide a new identity for the same acquisition.
    return content_id({k: v for k, v in request.items()
                       if k not in {"max_requests", "max_bytes"}})[:20]


def _checked_artifacts(folder, receipt):
    for name, expected in receipt["artifacts"].items():
        path = folder / name
        if not path.is_file() or digest(path) != expected["sha256"]:
            raise ValueError(f"Content changed or missing: {path}")


def _check_frozen(folder, expected):
    for name, sha in expected["files"].items():
        path = folder / "implementation" / name
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"Frozen implementation missing or changed: {name}")


def verify_batch(folder, *, reaudit=False):
    """Verify actual bytes; re-audit if implementation/dependencies have changed."""
    folder = _resolve_path(folder)
    receipt = _read(folder / "receipt.json")
    if receipt["status"] != "complete":
        raise ValueError("Batch is not complete")
    request = _read(folder / "request.json")
    if content_id(request) != receipt["request_sha256"] or receipt["request"] != request:
        raise ValueError("Request content changed")
    quality = "source-differences" if any(a["status"] != "pass" for a in receipt["audits"].values()) else "pass"
    if receipt["quality_status"] != quality:
        raise ValueError("Receipt quality status disagrees with its audits")
    _checked_artifacts(folder, receipt)
    _check_frozen(folder, receipt["implementation"])
    audit_changed = receipt["implementation"] != implementation()
    if reaudit or audit_changed:
        calendar = pd.read_parquet(folder / "calendar.raw.parquet")
        for code in request["symbols"]:
            daily = pd.read_parquet(folder / f"{code}.daily.raw.parquet")
            bars = normalize_bars(pd.read_parquet(folder / f"{code}.bars.raw.parquet"), code,
                                  request["start"], request["end"], request["frequency"], daily_raw=daily)
            stored = pd.read_parquet(folder / f"{code}.parquet")
            pd.testing.assert_frame_equal(bars, stored)
            audit = audit_bars(bars, daily, calendar,
                               code, request["start"], request["end"], request["frequency"],
                               strict_daily=request["strict_daily"])
            # Factor counts belong to collection, not the price audit.
            expected_audit = {k: v for k, v in receipt["audits"][code].items() if k != "factor_rows"}
            if audit != expected_audit:
                raise ValueError(f"Stored audit differs from current recomputation: {code}")
            if request["factors"]:
                _validate_factors(pd.read_parquet(folder / f"{code}.factors.raw.parquet"),
                                  code, request["start"], request["end"])
    return {**receipt, "path": str(folder), "reused": True,
            "verification": "reaudited" if reaudit or audit_changed else "content-bound-audit"}


def _validate_factors(frame, code, start, end):
    """Factors are vendor snapshots, not historical point-in-time knowledge."""
    import numpy as np
    expected = {"code", "dividOperateDate", "foreAdjustFactor",
                "backAdjustFactor", "adjustFactor"}
    if not expected.issubset(frame.columns):
        raise ValueError("Invalid adjustment factor schema")
    if frame.empty:
        return
    source_code = code[-2:].lower() + "." + code[:6]
    dates = pd.to_datetime(frame.dividOperateDate, errors="raise").dt.strftime("%Y-%m-%d")
    nums = frame[["foreAdjustFactor", "backAdjustFactor", "adjustFactor"]].apply(pd.to_numeric)
    if (not frame.code.eq(source_code).all() or not dates.between(start, end).all()
            or dates.duplicated().any() or not np.isfinite(nums.to_numpy()).all()
            or nums.le(0).any().any()):
        raise ValueError("Invalid adjustment factor values/code/dates")


def _archive_client(folder, request):
    """Only reuse completed, content-checked responses from a terminated batch."""
    folder = _resolve_path(folder)
    original, progress = _read(folder / "request.json"), _read(folder / "progress.json")
    if (progress["status"] not in {"failed", "complete"}
            or any(original[k] != request[k] for k in ("source", "start", "end", "frequency"))
            or not set(request["symbols"]).issubset(original["symbols"])):
        raise ValueError("Archive must be a terminated batch with matching requested data")
    names = ["calendar"] + [f"{code}.{kind}" for code in request["symbols"]
                            for kind in (["bars", "daily", "factors"] if request["factors"]
                                         else ["bars", "daily"])]
    hashes = {}
    for name in names:
        step = progress["steps"].get(name, {})
        path = folder / f"{name}.raw.parquet"
        if step.get("status") != "complete" or not path.is_file() or digest(path) != step["sha256"]:
            raise ValueError(f"No verified completed source response: {name}")
        hashes[name] = step["sha256"]
    provenance = {"path": str(folder), "original_status": progress["status"], "raw_sha256": hashes,
                  "request_sha256": digest(folder / "request.json"),
                  "progress_sha256": digest(folder / "progress.json"),
                  "known_at": max(progress["steps"][name]["finished_at"] for name in names)}

    class ArchivedClient:
        def read(self, name):
            path = folder / f"{name}.raw.parquet"
            if digest(path) != hashes[name]:
                raise ValueError("Source archive changed during local audit")
            frame = pd.read_parquet(path)
            if digest(path) != hashes[name]:
                raise ValueError("Source archive changed while reading")
            return frame

        def fetch_calendar(self, start, end):
            return self.read("calendar")

        def fetch_bars(self, code, start, end, frequency):
            return self.read(f"{code}.bars")

        def fetch_daily_reference(self, code, start, end):
            return self.read(f"{code}.daily")

        def fetch_adjust_factors(self, code, start, end):
            return self.read(f"{code}.factors")

        def logout(self):
            pass

    return ArchivedClient, provenance


def acquire_intraday(symbols, start, end, frequency=60, *, output_root=DEFAULT_ROOT,
                     factors=False, max_requests=30, max_bytes=100 * 1024**2,
                     strict_daily=True, client_factory=IntradayClient, raw_archive=None):
    request = make_request(symbols, start, end, frequency, factors=factors,
                           max_requests=max_requests, max_bytes=max_bytes, strict_daily=strict_daily)
    if raw_archive is not None:
        client_factory, request["source_archive"] = _archive_client(raw_archive, request)
    root = _resolve_path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"{request['frequency']}min" / _request_key(request)
    folder.mkdir(parents=True, exist_ok=True)
    # The provider explicitly prohibits concurrent sessions. One root-wide lock.
    with exclusive_run(root):
        if (folder / "request.json").exists():
            if _read(folder / "request.json") != request:
                raise ValueError("Stored request differs")
            if (folder / "receipt.json").exists():
                return verify_batch(folder)
            state = _read(folder / "progress.json")
            if state["implementation"] != implementation():
                raise ValueError("Partial batch implementation changed; inspect original evidence")
            _check_frozen(folder, state["implementation"])
            if state["status"] == "failed":
                raise RuntimeError("Failed batch retained; no automatic retry: " + state["error"])
            if any(step["status"] != "complete" for step in state["steps"].values()):
                raise RuntimeError("Interrupted request outcome unknown; inspect original progress, do not restart")
        else:
            if any(folder.iterdir()):
                raise RuntimeError("Unpublished request files exist; inspect original state before recovery")
            # Write progress first, then publish the persistent request.
            state = {"status": "running", "started_at": utc_now(), "steps": {},
                     "implementation": implementation(), "attempted_requests": 0}
            write_json(folder / "progress.json", state)
            write_json(folder / "request.json", request)
            for relative in state["implementation"]["files"]:
                frozen = folder / "implementation" / relative
                frozen.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT / relative, frozen)
        if shutil.disk_usage(root).free < request["max_bytes"] + 1024**3:
            raise OSError("Insufficient free disk for declared batch budget plus 1 GiB reserve")

        def size_used():
            return sum(p.stat().st_size for p in folder.glob("*.parquet*"))

        client = None

        def fetch(name, method, *args):
            nonlocal client
            path = folder / f"{name}.raw.parquet"
            if name in state["steps"]:
                step = state["steps"][name]
                if digest(path) != step["sha256"]:
                    raise ValueError(f"Saved response changed: {path}")
                return pd.read_parquet(path)
            if state["attempted_requests"] >= request["max_requests"]:
                raise RuntimeError("Request budget exhausted")
            state["attempted_requests"] += 1
            state["steps"][name] = {"status": "started", "started_at": utc_now()}
            write_json(folder / "progress.json", state)
            if client is None:
                client = client_factory()
            frame = getattr(client, method)(*args)
            # Save raw response before checking semantics; preserve failures too.
            frame.to_parquet(path, index=False, compression="zstd")
            if size_used() > request["max_bytes"]:
                raise RuntimeError("Batch byte budget exceeded; raw response retained")
            state["steps"][name].update(status="complete", rows=len(frame), sha256=digest(path),
                                         finished_at=utc_now())
            write_json(folder / "progress.json", state)
            return frame

        try:
            calendar = fetch("calendar", "fetch_calendar", request["start"], request["end"])
            audits = {}
            for code in request["symbols"]:
                args = (code, request["start"], request["end"])
                raw = fetch(f"{code}.bars", "fetch_bars", *args, request["frequency"])
                daily = fetch(f"{code}.daily", "fetch_daily_reference", *args)
                bars = normalize_bars(raw, *args, request["frequency"], daily_raw=daily)
                audits[code] = audit_bars(bars, daily, calendar, *args, request["frequency"],
                                          strict_daily=request["strict_daily"])
                if request["factors"]:
                    factor_frame = fetch(f"{code}.factors", "fetch_adjust_factors", *args)
                    _validate_factors(factor_frame, *args)
                    audits[code]["factor_rows"] = len(factor_frame)
                target = folder / f"{code}.parquet"
                # Readers only consume receipt-complete batches.
                bars.to_parquet(target, index=False, compression="zstd")
                if size_used() > request["max_bytes"]:
                    raise RuntimeError("Batch byte budget exceeded; unpublished evidence retained")
            _check_frozen(folder, state["implementation"])
            if raw_archive is not None:
                _, current_provenance = _archive_client(raw_archive, request)
                if current_provenance != request["source_archive"]:
                    raise ValueError("Source archive changed during local audit; no receipt published")
            if implementation() != state["implementation"]:
                raise ValueError("Implementation changed during acquisition; unpublished evidence retained")
            state.update(status="complete", finished_at=utc_now())
            write_json(folder / "progress.json", state)
            files = list(folder.glob("*.parquet")) + list((folder / "implementation").rglob("*.py"))
            artifacts = {p.relative_to(folder).as_posix():
                         {"sha256": digest(p), "bytes": p.stat().st_size} for p in sorted(files)}
            receipt = {"schema": "intraday-receipt-v1", "status": "complete",
                       "request_sha256": content_id(request), "request": request,
                       "implementation": state["implementation"], "started_at": state["started_at"],
                       "finished_at": state["finished_at"], "audits": audits,
                       "quality_status": ("source-differences" if any(a["status"] != "pass"
                                          for a in audits.values()) else "pass"),
                       "artifacts": artifacts, "bytes": sum(x["bytes"] for x in artifacts.values()),
                       "attempted_requests": state["attempted_requests"],
                       "network_queries_started": 0 if raw_archive is not None else state["attempted_requests"],
                       "known_at": request.get("source_archive", {}).get("known_at", state["finished_at"]),
                       "limits": "Vendor historical snapshot; not original point-in-time publication. "
                                 "No Beijing, tick data, or independent exchange reconciliation."}
            write_json(folder / "receipt.json", receipt)
            return {**receipt, "path": str(folder), "reused": False}
        except Exception as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_at=utc_now())
            write_json(folder / "progress.json", state)
            raise
        finally:
            if client is not None:
                client.logout()


def audit_archive(folder, *, symbols=None, factors=False, strict_daily=True, output_root=DEFAULT_ROOT):
    """Re-audit saved responses without any network request or altering prior failures."""
    folder = _resolve_path(folder)
    original = _read(folder / "request.json")
    return acquire_intraday(symbols or original["symbols"], original["start"], original["end"],
                            original["frequency"], factors=factors, strict_daily=strict_daily,
                            output_root=output_root, raw_archive=folder,
                            max_requests=original["max_requests"], max_bytes=original["max_bytes"])


def load_intraday(folder, *, allow_source_differences=False):
    """Load one fully audited batch; never mix prices into the daily dataset."""
    result = verify_batch(folder)
    if result["quality_status"] != "pass" and not allow_source_differences:
        raise ValueError("Minute/daily source differences: inspect receipt before explicitly opting in")
    root = Path(result["path"])
    return pd.concat([pd.read_parquet(root / f"{code}.parquet")
                      for code in result["request"]["symbols"]], ignore_index=True)
