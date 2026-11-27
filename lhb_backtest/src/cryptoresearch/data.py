"""Canonical public bars for retrospective research; never an execution adapter."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "crypto-recommendation-bars-v1"
SYMBOLS = ("BTC", "INJ", "ETH", "ZEC", "NEAR", "ICP", "AVAX", "XLM")
START = "2026-11-10T00:00:00Z"
END = "2026-11-16T02:00:00Z"
LATENCY_SECONDS = 60
TIME_COLUMNS = ("open_time", "close_time", "available_at", "retrieved_at")
NUMERIC_COLUMNS = ("open", "high", "low", "close", "volume", "quote_volume",
                   "taker_buy_quote_volume")
BAR_COLUMNS = ["symbol", "venue", "instrument", "quote_currency", *TIME_COLUMNS,
               "available_at_basis", *NUMERIC_COLUMNS, "trades", "has_trades",
               "source_interval_complete", "source_archive_id"]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def utc_timestamp(value):
    parsed = pd.Timestamp(value)
    if parsed.tzinfo is None:
        raise ValueError("Explicit UTC/timezone is required")
    return parsed.tz_convert("UTC")


def empty_bars():
    frame = pd.DataFrame({name: pd.Series(dtype="object") for name in BAR_COLUMNS})
    for name in TIME_COLUMNS:
        frame[name] = pd.Series(dtype="datetime64[ns, UTC]")
    for name in NUMERIC_COLUMNS:
        frame[name] = pd.Series(dtype="float64")
    frame["trades"] = pd.Series(dtype="int64")
    for name in ["has_trades", "source_interval_complete"]:
        frame[name] = pd.Series(dtype="bool")
    return frame


def validate_bars(frame, *, interval_minutes=None, latency_seconds=LATENCY_SECONDS, allow_missing_flow=False):
    """Return a normalized copy. Missing rows are allowed; invalid rows are not."""
    missing = set(BAR_COLUMNS[:BAR_COLUMNS.index("trades")]) - set(frame)
    if missing:
        raise ValueError(f"Required bar fields absent: {sorted(missing)}")
    if not isinstance(latency_seconds, int) or isinstance(latency_seconds, bool) or latency_seconds < 0:
        raise ValueError("Latency must be a nonnegative integer")
    frame = frame.copy()
    for column in TIME_COLUMNS:
        # Naive datetime arrays must not silently acquire a UTC interpretation.
        for value in frame[column]:
            if pd.isna(value) or pd.Timestamp(value).tzinfo is None:
                raise ValueError(f"Missing or timezone-naive {column}")
        frame[column] = pd.to_datetime(frame[column], utc=True).astype("datetime64[ns, UTC]")
    if frame.empty:
        return frame
    identities = ["symbol", "venue", "instrument", "quote_currency"]
    if frame[identities].isna().any().any() or (frame[identities].astype(str).apply(lambda s: s.str.len()) == 0).any().any():
        raise ValueError("Missing market identity")
    if frame.duplicated(identities + ["open_time"]).any():
        raise ValueError("Duplicate market bar")
    # A symbol is not enough to identify a market; conflicting identities stay separate.
    for _, group in frame.groupby(identities, sort=False):
        if not group.open_time.is_monotonic_increasing:
            raise ValueError("Bars are not ordered within market")
    numeric = frame[list(NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="raise")
    allowed_missing = ("quote_volume", "taker_buy_quote_volume") if allow_missing_flow else ()
    required_numeric = [column for column in NUMERIC_COLUMNS if column not in allowed_missing]
    if not np.isfinite(numeric[required_numeric].to_numpy(dtype=float)).all() or any(
            np.isinf(numeric[column].to_numpy(dtype=float)).any() for column in allowed_missing):
        raise ValueError("Nonfinite bar numeric value")
    if (numeric[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Nonpositive price")
    if ((numeric.high < numeric[["open", "low", "close"]].max(axis=1)) |
        (numeric.low > numeric[["open", "high", "close"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC ordering")
    if (numeric[["volume", "quote_volume", "taker_buy_quote_volume"]] < 0).any().any():
        raise ValueError("Negative volume")
    if (numeric.taker_buy_quote_volume > numeric.quote_volume +
        np.maximum(1e-8, numeric.quote_volume.abs() * 1e-10)).any():
        raise ValueError("Aggressor buy volume exceeds quote volume")
    frame[list(NUMERIC_COLUMNS)] = numeric
    duration = (frame.close_time - frame.open_time).dt.total_seconds()
    if (duration <= 0).any() or (duration % 60 != 0).any():
        raise ValueError("Nonintegral or nonpositive bar interval")
    if interval_minutes is not None and (duration != interval_minutes * 60).any():
        raise ValueError("Wrong bar interval")
    open_nanoseconds = frame.open_time.astype("int64")
    if (open_nanoseconds % (duration.to_numpy().astype("int64") * 10**9) != 0).any():
        raise ValueError("Off-grid bar")
    if (frame.close_time > frame.retrieved_at).any():
        raise ValueError("Unclosed source bar at retrieval")
    if (~frame.available_at_basis.isin(["historical_close_plus_latency", "observed_arrival"])).any():
        raise ValueError("Unknown availability basis")
    historical = frame.available_at_basis == "historical_close_plus_latency"
    if (frame.loc[historical, "available_at"] !=
        frame.loc[historical, "close_time"] + pd.Timedelta(seconds=latency_seconds)).any():
        raise ValueError("Historical availability differs from frozen latency")
    observed = ~historical
    if (frame.loc[observed, "available_at"] < frame.loc[observed, "close_time"]).any():
        raise ValueError("Arrival precedes completion")
    if (frame.loc[observed, "available_at"] > frame.loc[observed, "retrieved_at"]).any():
        raise ValueError("Observed arrival follows retrieval")
    if "source_interval_complete" in frame and not frame.source_interval_complete.eq(True).all():
        raise ValueError("Incomplete source interval")
    if "trades" in frame:
        trades = pd.to_numeric(frame.trades, errors="raise").to_numpy(float)
        if not np.isfinite(trades).all() or np.any(trades < 0) or np.any(trades != np.floor(trades)):
            raise ValueError("Invalid trade count")
        zero = trades == 0
        zero_values = numeric.loc[zero, ["volume", "quote_volume", "taker_buy_quote_volume"]]
        if (zero_values.notna() & zero_values.ne(0)).any().any():
            raise ValueError("Positive volume with zero trades")
        if "has_trades" in frame and not np.array_equal(frame.has_trades.to_numpy(), ~zero):
            raise ValueError("Trade-presence flag differs")
    return frame


def parse_klines(rows, *, symbol, unit, retrieved_at, source_id,
                 start, end, latency_seconds=LATENCY_SECONDS):
    """Parse official 12-column 1m bars. Raw responses remain source dependencies."""
    start, end, retrieved = map(utc_timestamp, (start, end, retrieved_at))
    if symbol not in SYMBOLS or unit not in ("ms", "us") or end <= start:
        raise ValueError("Unsupported source identity or interval")
    if not rows:
        return empty_bars(), {"source_rows": 0, "closed_rows": 0, "unclosed_rows": 0}
    rows = list(rows)
    if isinstance(rows[0][0], str) and rows[0][0].strip().lower() in ("open_time", "open time", "opentime"):
        rows = rows[1:]
    if not rows or any(len(row) != 12 for row in rows):
        raise ValueError("Expected 12 source columns")
    # Parsing timestamps as decimal strings avoids float rounding of microseconds.
    def integer(value):
        text = str(value)
        if not text.lstrip("-").isdigit():
            raise ValueError("Noninteger source timestamp/count")
        return int(text)
    raw_open = np.array([integer(row[0]) for row in rows], dtype=np.int64)
    raw_close = np.array([integer(row[6]) for row in rows], dtype=np.int64)
    raw_trades = np.array([integer(row[8]) for row in rows], dtype=np.int64)
    step = 60 * (10**6 if unit == "us" else 10**3)
    if np.any(raw_close - raw_open != step - 1):
        raise ValueError("Nonstandard source completion time")
    opens = pd.to_datetime(raw_open, unit=unit, utc=True)
    closes = opens + pd.Timedelta(minutes=1)
    if np.any(opens < start) or np.any(opens >= end):
        raise ValueError("Source data outside exact requested interval")
    frame = pd.DataFrame({
        "symbol": symbol, "venue": "binance_spot", "instrument": symbol + "USDT",
        "quote_currency": "USDT", "open_time": opens, "close_time": closes,
        "available_at": closes + pd.Timedelta(seconds=latency_seconds),
        "retrieved_at": retrieved, "available_at_basis": "historical_close_plus_latency",
        "open": [float(row[1]) for row in rows], "high": [float(row[2]) for row in rows],
        "low": [float(row[3]) for row in rows], "close": [float(row[4]) for row in rows],
        "volume": [float(row[5]) for row in rows], "quote_volume": [float(row[7]) for row in rows],
        "taker_buy_quote_volume": [float(row[10]) for row in rows],
        "trades": raw_trades, "has_trades": raw_trades > 0,
        "source_interval_complete": True, "source_archive_id": source_id,
    })
    # Validate base volume too even though the canonical table only needs quote-side flow.
    buy_base = np.array([float(row[9]) for row in rows])
    if not np.isfinite(buy_base).all() or np.any(buy_base < 0) or np.any(
            buy_base > frame.volume.to_numpy() + np.maximum(1e-8, np.abs(frame.volume.to_numpy()) * 1e-10)):
        raise ValueError("Invalid aggressor base volume")
    closed = frame.close_time <= retrieved
    result = validate_bars(frame.loc[closed].reset_index(drop=True), interval_minutes=1,
                           latency_seconds=latency_seconds)
    return result, {"source_rows": len(frame), "closed_rows": len(result),
                    "unclosed_rows": int((~closed).sum()), "timestamp_unit": unit}


def parse_archive_csv(data, **kwargs):
    return parse_klines(list(csv.reader(io.StringIO(data.decode("utf-8-sig")))), **kwargs)


def aggregate_bars(frame, interval_minutes, *, latency_seconds=LATENCY_SECONDS):
    """Only complete contiguous 1m groups produce a bar; never forward-fill a gap."""
    if interval_minutes not in (5, 60):
        raise ValueError("Only fixed 5m and 1h aggregation is supported")
    frame = validate_bars(frame, interval_minutes=1, latency_seconds=latency_seconds)
    rows, rejected = [], []
    if frame.empty:
        return empty_bars(), {"interval_minutes": interval_minutes, "accepted_groups": 0, "incomplete_groups": []}
    identities = ["symbol", "venue", "instrument", "quote_currency"]
    frame["_bucket"] = frame.open_time.dt.floor(f"{interval_minutes}min")
    for key, group in frame.groupby(identities + ["_bucket"], sort=True):
        bucket = key[-1]
        expected = pd.date_range(bucket, periods=interval_minutes, freq="min", tz="UTC")
        if len(group) != interval_minutes or not pd.DatetimeIndex(group.open_time).equals(expected):
            rejected.append({"symbol": key[0], "venue": key[1], "instrument": key[2],
                             "open_time": bucket.isoformat(), "observed_minutes": len(group),
                             "missing_minutes": interval_minutes - len(group)})
            continue
        if group.available_at_basis.nunique() != 1:
            raise ValueError("Cannot mix availability bases inside aggregate")
        row = dict(zip(identities, key[:-1]))
        row.update(open_time=bucket, close_time=bucket + pd.Timedelta(minutes=interval_minutes),
                   available_at=group.available_at.max(), retrieved_at=group.retrieved_at.max(),
                   available_at_basis=group.available_at_basis.iloc[0], open=float(group.open.iloc[0]),
                   high=float(group.high.max()), low=float(group.low.min()), close=float(group.close.iloc[-1]),
                   volume=float(group.volume.sum()), quote_volume=float(group.quote_volume.sum()),
                   taker_buy_quote_volume=float(group.taker_buy_quote_volume.sum()),
                   source_interval_complete=True,
                   source_archive_id=canonical_hash(sorted(group.source_archive_id.unique().tolist())) if "source_archive_id" in group else "aggregate")
        if "trades" in group:
            row.update(trades=int(group.trades.sum()), has_trades=bool(group.trades.sum() > 0))
        rows.append(row)
    result = validate_bars(pd.DataFrame(rows) if rows else empty_bars(),
                           interval_minutes=interval_minutes, latency_seconds=latency_seconds)
    return result, {"interval_minutes": interval_minutes, "accepted_groups": len(result),
                    "incomplete_groups": rejected}


def coverage(frame, *, symbols=SYMBOLS, start=START, end=END):
    """Run-length gaps are explicit; absence is never converted to a price."""
    expected = pd.date_range(utc_timestamp(start), utc_timestamp(end), freq="min", inclusive="left")
    result = []
    for symbol in symbols:
        observed = pd.DatetimeIndex(frame.loc[frame.symbol == symbol, "open_time"])
        missing = expected.difference(observed)
        runs = []
        for stamp in missing:
            if runs and pd.Timestamp(runs[-1]["end_exclusive"]) == stamp:
                runs[-1]["end_exclusive"] = (stamp + pd.Timedelta(minutes=1)).isoformat()
                runs[-1]["minutes"] += 1
            else:
                runs.append({"start": stamp.isoformat(),
                             "end_exclusive": (stamp + pd.Timedelta(minutes=1)).isoformat(), "minutes": 1})
        result.append({"symbol": symbol, "expected_rows": len(expected), "observed_rows": len(observed),
                       "missing_rows": len(missing), "missing_intervals": runs})
    return result


def load_bars(path, receipt_path, *, allow_missing_flow=False):
    receipt = json.loads(Path(receipt_path).read_text("utf-8"))
    if receipt.get("schema") != "crypto-recommendation-data-receipt-v1":
        raise ValueError("Unknown data receipt")
    if digest(path) != receipt["bars_sha256"]:
        raise ValueError("Source content differs from receipt")
    frame = validate_bars(pd.read_parquet(path), interval_minutes=1,
                           latency_seconds=receipt["latency_seconds"], allow_missing_flow=allow_missing_flow)
    if len(frame) != receipt["rows"]:
        raise ValueError("Source row count differs")
    return frame


def parse_kraken_ohlc(payload, *, retrieved_at, source_id, interval_minutes=1):
    """Separate observed-arrival price feed, intentionally incompatible with flow models."""
    if interval_minutes not in (1, 5, 15, 30, 60):
        raise ValueError("Unsupported Kraken public interval")
    if not isinstance(payload, dict) or payload.get("error") != []:
        raise ValueError("Kraken response contains an error or missing error status")
    values = payload.get("result", {})
    pair_keys = [key for key in values if key != "last"]
    if len(pair_keys) != 1 or pair_keys[0] not in ("XXBTZUSD", "XBTUSD", "BTC/USD"):
        raise ValueError("Only explicitly identified BTC/USD OHLC is supported")
    raw = values[pair_keys[0]]
    if not isinstance(raw, list) or len(raw) > 721 or any(len(row) != 8 for row in raw):
        raise ValueError("Invalid Kraken OHLC row shape or 720 committed plus one uncommitted limit")
    retrieved = utc_timestamp(retrieved_at)
    rows, unclosed = [], 0
    # Kraken documents the final entry as uncommitted, regardless of since.
    for index, row in enumerate(raw):
        stamp, *rest = row
        if isinstance(stamp, bool) or int(stamp) != float(stamp):
            raise ValueError("Invalid Kraken source time")
        opened = pd.Timestamp(int(stamp), unit="s", tz="UTC")
        closed = opened + pd.Timedelta(minutes=interval_minutes)
        numeric = np.array(rest, dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("Nonfinite Kraken source values")
        o, h, l, c, vwap, volume, trades = numeric
        if min(o, h, l, c) <= 0 or h < max(o, l, c) or l > min(o, h, c):
            raise ValueError("Invalid Kraken OHLC")
        if volume < 0 or trades < 0 or trades != int(trades) or (trades == 0 and volume != 0):
            raise ValueError("Invalid Kraken volume or trade count")
        if int(opened.timestamp()) % (interval_minutes * 60):
            raise ValueError("Off-grid Kraken bar")
        if index == len(raw) - 1 or closed > retrieved:
            unclosed += 1
            continue
        rows.append({"symbol": "BTC", "venue": "kraken_spot", "instrument": "BTC/USD",
            "quote_currency": "USD", "open_time": opened, "close_time": closed,
            "available_at": retrieved, "retrieved_at": retrieved, "available_at_basis": "observed_arrival",
            "open": o, "high": h, "low": l, "close": c, "volume": volume,
            "quote_volume": np.nan, "taker_buy_quote_volume": np.nan, "vwap": vwap,
            "trades": int(trades), "has_trades": trades > 0, "source_interval_complete": True,
            "source_archive_id": source_id,
            "missing_fields": "quote_volume,taker_buy_quote_volume",
            "feed_schema": "kraken-public-price-feed-v1"})
    result = pd.DataFrame(rows)
    if result.empty:
        result = empty_bars()
        result["missing_fields"] = pd.Series(dtype="object")
        result["feed_schema"] = pd.Series(dtype="object")
    else:
        for column in TIME_COLUMNS:
            result[column] = pd.to_datetime(result[column], utc=True).astype("datetime64[ns, UTC]")
        if result.open_time.duplicated().any() or not result.open_time.is_monotonic_increasing:
            raise ValueError("Duplicate or unordered Kraken bars")
    expected_missing = []
    if len(result) > 1:
        expected = pd.date_range(result.open_time.min(), result.open_time.max(),
                                 freq=f"{interval_minutes}min", tz="UTC")
        expected_missing = [stamp.isoformat() for stamp in expected.difference(pd.DatetimeIndex(result.open_time))]
    return result, {"schema": "kraken-public-price-feed-audit-v1",
        "source_rows": len(raw), "closed_rows": len(result), "unclosed_rows_excluded": unclosed,
        "documented_recent_limit": 720, "allowed_uncommitted_tail_rows": 1,
        "source_rows_exceed_documented_limit": len(raw) > 720,
        "missing_fields": ["quote_volume", "taker_buy_quote_volume"],
        "missing_intervals": expected_missing, "source_pair": pair_keys[0],
        "latest_closed_age_seconds": float((retrieved - result.close_time.max()).total_seconds()) if len(result) else None,
        "current_crypto_event_design_compatible": False,
        "limitation": "Latest recent price feed only; missing flow fields are unknown, not zero. No historical replay backfill or authenticated account."}


def load_observed_feed(base):
    """Resolve a small warm-up parent plus immutable forward increments in memory."""
    base = Path(base)
    receipt = json.loads((base / "forward_data_receipt.json").read_text("utf-8"))
    if receipt["schema"] != "crypto-observed-source-parts-v1":
        raise ValueError("Unknown observed source parts")
    frames = []
    for part in receipt["parts"]:
        relative = Path(part["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Observed source path escapes its root")
        path = base / relative
        if digest(path) != part["sha256"]:
            raise ValueError("Observed source part content changed")
        frame = validate_bars(pd.read_parquet(path), interval_minutes=1, allow_missing_flow=True)
        if len(frame) != part["rows"]:
            raise ValueError("Observed part row count differs")
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["symbol", "venue", "instrument", "open_time"]).reset_index(drop=True)
    return validate_bars(result, interval_minutes=1, allow_missing_flow=True)
