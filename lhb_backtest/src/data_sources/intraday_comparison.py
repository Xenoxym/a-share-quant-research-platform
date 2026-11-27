"""Session-aware aggregation and explicit, one-to-one cross-frequency diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .intraday import NUMERIC, _validate_bars


def _checked_bars(frame):
    if frame.empty or frame.frequency_minutes.nunique(dropna=False) != 1:
        raise ValueError("One nonempty frequency required")
    frequency = int(frame.frequency_minutes.iloc[0])
    if frequency not in {5, 15, 30, 60}:
        raise ValueError("Unsupported input frequency")
    for code, part in frame.groupby("stock_code", dropna=False):
        _validate_bars(part, code, part.trade_date.min(), part.trade_date.max(), frequency)
    expected = 240 // frequency
    counts = frame.groupby(["stock_code", "trade_date"]).size()
    if not counts.eq(expected).all():
        raise ValueError("Incomplete source session; cannot aggregate missing bars")
    return frequency, frame.sort_values(["stock_code", "bar_end"]).copy()


def aggregate_intraday(frame, target_minutes):
    """Anchor morning at 09:30 and afternoon at 13:00; timestamps label bar end."""
    source, frame = _checked_bars(frame)
    if (isinstance(target_minutes, bool) or target_minutes not in {5, 15, 30, 60}
            or target_minutes < source or target_minutes % source):
        raise ValueError("Target must be a supported integral multiple of the source")
    minute = frame.bar_end.dt.hour * 60 + frame.bar_end.dt.minute
    opening = np.where(minute <= 690, 570, 780)
    ending = opening + ((minute - opening - 1) // target_minutes + 1) * target_minutes
    frame["bar_end"] = frame.bar_end.dt.normalize() + pd.to_timedelta(ending, unit="m")
    result = frame.groupby(["stock_code", "trade_date", "bar_end"], as_index=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), amount=("amount", "sum"),
        source_count=("frequency_minutes", "size"), data_source=("data_source", "first"),
        quote_contract=("quote_contract", "first"))
    if not result.source_count.eq(target_minutes // source).all():
        raise ValueError("Incomplete aggregation group")
    result = result.drop(columns="source_count")
    result["frequency_minutes"] = target_minutes
    result.attrs["aggregation"] = {"from_minutes": source, "to_minutes": target_minutes,
                                   "method": "Shanghai morning/afternoon session, right-closed"}
    return result


def aggregate_daily(frame):
    """Aggregate complete active sessions; no synthetic rows for suspended dates."""
    _, frame = _checked_bars(frame)
    return frame.groupby(["stock_code", "trade_date"], as_index=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), amount=("amount", "sum"))


def compare_ohlcva(derived, reference, *, keys):
    """Report the union of keys, field discrepancies, and yearly coverage.

    'Match' uses declared numerical tolerances; exact nonzero floating differences
    are separately counted and measured. Missing records are never inner-joined away.
    """
    for label, frame in (("derived", derived), ("reference", reference)):
        if not set(keys + NUMERIC).issubset(frame.columns):
            raise ValueError(f"{label}: missing comparison fields")
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"{label}: null or duplicate comparison keys")
        if not np.isfinite(frame[NUMERIC].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: non-finite comparison value")
    joined = derived[keys + NUMERIC].merge(reference[keys + NUMERIC], on=keys,
                                          suffixes=("_derived", "_reference"),
                                          how="outer", indicator=True, validate="one_to_one")
    common = joined.loc[joined._merge.eq("both")].copy()
    field_counts, exact_counts, max_abs, max_rel = {}, {}, {}, {}
    failures = pd.Series(False, index=common.index)
    for field in NUMERIC:
        left, right = common[f"{field}_derived"], common[f"{field}_reference"]
        delta = left - right
        if field == "volume":
            tolerance = 0
        elif field == "amount":
            tolerance = np.maximum(0.02, right.abs() * 1e-6)
        else:
            tolerance = 1e-6 + right.abs() * 1e-8
        bad = delta.abs() > tolerance
        common[f"{field}_delta"] = delta
        common[f"{field}_mismatch"] = bad
        failures |= bad
        field_counts[field] = int(bad.sum())
        exact_counts[field] = int(delta.ne(0).sum())
        max_abs[field] = float(delta.abs().max()) if len(delta) else None
        relative = delta.abs() / right.abs().replace(0, np.nan)
        max_rel[field] = float(relative.max()) if relative.notna().any() else None
    common["mismatch"] = failures
    date_key = "bar_end" if "bar_end" in keys else "trade_date"
    common["year"] = pd.to_datetime(common[date_key]).dt.year
    joined["year"] = pd.to_datetime(joined[date_key]).dt.year
    years = []
    for year, coverage in joined.groupby("year"):
        part = common.loc[common.year.eq(year)]
        years.append({"year": int(year), "matched_rows": len(part),
                      "derived_only": int(coverage._merge.eq("left_only").sum()),
                      "reference_only": int(coverage._merge.eq("right_only").sum()),
                      "different_rows": int(part.mismatch.sum()),
                      "field_mismatches": {f: int(part[f"{f}_mismatch"].sum()) for f in NUMERIC}})
    missing = joined.loc[~joined._merge.eq("both")].copy()
    missing["mismatch"] = True
    details = pd.concat([common.loc[failures], missing], ignore_index=True)
    details["_merge"] = details._merge.astype("str")
    summary = {"derived_rows": len(derived), "reference_rows": len(reference),
               "matched_rows": len(common), "different_rows": int(failures.sum()),
               "derived_only": int(joined._merge.eq("left_only").sum()),
               "reference_only": int(joined._merge.eq("right_only").sum()),
               "field_mismatches": field_counts, "exact_nonzero_counts": exact_counts,
               "max_abs_delta": max_abs, "max_relative_delta": max_rel, "by_year": years,
               "tolerances": {"price": "1e-6 + abs(reference)*1e-8", "volume": "exact shares",
                              "amount": "max(0.02 CNY, abs(reference)*1e-6)"}}
    return summary, details
