"""Pure membership, weekly clocks and reference-linked labels for minute inputs.

Prediction membership uses only completed daily quotes through the decision day.
Labels are separate future observations, never a membership filter. A weekly row
with an unknown target_end_at remains a prediction row, but cannot satisfy the
existing learning protocol's required non-null clocks until its horizon is known.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..technical.artifacts import content_id
from ..technical.signals import decision_dates
from .contracts import timestamps

KEYS = ["sample_id", "trade_date", "stock_code"]
CLOCKS = ["decision_at", "execution_at", "target_end_at"]
LABELS = ["target_return", "label_start", "label_end", "label_known_at", "label_observed"]
DAILY_FIELDS = ["open", "high", "low", "close", "pre_close", "volume", "amount"]
PRICE_FIELDS = ["open", "high", "low", "close", "pre_close"]


def _days(values):
    days = list(values)
    for value in days:
        if (not isinstance(value, str) or len(value) != 10
                or date.fromisoformat(value).isoformat() != value):
            raise ValueError("Canonical YYYY-MM-DD dates required")
    return days


def _calendar(calendar):
    days = _days(calendar)
    if not days or days != sorted(set(days)):
        raise ValueError("Ordered unique official trading calendar required")
    return days


def _members(members, days):
    if (not isinstance(members, pd.DataFrame) or members.columns.duplicated().any()
            or not {"trade_date", "stock_code"} <= set(members)):
        raise ValueError("Unique named membership date/stock columns required")
    p = members.copy().reset_index(drop=True)
    if (p[["trade_date", "stock_code"]].isna().any().any()
            or p.duplicated(["trade_date", "stock_code"]).any()
            or not p.stock_code.map(lambda v: isinstance(v, str) and bool(v.strip())).all()):
        raise ValueError("Unique complete membership stock/date keys required")
    _days(p.trade_date)
    if not p.trade_date.isin(days).all():
        raise ValueError("Membership date is outside the official calendar")
    if "sample_id" in p and (p.sample_id.isna().any() or p.sample_id.duplicated().any()
            or not p.sample_id.map(lambda v: isinstance(v, str) and bool(v.strip())).all()):
        raise ValueError("Unique nonempty sample_id strings required")
    return p


def _bars(bars, days, fields):
    if (not isinstance(bars, pd.DataFrame) or bars.columns.duplicated().any()
            or not {"trade_date", "stock_code", *fields} <= set(bars)):
        raise ValueError("Required named daily quote columns are missing")
    if (bars[["trade_date", "stock_code"]].isna().any().any()
            or bars.duplicated(["trade_date", "stock_code"]).any()
            or not bars.stock_code.map(lambda v: isinstance(v, str) and bool(v.strip())).all()):
        raise ValueError("Daily quotes require unique complete stock/date keys")
    _days(bars.trade_date)
    if not bars.trade_date.isin(days).all():
        raise ValueError("Daily quote date is outside the official calendar")
    return bars


def _clock(values, time):
    values = pd.Series(values, dtype=object)
    return pd.to_datetime(values.map(
        lambda day: None if pd.isna(day) else f"{day}T{time}:00+08:00"),
        utc=True).dt.tz_convert("Asia/Shanghai")


def _count_window(mask, start, stop):
    prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
    return prefix[stop] - prefix[start]


def strict_daily_eligibility(bars, members, calendar, sessions=61):
    """Retain member order and diagnose every required official-session cell.

    The window includes the decision date. A true source row is required for each
    session; no fill or synthetic row qualifies. All seven fields must be finite,
    all prices positive, and volume/amount positive. Missing leading history is
    distinguished from a missing session after the first observed quote. The
    single reason follows this precedence: history, missing day, nonfinite value,
    nonpositive price, zero trading, negative trading. Diagnostic counts retain
    overlapping failures. Future quote values never enter these diagnostics.
    """
    if type(sessions) is not int or sessions < 1:
        raise ValueError("Positive integer history sessions required")
    days = _calendar(calendar)
    p = _members(members, days)
    b = _bars(bars, days, DAILY_FIELDS)
    position = {day: i for i, day in enumerate(days)}
    stop = p.trade_date.map(position).to_numpy(dtype=np.int64) + 1
    start = np.maximum(0, stop - sessions)
    p["history_required_sessions"] = sessions
    p["history_calendar_sessions"] = stop - start
    p["history_start"] = [days[i] for i in start]
    p["history_end"] = p.trade_date
    count_names = ["history_observed_sessions", "missing_sessions", "nonfinite_sessions",
                   "nonpositive_price_sessions", "zero_trade_sessions", "negative_trade_sessions"]
    counts = {name: np.zeros(len(p), dtype=np.int64) for name in count_names}
    insufficient = stop < sessions
    quote_groups = b.groupby("stock_code", sort=False)
    for code, rows in p.groupby("stock_code", sort=False).indices.items():
        a, z = start[rows], stop[rows]
        cutoff = days[int(z.max()) - 1]
        if code not in quote_groups.indices:
            counts["missing_sessions"][rows] = z - a
            insufficient[rows] = True
            continue
        raw = quote_groups.get_group(code)
        raw = raw.loc[raw.trade_date.le(cutoff), ["trade_date"] + DAILY_FIELDS]
        if raw.empty:
            counts["missing_sessions"][rows] = z - a
            insufficient[rows] = True
            continue
        first = min(raw.trade_date)
        insufficient[rows] |= np.asarray([first > days[i] for i in a])
        grid = raw.set_index("trade_date").reindex(days[:int(z.max())])
        present = grid.index.isin(raw.trade_date)
        values = grid.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        price = values[:, :len(PRICE_FIELDS)]
        trade = values[:, len(PRICE_FIELDS):]
        masks = [present, ~present, present & ~finite.all(axis=1),
                 present & ((price <= 0) & np.isfinite(price)).any(axis=1),
                 present & (trade == 0).any(axis=1),
                 present & ((trade < 0) & np.isfinite(trade)).any(axis=1)]
        for name, mask in zip(count_names, masks):
            counts[name][rows] = _count_window(mask, a, z)
    for name, values in counts.items():
        p[name] = values
    p["reason"] = np.select([
        insufficient, counts["missing_sessions"] > 0, counts["nonfinite_sessions"] > 0,
        counts["nonpositive_price_sessions"] > 0, counts["zero_trade_sessions"] > 0,
        counts["negative_trade_sessions"] > 0], [
        "insufficient_history", "missing_session", "nonfinite_quote", "nonpositive_price",
        "zero_trading", "negative_trading"], default="eligible")
    p["eligible"] = p.reason.eq("eligible")
    p["history_valid"] = p.eligible
    return p


def weekly_decisions(members, calendar):
    """Return KEYS + CLOCKS for confirmed natural-week final official sessions.

    The shared decision_dates calendar determines weekly boundaries. The calendar
    must extend beyond a boundary to confirm it; its final date is never guessed
    to be a weekly rebalance. Horizons come from the full calendar, irrespective
    of missing members in the following week. Unknown final targets stay NaT;
    these rows retain prediction eligibility but are not valid learning records.
    Input sample IDs are preserved; otherwise a stable date/stock ID is assigned.
    """
    days = _calendar(calendar)
    p = _members(members, days)
    schedule = decision_dates(days, days[0], days[-1], "weekly")
    weeks = list(schedule)
    exits = {day: schedule[weeks[i + 1]] for i, day in enumerate(weeks[:-1])}
    p = p.loc[p.trade_date.isin(schedule)].reset_index(drop=True)
    if "sample_id" not in p:
        p["sample_id"] = [content_id(["minute-weekly-member-v1", day, code])
                          for day, code in zip(p.trade_date, p.stock_code)]
    out = p[KEYS].copy()
    out["decision_at"] = _clock(p.trade_date, "15:30")
    out["execution_at"] = _clock(p.trade_date.map(schedule), "09:30")
    out["target_end_at"] = _clock(p.trade_date.map(exits), "09:30")
    return out[KEYS + CLOCKS]


def weekly_labels(decisions, bars, calendar):
    """Return KEYS + LABELS without selecting or dropping any decision member.

    This is study_data.open_labels' reference-price-link definition:
      product(close/pre_close)[entry:exit) * pre_close(entry)/open(entry)
      * open(exit)/pre_close(exit) - 1.
    The final close is deliberately not read. Missing/invalid intermediate links,
    entry/exit open or reference price, or an unknown target produce an unobserved
    label and NaT known_at. An observed label becomes usable at exit 09:31, not
    exit 09:30. Callers apply their own explicit maturity cutoff separately.
    """
    days = _calendar(calendar)
    p = _members(decisions, days)
    if not set(KEYS + CLOCKS) <= set(p):
        raise ValueError("Weekly labels require complete decision keys and clock columns")
    expected = weekly_decisions(p[KEYS], days)
    if len(expected) != len(p) or not expected[KEYS].equals(p[KEYS]):
        raise ValueError("Labels require original weekly decision membership")
    for name in CLOCKS:
        observed = p[name].notna()
        if not observed.equals(expected[name].notna()):
            raise ValueError("Decision clocks differ from the official weekly schedule")
        if not timestamps(p.loc[observed, name]).reset_index(drop=True).eq(
                timestamps(expected.loc[observed, name]).reset_index(drop=True)).all():
            raise ValueError("Decision clocks differ from the official weekly schedule")
    return reference_open_labels(p, bars, days)


def reference_open_labels(decisions, bars, calendar):
    """Reference-link open-to-open labels for already explicit causal clocks.

    Missing future quotes/calendar remain unobserved; membership never changes.
    Caller owns the versioned horizon/schedule declaration. Weekly and fixed-day
    frontends independently validate those declarations before calling here.
    """
    days = _calendar(calendar)
    p = _members(decisions, days)
    if not set(KEYS + CLOCKS) <= set(p):
        raise ValueError("Explicit decision, entry and target clocks required")
    expected = p
    b = _bars(bars, days, ["open", "close", "pre_close"])
    out = p[KEYS].copy()
    out["target_return"] = np.nan
    out["label_start"] = expected.execution_at
    out["label_end"] = expected.target_end_at
    out["label_known_at"] = pd.Series(pd.NaT, index=p.index,
                                      dtype="datetime64[ns, Asia/Shanghai]")
    position = {day: i for i, day in enumerate(days)}
    quote_groups = b.groupby("stock_code", sort=False)
    for code, rows in p.groupby("stock_code", sort=False).indices.items():
        selected = rows[expected.target_end_at.iloc[rows].notna().to_numpy()]
        if not len(selected) or code not in quote_groups.indices:
            continue
        raw = quote_groups.get_group(code).set_index("trade_date")
        entry = expected.execution_at.iloc[selected].dt.strftime("%Y-%m-%d")
        exit_day = expected.target_end_at.iloc[selected].dt.strftime("%Y-%m-%d")
        a, z = entry.map(position).to_numpy(), exit_day.map(position).to_numpy()
        widths = z - a
        if (widths <= 0).any():
            raise ValueError("Weekly label target must follow entry")
        # Gather each path explicitly in [entry, exit), never its exit close.
        # Flattening paths batches a stock's samples without a per-row DataFrame loop.
        path = np.concatenate([np.arange(left, right) for left, right in zip(a, z)])
        owner = np.repeat(np.arange(len(selected)), widths)
        path_days = np.asarray(days, dtype=object)[path]
        links = raw.reindex(path_days)[["close", "pre_close"]]
        links = links.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        endpoints = raw.reindex(entry.tolist() + exit_day.tolist())[["open", "pre_close"]]
        endpoints = endpoints.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        endpoints = endpoints.reshape(2, len(selected), 2)
        good_link = np.isfinite(links).all(axis=1) & (links > 0).all(axis=1)
        good_ends = np.isfinite(endpoints).all(axis=(0, 2)) & (endpoints > 0).all(axis=(0, 2))
        safe_links = np.where(good_link[:, None], links, 1.)
        sums = np.bincount(owner, weights=np.log(safe_links[:, 0]) - np.log(safe_links[:, 1]),
                           minlength=len(selected))
        bad = np.bincount(owner, weights=~good_link, minlength=len(selected))
        safe_ends = np.where(good_ends[None, :, None], endpoints, 1.)
        total = (sums + np.log(safe_ends[0, :, 1]) - np.log(safe_ends[0, :, 0])
                 + np.log(safe_ends[1, :, 0]) - np.log(safe_ends[1, :, 1]))
        with np.errstate(over="ignore", invalid="ignore"):
            target = np.expm1(total)
        valid = (bad == 0) & good_ends & np.isfinite(target)
        known = selected[valid]
        out.loc[known, "target_return"] = target[valid]
        out.loc[known, "label_known_at"] = (
            expected.target_end_at.iloc[known] + pd.Timedelta(minutes=1))
    out["label_observed"] = np.isfinite(out.target_return)
    return out[KEYS + LABELS]
