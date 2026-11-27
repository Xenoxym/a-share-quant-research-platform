"""Raw BaoStock intraday acquisition and strict, independent coverage audits."""
from __future__ import annotations

from datetime import date, timedelta
import re
import threading
import time

import baostock as bs
import numpy as np
import pandas as pd

from .baostock_client import BaostockClient

TIMEZONE = "Asia/Shanghai"
QUOTE_CONTRACT = "raw-shares-cny-v1"
BAR_FIELDS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
DAILY_FIELDS = "date,code,open,high,low,close,volume,amount,tradestatus,adjustflag"
NUMERIC = ["open", "high", "low", "close", "volume", "amount"]
BAR_COLUMNS = ["stock_code", "trade_date", "bar_end", *NUMERIC,
               "frequency_minutes", "data_source", "quote_contract"]
_QUERY_LOCK = threading.RLock()  # BaoStock uses a process-global socket.


def _dates(start: str, end: str) -> tuple[str, str]:
    for value in (start, end):
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("Request dates must be YYYY-MM-DD")
        date.fromisoformat(value)
    if start > end:
        raise ValueError("start must not exceed end")
    return start, end


def _code(stock_code: str) -> str:
    if not isinstance(stock_code, str) or not re.fullmatch(
        r"(?:(?:60|68)\d{4}\.SH|(?:00|30)\d{4}\.SZ)", stock_code
    ):
        raise ValueError("Expected a canonical Shanghai/Shenzhen A-share stock_code")
    return stock_code[-2:].lower() + "." + stock_code[:6]


def _frequency(value) -> int:
    if isinstance(value, bool) or str(value) not in {"5", "15", "30", "60"}:
        raise ValueError("frequency must be 5, 15, 30 or 60 minutes")
    return int(value)


def validate_request(stock_code, start, end, frequency) -> None:
    """Validate a bounded request without any network or filesystem access."""
    _code(stock_code)
    _dates(start, end)
    _frequency(frequency)


def _require_columns(frame: pd.DataFrame, columns, name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or not set(columns).issubset(frame.columns):
        raise ValueError(f"{name}: missing required columns")
    if frame.columns.duplicated().any():
        raise ValueError(f"{name}: duplicate columns")


def _response_dates(values: pd.Series, start: str, end: str, name: str) -> pd.Series:
    values = values.astype("string")
    if values.isna().any() or not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError(f"{name}: invalid date format")
    pd.to_datetime(values, format="%Y-%m-%d", errors="raise")
    if not values.between(start, end).all():
        raise ValueError(f"{name}: date outside request")
    return values


def _raw_keys(raw: pd.DataFrame, stock_code: str, start: str, end: str) -> pd.Series:
    if not raw.code.eq(_code(stock_code)).fillna(False).all():
        raise ValueError("Response contains an unexpected stock code")
    if not raw.adjustflag.astype("string").eq("3").fillna(False).all():
        raise ValueError("Only raw, unadjusted prices (adjustflag=3) are allowed")
    return _response_dates(raw.date, start, end, "Response")


def _numeric(frame: pd.DataFrame, *, allow_zero_prices: bool = False) -> pd.DataFrame:
    values = frame[NUMERIC].apply(pd.to_numeric, errors="raise").astype("float64")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("OHLC/volume/amount must be finite")
    prices = values[["open", "high", "low", "close"]]
    bad_prices = prices.lt(0) if allow_zero_prices else prices.le(0)
    if (bad_prices.any().any() or values[["volume", "amount"]].lt(0).any().any()
            or values.high.lt(prices.max(axis=1)).any()
            or values.low.gt(prices.min(axis=1)).any()):
        raise ValueError("Invalid OHLC or negative volume/amount")
    if (values.volume.mod(1).ne(0).any()
            or values.volume.ge(2**53).any()):
        raise ValueError("volume must be an integer number of shares")
    if values.volume.eq(0).ne(values.amount.eq(0)).any():
        raise ValueError("Zero volume and amount must agree")
    values["volume"] = values.volume.astype("int64")
    return values


def _daily_reference(raw, stock_code, start, end) -> pd.DataFrame:
    """Validate dated suspension evidence before interpreting provider empty fields."""
    _require_columns(raw, DAILY_FIELDS.split(","), "Daily reference")
    daily = raw.copy()
    daily["date"] = _raw_keys(daily, stock_code, start, end)
    if daily.date.duplicated().any():
        raise ValueError("Daily reference contains duplicate dates")
    daily["tradestatus"] = daily.tradestatus.astype("string")
    if not daily.tradestatus.isin(["0", "1"]).all():
        raise ValueError("Daily reference has unknown tradestatus")
    halted = daily.tradestatus.eq("0")
    for column in ("volume", "amount"):
        # BaoStock encodes no trading as empty strings in some suspended rows.
        # Missing/invalid values and empty strings on active days remain errors.
        empty_halted = halted & daily[column].astype("string").eq("").fillna(False)
        if empty_halted.any():
            daily.loc[empty_halted, column] = "0"
    daily[NUMERIC] = _numeric(daily, allow_zero_prices=True)
    _numeric(daily.loc[~halted])
    if daily.loc[halted, ["volume", "amount"]].ne(0).any().any():
        raise ValueError("Suspended daily rows must have zero volume and amount")
    return daily


def _session_times(frequency: int) -> list[str]:
    return [f"{minute // 60:02d}:{minute % 60:02d}:00.000000"
            for opening in (9 * 60 + 30, 13 * 60)
            for minute in range(opening + frequency, opening + 121, frequency)]


def _validate_bars(bars, stock_code, start, end, frequency, now=None,
                   *, allow_zero_prices=False) -> None:
    _require_columns(bars, BAR_COLUMNS, "Bars")
    if (not bars.stock_code.eq(stock_code).fillna(False).all()
            or not bars.data_source.eq("baostock").fillna(False).all()
            or not bars.quote_contract.eq(QUOTE_CONTRACT).fillna(False).all()
            or not bars.frequency_minutes.eq(frequency).fillna(False).all()):
        raise ValueError("Bars have an unexpected stock/source/frequency/unit contract")
    _response_dates(bars.trade_date, start, end, "Bars")
    if not isinstance(bars.bar_end.dtype, pd.DatetimeTZDtype) or str(bars.bar_end.dt.tz) != TIMEZONE:
        raise ValueError("bar_end must explicitly use Asia/Shanghai timezone")
    if bars.bar_end.isna().any():
        raise ValueError("bar_end cannot be missing")
    if not bars.trade_date.eq(bars.bar_end.dt.strftime("%Y-%m-%d")).all():
        raise ValueError("bar_end disagrees with trade_date")
    if (not bars.bar_end.dt.strftime("%H:%M:%S.%f").isin(_session_times(frequency)).all()
            or bars.bar_end.dt.nanosecond.ne(0).any()):
        raise ValueError("bar_end is outside the expected session boundaries")
    if bars.duplicated(["stock_code", "bar_end"]).any():
        raise ValueError("Duplicate bar_end")
    current = pd.Timestamp.now(tz=TIMEZONE) if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        raise ValueError("now must be timezone aware")
    if bars.bar_end.gt(current).any():
        raise ValueError("Response includes a bar that has not ended")
    _numeric(bars, allow_zero_prices=allow_zero_prices)


class IntradayClient(BaostockClient):
    """Serialize requests; preserve every provider field and fail on paging errors."""

    def _query(self, method, **kwargs) -> pd.DataFrame:
        with _QUERY_LOCK:
            self._ensure_login()
            time.sleep(0.3)
            result = method(**kwargs)
            self._check_result(result)
            frame = result.get_data()
            self._check_result(result)
            if not isinstance(frame, pd.DataFrame):
                raise RuntimeError("BaoStock returned no DataFrame")
            return frame

    @staticmethod
    def _check_result(result) -> None:
        if result is None or getattr(result, "error_code", None) != "0":
            raise RuntimeError(
                f"BaoStock query/pagination failed: {getattr(result, 'error_code', None)}: "
                f"{getattr(result, 'error_msg', 'missing response')}"
            )

    def fetch_bars(self, stock_code, start, end, frequency) -> pd.DataFrame:
        code, frequency = _code(stock_code), _frequency(frequency)
        _dates(start, end)
        return self._query(bs.query_history_k_data_plus, code=code, fields=BAR_FIELDS,
                           start_date=start, end_date=end, frequency=str(frequency), adjustflag="3")

    def fetch_daily_reference(self, stock_code, start, end) -> pd.DataFrame:
        code = _code(stock_code)
        _dates(start, end)
        return self._query(bs.query_history_k_data_plus, code=code, fields=DAILY_FIELDS,
                           start_date=start, end_date=end, frequency="d", adjustflag="3")

    def fetch_calendar(self, start, end) -> pd.DataFrame:
        _dates(start, end)
        return self._query(bs.query_trade_dates, start_date=start, end_date=end)

    def fetch_adjust_factors(self, stock_code, start, end) -> pd.DataFrame:
        code = _code(stock_code)
        _dates(start, end)
        return self._query(bs.query_adjust_factor, code=code, start_date=start, end_date=end)


def normalize_bars(raw, stock_code, start, end, frequency, now=None,
                   daily_raw=None) -> pd.DataFrame:
    """Normalize a raw response without claiming calendar or daily completeness."""
    _dates(start, end)
    _code(stock_code)
    frequency = _frequency(frequency)
    _require_columns(raw, BAR_FIELDS.split(","), "Raw bars")
    days = _raw_keys(raw, stock_code, start, end)
    daily = (_daily_reference(daily_raw, stock_code, start, end)
             if daily_raw is not None else None)
    timestamps = raw.time.astype("string")
    if (timestamps.isna().any() or not timestamps.str.fullmatch(r"\d{17}").all()
            or not timestamps.str[:8].eq(days.str.replace("-", "", regex=False)).all()):
        raise ValueError("Expected a 17-digit time matching the response date")
    ends = pd.to_datetime(timestamps, format="%Y%m%d%H%M%S%f", errors="raise").dt.tz_localize(TIMEZONE)
    ends = ends.astype("datetime64[ns, Asia/Shanghai]")
    bars = _numeric(raw, allow_zero_prices=True).copy()
    bars["stock_code"], bars["trade_date"], bars["bar_end"] = stock_code, days, ends
    bars["frequency_minutes"] = frequency
    bars["data_source"], bars["quote_contract"] = "baostock", QUOTE_CONTRACT
    bars = bars[BAR_COLUMNS].sort_values(["stock_code", "bar_end"]).reset_index(drop=True)
    _validate_bars(bars, stock_code, start, end, frequency, now, allow_zero_prices=True)
    zero_rows = bars[NUMERIC].eq(0).all(axis=1)
    placeholder_days = []
    for day in bars.loc[zero_rows, "trade_date"].unique():
        if (daily is None or not daily.loc[daily.date.eq(day), "tradestatus"].eq("0").any()
                or not zero_rows.loc[bars.trade_date.eq(day)].all()):
            raise ValueError("Zero-price placeholders require an entirely zero day and confirmed suspension")
        placeholder_days.append(day)
    bars = bars.loc[~bars.trade_date.isin(placeholder_days)].reset_index(drop=True)
    _numeric(bars)
    bars.attrs["raw_bar_count"] = len(raw)
    bars.attrs["suspended_placeholder_rows_removed"] = len(raw) - len(bars)
    return bars


def audit_bars(bars, daily_raw, calendar_raw, stock_code, start, end, frequency,
               strict_daily=True) -> dict:
    """Audit coverage; optionally report source differences without certifying equality.

    ``strict_daily=False`` changes only daily reconciliation failures into explicit
    diagnostics. Structural, numerical, clock and coverage errors always fail.
    """
    if not isinstance(strict_daily, bool):
        raise ValueError("strict_daily must be a boolean")
    _dates(start, end)
    _code(stock_code)
    frequency = _frequency(frequency)
    _validate_bars(bars, stock_code, start, end, frequency)
    _require_columns(calendar_raw, ["calendar_date", "is_trading_day"], "Calendar")
    calendar = _response_dates(calendar_raw.calendar_date, start, end, "Calendar")
    natural_days = {(date.fromisoformat(start) + timedelta(days=i)).isoformat()
                    for i in range((date.fromisoformat(end) - date.fromisoformat(start)).days + 1)}
    if calendar.duplicated().any() or set(calendar) != natural_days:
        raise ValueError("Calendar must cover every requested natural date exactly once")
    trading_flags = calendar_raw.is_trading_day.astype("string")
    if not trading_flags.isin(["0", "1"]).all():
        raise ValueError("Calendar has unknown trading-day flags")
    trading_days = set(calendar.loc[trading_flags.eq("1")])
    if not trading_days:
        raise ValueError("Calendar contains no trading days")
    daily = _daily_reference(daily_raw, stock_code, start, end)
    if set(daily.date) != trading_days:
        raise ValueError("Daily reference must cover every trading date exactly once")
    active = daily.loc[daily.tradestatus.eq("1")]
    halted = daily.loc[daily.tradestatus.eq("0")]
    if not set(bars.trade_date).issubset(set(active.date)):
        raise ValueError("Bars occur on a suspended or non-trading day")
    max_amount_error = max_price_error = max_volume_relative_error = 0.0
    max_volume_error = 0
    differences = []
    times = set(_session_times(frequency))
    for row in active.sort_values("date").itertuples(index=False):
        part = bars.loc[bars.trade_date.eq(row.date)].sort_values("bar_end")
        if len(part) != 240 // frequency or set(part.bar_end.dt.strftime("%H:%M:%S.%f")) != times:
            raise ValueError(f"Incomplete minute session: {row.date}")
        actual_prices = np.array([part.open.iloc[0], part.high.max(), part.low.min(), part.close.iloc[-1]])
        expected_prices = np.array([row.open, row.high, row.low, row.close], dtype=float)
        price_error = float(np.abs(actual_prices - expected_prices).max())
        price_mismatch = not np.allclose(actual_prices, expected_prices, atol=1e-6, rtol=1e-8)
        volume_delta = int(part.volume.sum()) - int(row.volume)
        amount_delta = float(part.amount.sum()) - float(row.amount)
        amount_error = abs(amount_delta)
        amount_mismatch = amount_error > max(0.02, abs(float(row.amount)) * 1e-6)
        if strict_daily:
            if price_mismatch:
                raise ValueError(f"Minute/daily OHLC mismatch: {row.date}")
            if volume_delta:
                raise ValueError(f"Minute/daily volume mismatch (shares): {row.date}")
            if amount_mismatch:
                raise ValueError(f"Minute/daily amount mismatch (CNY): {row.date}")
        relative_volume = (abs(volume_delta) / float(row.volume) if row.volume
                           else (None if volume_delta else 0.0))
        if price_mismatch or volume_delta or amount_mismatch:
            minute = dict(zip(["open", "high", "low", "close"], map(float, actual_prices)))
            minute.update(volume=int(part.volume.sum()), amount=float(part.amount.sum()))
            daily_values = {name: float(getattr(row, name)) for name in NUMERIC}
            daily_values["volume"] = int(row.volume)
            differences.append({"trade_date": str(row.date), "minute": minute, "daily": daily_values,
                                "max_price_error": price_error, "volume_delta": volume_delta,
                                "amount_delta": amount_delta, "volume_relative_error": relative_volume})
        max_amount_error = max(max_amount_error, amount_error)
        max_price_error = max(max_price_error, price_error)
        max_volume_error = max(max_volume_error, abs(volume_delta))
        max_volume_relative_error = (None if relative_volume is None or max_volume_relative_error is None
                                     else max(max_volume_relative_error, relative_volume))
    return {"status": "source-differences" if differences else "pass", "stock_code": stock_code,
            "start": start, "end": end, "strict_daily": strict_daily,
            "frequency_minutes": frequency, "data_source": "baostock", "quote_contract": QUOTE_CONTRACT,
            "calendar_days": len(calendar), "trading_days": len(trading_days),
            "active_days": len(active), "suspended_days": len(halted), "bar_count": len(bars),
            "expected_bar_count": len(active) * (240 // frequency), "received_bar_count": len(bars),
            "raw_bar_count": bars.attrs.get("raw_bar_count", len(bars)),
            "suspended_placeholder_rows_removed": bars.attrs.get("suspended_placeholder_rows_removed", 0),
            "difference_days": len(differences), "daily_differences": differences,
            "max_daily_amount_abs_error_cny": max_amount_error, "max_daily_ohlc_abs_error": max_price_error,
            "max_daily_volume_abs_error_shares": max_volume_error,
            "max_daily_volume_relative_error": max_volume_relative_error}
