"""Counterexamples for provider failures, market clocks and daily reconciliation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data_sources import intraday as source

CODE = "600000.SH"
START, END = "2024-01-08", "2024-01-09"


def raw_bars(days=(START, END), frequency=60):
    rows = []
    for day in days:
        for opening in ("09:30", "13:00"):
            origin = pd.Timestamp(f"{day} {opening}")
            for offset in range(frequency, 121, frequency):
                end = origin + pd.Timedelta(minutes=offset)
                rows.append(dict(date=day, time=end.strftime("%Y%m%d%H%M%S") + "000",
                                 code="sh.600000", open="10", high="11", low="9",
                                 close="10.5", volume="100", amount="1000", adjustflag="3"))
    return pd.DataFrame(rows, columns=source.BAR_FIELDS.split(","))


def references(days=(START, END), frequency=60):
    daily = pd.DataFrame([dict(date=day, code="sh.600000", open="10", high="11", low="9",
                               close="10.5", volume=str(24000 // frequency),
                               amount=str(240000 // frequency), tradestatus="1", adjustflag="3")
                          for day in days], columns=source.DAILY_FIELDS.split(","))
    calendar = pd.DataFrame({"calendar_date": pd.date_range(days[0], days[-1]).strftime("%Y-%m-%d")})
    calendar["is_trading_day"] = calendar.calendar_date.isin(days).map({True: "1", False: "0"})
    return daily, calendar


def normalize(raw=None, **kwargs):
    return source.normalize_bars(raw_bars() if raw is None else raw, CODE, START, END, 60, **kwargs)


def audit(bars=None, daily=None, calendar=None):
    default_daily, default_calendar = references()
    return source.audit_bars(normalize() if bars is None else bars,
                             default_daily if daily is None else daily,
                             default_calendar if calendar is None else calendar,
                             CODE, START, END, 60)


@pytest.mark.parametrize("frequency", [5, 15, 30, 60, "60"])
def test_complete_sessions_reconcile_independently_to_daily(frequency):
    raw = raw_bars(frequency=int(frequency)).sample(frac=1, random_state=8)
    bars = source.normalize_bars(raw, CODE, START, END, frequency)
    daily, calendar = references(frequency=int(frequency))
    report = source.audit_bars(bars, daily, calendar, CODE, START, END, frequency)
    assert report["status"] == "pass"
    assert report["active_days"] == 2
    assert report["bar_count"] == 480 // int(frequency)
    assert report["max_daily_amount_abs_error_cny"] == 0
    assert bars.bar_end.is_monotonic_increasing
    assert str(bars.bar_end.dtype) == "datetime64[ns, Asia/Shanghai]"
    assert list(bars.columns) == source.BAR_COLUMNS
    assert bars.volume.dtype == np.dtype("int64")
    assert bars.stock_code.eq(CODE).all()
    assert raw.code.eq("sh.600000").all()  # The preserved provider response is unchanged.


@pytest.mark.parametrize("field,value", [
    ("code", "sz.000001"), ("code", None), ("adjustflag", "1"),
    ("adjustflag", "2"), ("adjustflag", None),
    ("date", "2024-01-10"), ("date", "2024-1-8"),
    ("time", "20240109103000000"), ("time", "2024010810300000"),
    ("time", "20240108120000000"), ("time", "20240108130000000"),
    ("time", "20240108093000000"), ("time", "20240108103000001"),
    ("open", "nan"), ("close", "inf"), ("high", "9"), ("low", "10.1"),
    ("close", "0"), ("volume", "-1"), ("amount", "-1"),
    ("volume", "0.5"), ("amount", "0"),
])
def test_normalization_rejects_bad_provider_rows(field, value):
    raw = raw_bars()
    raw.loc[0, field] = value
    with pytest.raises((ValueError, TypeError)):
        normalize(raw)


def test_duplicate_raw_bars_are_rejected():
    raw = raw_bars()
    with pytest.raises(ValueError, match="Duplicate"):
        normalize(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))


def test_unended_bars_and_ambiguous_current_time_are_rejected():
    raw = raw_bars((START,)).iloc[:1]
    with pytest.raises(ValueError, match="not ended"):
        normalize(raw, now="2024-01-08T10:29:59+08:00")
    with pytest.raises(ValueError, match="timezone aware"):
        normalize(raw, now="2024-01-08 10:30:00")
    assert len(normalize(raw, now="2024-01-08T02:30:00+00:00")) == 1


@pytest.mark.parametrize("mutation", ["naive", "utc", "date", "duplicate", "nanosecond"])
def test_audit_rejects_tampered_bar_clock(mutation):
    bars = normalize()
    if mutation == "naive":
        bars["bar_end"] = bars.bar_end.dt.tz_localize(None)
    elif mutation == "utc":
        bars["bar_end"] = bars.bar_end.dt.tz_convert("UTC")
    elif mutation == "date":
        bars.loc[0, "trade_date"] = END
    elif mutation == "duplicate":
        bars = pd.concat([bars, bars.iloc[[0]]], ignore_index=True)
    else:
        bars.loc[0, "bar_end"] += pd.Timedelta(nanoseconds=1)
    with pytest.raises(ValueError):
        audit(bars=bars)


@pytest.mark.parametrize("field,value", [
    ("stock_code", "000001.SZ"), ("quote_contract", "raw-lots-cny-v1"),
    ("data_source", "akshare"), ("frequency_minutes", 30), ("volume", 1),
    ("amount", 10000), ("open", 10.1), ("high", 11.1), ("low", 8.9),
])
def test_audit_rechecks_contract_and_daily_numbers(field, value):
    bars = normalize()
    bars.loc[0, field] = value
    with pytest.raises(ValueError):
        audit(bars=bars)


@pytest.mark.parametrize("missing", ["bar", "day", "all"])
def test_missing_bar_or_entire_day_cannot_pass(missing):
    raw = raw_bars()
    raw = raw.iloc[1:] if missing == "bar" else raw.loc[raw.date.ne(START)]
    if missing == "all":
        raw = raw.iloc[:0]
    with pytest.raises(ValueError, match="Incomplete minute session"):
        audit(bars=normalize(raw))


@pytest.mark.parametrize("mutation", ["missing", "empty", "duplicate", "unknown", "no_trading", "out_of_range"])
def test_calendar_holes_and_uncertainty_cannot_pass(mutation):
    _, calendar = references()
    if mutation == "missing":
        calendar = calendar.iloc[:1]
    elif mutation == "empty":
        calendar = calendar.iloc[:0]
    elif mutation == "duplicate":
        calendar = pd.concat([calendar, calendar.iloc[[0]]], ignore_index=True)
    elif mutation == "unknown":
        calendar.loc[0, "is_trading_day"] = None
    elif mutation == "no_trading":
        calendar["is_trading_day"] = "0"
    else:
        calendar.loc[0, "calendar_date"] = "2024-01-07"
    with pytest.raises(ValueError, match="Calendar"):
        audit(calendar=calendar)


def test_weekend_dates_are_required_in_calendar_but_have_no_bars():
    days = ("2024-01-05", START)
    daily, calendar = references(days)
    bars = source.normalize_bars(raw_bars(days), CODE, *days, 60)
    assert source.audit_bars(bars, daily, calendar, CODE, *days, 60)["calendar_days"] == 4
    with pytest.raises(ValueError, match="natural date"):
        source.audit_bars(bars, daily, calendar.loc[calendar.is_trading_day.eq("1")], CODE, *days, 60)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "code", "adjustment", "status", "volume", "amount"])
def test_invalid_daily_reference_cannot_validate_minutes(mutation):
    daily, _ = references()
    if mutation == "missing":
        daily = daily.iloc[:1]
    elif mutation == "duplicate":
        daily = pd.concat([daily, daily.iloc[[0]]], ignore_index=True)
    else:
        field, value = {"code": ("code", "sz.000001"), "adjustment": ("adjustflag", "1"),
                        "status": ("tradestatus", ""), "volume": ("volume", "4"),
                        "amount": ("amount", "40000")}[mutation]
        daily.loc[0, field] = value
    with pytest.raises(ValueError):
        audit(daily=daily)


def test_suspended_days_allow_no_minutes_but_active_zero_volume_requires_complete_session():
    daily, _ = references()
    daily.loc[0, ["tradestatus", "volume", "amount"]] = ["0", "0", "0"]
    report = audit(bars=normalize(raw_bars((END,))), daily=daily)
    assert report["suspended_days"] == 1
    with pytest.raises(ValueError, match="suspended"):
        audit(daily=daily)
    daily.loc[0, "tradestatus"] = "1"
    with pytest.raises(ValueError, match="Incomplete"):
        audit(bars=normalize(raw_bars((END,))), daily=daily)
    raw = raw_bars()
    raw.loc[raw.date.eq(START), ["volume", "amount"]] = "0"
    assert audit(bars=normalize(raw), daily=daily)["active_days"] == 2


def test_all_suspended_with_empty_bars_is_valid_but_missing_daily_is_not():
    daily, _ = references()
    daily[["tradestatus", "volume", "amount"]] = "0"
    bars = normalize(raw_bars(())[0:0])
    assert audit(bars=bars, daily=daily)["bar_count"] == 0
    with pytest.raises(ValueError, match="every trading date"):
        audit(bars=bars, daily=daily.iloc[:0])


def test_confirmed_suspension_allows_empty_daily_amount_and_removes_zero_placeholders():
    raw = raw_bars()
    raw.loc[raw.date.eq(START), source.NUMERIC] = "0"
    daily, calendar = references()
    daily.loc[0, ["tradestatus", "volume", "amount"]] = ["0", "", ""]
    original = raw.copy(deep=True)
    bars = normalize(raw, daily_raw=daily)
    assert list(bars.trade_date.unique()) == [END]
    pd.testing.assert_frame_equal(raw, original)
    report = source.audit_bars(bars, daily, calendar, CODE, START, END, 60)
    assert report["suspended_days"] == 1
    assert report["expected_bar_count"] == report["received_bar_count"] == 4
    assert report["raw_bar_count"] == 8
    assert report["suspended_placeholder_rows_removed"] == 4
    # The same dated status also authorizes an absent, rather than placeholder, response.
    assert audit(bars=normalize(raw.loc[raw.date.eq(END)]), daily=daily)["status"] == "pass"


@pytest.mark.parametrize("mutation", ["active", "wrong_code", "adjusted", "wrong_date",
                                      "unknown_status", "mixed_day", "duplicate_time", "missing_daily"])
def test_zero_placeholders_require_unambiguous_dated_suspension(mutation):
    raw = raw_bars()
    raw.loc[raw.date.eq(START), source.NUMERIC] = "0"
    daily, _ = references()
    daily.loc[0, ["tradestatus", "volume", "amount"]] = ["0", "0", "0"]
    if mutation == "active":
        daily.loc[0, "tradestatus"] = "1"
    elif mutation == "wrong_code":
        daily.loc[0, "code"] = "sh.600001"
    elif mutation == "adjusted":
        daily.loc[0, "adjustflag"] = "1"
    elif mutation == "wrong_date":
        daily = daily.iloc[1:]
    elif mutation == "unknown_status":
        daily.loc[0, "tradestatus"] = ""
    elif mutation == "mixed_day":
        raw.loc[0, source.NUMERIC] = ["10", "11", "9", "10.5", "100", "1000"]
    elif mutation == "duplicate_time":
        raw.loc[0, "time"] = raw.loc[1, "time"]
    else:
        daily = None
    with pytest.raises(ValueError):
        normalize(raw, daily_raw=daily)


@pytest.mark.parametrize("status,value", [("1", ""), ("0", None), ("0", "unknown"), ("0", " ")])
def test_only_exact_empty_fields_on_confirmed_halted_daily_rows_become_zero(status, value):
    daily, _ = references()
    daily.loc[0, ["tradestatus", "volume", "amount"]] = [status, value, value]
    with pytest.raises((ValueError, TypeError)):
        audit(daily=daily)


def test_numeric_daily_reference_does_not_receive_string_suspension_replacements():
    daily, _ = references()
    daily[source.NUMERIC] = daily[source.NUMERIC].astype(float)
    assert audit(daily=daily)["status"] == "pass"


def test_amount_rounding_tolerance_is_bounded():
    daily, _ = references()
    daily.loc[0, "amount"] = "4000.015"
    assert audit(daily=daily)["max_daily_amount_abs_error_cny"] == pytest.approx(0.015)
    daily.loc[0, "amount"] = "4000.021"
    with pytest.raises(ValueError, match="amount mismatch"):
        audit(daily=daily)


def test_explicit_difference_report_preserves_daily_evidence_and_default_rejection():
    bars = normalize()
    daily, calendar = references()
    daily.loc[1, ["high", "volume", "amount"]] = ["11.01", "401", "4010"]
    with pytest.raises(ValueError, match="OHLC mismatch"):
        source.audit_bars(bars, daily, calendar, CODE, START, END, 60)
    report = source.audit_bars(bars, daily, calendar, CODE, START, END, 60, strict_daily=False)
    assert report["status"] == "source-differences" and report["difference_days"] == 1
    difference, = report["daily_differences"]
    assert difference["trade_date"] == END
    assert difference["minute"] == dict(open=10., high=11., low=9., close=10.5, volume=400, amount=4000.)
    assert difference["daily"]["high"] == 11.01 and difference["daily"]["volume"] == 401
    assert difference["max_price_error"] == pytest.approx(.01)
    assert difference["volume_delta"] == -1 and difference["amount_delta"] == -10
    assert difference["volume_relative_error"] == pytest.approx(1 / 401)
    assert report["max_daily_volume_abs_error_shares"] == 1
    assert report["max_daily_volume_relative_error"] == pytest.approx(1 / 401)
    assert report["max_daily_amount_abs_error_cny"] == 10


@pytest.mark.parametrize("failure", ["missing_bar", "bad_number", "calendar_hole", "suspension"])
def test_report_mode_does_not_downgrade_structural_failures(failure):
    bars = normalize()
    daily, calendar = references()
    if failure == "missing_bar":
        bars = bars.iloc[1:]
    elif failure == "bad_number":
        bars.loc[0, "close"] = np.nan
    elif failure == "calendar_hole":
        calendar = calendar.iloc[1:]
    else:
        daily.loc[0, ["tradestatus", "volume", "amount"]] = ["0", "0", "0"]
    with pytest.raises(ValueError):
        source.audit_bars(bars, daily, calendar, CODE, START, END, 60, strict_daily=False)


def test_report_mode_passes_equal_data_and_handles_zero_daily_volume_without_infinity():
    bars = normalize()
    daily, calendar = references()
    report = source.audit_bars(bars, daily, calendar, CODE, START, END, 60, strict_daily=False)
    assert report["status"] == "pass" and report["daily_differences"] == []
    daily.loc[0, ["volume", "amount"]] = "0"
    report = source.audit_bars(bars, daily, calendar, CODE, START, END, 60, strict_daily=False)
    assert report["difference_days"] == 1
    assert report["daily_differences"][0]["volume_relative_error"] is None
    assert report["max_daily_volume_relative_error"] is None
    import json
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("stock,start,end,frequency", [
    ("900001.SH", START, END, 60), ("430047.BJ", START, END, 60),
    ("600000.SS", START, END, 60), ("sh.600000", START, END, 60),
    (CODE, "2024-1-08", END, 60), (CODE, "2024-02-30", "2024-03-01", 60),
    (CODE, END, START, 60), (CODE, START, END, True), (CODE, START, END, 1),
    (CODE, START, END, 60.0),
])
def test_bad_requests_fail_before_login(monkeypatch, stock, start, end, frequency):
    client = source.IntradayClient()
    monkeypatch.setattr(client, "_ensure_login", lambda: pytest.fail("Unexpected login"))
    with pytest.raises(ValueError):
        client.fetch_bars(stock, start, end, frequency)
    with pytest.raises(ValueError):
        source.validate_request(stock, start, end, frequency)


def test_client_preserves_responses_and_uses_raw_serial_requests(monkeypatch):
    calls, waits, logins = [], [], []
    response = pd.DataFrame({"provider_column": ["untouched"]})
    def query(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(error_code="0", get_data=lambda: response)
    for method in ("query_history_k_data_plus", "query_trade_dates", "query_adjust_factor"):
        monkeypatch.setattr(source.bs, method, query)
    monkeypatch.setattr(source.time, "sleep", waits.append)
    client = source.IntradayClient()
    monkeypatch.setattr(client, "_ensure_login", lambda: logins.append(True))
    assert client.fetch_bars(CODE, START, END, 60) is response
    assert client.fetch_daily_reference(CODE, START, END) is response
    assert client.fetch_calendar(START, END) is response
    assert client.fetch_adjust_factors(CODE, START, END) is response
    assert len(logins) == 4 and waits == [0.3] * 4
    assert calls[0] == dict(code="sh.600000", fields=source.BAR_FIELDS, start_date=START,
                           end_date=END, frequency="60", adjustflag="3")
    assert calls[1]["fields"] == source.DAILY_FIELDS and calls[1]["frequency"] == "d"
    assert calls[2] == dict(start_date=START, end_date=END)
    assert calls[3] == dict(code="sh.600000", start_date=START, end_date=END)


@pytest.mark.parametrize("failure", ["missing", "initial_error", "pagination_error", "not_dataframe"])
def test_transport_or_pagination_failure_is_never_an_empty_success(monkeypatch, failure):
    result = SimpleNamespace(error_code="1" if failure == "initial_error" else "0", error_msg="failed")
    def get_data():
        if failure == "initial_error":
            pytest.fail("get_data called despite initial error")
        if failure == "pagination_error":
            result.error_code = "1"
        return None if failure == "not_dataframe" else pd.DataFrame()
    result.get_data = get_data
    monkeypatch.setattr(source.bs, "query_history_k_data_plus", lambda **kwargs: None if failure == "missing" else result)
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    client = source.IntradayClient()
    monkeypatch.setattr(client, "_ensure_login", lambda: None)
    with pytest.raises(RuntimeError):
        client.fetch_bars(CODE, START, END, 60)
