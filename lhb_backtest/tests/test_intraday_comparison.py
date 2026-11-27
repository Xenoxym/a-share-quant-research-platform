"""Independent examples for session anchoring, exact keys, and failure visibility."""
import pandas as pd
import pytest

from src.data_sources.intraday_comparison import aggregate_daily, aggregate_intraday, compare_ohlcva


def bars(frequency=5, days=("2024-01-02",)):
    rows = []
    for day in days:
        for start in (570, 780):
            for end in range(start + frequency, start + 121, frequency):
                rows.append({"stock_code": "600000.SH", "trade_date": day,
                             "bar_end": pd.Timestamp(day, tz="Asia/Shanghai") + pd.Timedelta(minutes=end),
                             "open": float(end), "high": float(end + 2), "low": float(end - 1),
                             "close": float(end + 1), "volume": 10, "amount": float(end * 10),
                             "frequency_minutes": frequency, "data_source": "baostock",
                             "quote_contract": "raw-shares-cny-v1"})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("source,target", [(5, 15), (5, 30), (5, 60), (15, 30), (15, 60), (30, 60)])
def test_session_groups_hand_calculated(source, target):
    result = aggregate_intraday(bars(source).sample(frac=1, random_state=4), target)
    assert len(result) == 240 // target
    first = result.iloc[0]
    assert first.bar_end.hour * 60 + first.bar_end.minute == 570 + target
    assert first.open == 570 + source
    assert first.high == 570 + target + 2
    assert first.low == 570 + source - 1
    assert first.close == 570 + target + 1
    assert first.volume == target // source * 10
    assert first.amount == sum(range(570 + source, 570 + target + 1, source)) * 10
    assert result.bar_end.dt.strftime("%H:%M").iloc[len(result) // 2] == f"{(780+target)//60:02}:{(780+target)%60:02}"


def test_hourly_lunch_and_whole_days_are_separate():
    result = aggregate_intraday(bars(days=("2024-01-02", "2024-01-03")), 60)
    assert result.bar_end.dt.strftime("%H:%M").tolist() == ["10:30", "11:30", "14:00", "15:00"] * 2
    assert len(aggregate_daily(bars(days=("2024-01-02", "2024-01-03")))) == 2


@pytest.mark.parametrize("kind", ["missing", "duplicate", "lunch", "future", "mixed_frequency", "wrong_contract"])
def test_bad_source_cannot_silently_aggregate(kind):
    data = bars()
    if kind == "missing": data = data.drop(index=4)
    elif kind == "duplicate": data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    elif kind == "lunch": data.loc[0, "bar_end"] = pd.Timestamp("2024-01-02 12:00", tz="Asia/Shanghai")
    elif kind == "future":
        data["bar_end"] += pd.Timedelta(days=36500)
        data["trade_date"] = data.bar_end.dt.strftime("%Y-%m-%d")
    elif kind == "mixed_frequency": data.loc[0, "frequency_minutes"] = 15
    else: data.loc[0, "quote_contract"] = "lots-adjusted"
    with pytest.raises(ValueError): aggregate_intraday(data, 60)


def test_incomplete_target_day_is_counted_not_intersected_away():
    left = aggregate_intraday(bars(days=("2024-01-02", "2024-01-03")), 60)
    right = left.iloc[:-4].copy()
    result, details = compare_ohlcva(left, right, keys=["stock_code", "bar_end"])
    assert result["matched_rows"] == 4 and result["derived_only"] == 4
    assert len(details) == 4


def test_distinct_time_key_names_cannot_cause_stock_only_cartesian_join():
    left = aggregate_intraday(bars(days=("2024-01-02", "2024-01-03")), 60)
    with pytest.raises(ValueError, match="missing comparison"):
        compare_ohlcva(left.rename(columns={"bar_end": "hour_end"}), left, keys=["stock_code", "bar_end"])
    result, _ = compare_ohlcva(left, left, keys=["stock_code", "bar_end"])
    assert result["matched_rows"] == 8


def test_numeric_tolerances_keep_real_price_and_share_differences_visible():
    left = aggregate_daily(bars(days=("2024-01-02", "2024-01-03")))
    right = left.copy()
    right.loc[0, "amount"] += 1e-7
    right.loc[1, "volume"] += 1
    right.loc[1, "high"] += 0.01
    result, details = compare_ohlcva(left, right, keys=["stock_code", "trade_date"])
    assert result["different_rows"] == 1
    assert result["field_mismatches"]["amount"] == 0
    assert result["exact_nonzero_counts"]["amount"] == 1
    assert details.trade_date.tolist() == ["2024-01-03"]
    assert result["by_year"][0]["field_mismatches"]["volume"] == 1


def test_duplicate_target_keys_are_rejected():
    left = aggregate_daily(bars())
    with pytest.raises(ValueError, match="duplicate"):
        compare_ohlcva(left, pd.concat([left, left]), keys=["stock_code", "trade_date"])


def test_year_missing_on_either_side_remains_in_annual_coverage():
    data = aggregate_daily(bars(days=("2023-12-29", "2024-01-02", "2025-01-02")))
    result, _ = compare_ohlcva(data.iloc[:2], data.iloc[1:], keys=["stock_code", "trade_date"])
    years = {p["year"]: p for p in result["by_year"]}
    assert sorted(years) == [2023, 2024, 2025]
    assert years[2023]["derived_only"] == 1 and years[2023]["matched_rows"] == 0
    assert years[2025]["reference_only"] == 1 and years[2025]["matched_rows"] == 0
