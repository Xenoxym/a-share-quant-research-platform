"""Independent calendar, action-link and causal-boundary counterexamples."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.alpharesearch.minute_input_clocks import (
    CLOCKS,
    DAILY_FIELDS,
    KEYS,
    LABELS,
    strict_daily_eligibility,
    weekly_decisions,
    weekly_labels,
)
from src.mlresearch.study_data import open_labels


def official_calendar():
    days = pd.bdate_range("2024-07-01", "2024-10-28").strftime("%Y-%m-%d").tolist()
    holidays = {"2024-09-16", "2024-09-17"}
    return [d for d in days if d not in holidays and not "2024-10-01" <= d <= "2024-10-07"]


def quotes(days, code="600000.SH"):
    return pd.DataFrame(dict(trade_date=days, stock_code=code, open=100., high=110.,
        low=90., close=100., pre_close=100., volume=1000., amount=100000.))


def members(days, codes=None):
    codes = codes or ["600000.SH"] * len(days)
    return pd.DataFrame(dict(sample_id=[f"original-{i}" for i in range(len(days))],
                             trade_date=days, stock_code=codes))


def action_example():
    days = official_calendar()
    p = members(["2024-10-11"])
    decision = weekly_decisions(p, days)
    raw = quotes(days)
    # A two-for-one action resets the next pre_close from 110 to 55.
    for day, op, close, reference in [
        ("2024-10-14", 100., 110., 99.),
        ("2024-10-15", 55., 55., 55.),
        ("2024-10-16", 55., 60., 55.),
        ("2024-10-17", 60., 60., 60.),
        ("2024-10-18", 60., 66., 60.),
        ("2024-10-21", 72.6, np.nan, 66.),
    ]:
        raw.loc[raw.trade_date.eq(day), ["open", "close", "pre_close"]] = [op, close, reference]
    return days, p, decision, raw


def test_exactly_61_official_sessions_including_decision_and_member_order():
    days = official_calendar()
    p = members([days[60], days[59], days[67]])
    p["original_order"] = [8, 2, 5]
    raw = quotes(days)
    result = strict_daily_eligibility(raw, p, days)
    pd.testing.assert_frame_equal(result[list(p)], p)
    assert result.eligible.tolist() == [True, False, True]
    assert result.reason.tolist() == ["eligible", "insufficient_history", "eligible"]
    assert result.history_calendar_sessions.tolist() == [61, 60, 61]
    assert result.history_observed_sessions.tolist() == [61, 60, 61]
    assert result.history_start.tolist() == [days[0], days[0], days[7]]
    assert result.history_end.tolist() == p.trade_date.tolist()
    # Public-holiday gaps are absent from the official sessions, not missing quotes.
    assert result.loc[2, "missing_sessions"] == 0


def test_history_missing_internal_nan_and_zero_trading_have_distinct_reasons():
    days = official_calendar()
    codes = [f"60000{i}.SH" for i in range(6)]
    raw = pd.concat([quotes(days, code) for code in codes], ignore_index=True)
    raw = raw.loc[~(raw.stock_code.eq(codes[1]) & raw.trade_date.eq(days[25]))]
    raw.loc[raw.stock_code.eq(codes[2]) & raw.trade_date.eq(days[23]), "high"] = np.nan
    raw.loc[raw.stock_code.eq(codes[3]) & raw.trade_date.eq(days[22]), "volume"] = 0
    raw = raw.loc[~(raw.stock_code.eq(codes[4]) & raw.trade_date.lt(days[8]))]
    raw.loc[raw.stock_code.eq(codes[5]) & raw.trade_date.eq(days[21]), "pre_close"] = 0
    p = members([days[67]] * len(codes), codes).iloc[[3, 0, 5, 1, 4, 2]].reset_index(drop=True)
    result = strict_daily_eligibility(raw, p, days)
    assert result.reason.tolist() == ["zero_trading", "eligible", "nonpositive_price",
                                     "missing_session", "insufficient_history", "nonfinite_quote"]
    assert result.eligible.tolist() == [False, True, False, False, False, False]
    assert result.loc[3, "history_observed_sessions"] == 60
    # This stock still has 67 real historical rows and its last adjacent pair is valid.
    assert len(raw.loc[raw.stock_code.eq(codes[1]) & raw.trade_date.le(days[67])]) >= 61
    assert result.loc[5, "nonfinite_sessions"] == 1
    assert result.loc[0, "zero_trade_sessions"] == 1


@pytest.mark.parametrize("field", DAILY_FIELDS)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_any_nonfinite_required_field_inside_window_invalidates_history(field, bad):
    days = official_calendar()
    raw = quotes(days)
    raw.loc[raw.trade_date.eq(days[20]), field] = bad
    result = strict_daily_eligibility(raw, members([days[67]]), days)
    assert result.reason.iloc[0] == "nonfinite_quote"
    assert result.nonfinite_sessions.iloc[0] == 1
    assert not result.history_valid.iloc[0]


@pytest.mark.parametrize("field", ["volume", "amount"])
def test_zero_trading_is_not_a_complete_trainable_quote(field):
    days = official_calendar()
    raw = quotes(days)
    raw.loc[raw.trade_date.eq(days[19]), field] = 0
    result = strict_daily_eligibility(raw, members([days[67]]), days)
    assert result.reason.iloc[0] == "zero_trading"
    assert result.history_observed_sessions.iloc[0] == 61


def test_future_quotes_never_change_decision_diagnostics_and_input_is_unchanged():
    days = official_calendar()
    p = members([days[67], days[60]])
    raw = quotes(days)
    original = raw.copy(deep=True)
    before = strict_daily_eligibility(raw.loc[raw.trade_date.le(days[67])], p, days)
    raw.loc[raw.trade_date.gt(days[67]), DAILY_FIELDS] = np.nan
    raw.loc[raw.trade_date.gt(days[67]), "volume"] = 0
    after = strict_daily_eligibility(raw, p, days)
    pd.testing.assert_frame_equal(before, after)
    # Calling a pure function changes neither member keys nor source quotes.
    pd.testing.assert_frame_equal(p, members([days[67], days[60]]))
    pd.testing.assert_frame_equal(strict_daily_eligibility(original, p, days), after)
    source_copy = raw.copy(deep=True)
    strict_daily_eligibility(raw, p, days)
    pd.testing.assert_frame_equal(raw, source_copy)


@pytest.mark.parametrize("failure", ["duplicate_quote", "nonofficial_quote", "duplicate_member",
                                      "nonofficial_member", "duplicate_calendar"])
def test_duplicate_and_nonofficial_dates_fail_closed(failure):
    days = official_calendar()
    raw, p = quotes(days), members([days[67]])
    if failure == "duplicate_quote":
        raw = pd.concat([raw, raw.iloc[[20]]], ignore_index=True)
    elif failure == "nonofficial_quote":
        raw.loc[0, "trade_date"] = "2024-10-01"
    elif failure == "duplicate_member":
        p = pd.concat([p, p], ignore_index=True)
    elif failure == "nonofficial_member":
        p.loc[0, "trade_date"] = "2024-10-01"
    else:
        days = days + [days[-1]]
    with pytest.raises(ValueError):
        strict_daily_eligibility(raw, p, days)


def test_frozen_weekly_example_uses_full_calendar_beyond_member_range():
    days = official_calendar()
    p = members(["2024-10-11"])
    result = weekly_decisions(p, days)
    assert list(result) == KEYS + CLOCKS
    pd.testing.assert_frame_equal(result[KEYS], p[KEYS])
    assert result.decision_at.iloc[0] == pd.Timestamp("2024-10-11T15:30:00+08:00")
    assert result.execution_at.iloc[0] == pd.Timestamp("2024-10-14T09:30:00+08:00")
    assert result.target_end_at.iloc[0] == pd.Timestamp("2024-10-21T09:30:00+08:00")


def test_holiday_short_week_daily_filter_and_original_key_order():
    days = official_calendar()
    p = members(["2024-10-11", "2024-09-30", "2024-10-10", "2024-10-11"],
                ["600001.SH", "600000.SH", "600000.SH", "600000.SH"])
    result = weekly_decisions(p, days)
    pd.testing.assert_frame_equal(result[KEYS], p.loc[[0, 1, 3], KEYS].reset_index(drop=True))
    assert result.execution_at.iloc[1] == pd.Timestamp("2024-10-08T09:30:00+08:00")
    assert result.target_end_at.iloc[1] == pd.Timestamp("2024-10-14T09:30:00+08:00")


def test_unknown_final_target_remains_prediction_member_and_is_not_learning_record():
    days = [d for d in official_calendar() if d <= "2024-10-21"]
    p = members(["2024-10-18"])
    decision = weekly_decisions(p, days)
    assert len(decision) == 1
    assert decision.execution_at.notna().all()
    assert decision.target_end_at.isna().all()
    labels = weekly_labels(decision, quotes(days), days)
    pd.testing.assert_frame_equal(labels[KEYS], p[KEYS])
    assert not labels.label_observed.any()
    assert labels.label_known_at.isna().all()
    assert labels.label_end.isna().all()
    # The final supplied date is not guessed to be a confirmed weekly endpoint.
    assert weekly_decisions(members([days[-1]]), days).empty


def test_generated_sample_id_is_stable_across_order_and_future_calendar_extension():
    days = official_calendar()
    p = members(["2024-10-11", "2024-10-18"]).drop(columns="sample_id")
    first = weekly_decisions(p, days)
    second = weekly_decisions(p.iloc[::-1], days + ["2024-10-29", "2024-10-30"])
    assert (first.set_index("trade_date").sample_id.to_dict()
            == second.set_index("trade_date").sample_id.to_dict())


def test_action_label_independent_hand_calculation_and_existing_reference_definition():
    days, _, decision, raw = action_example()
    labels = weekly_labels(decision, raw, days)
    # Entry session contributes 110/100; the split session contributes 55/55;
    # later links are 60/55, 60/60, 66/60 and the exit gap is 72.6/66.
    expected = (110 / 100) * (55 / 55) * (60 / 55) * (60 / 60) * (66 / 60) * (72.6 / 66) - 1
    assert expected == pytest.approx(.452)
    assert labels.target_return.iloc[0] == pytest.approx(expected)
    assert labels.target_return.iloc[0] != pytest.approx(72.6 / 100 - 1)
    reference = open_labels(decision.assign(split="test"), raw, days,
        SimpleNamespace(train_start=days[0], test_end=days[-1], frequency="weekly"))
    assert labels.target_return.iloc[0] == pytest.approx(reference.label_return.iloc[0])
    assert list(labels) == KEYS + LABELS
    pd.testing.assert_frame_equal(labels[KEYS], decision[KEYS])


@pytest.mark.parametrize("exit_close", [np.nan, np.inf, -100., 1e12])
def test_exit_close_is_never_required_or_used(exit_close):
    days, _, decision, raw = action_example()
    raw.loc[raw.trade_date.eq("2024-10-21"), "close"] = exit_close
    labels = weekly_labels(decision, raw, days)
    assert labels.label_observed.iloc[0]
    assert labels.target_return.iloc[0] == pytest.approx(.452)
    assert labels.label_known_at.iloc[0] == pd.Timestamp("2024-10-21T09:31:00+08:00")


@pytest.mark.parametrize("day,field,bad", [
    ("2024-10-15", "pre_close", 0), ("2024-10-16", "close", np.nan),
    ("2024-10-17", "close", np.inf), ("2024-10-14", "open", 0),
    ("2024-10-14", "pre_close", np.nan), ("2024-10-21", "open", np.nan),
    ("2024-10-21", "pre_close", -1),
])
def test_invalid_intermediate_or_entry_exit_reference_makes_label_unknown(day, field, bad):
    days, _, decision, raw = action_example()
    raw.loc[raw.trade_date.eq(day), field] = bad
    labels = weekly_labels(decision, raw, days)
    assert not labels.label_observed.iloc[0]
    assert labels.target_return.isna().all()
    assert labels.label_known_at.isna().all()
    assert labels.label_start.notna().all() and labels.label_end.notna().all()


def test_missing_future_quotes_change_labels_without_changing_prediction_membership():
    days, p, decision, raw = action_example()
    past = raw.loc[raw.trade_date.le("2024-10-11")].copy()
    eligibility = strict_daily_eligibility(past, p, days)
    assert eligibility.eligible.all()
    pd.testing.assert_frame_equal(decision, weekly_decisions(eligibility, days))
    for future in [past, raw.loc[~raw.trade_date.eq("2024-10-16")],
                   raw.loc[~raw.trade_date.eq("2024-10-21")]]:
        labels = weekly_labels(decision, future, days)
        pd.testing.assert_frame_equal(labels[KEYS], decision[KEYS])
        assert not labels.label_observed.any()
        assert labels.label_known_at.isna().all()
        pd.testing.assert_frame_equal(eligibility, strict_daily_eligibility(future, p, days))


def test_label_maturity_boundary_is_exit_plus_one_minute():
    days, _, decision, raw = action_example()
    label = weekly_labels(decision, raw, days).iloc[0]
    assert label.label_start == pd.Timestamp("2024-10-14T09:30:00+08:00")
    assert label.label_end == pd.Timestamp("2024-10-21T09:30:00+08:00")
    assert label.label_known_at > pd.Timestamp("2024-10-21T09:30:59.999999999+08:00")
    assert label.label_known_at <= pd.Timestamp("2024-10-21T09:31:00+08:00")


def test_label_keys_order_empty_members_and_purity():
    days, _, decision, raw = action_example()
    other = decision.copy()
    other["stock_code"] = "600001.SH"
    other["sample_id"] = "other-original-id"
    p = pd.concat([other, decision], ignore_index=True)
    before_p, before_raw = p.copy(deep=True), raw.copy(deep=True)
    labels = weekly_labels(p, raw, days)
    pd.testing.assert_frame_equal(labels[KEYS], p[KEYS])
    assert labels.label_observed.tolist() == [False, True]
    pd.testing.assert_frame_equal(p, before_p)
    pd.testing.assert_frame_equal(raw, before_raw)
    empty = weekly_decisions(p.iloc[:0], days)
    assert list(empty) == KEYS + CLOCKS
    assert list(weekly_labels(empty, raw, days)) == KEYS + LABELS


def test_labels_reject_clock_changes_and_duplicate_or_nonofficial_quotes():
    days, _, decision, raw = action_example()
    changed = decision.copy()
    changed["target_end_at"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="clocks"):
        weekly_labels(changed, raw, days)
    for invalid in [pd.concat([raw, raw.iloc[[0]]], ignore_index=True),
                    pd.concat([raw, quotes(["2024-10-01"])], ignore_index=True)]:
        with pytest.raises(ValueError):
            weekly_labels(decision, invalid, days)


def test_all_weekly_paths_batch_matches_reference_with_multiple_stocks_and_dates():
    days = official_calendar()
    raw = pd.concat([quotes(days, code) for code in ["600000.SH", "000001.SZ"]],
                    ignore_index=True)
    step = np.arange(len(raw))
    raw["pre_close"] = 40. + step / 200
    raw["open"] = raw.pre_close * (1 + .002 * np.sin(step))
    raw["close"] = raw.pre_close * (1 + .01 * np.cos(step))
    p = pd.DataFrame([(day, code) for day in days for code in ["600000.SH", "000001.SZ"]],
                     columns=["trade_date", "stock_code"])
    p["sample_id"] = [f"unaltered-id-{i}" for i in range(len(p))]
    p = p.sample(frac=1, random_state=19).reset_index(drop=True)
    decisions = weekly_decisions(p, days)
    labels = weekly_labels(decisions, raw, days)
    reference = open_labels(decisions.assign(split="test"), raw, days,
        SimpleNamespace(train_start=days[0], test_end=days[-1], frequency="weekly"))
    np.testing.assert_allclose(labels.target_return, reference.label_return, rtol=1e-10,
                               atol=1e-13, equal_nan=True)
    pd.testing.assert_frame_equal(labels[KEYS], decisions[KEYS])
