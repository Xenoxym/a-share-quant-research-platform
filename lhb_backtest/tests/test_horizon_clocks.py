import numpy as np
import pandas as pd
import pytest
from src.alpharesearch.horizon_clocks import daily_decisions,daily_labels
from src.alpharesearch.minute_input_clocks import weekly_decisions,weekly_labels


def source():
    days=['2025-01-24','2025-01-27','2025-02-05','2025-02-06','2025-02-07','2025-02-10','2025-02-11','2025-02-12','2025-02-13','2025-02-14','2025-02-17','2025-02-18']
    bars=pd.DataFrame(dict(stock_code=['A']*len(days),trade_date=days,open=[100,100,52,55]+[55]*8,close=[100,102,54,55]+[55]*8,pre_close=[100,100,51,54]+[55]*8))
    members=pd.DataFrame(dict(trade_date=[days[0]],stock_code=['A']))
    return days,bars,members


def test_holiday_and_reference_action_chain_without_exit_close():
    days,bars,members=source();d=daily_decisions(members,days,2);r=daily_labels(d,bars,days,2)
    assert d.execution_at.dt.strftime('%Y-%m-%d').iloc[0]=='2025-01-27'
    assert d.target_end_at.dt.strftime('%Y-%m-%d').iloc[0]=='2025-02-06'
    assert r.target_return.iloc[0]==pytest.approx(.1)
    assert r.label_known_at.iloc[0]==pd.Timestamp('2025-02-06T09:31:00+08:00')
    bars.loc[bars.trade_date.eq('2025-02-06'),'close']=9999
    assert daily_labels(d,bars,days,2).target_return.iloc[0]==pytest.approx(.1)


def test_missing_future_stays_missing_without_member_loss():
    days,bars,members=source();d=daily_decisions(members,days,2)
    r=daily_labels(d,bars.loc[bars.trade_date.ne('2025-02-05')],days,2)
    assert len(r)==1 and not r.label_observed.iloc[0] and pd.isna(r.target_return.iloc[0])
    terminal=members.copy();terminal['trade_date']=days[-2];d=daily_decisions(terminal,days,10);r=daily_labels(d,bars,days,10)
    assert len(r)==1 and not r.label_observed.iloc[0] and pd.isna(r.label_end.iloc[0])


def test_delayed_same_exit_and_same_length_are_different():
    days,bars,members=source();a=daily_decisions(members,days,5,entry_delay=2,fixed_exit_offset=5);b=daily_decisions(members,days,5,entry_delay=2)
    assert a.execution_at.iloc[0]==b.execution_at.iloc[0]
    assert a.target_end_at.iloc[0]<b.target_end_at.iloc[0]
    a.loc[0,'decision_at']+=pd.Timedelta(days=1)
    with pytest.raises(ValueError,match='clocks differ'):daily_labels(a,bars,days,5,entry_delay=2,fixed_exit_offset=5)


def test_old_weekly_frontend_and_daily_normal_week_returns_agree():
    days=pd.bdate_range('2025-01-03',periods=16).strftime('%Y-%m-%d').tolist();members=pd.DataFrame(dict(stock_code=['A'],trade_date=[days[0]]));bars=pd.DataFrame(dict(stock_code=['A']*len(days),trade_date=days,open=np.arange(len(days))+100.,close=np.arange(len(days))+100.5,pre_close=np.r_[99.5,np.arange(len(days)-1)+100.5]))
    w=weekly_labels(weekly_decisions(members,days),bars,days);d=daily_labels(daily_decisions(members,days,5),bars,days,5)
    assert w.target_return.iloc[0]==pytest.approx(d.target_return.iloc[0],abs=1e-14)
    assert w.label_end.iloc[0]==d.label_end.iloc[0]
