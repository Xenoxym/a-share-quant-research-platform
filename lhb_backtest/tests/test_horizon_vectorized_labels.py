"""Independent old-kernel oracle and hand cases for bounded vectorized labels."""
import json,time
import numpy as np
import pandas as pd
import pytest
from src.alpharesearch.horizon_clocks import daily_decisions,daily_labels,daily_labels_vectorized


def test_vectorized_labels_match_original_all_horizons_delays_and_bad_quotes(tmp_path):
    rng=np.random.default_rng(11)
    days=pd.bdate_range('2025-01-02',periods=40).strftime('%Y-%m-%d').tolist()
    bars=pd.MultiIndex.from_product([[f'S{i:03}' for i in range(100)],days],names=['stock_code','trade_date']).to_frame(index=False)
    base=rng.uniform(10,40,len(bars));bars['open']=base;bars['close']=base*rng.uniform(.95,1.05,len(bars));bars['pre_close']=base*rng.uniform(.97,1.03,len(bars))
    bars=bars.drop(index=[71,120,301]).reset_index(drop=True)
    bars.loc[[83,413],'close']=np.nan;bars.loc[55,'pre_close']=0;bars.loc[600,'open']=-1
    members=pd.MultiIndex.from_product([days[5:],[f'S{i:03}' for i in range(100)]],names=['trade_date','stock_code']).to_frame(index=False).sample(frac=1,random_state=11).reset_index(drop=True)
    timings=[]
    options=[(h,{}) for h in (1,2,5,10)]+[(5,dict(entry_delay=d,**({'fixed_exit_offset':5} if kind=='same_exit' else {}))) for d in (1,2) for kind in ('same_exit','same_length')]
    for h,kw in options:
        dec=daily_decisions(members,days,h,**kw)
        started=time.perf_counter();expected=daily_labels(dec,bars,days,h,**kw);old=time.perf_counter()-started
        started=time.perf_counter();actual=daily_labels_vectorized(dec,bars,days,h,**kw);new=time.perf_counter()-started
        pd.testing.assert_frame_equal(actual,expected,check_exact=True)
        timings.append(dict(horizon=h,options=kw,reference_seconds=old,vectorized_seconds=new))
    (tmp_path/'timings.json').write_text(json.dumps(timings),encoding='utf-8')
    print(json.dumps(dict(rows=len(members),stocks=100,cases=len(options),reference_seconds=sum(x['reference_seconds'] for x in timings),vectorized_seconds=sum(x['vectorized_seconds'] for x in timings))))


def test_vectorized_reference_links_hand_calculation_exit_close_and_unknown_tail():
    days=pd.bdate_range('2025-01-02',periods=6).strftime('%Y-%m-%d').tolist()
    bars=pd.DataFrame(dict(stock_code='S',trade_date=days,open=[100,100,50,60,60,60],close=[100,105,52.5,np.nan,60,60],pre_close=[100,100,52.5,52.5,60,60]))
    members=pd.DataFrame(dict(stock_code=['S','S'],trade_date=[days[0],days[-1]]))
    dec=daily_decisions(members,days,2)
    actual=daily_labels_vectorized(dec,bars,days,2)
    assert actual.target_return.iloc[0]==pytest.approx(.2,abs=1e-14)
    assert actual.label_known_at.iloc[0]==dec.target_end_at.iloc[0]+pd.Timedelta(minutes=1)
    assert actual.label_observed.tolist()==[True,False] and pd.isna(actual.label_known_at.iloc[1])
    missing=bars.loc[bars.trade_date.ne(days[2])]
    assert not daily_labels_vectorized(dec,missing,days,2).label_observed.any()
    wrong=dec.copy();wrong.loc[0,'execution_at']+=pd.Timedelta(minutes=1)
    with pytest.raises(ValueError,match='clocks differ'):daily_labels_vectorized(wrong,bars,days,2)
    pd.testing.assert_frame_equal(daily_labels_vectorized(dec,bars.iloc[:0],days,2),daily_labels(dec,bars.iloc[:0],days,2),check_exact=True)
