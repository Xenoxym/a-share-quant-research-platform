"""Daily completed-observation clocks and fixed market-session return horizons."""
import numpy as np
import pandas as pd
from .minute_input_clocks import _calendar,_members,_clock,reference_open_labels,KEYS,CLOCKS
from .contracts import timestamps
from ..technical.artifacts import content_id


def daily_decisions(members,calendar,horizon,*,entry_delay=0,fixed_exit_offset=None):
    if type(horizon) is not int or horizon not in {1,2,5,10} or type(entry_delay) is not int or entry_delay not in {0,1,2}:raise ValueError('Fixed declared horizon and delay required')
    if fixed_exit_offset is not None and (type(fixed_exit_offset) is not int or not entry_delay<fixed_exit_offset<=10):raise ValueError('Exit must follow delayed entry')
    days=_calendar(calendar);p=_members(members,days);position={d:i for i,d in enumerate(days)}
    if 'sample_id' not in p:p['sample_id']=[content_id(['minute-daily-member-v1',d,c]) for d,c in zip(p.trade_date,p.stock_code)]
    ix=p.trade_date.map(position).to_numpy(dtype=int);entry=ix+1+entry_delay;end=ix+1+(fixed_exit_offset if fixed_exit_offset is not None else entry_delay+horizon)
    at=lambda indices:pd.Series([days[i] if i<len(days) else None for i in indices],index=p.index)
    out=p[KEYS].copy();out['decision_at']=_clock(p.trade_date,'15:10');out['execution_at']=_clock(at(entry),'09:30');out['target_end_at']=_clock(at(end),'09:30')
    return out[KEYS+CLOCKS]


def daily_labels(decisions,bars,calendar,horizon,*,entry_delay=0,fixed_exit_offset=None):
    expected=daily_decisions(decisions[KEYS],calendar,horizon,entry_delay=entry_delay,fixed_exit_offset=fixed_exit_offset)
    for name in CLOCKS:
        a=decisions[name].reset_index(drop=True);b=expected[name].reset_index(drop=True);known=a.notna()
        if not known.equals(b.notna()) or not np.array_equal(timestamps(a[known]).to_numpy(),timestamps(b[known]).to_numpy()):raise ValueError('Daily label clocks differ from declared market-session horizon')
    return reference_open_labels(decisions,bars,calendar)


def daily_labels_vectorized(decisions,bars,calendar,horizon,*,entry_delay=0,fixed_exit_offset=None):
    """Same reference-link labels; batch key gathers replace per-stock frames.

    Intended for bounded caller batches. The original daily_labels remains the
    independent numerical oracle. Never reads the exit day's closing price.
    """
    from .minute_input_clocks import _bars,LABELS
    expected=daily_decisions(decisions[KEYS],calendar,horizon,entry_delay=entry_delay,fixed_exit_offset=fixed_exit_offset)
    for name in CLOCKS:
        a=decisions[name].reset_index(drop=True);b=expected[name].reset_index(drop=True);known=a.notna()
        if not known.equals(b.notna()) or not np.array_equal(timestamps(a[known]).to_numpy(),timestamps(b[known]).to_numpy()):raise ValueError('Daily label clocks differ from declared market-session horizon')
    days=_calendar(calendar);p=_members(decisions,days)
    quotes=_bars(bars,days,['open','close','pre_close']).set_index(['stock_code','trade_date'])
    out=p[KEYS].copy();out['target_return']=np.nan
    out['label_start']=p.execution_at;out['label_end']=p.target_end_at
    out['label_known_at']=pd.Series(pd.NaT,index=p.index,dtype='datetime64[ns, Asia/Shanghai]')
    selected=np.flatnonzero(p.target_end_at.notna().to_numpy())
    if len(selected):
        position={day:i for i,day in enumerate(days)}
        entry=p.execution_at.iloc[selected].dt.strftime('%Y-%m-%d')
        exit_day=p.target_end_at.iloc[selected].dt.strftime('%Y-%m-%d')
        a=entry.map(position).to_numpy(dtype=np.int64);z=exit_day.map(position).to_numpy(dtype=np.int64)
        widths=z-a
        if (widths<=0).any():raise ValueError('Label target must follow entry')
        owner=np.repeat(np.arange(len(selected)),widths)
        starts=np.repeat(np.cumsum(widths)-widths,widths)
        path=np.repeat(a,widths)+np.arange(len(owner))-starts
        codes=p.stock_code.iloc[selected].to_numpy()
        path_keys=pd.MultiIndex.from_arrays([codes[owner],np.asarray(days,dtype=object)[path]],names=['stock_code','trade_date'])
        links=quotes.reindex(path_keys)[['close','pre_close']].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
        end_keys=pd.MultiIndex.from_arrays([np.tile(codes,2),np.concatenate([entry.to_numpy(),exit_day.to_numpy()])],names=['stock_code','trade_date'])
        endpoints=quotes.reindex(end_keys)[['open','pre_close']].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float).reshape(2,len(selected),2)
        good_link=np.isfinite(links).all(axis=1)&(links>0).all(axis=1)
        good_ends=np.isfinite(endpoints).all(axis=(0,2))&(endpoints>0).all(axis=(0,2))
        safe_links=np.where(good_link[:,None],links,1.)
        sums=np.bincount(owner,weights=np.log(safe_links[:,0])-np.log(safe_links[:,1]),minlength=len(selected))
        bad=np.bincount(owner,weights=~good_link,minlength=len(selected))
        safe_ends=np.where(good_ends[None,:,None],endpoints,1.)
        total=(sums+np.log(safe_ends[0,:,1])-np.log(safe_ends[0,:,0])+np.log(safe_ends[1,:,0])-np.log(safe_ends[1,:,1]))
        with np.errstate(over='ignore',invalid='ignore'):target=np.expm1(total)
        valid=(bad==0)&good_ends&np.isfinite(target);known=selected[valid]
        out.loc[known,'target_return']=target[valid]
        out.loc[known,'label_known_at']=p.target_end_at.iloc[known]+pd.Timedelta(minutes=1)
    out['label_observed']=np.isfinite(out.target_return)
    return out[KEYS+LABELS]
