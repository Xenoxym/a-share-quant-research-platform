"""Independent arithmetic and ordering counterexamples for the fixed stage4 design."""
import numpy as np
import pandas as pd
import pytest
from src.alpharesearch.multiday_shapes import reference_bridge,raw_five_day,clock_gate,day_channels,scale_floors,normalize_days,fit_dictionary,verify_dictionary,similarities,canonical_first_four,feature_extra,WIDTHS


@pytest.mark.parametrize("C,P,expected",[
    ([10,11,12,13,14],[10,10,11,12,13],np.log(1.4)),
    ([10,5,5,5,5],[10,5,5,5,5],0.),
    ([10,9,9,9,9],[10,9,9,9,9],0.),
    ([10,11,11,11,11],[10,10,11,11,11],np.log(1.1)),
    ([10,10,10,10,10],[10,9,10,10,10],np.log(10/9)),
])
def test_reference_bridge_hand_cases_and_raw_share_volume(C,P,expected):
    C=np.array([C],float);P=np.array([P],float);close=np.repeat(C[:,:,None],16,axis=2);volume=np.arange(80).reshape(1,5,16)
    path,scale,ratios=raw_five_day(close,volume,C,P)
    assert path.shape==(1,159) and path[0,78]==pytest.approx(expected)
    np.testing.assert_array_equal(path[:,79:],np.log1p(volume.reshape(1,80)))
    assert scale[0,-1]==1


def test_reference_clock_missing_mismatch_and_future_factor():
    c=np.ones((1,5,16))*10;C=np.ones((1,5))*10;P=C.copy()
    for bad in [P*0,P*np.nan]:
        with pytest.raises(ValueError):reference_bridge(c,C,bad)
    with pytest.raises(ValueError,match="differs"):reference_bridge(c,C+1,P)
    with pytest.raises(ValueError):reference_bridge(np.ones((1,6,16)),np.ones((1,6)),np.ones((1,6)))
    clock_gate('2025-01-02T15:00:00+08:00','2025-01-02T15:00:00+08:00','2025-01-02T15:01:00+08:00')
    for known in ['2025-01-03T15:00:00+08:00',None,'2025-01-02 15:00:00']:
        with pytest.raises(ValueError):clock_gate('2025-01-02T15:00:00+08:00',known,'2025-01-02T15:01:00+08:00')
    with pytest.raises(ValueError):clock_gate('2025-01-02T15:00:00+08:00','2025-01-02T15:00:00+08:00','2025-01-02T15:01:00+08:00',market_known_at='2025-01-03T15:00:00+08:00')


def test_normalized_daily_shape_ignores_price_scale_but_keeps_channel_floor():
    c=np.exp(np.random.default_rng(3).normal(size=(20,16)));v=np.arange(1,321).reshape(20,16)
    raw=day_channels(c,v);floors=scale_floors(raw)
    np.testing.assert_allclose(normalize_days(raw,floors),normalize_days(day_channels(c*3,v),floors),atol=1e-12)
    with pytest.raises(ValueError):scale_floors(np.ones((8,32))*np.log(10))
    assert np.isfinite(normalize_days(np.ones((2,32)),floors)).all()


def test_u5_same_first_four_set_and_same_last_day_but_raw_order_retained():
    rng=np.random.default_rng(7);q=rng.dirichlet(np.ones(8),size=(3,5));path=rng.normal(size=(3,159));a=canonical_first_four(q)
    perm=q[:,[2,0,3,1,4]];b=canonical_first_four(perm);np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a[:,4,:],q[:,4,:])
    out,names=feature_extra('U5',path,q);np.testing.assert_array_equal(out[:,:159],path);assert len(names)+32==WIDTHS['U5']
    changed=q.copy();changed[:,4]=changed[:,0];assert not np.array_equal(canonical_first_four(changed),a)


def test_t5_four_hand_transitions_are_not_row_normalized():
    q=np.zeros((1,5,8));q[0,np.arange(5),[0,1,1,2,0]]=1
    out,names=feature_extra('T5',np.zeros((1,159)),q);expected=np.zeros((8,8));expected[0,1]=expected[1,1]=expected[1,2]=expected[2,0]=.25
    np.testing.assert_array_equal(out[0,159:].reshape(8,8),expected);assert len(names)+32==255


def test_train_only_dictionary_and_zero_fit_typed_verification():
    rng=np.random.default_rng(19);raw=rng.normal(size=(160,32));keys=pd.DataFrame(dict(trade_date=np.repeat(pd.date_range('2025-01-01',periods=16).strftime('%Y-%m-%d'),10),stock_code=np.tile([str(x) for x in range(10)],16)))
    events=[];state,prototypes=fit_dictionary(raw,keys,events.append);assert [x['event'] for x in events]==['fit_started','fit_completed'] and len(prototypes)==8
    assert verify_dictionary(state,raw,keys)['additional_fits']==0
    normalized=normalize_days(raw,state['floors']);q=similarities(normalized,state['centers'],state['temperature']);np.testing.assert_allclose(q.sum(axis=1),1);assert np.isfinite(q).all()
    with pytest.raises(ValueError):fit_dictionary(raw,np.concatenate([keys.to_numpy()]))
    wrong=dict(state,random_centers=np.zeros((8,32)).tolist())
    with pytest.raises(AssertionError):verify_dictionary(wrong,raw,keys)
