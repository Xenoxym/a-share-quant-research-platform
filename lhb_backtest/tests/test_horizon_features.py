import numpy as np
import pytest
from src.alpharesearch.horizon_features import traditional_scores,learned_coordinates


def test_flat_zero_is_legal_but_missing_and_negative_volume_are_not():
    x=np.zeros((3,80));v=np.zeros_like(x);x[1,3]=np.nan;v[2,4]=-1
    out,valid=traditional_scores(x,v)
    assert valid.tolist()==[True,False,False]
    np.testing.assert_array_equal(out[0],0);assert np.isnan(out[1:]).all()


def test_ramp_breakout_and_volume_confirmation_have_hand_values():
    x=np.arange(80)[None,:]/100;v=np.full_like(x,100.);v[:,64:]=200.
    a,ok=traditional_scores(x,v);assert ok.all()
    assert a[0,0]==pytest.approx(.16/.79)
    assert a[0,6]==pytest.approx(np.log(3201/1601))
    assert a[0,1]==a[0,2]==a[0,3]==a[0,7]==0


def test_failed_breakout_and_confirmed_double_bottom():
    x=np.linspace(-1,0,80)[None,:];x[0,:64]=np.linspace(-1,0,64);x[0,64:]=-.1;x[0,65]=.2
    a,_=traditional_scores(x,np.ones_like(x));assert a[0,2]==pytest.approx(.2*.1/1.2**2);assert a[0,0]==0
    x=np.zeros((1,80));x[:,:24]=-1;x[:,40:64]=-1;x[:,-1]=.5
    a,_=traditional_scores(x,np.ones_like(x));assert a[0,4]==pytest.approx(2/9)
    x[:,-1]=0;a,_=traditional_scores(x,np.ones_like(x));assert a[0,4]==0 # cannot confirm at either earlier trough


def test_mirror_and_nonflat_translation_scale():
    rng=np.random.default_rng(11);x=rng.normal(size=(20,80)).cumsum(axis=1);v=rng.integers(0,1000,size=x.shape)
    a,_=traditional_scores(x,v);b,_=traditional_scores(-x,v);c,_=traditional_scores(x*7+100,v)
    np.testing.assert_allclose(a,b[:,[1,0,3,2,5,4,7,6]],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(a,c,rtol=1e-12,atol=1e-12)


def test_learned_and_random_use_same_fixed_104_geometry():
    q=np.eye(8)[[0,1,2,3,4]][None,:,:]
    a,names=learned_coordinates(q);z,znames=learned_coordinates(q,random_reference=True)
    assert len(names)==104 and names!=znames
    np.testing.assert_array_equal(a,z);np.testing.assert_array_equal(a[:,:40],q.reshape(1,40))
    expected=np.zeros((8,8));expected[0,1]=expected[1,2]=expected[2,3]=expected[3,4]=.25
    np.testing.assert_array_equal(a[:,40:],expected.reshape(1,64))


def test_wrong_window_is_not_silently_truncated():
    with pytest.raises(ValueError,match='Exactly80'):traditional_scores(np.zeros((1,81)),np.ones((1,81)))
