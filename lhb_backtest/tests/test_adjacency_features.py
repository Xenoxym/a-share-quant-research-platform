import numpy as np
import pytest
from src.alpharesearch.adjacency_features import pair_features,feature_names


def test_fixed_products_have_equal_marginals_and_reversal_is_transpose():
    q=np.random.default_rng(17).dirichlet(np.ones(8),size=(9,5))
    values={a:pair_features(a,q).reshape(-1,8,8) for a in ['A','N','M']}
    for x in values.values():
        np.testing.assert_allclose(x.sum(axis=2),q[:,:4].mean(axis=1),rtol=1e-12,atol=1e-15)
        np.testing.assert_allclose(x.sum(axis=1),q[:,1:].mean(axis=1),rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(pair_features('A',q[:,::-1]).reshape(-1,8,8),values['A'].transpose(0,2,1),rtol=1e-12,atol=1e-15)


@pytest.mark.parametrize('days,nonzero',[( [0,1],{'A','M'}),([0,2],{'N','M'}),([0,3],{'M'})])
def test_mixed_difference_distinguishes_pair_graphs(days,nonzero):
    values={a:[] for a in ['A','N','M']}
    for s,t in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        q=np.full((1,5,8),1/8);q[0,days[0],:2]+=s*np.array([1,-1])/32;q[0,days[1],2:4]+=t*np.array([1,-1])/32
        for a in values:values[a].append(pair_features(a,q))
    for a,(pp,pm,mp,mm) in values.items():
        assert (np.max(np.abs(pp-pm-mp+mm))>1e-12)==(a in nonzero)


def test_random_reference_and_input_order_are_explicit_no_hidden_renormalization():
    q=np.random.default_rng(11).dirichlet(np.ones(8),size=(3,5));z=np.random.default_rng(12).dirichlet(np.ones(8),size=(3,5))
    np.testing.assert_array_equal(pair_features('Z',q,z),pair_features('A',z))
    assert feature_names('A')[0]=='shape.adjacent_0_0' and len(feature_names('N'))==64
    with pytest.raises(ValueError,match='do not normalize'):pair_features('N',q*2)
    with pytest.raises(ValueError,match='Frozen same-fold'):pair_features('Z',q)
