"""Fixed stage5 products of the same five observed soft-shape vectors."""
import numpy as np

EDGES_A=((0,1),(1,2),(2,3),(3,4))
EDGES_N=((0,2),(1,3),(2,4),(3,1))


def pair_features(arm,q,z=None):
    q=np.asarray(q,dtype=np.float64)
    if q.ndim!=3 or q.shape[1:]!=(5,8) or not np.isfinite(q).all() or (q<0).any():
        raise ValueError('Complete five-by-eight nonnegative shape vectors required')
    if not np.allclose(q.sum(axis=2),1,rtol=1e-12,atol=1e-12):
        raise ValueError('Original soft-shape simplex required; do not normalize silently')
    if arm=='M':
        result=q[:,:4].mean(axis=1)[:,:,None]*q[:,1:].mean(axis=1)[:,None,:]
    else:
        if arm=='Z':
            if z is None:raise ValueError('Frozen same-fold random reference coordinates required')
            z=np.asarray(z,dtype=np.float64)
            if z.shape!=q.shape or not np.isfinite(z).all() or (z<0).any() or not np.allclose(z.sum(axis=2),1,rtol=1e-12,atol=1e-12):
                raise ValueError('Complete frozen random-reference simplex required')
            q=z
        if arm not in {'A','N','Z'}:raise ValueError('Only frozen A/N/M/Z definitions supported')
        edges=EDGES_N if arm=='N' else EDGES_A
        result=sum(q[:,a,:,None]*q[:,b,None,:] for a,b in edges)/4
    return result.reshape(len(q),64)


def feature_names(arm):
    if arm not in {'A','N','M','Z'}:raise ValueError('Fixed arm required')
    return [f'shape.adjacent_{i}_{j}' if arm=='A' else f'pair.{arm.lower()}_{i}_{j}' for i in range(8) for j in range(8)]
