"""Eight fixed, close/volume-only continuous pattern scores; no fitting."""
import numpy as np

TRADITIONAL_NAMES=['traditional.close_break_up','traditional.close_break_down','traditional.failed_break_up','traditional.failed_break_down','traditional.double_bottom','traditional.double_top','traditional.volume_up','traditional.volume_down']


def traditional_scores(log_close,volume):
    x=np.asarray(log_close,dtype=np.float64);v=np.asarray(volume,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=80 or v.shape!=x.shape:raise ValueError('Exactly80 completed close/volume slots required')
    valid=np.isfinite(x).all(axis=1)&np.isfinite(v).all(axis=1)&(v>=0).all(axis=1)
    result=np.full((len(x),8),np.nan);a=x[valid];w=v[valid]
    if not len(a):return result,valid
    positive=lambda z:np.maximum(z,0.)
    s=np.maximum(np.ptp(a,axis=1),1e-6);high=a[:,:64].max(axis=1);low=a[:,:64].min(axis=1);last=a[:,-1]
    def bottom(y):
        b1=y[:,:24].min(axis=1);peak=y[:,24:40].max(axis=1);b2=y[:,40:64].min(axis=1)
        return np.exp(-np.abs(b1-b2)/(.1*s))*np.minimum(positive(peak-b1),positive(peak-b2))/s*positive(y[:,-1]-peak)/s
    r=last-a[:,0];efficiency=np.abs(r)/np.maximum(np.abs(np.diff(a,axis=1)).sum(axis=1),1e-6)
    expansion=positive(np.log((w[:,64:].sum(axis=1)+1)/(w[:,:64].sum(axis=1)/4+1)))
    result[valid]=np.column_stack([positive(last-high)/s,positive(low-last)/s,
        positive(a[:,64:].max(axis=1)-high)*positive(high-last)/s**2,
        positive(low-a[:,64:].min(axis=1))*positive(last-low)/s**2,bottom(a),bottom(-a),positive(r)*efficiency*expansion/s,positive(-r)*efficiency*expansion/s])
    return result,valid


def learned_coordinates(q,*,random_reference=False):
    from .adjacency_features import pair_features
    q=np.asarray(q,dtype=float);adjacent=pair_features('A',q)
    prefix='random' if random_reference else 'ordered'
    names=[f'shape.{prefix}_d{d}_k{k}' for d in range(5) for k in range(8)]
    names += [f'shape.{"random_adjacent" if random_reference else "adjacent"}_{i}_{j}' for i in range(8) for j in range(8)]
    return np.column_stack([q.reshape(-1,40),adjacent]),names
