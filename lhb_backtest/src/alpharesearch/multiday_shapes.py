"""Stage4 fixed five-day price bridge and train-only eight-shape dictionary.

No account logic, search, return-based clustering, or automatic fitting on load.
"""
import numpy as np
import pandas as pd

ARMS=("D1","R5","C5","O5","U5","Z5","T5")
WIDTHS=dict(D1=61,R5=191,C5=207,O5=231,U5=231,Z5=231,T5=255)
PATH_COLUMNS=[f"m5.price_{i:02d}" for i in range(1,80)]+[f"m5.logvolume_{i:02d}" for i in range(80)]
Q_COLUMNS=[f"shape.ordered_d{d}_k{k}" for d in range(5) for k in range(8)]


def clock_gate(observed_end,available_at,decision_at,market_known_at=None):
    from .contracts import timestamps
    def aware(v):
        return timestamps(pd.Series([v] if np.ndim(v)==0 else v).reset_index(drop=True)).to_numpy()
    decision=aware(decision_at)
    for values in [observed_end,available_at]+([] if market_known_at is None else [market_known_at]):
        if not np.asarray(aware(values)<=decision).all():
            raise ValueError("Future market observation/availability")
    # Acquisition/revision time stays separate snapshot provenance. This is not
    # a supplier-vintage certification or a rewrite of actual known_at.


def reference_bridge(close,daily_close,pre_close):
    c=np.asarray(close,dtype=np.float64);C=np.asarray(daily_close,dtype=np.float64);P=np.asarray(pre_close,dtype=np.float64)
    if c.ndim!=3 or c.shape[1:]!=(5,16) or C.shape!=c.shape[:2] or P.shape!=C.shape:
        raise ValueError("Exactly five ordered market days and sixteen closes required")
    if any(not np.isfinite(a).all() or (a<=0).any() for a in [c,C,P]):
        raise ValueError("Missing/nonpositive close or daily reference")
    # The published quote comparator uses absolute 1e-8, not a new tolerance.
    if not (np.abs(c[:,:,-1]-C)<=1e-8).all():raise ValueError("Minute last close differs from daily close")
    ratios=P[:,1:]/C[:,:-1];scale=np.ones(C.shape,dtype=np.float64)
    for day in range(3,-1,-1):scale[:,day]=scale[:,day+1]*ratios[:,day]
    adjusted=c*scale[:,:,None]
    if not np.isfinite(adjusted).all() or (adjusted<=0).any():raise ValueError("Nonfinite reference bridge")
    return adjusted,scale,ratios


def raw_five_day(close,volume,daily_close,pre_close):
    v=np.asarray(volume,dtype=np.float64)
    if v.shape!=np.asarray(close).shape or not np.isfinite(v).all() or (v<0).any():raise ValueError("Finite nonnegative actual-share volumes required")
    adjusted,scale,ratios=reference_bridge(close,daily_close,pre_close)
    log=np.log(adjusted.reshape(len(adjusted),80));path=log[:,1:]-log[:,:1]
    return np.c_[path,np.log1p(v.reshape(len(v),80))],scale,ratios


def day_channels(close,volume):
    c=np.asarray(close,dtype=np.float64);v=np.asarray(volume,dtype=np.float64)
    if c.ndim!=2 or c.shape[1]!=16 or v.shape!=c.shape or not np.isfinite(c).all() or (c<=0).any() or not np.isfinite(v).all() or (v<0).any():
        raise ValueError("Complete sixteen-slot positive price/raw-share day required")
    return np.c_[np.log(c),np.log1p(v)]


def scale_floors(channels):
    x=np.asarray(channels,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=32 or not len(x) or not np.isfinite(x).all():raise ValueError("Finite training-only daily32 bank required")
    channel=x.reshape(len(x),2,16);std=channel.std(axis=2,ddof=0);std[np.ptp(channel,axis=2)==0]=0;floors=[]
    for k in range(2):
        positive=std[:,k][std[:,k]>0]
        if not len(positive):raise ValueError("No positive training channel scale")
        floors.append(max(1e-8,float(np.quantile(positive,.1))))
    return floors


def normalize_days(channels,floors):
    x=np.asarray(channels,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=32 or not np.isfinite(x).all() or len(floors)!=2 or not np.isfinite(floors).all() or min(floors)<1e-8:
        raise ValueError("Frozen positive two-channel floors and daily32 required")
    x=x.reshape(len(x),2,16);centered=x-x.mean(axis=2,keepdims=True);std=x.std(axis=2,ddof=0,keepdims=True);constant=np.ptp(x,axis=2)==0;centered[constant]=0;std[constant]=0
    return (centered/np.maximum(std,np.asarray(floors)[None,:,None])).reshape(len(x),32)


def distances(x,centers):
    x=np.asarray(x,dtype=np.float64);c=np.asarray(centers,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=32 or c.shape!=(8,32) or not np.isfinite(x).all() or not np.isfinite(c).all():raise ValueError("Exact32 coordinates and8 finite centers required")
    return np.square(x[:,None,:]-c[None,:,:]).sum(axis=2)/32.


def similarities(x,centers,temperature):
    if not np.isfinite(temperature) or temperature<1e-12:raise ValueError("Frozen positive training temperature required")
    logits=-distances(x,centers)/temperature;logits-=logits.max(axis=1,keepdims=True);value=np.exp(logits);return value/value.sum(axis=1,keepdims=True)


def fit_dictionary(channels,keys,progress=lambda event:None):
    from sklearn.cluster import KMeans
    if not isinstance(keys,pd.DataFrame) or not {"trade_date","stock_code"}<=set(keys):raise ValueError("Typed training day keys required")
    channels=np.asarray(channels,dtype=np.float64);keys=keys.reset_index(drop=True)
    if len(channels)!=len(keys) or len(keys)>100000 or keys.duplicated(["trade_date","stock_code"]).any():raise ValueError("Deduplicated at most100000 training stock-days required")
    floors=scale_floors(channels);x=normalize_days(channels,floors)
    if len(np.unique(x,axis=0))<8:raise ValueError("Eight distinct learning shapes required; K unchanged")
    counts=keys.groupby("trade_date").stock_code.transform("size").to_numpy(dtype=float);weights=1./(keys.trade_date.nunique()*counts)
    model=KMeans(n_clusters=8,init="k-means++",n_init=1,max_iter=100,tol=1e-4,random_state=11,algorithm="lloyd")
    progress(dict(event="fit_started",fit_attempts=1));model.fit(x,sample_weight=weights);progress(dict(event="fit_completed",fit_attempts=1,iterations=int(model.n_iter_)))
    centers=model.cluster_centers_
    if len(np.unique(centers,axis=0))!=8:raise ValueError("Learning did not produce8 distinct centers")
    d=distances(x,centers);nearest=d.min(axis=1);positive=nearest[nearest>0]
    if not len(positive):raise ValueError("No positive training nearest distance for temperature")
    temperature=max(1e-12,float(np.median(positive)))
    random_indices=np.random.default_rng(11).choice(len(x),size=8,replace=False);labels=d.argmin(axis=1);nearest_indices=d.argmin(axis=0)
    state=dict(schema="eight-shape-dictionary-v1",seed=11,n_clusters=8,n_init=1,max_iter=100,tol=1e-4,algorithm="lloyd",init="k-means++",training_rows=len(x),training_dates=int(keys.trade_date.nunique()),training_codes=int(keys.stock_code.nunique()),sample_weight_sum=float(weights.sum()),sample_weighting="equal date; unit total",floors=floors,temperature=temperature,centers=centers.tolist(),random_centers=x[random_indices].tolist(),random_indices=random_indices.tolist(),n_iter=int(model.n_iter_),inertia=float(model.inertia_),fit_attempts=1,additional_fit_on_load=False,learned_center_parameters=256)
    prototypes=[]
    for k in range(8):
        selected=labels==k;mass=float(weights[selected].sum());date_share=pd.Series(selected.astype(float)).groupby(keys.trade_date).mean()
        prototypes.append(dict(center_id=k,legend="训练形状"+str(k),nearest_training_key=keys.iloc[int(nearest_indices[k])].to_dict(),nearest_distance=float(d[nearest_indices[k],k]),weighted_occupancy=mass,weighted_dispersion=float(np.average(d[selected,k],weights=weights[selected])) if selected.any() else None,across_date_occupancy_std=float(date_share.std(ddof=0)),prototype=centers[k].tolist()))
    return state,prototypes


def verify_dictionary(state,channels,keys):
    if state["schema"]!="eight-shape-dictionary-v1" or state["additional_fit_on_load"] is not False or state["fit_attempts"]!=1 or not 1<=state["n_iter"]<=100:raise ValueError("Typed single-fit dictionary checkpoint required")
    expected=dict(seed=11,n_clusters=8,n_init=1,max_iter=100,tol=1e-4,algorithm="lloyd",init="k-means++")
    if any(state.get(k)!=v for k,v in expected.items()):raise ValueError("Dictionary fixed hyperparameters differ")
    floors=scale_floors(channels);np.testing.assert_array_equal(floors,state["floors"]);x=normalize_days(channels,floors);centers=np.asarray(state["centers"])
    if len(np.unique(centers,axis=0))!=8:raise ValueError("Collapsed learned centers")
    d=distances(x,centers);nearest=d.min(axis=1);positive=nearest[nearest>0];assert len(positive)
    np.testing.assert_allclose(max(1e-12,float(np.median(positive))),state["temperature"],rtol=1e-12,atol=0)
    random_indices=np.random.default_rng(11).choice(len(x),size=8,replace=False);np.testing.assert_array_equal(random_indices,state["random_indices"]);np.testing.assert_array_equal(x[random_indices],state["random_centers"])
    counts=keys.groupby("trade_date").stock_code.transform("size").to_numpy(dtype=float);weights=1./(keys.trade_date.nunique()*counts)
    np.testing.assert_allclose(float(np.sum(weights*nearest*32)),state["inertia"],rtol=1e-8,atol=1e-10)
    return dict(verified=True,additional_fits=0,training_rows=len(x),training_dates=int(keys.trade_date.nunique()),training_codes=int(keys.stock_code.nunique()))


def canonical_first_four(q):
    q=np.asarray(q,dtype=np.float64)
    if q.ndim!=3 or q.shape[1:]!=(5,8) or not np.isfinite(q).all():raise ValueError("Five8-dimensional daily similarities required")
    first=q[:,:4,:];winner=first.argmax(axis=2);index=np.broadcast_to(np.arange(4),(len(q),4));order=np.lexsort(tuple([index]+[first[:,:,j] for j in range(7,-1,-1)]+[winner]),axis=1)
    return np.concatenate([np.take_along_axis(first,order[:,:,None],axis=1),q[:,4:,:]],axis=1)


def feature_extra(arm,path,q=None,z=None):
    path=np.asarray(path,dtype=np.float64)
    if arm not in ARMS or path.ndim!=2 or path.shape[1]!=159:raise ValueError("Fixed stage4 arm and159 path coordinates required")
    if arm=="R5":return path,PATH_COLUMNS
    if q is None or np.asarray(q).shape!=(len(path),5,8):raise ValueError("Five learned soft-shape vectors required")
    q=np.asarray(q,dtype=np.float64)
    if arm=="C5":return np.c_[path,q[:,:4,:].mean(axis=1),q[:,4,:]],PATH_COLUMNS+[f"shape.mean4_{k}" for k in range(8)]+[f"shape.last_{k}" for k in range(8)]
    if arm=="O5":return np.c_[path,q.reshape(len(q),40)],PATH_COLUMNS+Q_COLUMNS
    if arm=="U5":return np.c_[path,canonical_first_four(q).reshape(len(q),40)],PATH_COLUMNS+[f"shape.unordered_d{d}_k{k}" for d in range(5) for k in range(8)]
    if arm=="Z5":
        if z is None or np.asarray(z).shape!=q.shape:raise ValueError("Same-bank random8 daily similarities required")
        return np.c_[path,np.asarray(z).reshape(len(q),40)],PATH_COLUMNS+[f"shape.random_d{d}_k{k}" for d in range(5) for k in range(8)]
    if arm=="T5":return np.c_[path,np.einsum("ndi,ndj->nij",q[:,:4,:],q[:,1:,:]).reshape(len(q),64)/4],PATH_COLUMNS+[f"shape.adjacent_{i}_{j}" for i in range(8) for j in range(8)]
    raise ValueError("D1 is original61 and has no new coordinates")
