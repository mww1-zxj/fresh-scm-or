"""Hourly P50/P90 forecasting, expanding window, selection/test separation.
Origins: selection days 60,67 (forecast 7d each); pure test days 76,83.
Restorer is fit on days<60 only, before every origin. Targets: restored
series (estimate) vs observed; evaluation on uncensored hours (observed =
truth there) plus all hours vs restored pseudo-truth, labelled as such."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .features import build_features
from .restoration import wape, bias_pct

def pinball(y,p,q):
    d=y-p; return float(np.mean(np.maximum(q*d,(q-1)*d)))

def _fit_q(X,y,mask,q,seed=0,max_iter=250):
    m=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=max_iter,
        learning_rate=0.06,categorical_features=[0,1,2,3],random_state=seed)
    idx=np.where(mask)[0]; m.fit(X[idx],np.maximum(y[idx],0)); return m

def run_forecast(data, restored):
    obs=data['observed'].astype(float); so=data['stockout']; S,D,H=obs.shape
    X,_=build_features(data,restored)
    t=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)
    sof=so.reshape(-1); y_obs=obs.reshape(-1); y_res=restored.reshape(-1).astype(float)
    def origin_eval(origin, max_iter, target):
        train=t<origin; ev=(t>=origin)&(t<origin+7)
        y=y_res if target=='restored' else y_obs
        p50=np.maximum(_fit_q(X,y,train,0.5,1,max_iter).predict(X),0)
        p90=np.maximum(_fit_q(X,y,train,0.9,2,max_iter).predict(X),0)
        unc=ev&~sof
        return dict(wape_uncensored=wape(y_obs[unc],p50[unc]),
            bias_uncensored_pct=bias_pct(y_obs[unc],p50[unc]),
            pinball50_uncensored=pinball(y_obs[unc],p50[unc],0.5),
            pinball90_uncensored=pinball(y_obs[unc],p90[unc],0.9),
            coverage90_uncensored=float((y_obs[unc]<=p90[unc]).mean()),
            wape_vs_restored_all=wape(y_res[ev],p50[ev]),
            censored_bias_vs_restored_pct=bias_pct(y_res[ev&sof],p50[ev&sof]))
    sel={}
    for cfg in (150,300):
        rs=[origin_eval(o,cfg,'restored') for o in (60,67)]
        sel[cfg]=float(np.mean([r['wape_uncensored'] for r in rs]))
    best=min(sel,key=sel.get)
    test_res=[origin_eval(o,best,'restored') for o in (76,83)]
    test_obs=[origin_eval(o,best,'observed') for o in (76,83)]
    def agg(rs): return {k:float(np.mean([r[k] for r in rs])) for k in rs[0]}
    # seasonal naive baseline on test origins (lag 7d restored)
    lag=np.zeros_like(restored); lag[:,7:]=restored[:,:-7]
    ev_days=np.concatenate([np.arange(76,83),np.arange(83,90)])
    m=np.zeros((S,D,H),bool); m[:,ev_days]=True; unc=m&~so
    naive=dict(wape_uncensored=wape(obs[unc],lag[unc].astype(float)))
    return dict(selection_wape_by_max_iter={str(k):v for k,v in sel.items()},
                chosen_max_iter=int(best), test_restored_target=agg(test_res),
                test_observed_target=agg(test_obs), seasonal_naive=naive)
