"""Hourly quantile/mean forecasting, expanding window, selection/test split.
Origins: selection days 60,67 (forecast 7d each); pure test days 76,83.
Restorer is fit on days<60 only, before every origin. Targets: restored
series (estimate) vs observed; evaluation on uncensored hours (observed =
truth there) plus all hours vs restored pseudo-truth, labelled as such.

rolling_epoch_forecast() is the production path consumed by the backtest:
for each test day it refits (expanding window, train < origin day) a Poisson
mean model and a P90 quantile model on the restored series, predicts that
day and the next (MPC horizon spill-over), and aggregates hours to 4h
epochs. sigma_epoch comes from the P90-mean spread, aggregated by
root-sum-of-squares over the 4 hours of an epoch.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .features import build_features
from .restoration import wape, bias_pct, _fit
from .config import SELECT_END

Z90 = 1.2816  # standard-normal 90th percentile

def pinball(y,p,q):
    d=y-p; return float(np.mean(np.maximum(q*d,(q-1)*d)))

def _fit_q(X,y,mask,q,seed=0,max_iter=250):
    m=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=max_iter,
        learning_rate=0.06,categorical_features=[0,1,2,3],random_state=seed)
    idx=np.where(mask)[0]; m.fit(X[idx],np.maximum(y[idx],0)); return m

def _origin_eval(X,t,sof,y_obs,y_res,origin,max_iter,target):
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

def select_max_iter(data, restored, candidates=(150,300), origins=(60,67)):
    """Selection-window-only choice of max_iter (never reads test days)."""
    obs=data['observed'].astype(float); so=data['stockout']; S,D,H=obs.shape
    X,_=build_features(data,restored)
    t=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)
    sof=so.reshape(-1); y_obs=obs.reshape(-1); y_res=restored.reshape(-1).astype(float)
    sel={}
    for cfg in candidates:
        rs=[_origin_eval(X,t,sof,y_obs,y_res,o,cfg,'restored') for o in origins]
        sel[cfg]=float(np.mean([r['wape_uncensored'] for r in rs]))
    return min(sel,key=sel.get), sel

def run_forecast(data, restored):
    obs=data['observed'].astype(float); so=data['stockout']; S,D,H=obs.shape
    X,_=build_features(data,restored)
    t=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)
    sof=so.reshape(-1); y_obs=obs.reshape(-1); y_res=restored.reshape(-1).astype(float)
    best,sel=select_max_iter(data,restored)
    test_res=[_origin_eval(X,t,sof,y_obs,y_res,o,best,'restored') for o in (76,83)]
    test_obs=[_origin_eval(X,t,sof,y_obs,y_res,o,best,'observed') for o in (76,83)]
    def agg(rs): return {k:float(np.mean([r[k] for r in rs])) for k in rs[0]}
    # seasonal naive baseline on test origins (lag 7d restored)
    lag=np.zeros_like(restored); lag[:,7:]=restored[:,:-7]
    ev_days=np.concatenate([np.arange(76,83),np.arange(83,90)])
    m=np.zeros((S,D,H),bool); m[:,ev_days]=True; unc=m&~so
    naive=dict(wape_uncensored=wape(obs[unc],lag[unc].astype(float)))
    return dict(selection_wape_by_max_iter={str(k):v for k,v in sel.items()},
                chosen_max_iter=int(best), test_restored_target=agg(test_res),
                test_observed_target=agg(test_obs), seasonal_naive=naive)

def rolling_epoch_forecast(data, restored, first_day=SELECT_END, n_days=10,
                           max_iter=150):
    """Daily rolling refits for the backtest test window.

    For origin day d in [first_day, first_day+n_days): fit Poisson mean +
    P90 quantile on restored hours with day < d, predict days d and d+1.
    Returns dict with mu/sigma arrays of shape (S, (n_days+1)*4) in 4h
    epochs starting at first_day (the extra day covers the MPC horizon at
    the end of the test window), plus provenance metadata.
    """
    S,D,H=restored.shape
    X,_=build_features(data,restored)
    t=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)
    y=restored.reshape(-1).astype(float)
    mu_h=np.zeros((S,n_days+1,H)); sig_h=np.zeros((S,n_days+1,H))
    for j in range(n_days):
        origin=first_day+j
        train=t<origin
        mu_model=_fit(X,y,train,seed=11,max_iter=max_iter)
        p90_model=_fit_q(X,y,train,0.9,seed=12,max_iter=max_iter)
        for dd in (origin,origin+1):
            if dd-first_day>n_days: continue
            if j>0 and dd==origin:
                pass  # overwrite yesterday's spill-over with today's fresher fit
            rows=(t==dd)
            mu=np.maximum(mu_model.predict(X[rows]),0).reshape(S,H)
            p90=np.maximum(p90_model.predict(X[rows]),0).reshape(S,H)
            mu_h[:,dd-first_day]=mu
            sig_h[:,dd-first_day]=np.maximum(p90-mu,0)/Z90
    # aggregate 16 core hours -> 4 epochs of 4h; sigma by root-sum-of-squares
    mu_ep=mu_h.reshape(S,n_days+1,4,4).sum(3).reshape(S,(n_days+1)*4)
    sig_ep=np.sqrt((sig_h.reshape(S,n_days+1,4,4)**2).sum(3)).reshape(S,(n_days+1)*4)
    return dict(mu=mu_ep,sigma=sig_ep,first_day=int(first_day),n_days=int(n_days),
                max_iter=int(max_iter),
                method='daily rolling refit (train<origin): Poisson mean + P90 '
                       'quantile on restored series, hours aggregated to 4h epochs')
