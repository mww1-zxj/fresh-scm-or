"""Censored-demand restoration on real FreshRetailNet-50K core window.
Ladder: naive / discard-censored / hour-share profile / Tobit-EM (NB) /
IPW censored-aware / oracle (masking only, trained on unmasked truth).
Real latent demand is unknown, so real-data evaluation is indirect
(restored uplift, bias proxies); ground-truth evaluation is the masking
experiment on zero-stockout days with artificial afternoon censoring.
Selection bias note: zero-stockout days skew to lower demand / higher stock.
"""
import numpy as np
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from .features import build_features
from .config import TRAIN_DAYS

def nb_cond_expectation(mu, c, k):
    mu=np.maximum(np.asarray(mu,float),1e-6); c=np.asarray(c,float)
    p=k/(k+mu); out=mu.copy(); m=c>=1
    if np.any(m):
        out[m]=mu[m]*nbinom.sf(c[m]-2,k+1,p[m])/np.maximum(nbinom.sf(c[m]-1,k,p[m]),1e-12)
    # c<1: zero stock all hour, sales=0 regardless of demand -> no lower
    # bound beyond Y>=0, so conditional expectation is the unconditional mu.
    # (E[Y|Y>=1] would badly overstate low-rate hours; masking exposed this.)
    return np.maximum(out,c)

def wape(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);return float(np.abs(y-p).sum()/max(np.abs(y).sum(),1e-9))
def bias_pct(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);return float((p-y).sum()/max(y.sum(),1e-9)*100)

def _fit(X,y,mask,seed=0,weights=None,**kw):
    m=HistGradientBoostingRegressor(loss='poisson',max_iter=kw.get('max_iter',250),
        learning_rate=kw.get('learning_rate',0.06),categorical_features=[0,1,2,3],
        random_state=seed)
    idx=np.where(mask)[0]
    m.fit(X[idx],np.maximum(y[idx],0),sample_weight=None if weights is None else weights[idx])
    return m

def hour_profile(obs, so, train_days=TRAIN_DAYS):
    """Share of core-day sales by hour from uncensored train hours."""
    o=obs[:,:train_days].copy(); o[so[:,:train_days]]=np.nan
    prof=np.nanmean(o,axis=(0,1)); prof=np.maximum(prof,1e-4)
    return prof/prof.sum()

def hourshare_restore_day(day_obs, day_so, prof):
    """Estimate latent day total/hourly: scale pre-stockout sales by profile."""
    out=day_obs.copy().astype(float)
    if not day_so.any(): return out
    first=int(np.argmax(day_so))
    share_before=prof[:first].sum()
    if share_before<0.15:  # stockout from opening: profile cannot identify
        return np.maximum(out, prof*max(day_obs.sum(),1)/max(prof[~day_so].sum(),0.05))
    total=day_obs[:first].sum()/share_before
    est=prof*total
    out=np.where(day_so,np.maximum(est,day_obs),day_obs)
    return out

class Restorer:
    """Fit on days < train_days only (time isolation)."""
    def __init__(self, k=3.0): self.k=k
    def fit(self, data, train_days=TRAIN_DAYS):
        obs=data['observed'].astype(float); so=data['stockout']
        S,D,H=obs.shape
        X,_=build_features(data,obs)
        y=obs.reshape(-1); sof=so.reshape(-1)
        t=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)
        train=t<train_days
        self.prof=hour_profile(obs,so,train_days)
        self.m_disc=_fit(X,y,train&~sof,0)
        mu=np.maximum(self.m_disc.predict(X),0.01)
        y_imp=y.copy(); self.m_em=self.m_disc
        for it in range(3):
            cens=train&sof
            y_imp[cens]=nb_cond_expectation(mu[cens],y[cens],self.k)
            self.m_em=_fit(X,y_imp,train,it+1)
            mu=np.maximum(self.m_em.predict(X),0.01)
        # IPW censored-aware: propensity of stockout, weight uncensored rows
        clf=HistGradientBoostingClassifier(max_iter=150,random_state=3)
        idx=np.where(train)[0]; clf.fit(X[idx],sof[idx].astype(int))
        prop=np.clip(clf.predict_proba(X)[:,1],0.02,0.95)
        w=np.where(sof,0,1.0/(1-prop)); w=np.clip(w,0,10)
        self.m_ipw=_fit(X,y,train&~sof,4,weights=w)
        self._X=X; self._mu_em=mu
        self._mu_disc=np.maximum(self.m_disc.predict(X),0.01)
        self._mu_ipw=np.maximum(self.m_ipw.predict(X),0.01)
        return self
    def restore(self, data, method='tobit_em_nb'):
        obs=data['observed'].astype(float); so=data['stockout']; S,D,H=obs.shape
        y=obs.reshape(-1); sof=so.reshape(-1)
        if method=='naive': r=y
        elif method=='hourshare':
            r=np.stack([hourshare_restore_day(obs[i,d],so[i,d],self.prof)
                        for i in range(S) for d in range(D)]).reshape(-1)
        else:
            mu={'discard':self._mu_disc,'tobit_em_nb':self._mu_em,'ipw':self._mu_ipw}[method]
            r=np.where(sof,nb_cond_expectation(mu,y,self.k),y)
        return r.reshape(S,D,H).astype(np.float32)

def masking_experiment(data, restorer, cut_hour_idx=8, seed=0):
    """Zero-stockout days in eval period: censor from core hour idx 8 (14:00).
    Truth = real sales. Methods use pre-period fits only; oracle refits on
    unmasked eval truth (upper bound, labelled as such)."""
    obs=data['observed'].astype(float); so=data['stockout']; S,D,H=obs.shape
    eval_days=np.arange(TRAIN_DAYS,D)
    zero_days=[(i,d) for i in range(S) for d in eval_days if not so[i,d].any()]
    rng=np.random.default_rng(seed)
    if len(zero_days)>4000:
        zero_days=[zero_days[j] for j in rng.choice(len(zero_days),4000,replace=False)]
    truth=[]; masked=[]; mso=[]
    for i,d in zero_days:
        truth.append(obs[i,d]); m=obs[i,d].copy(); m[cut_hour_idx:]=0; masked.append(m)
        s=np.zeros(H,bool); s[cut_hour_idx:]=True; mso.append(s)
    truth=np.array(truth); masked=np.array(masked); mso=np.array(mso)
    # mu predictions for these rows from restorer models
    X=restorer._X.reshape(S,D,H,-1)
    mus={'discard':restorer._mu_disc.reshape(S,D,H),'tobit_em_nb':restorer._mu_em.reshape(S,D,H),
         'ipw':restorer._mu_ipw.reshape(S,D,H)}
    mu_sel={k:np.array([v[i,d] for i,d in zero_days]) for k,v in mus.items()}
    # oracle: fit on train + unmasked eval truth rows (upper bound only)
    y=obs.reshape(-1); sof=so.reshape(-1)
    t=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)
    oracle_mask=(t<TRAIN_DAYS)&~sof
    # add zero-stockout eval rows as truth
    flat_idx=np.array([ (i*D+d)*H+h for i,d in zero_days for h in range(H)])
    oracle_mask[flat_idx]=True
    m_or=_fit(restorer._X,y,oracle_mask,9)
    mu_or=np.maximum(m_or.predict(restorer._X),0.01).reshape(S,D,H)
    mu_sel['oracle']=np.array([mu_or[i,d] for i,d in zero_days])
    prof=restorer.prof
    preds={'naive_masked':masked,
           'hourshare':np.stack([hourshare_restore_day(masked[j],mso[j],prof) for j in range(len(masked))])}
    for name,mu in mu_sel.items():
        preds[name]=np.where(mso,nb_cond_expectation(mu,masked,restorer.k),masked)
    out={}
    aft=slice(cut_hour_idx,None)
    for name,p in preds.items():
        out[name]=dict(afternoon_wape=wape(truth[:,aft],p[:,aft]),
                       afternoon_bias_pct=bias_pct(truth[:,aft],p[:,aft]),
                       day_total_bias_pct=bias_pct(truth.sum(1),p.sum(1)))
    out['_meta']=dict(n_zero_stockout_days=int(len(zero_days)),cut_core_hour_idx=cut_hour_idx,
                      note='zero-stockout days are a selected subset (lower demand/higher stock); oracle is an upper bound')
    return out

def masking_patterns(data, restorer, seed=0):
    """Multiple censoring patterns + stratification (selection-bias control).
    Patterns: afternoon cut idx8, morning-peak cut idx2, random start.
    Stratified afternoon results by weekend and sales tercile."""
    obs=data['observed'].astype(float); so=data['stockout']; S,D,H=obs.shape
    zero=[(i,d) for i in range(S) for d in range(TRAIN_DAYS,D) if not so[i,d].any()]
    rng=np.random.default_rng(seed)
    mus={'discard':restorer._mu_disc.reshape(S,D,H),'tobit_em_nb':restorer._mu_em.reshape(S,D,H),
         'ipw':restorer._mu_ipw.reshape(S,D,H)}
    def evaluate(cuts):
        truth=np.array([obs[i,d] for i,d in zero])
        masked=truth.copy(); mso=np.zeros_like(truth,bool)
        for j,c in enumerate(cuts): masked[j,c:]=0; mso[j,c:]=True
        preds={'hourshare':np.stack([hourshare_restore_day(masked[j],mso[j],restorer.prof) for j in range(len(zero))])}
        for name,mu in mus.items():
            m=np.array([mu[i,d] for i,d in zero])
            preds[name]=np.where(mso,nb_cond_expectation(m,masked,restorer.k),masked)
        out={}
        for name,p in preds.items():
            out[name]=dict(censored_wape=wape(truth[mso],p[mso]),
                           censored_bias_pct=bias_pct(truth[mso],p[mso]))
        return out,truth,mso,preds
    patterns={}
    patterns['afternoon_cut14h'],truth,mso,preds=evaluate([8]*len(zero))
    patterns['morning_peak_cut8h'],_,_,_=evaluate([2]*len(zero))
    patterns['random_start'],_,_,_=evaluate(rng.integers(2,13,len(zero)).tolist())
    # stratification of afternoon pattern
    dow=np.array([d%7 for i,d in zero]); sales=truth.sum(1)
    terc=np.quantile(sales,[1/3,2/3])
    strata={}
    for label,mask in [('weekday',dow<5),('weekend',dow>=5),
                       ('sales_low',sales<=terc[0]),('sales_mid',(sales>terc[0])&(sales<=terc[1])),
                       ('sales_high',sales>terc[1])]:
        strata[label]={name:dict(n=int(mask.sum()),
            censored_bias_pct=bias_pct(truth[mask][mso[mask]],p[mask][mso[mask]]))
            for name,p in preds.items()}
    return dict(patterns=patterns,strata_afternoon=strata,n_zero_stockout_days=len(zero),
        note='zero-stockout days skew to lower demand/higher stock; stratified + multi-pattern to bound selection bias')
