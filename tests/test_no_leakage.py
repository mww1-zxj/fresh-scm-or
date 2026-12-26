"""Leakage guards: features use lag>=7d; restorer/forecast fit pre-origin;
tampering with test-period data must not change Restorer.fit, forecast
selection, SKU selection, or rolling forecasts for earlier origins."""
import numpy as np, unittest, sys, os
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import build_features
from src.config import TRAIN_DAYS, SELECT_END
import src.restoration as restoration
from src.restoration import Restorer
from src.forecast import select_max_iter, rolling_epoch_forecast
from src.data_real import select_skus

def fake_data(S=120,D=90):
    rng=np.random.default_rng(0)
    return dict(sku_meta=[dict(first_category_id=i%10) for i in range(40)],
        covariates={k:rng.random((S,D)).astype(np.float32) for k in
        ['discount','holiday','activity','precpt','temp','humidity','wind']})

def full_fake_data():
    data=fake_data(); rng=np.random.default_rng(2)
    data['observed']=rng.poisson(2,(120,90,16)).astype(np.float32)
    data['stockout']=rng.random((120,90,16))<0.2
    return data

def tampered(data, from_day=SELECT_END):
    import copy
    d=copy.deepcopy(data)
    d['observed'][:,from_day:]=999.0
    d['stockout'][:,from_day:]=True
    for k in d['covariates']:
        d['covariates'][k][:,from_day:]=999.0
    return d

class TestNoLeakage(unittest.TestCase):
    def setUp(self):
        self.data=fake_data(); rng=np.random.default_rng(1)
        self.hist=rng.poisson(2,(120,90,16)).astype(float)
    def test_future_shuffle_past_features_unchanged(self):
        X1,_=build_features(self.data,self.hist)
        h2=self.hist.copy(); h2[:,80:]=999
        X2,_=build_features(self.data,h2)
        S,D,H=120,90,16
        past=np.tile(np.repeat(np.arange(D),H),(S,1)).reshape(-1)<73
        np.testing.assert_allclose(X1[past],X2[past])
    def test_lag_columns_zero_first_week(self):
        X,names=build_features(self.data,self.hist)
        lag=X[:,names.index('lag7d')].reshape(120,90,16)
        self.assertTrue((lag[:,:7]==0).all())
    def test_train_select_test_order(self):
        self.assertLess(TRAIN_DAYS,SELECT_END); self.assertLess(SELECT_END,90)
    def test_no_latent_feature(self):
        _,names=build_features(self.data,self.hist)
        self.assertFalse(any('latent' in n or 'truth' in n for n in names))

class TestTamperInvariance(unittest.TestCase):
    """Strong assertions: test-period tampering changes nothing upstream."""
    def test_restorer_fit_unchanged_by_test_tamper(self):
        data=full_fake_data(); bad=tampered(data)
        orig_fit=restoration._fit
        orig_clf=restoration.HistGradientBoostingClassifier
        def fast_fit(X,y,mask,seed=0,weights=None,**kw):
            return orig_fit(X,y,mask,seed,weights,max_iter=15)
        def fast_clf(**kw):
            kw['max_iter']=15; return orig_clf(**kw)
        with mock.patch.object(restoration,'_fit',fast_fit), \
             mock.patch.object(restoration,'HistGradientBoostingClassifier',fast_clf):
            r1=Restorer().fit(data); r2=Restorer().fit(bad)
        self.assertEqual(r1.k,r2.k)
        np.testing.assert_allclose(r1.prof,r2.prof)
        for attr in ('_mu_disc','_mu_em','_mu_ipw'):
            a=getattr(r1,attr).reshape(120,90,16)[:,:SELECT_END]
            b=getattr(r2,attr).reshape(120,90,16)[:,:SELECT_END]
            np.testing.assert_allclose(a,b)
    def test_forecast_selection_unchanged_by_test_tamper(self):
        data=full_fake_data(); bad=tampered(data)
        restored=data['observed'].astype(float)*1.2
        bad_restored=restored.copy(); bad_restored[:,SELECT_END:]=999.0
        best1,sel1=select_max_iter(data,restored,candidates=(5,10))
        best2,sel2=select_max_iter(bad,bad_restored,candidates=(5,10))
        self.assertEqual(best1,best2)
        for k in sel1: self.assertAlmostEqual(sel1[k],sel2[k],places=9)
    def test_rolling_forecast_unchanged_by_future_tamper(self):
        # Origin-75 version (targets days 75-76) must not move when day-75+
        # realised demand is tampered: it was issued before day 75.  The
        # origin-76 version legitimately retrains on day 75 and may move --
        # that is exactly why versions are stored by origin and day-75
        # decisions must consume the origin-75 version, not a flat array
        # overwritten by origin 76.
        data=full_fake_data()
        restored=data['observed'].astype(float)*1.2
        bad_restored=restored.copy(); bad_restored[:,75:]=999.0
        fc1=rolling_epoch_forecast(data,restored,first_day=75,n_days=2,max_iter=10)
        fc2=rolling_epoch_forecast(data,bad_restored,first_day=75,n_days=2,max_iter=10)
        self.assertEqual(fc1['mu_by_origin'].shape,(120,2,8))
        np.testing.assert_allclose(fc1['mu_by_origin'][:,0],fc2['mu_by_origin'][:,0])
        np.testing.assert_allclose(fc1['sigma_by_origin'][:,0],fc2['sigma_by_origin'][:,0])
        self.assertFalse(np.allclose(fc1['mu_by_origin'][:,1],fc2['mu_by_origin'][:,1]))
    def test_select_skus_unchanged_by_test_tamper(self):
        import pandas as pd
        rng=np.random.default_rng(0)
        dates=[f'2024-{(d//28)+1:02d}-{(d%28)+1:02d}' for d in range(90)]
        rows=[]
        for store in (18,235,263):
            for pid in range(50):
                base=10.0-pid*0.1
                for d,dt in enumerate(dates):
                    rows.append(dict(store_id=store,product_id=pid,dt=dt,
                        sale_amount=base+rng.normal(0,0.01),
                        stock_hour6_22_cnt=float(pid%5),
                        first_category_id=pid%7,second_category_id=pid%11))
        sub=pd.DataFrame(rows)
        chosen1,n1=select_skus(sub,n=40)
        bad=sub.copy()
        mask=bad.dt.isin(dates[TRAIN_DAYS:])
        bad.loc[mask,'sale_amount']=1e6          # test-period sales explosion
        bad.loc[mask & (bad.product_id==49),'sale_amount']=1e9
        bad.loc[mask,'stock_hour6_22_cnt']=16.0
        chosen2,n2=select_skus(bad,n=40)
        self.assertEqual(n1,n2)
        self.assertEqual(sorted(chosen1.index),sorted(chosen2.index))
        np.testing.assert_allclose(chosen1['volume_total'].sort_index(),
                                   chosen2['volume_total'].sort_index())

if __name__=='__main__': unittest.main()
