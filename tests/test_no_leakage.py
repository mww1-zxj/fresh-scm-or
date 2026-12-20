"""Leakage guards: features use lag>=7d; restorer/forecast fit pre-origin;
shuffling future demand must not change past features."""
import numpy as np, unittest, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import build_features
from src.config import TRAIN_DAYS, SELECT_END

def fake_data(S=120,D=90):
    rng=np.random.default_rng(0)
    return dict(sku_meta=[dict(first_category_id=i%10) for i in range(40)],
        covariates={k:rng.random((S,D)).astype(np.float32) for k in
        ['discount','holiday','activity','precpt','temp','humidity','wind']})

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
if __name__=='__main__': unittest.main()
