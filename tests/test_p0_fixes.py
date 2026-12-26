"""Regression tests for the six P0 audit findings (2026-12-26 review):
1. rolling-forecast overwrite leakage across days,
2. initial inventory sized from the test window,
3. target-day realised weather features,
4. OR optimiser letting expiring stock satisfy future demand,
5. independent baselines not given the scenario lead time,
6. ABC labelled revenue while computed from sales volume.
"""
import numpy as np, unittest, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import SELECT_END, AGE_BUCKETS
from src.features import build_features
from src.or_model import ORModel
from src.simulator import Simulator
from src.backtest import (make_ctx, run_one, initial_inventory, forecast_window,
                          planning_demand, SCENARIOS)
from src.data_real import abc_pareto

META = [dict(sku=i, product_id=i, first_category_id=i % 10, shelf_days=1 + i % 5,
             cost=5. + i % 7, price=12. + i % 9, abc='A') for i in range(40)]

def fake_ctx(mu=3.0, only=('B2_restore_indep',)):
    rng = np.random.default_rng(0)
    data = dict(observed=np.full((120, 90, 16), 0.25, dtype=np.float32),
                stockout=np.zeros((120, 90, 16), bool), sku_meta=META,
                covariates={k: rng.random((120, 90)).astype(np.float32) for k in
                            ['discount', 'holiday', 'activity', 'precpt',
                             'temp', 'humidity', 'wind']})
    restored = np.full((120, 90, 16), 0.25)
    fc = dict(mu_by_origin=np.full((120, 10, 8), mu),
              sigma_by_origin=np.zeros((120, 10, 8)))
    return make_ctx(data, restored, fc, only=list(only), trace_orders=True)

class TestOriginVersionedForecast(unittest.TestCase):
    def test_decision_window_reads_own_origin_only(self):
        mu = np.zeros((2, 3, 8)); sigma = np.zeros((2, 3, 8))
        for j in range(3): mu[:, j] = j * 100 + np.arange(8)
        # last epoch of day 0, horizon spills into day 1: must still be
        # the origin-0 version (values 3..6), not origin-1's rewrite
        w, _ = forecast_window(mu, sigma, t=3, length=4)
        np.testing.assert_allclose(w[:, 0], [3, 4, 5, 6])
        w, _ = forecast_window(mu, sigma, t=4, length=4)
        np.testing.assert_allclose(w[:, 0], [100, 101, 102, 103])

    def test_future_origin_tamper_leaves_current_day_orders_unchanged(self):
        ctx1 = fake_ctx()
        ctx2 = fake_ctx()
        ctx2['fc_mu_by_origin'][:, 1:] = 999.0     # future forecast versions
        ctx2['fc_sigma_by_origin'][:, 1:] = 999.0
        o1 = run_one(('normal', 1000, ctx1))['B2_restore_indep']['orders']
        o2 = run_one(('normal', 1000, ctx2))['B2_restore_indep']['orders']
        for t in range(4):                          # all of day 0
            np.testing.assert_allclose(o1[t], o2[t])
        self.assertFalse(np.allclose(o1[4], o2[4]))  # tamper does bite later

class TestInitialInventory(unittest.TestCase):
    def test_init_ignores_burn_and_test_windows(self):
        rng = np.random.default_rng(3)
        res_ep = rng.random((120, 360)) * 5
        bad = res_ep.copy(); bad[:, SELECT_END * 4 - 40:] = 999.0
        a = initial_inventory(res_ep, 1.0, np.random.default_rng(7))
        b = initial_inventory(bad, 1.0, np.random.default_rng(7))
        np.testing.assert_allclose(a, b)

class TestWeatherLag(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.data = dict(sku_meta=[dict(first_category_id=i % 10) for i in range(40)],
            covariates={k: rng.random((120, 90)).astype(np.float32) for k in
                        ['discount', 'holiday', 'activity', 'precpt',
                         'temp', 'humidity', 'wind']})
        self.hist = rng.poisson(2, (120, 90, 16)).astype(float)

    def _weather_col(self, X, names, day):
        j = names.index('precpt_lag7') if 'precpt_lag7' in names else \
            names.index('precpt_actual')
        return X[:, j].reshape(120, 90, 16)[:, day]

    def test_lag7_weather_ignores_target_day_realised_weather(self):
        X1, names = build_features(self.data, self.hist)
        self.assertIn('precpt_lag7', names)
        import copy
        bad = copy.deepcopy(self.data)
        bad['covariates']['precpt'][:, 80] = 999.0
        X2, _ = build_features(bad, self.hist)
        np.testing.assert_allclose(self._weather_col(X1, names, 80),
                                   self._weather_col(X2, names, 80))
        self.assertFalse(np.allclose(self._weather_col(X1, names, 87),
                                     self._weather_col(X2, names, 87)))

    def test_actual_weather_is_labelled_and_none_is_zero(self):
        _, names = build_features(self.data, self.hist, weather='actual')
        self.assertIn('precpt_actual', names)
        X, names = build_features(self.data, self.hist, weather='none')
        j = names.index('precpt_none')
        self.assertTrue((X[:, j] == 0).all())

class TestORExpiry(unittest.TestCase):
    """Minimal case: stock 10 expiring this epoch, demand 0 then 10,
    lead 1, order cost 10, shortage penalty 30, no transfer value."""
    @classmethod
    def setUpClass(cls):
        meta = [dict(sku=0, product_id=0, first_category_id=0, shelf_days=5,
                     cost=10., price=20., abc='A')]
        cls.m = ORModel(meta, horizon=4, n_fdc=3, allow_transfer=False,
                        penalty_mult=3.0, lead_epochs=1)  # short_pen = 30
        cls.mt = ORModel(meta, horizon=4, n_fdc=3, allow_transfer=True,
                         penalty_mult=3.0, lead_epochs=1)

    def solve(self, bucket, dem, model=None, store=0):
        init = np.zeros((3, AGE_BUCKETS)); init[store, bucket] = 10.
        d = np.zeros((4, 3)); d[:, 0] = dem
        return (model or self.m).solve(d, init, np.zeros(3), np.zeros(3))

    def test_expiring_stock_cannot_cover_next_epoch(self):
        order, _, _ = self.solve(0, [0, 10, 0, 0])
        self.assertAlmostEqual(order[0], 10.0, places=4)

    def test_r2_stock_ages_and_covers_next_epoch(self):
        order, _, _ = self.solve(1, [0, 10, 0, 0])
        self.assertLess(order[0], 1e-6)

    def test_expiring_stock_covers_current_epoch(self):
        order, _, _ = self.solve(0, [10, 0, 0, 0])
        self.assertLess(order[0], 1e-6)

    def test_expiring_stock_cannot_be_transferred_to_cover_future(self):
        # 30 units r=1 at store 1, demand next epoch at store 0: transfer
        # cannot rescue it (it wastes at epoch end wherever it sits)
        init = np.zeros((3, AGE_BUCKETS)); init[1, 0] = 30.
        d = np.zeros((4, 3)); d[1, 0] = 10.
        order, transfer, _ = self.mt.solve(d, init, np.zeros(3), np.zeros(3))
        self.assertAlmostEqual(order[0], 10.0, places=4)
        self.assertLess(sum(v.sum() for v in transfer.values()), 1e-6)

    def test_young_stock_can_be_transferred(self):
        init = np.zeros((3, AGE_BUCKETS)); init[1, 3] = 30.
        d = np.zeros((4, 3)); d[1, 0] = 10.
        order, transfer, _ = self.mt.solve(d, init, np.zeros(3), np.zeros(3))
        self.assertLess(order[0], 1e-6)
        self.assertGreaterEqual(sum(v.sum() for v in transfer.values()), 20)

    def test_simulator_agrees_on_minimal_case(self):
        meta = [dict(sku=0, product_id=0, first_category_id=0, shelf_days=5,
                     cost=10., price=20., abc='A')]
        sim = Simulator(meta).reset(np.zeros(3), np.random.default_rng(0))
        sim.lots[0, 0] = 10.
        order, _, _ = self.solve(0, [0, 10, 0, 0])
        r0 = sim.step(np.zeros(3), order, {}, lead_epochs=1)
        r1 = sim.step(np.array([10., 0, 0]), np.zeros(3), {}, lead_epochs=1)
        self.assertAlmostEqual(r0['waste'], 10.0)   # expiring stock wastes
        self.assertAlmostEqual(r1['sales'], 10.0)   # replenishment covers

class TestBaselineLeadCover(unittest.TestCase):
    def test_supply_delay_widens_independent_cover(self):
        self.assertEqual(SCENARIOS['supply_delay']['lead'], 2)
        ctx = fake_ctx(mu=2.0)
        normal = run_one(('normal', 1000, ctx))['B2_restore_indep']['orders'][0]
        ctx = fake_ctx(mu=2.0)
        delayed = run_one(('supply_delay', 1000, ctx))['B2_restore_indep']['orders'][0]
        # same seed/state, cover 3 epochs vs 2 at mu=2 -> +2 per series
        np.testing.assert_allclose(delayed - normal, 2.0, atol=1e-6)

class TestABCVolume(unittest.TestCase):
    def test_abc_by_volume_total(self):
        import pandas as pd
        chosen = pd.DataFrame({'volume_total': [70., 15., 10., 5.]},
                              index=[1, 2, 3, 4])
        abc = abc_pareto(chosen)
        self.assertEqual(abc[1][0], 'A'); self.assertEqual(abc[2][0], 'B')
        self.assertEqual(abc[4][0], 'C')
        self.assertAlmostEqual(abc[1][1], 0.7)

if __name__ == '__main__':
    unittest.main()
