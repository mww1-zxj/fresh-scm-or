import numpy as np, unittest, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CFG, UNIT_SCALE, LANES, MIN_SHIPMENT, AGE_BUCKETS, SAFETY_Z
from src.restoration import (nb_cond_expectation, hourshare_restore_day, wape, bias_pct,
    fit_nb_dispersion, select_restoration_method, UPPER_BOUND)
from src.data_real import abc_pareto
from src.simulator import Simulator
from src.or_model import ORModel
from src.backtest import epoch_series, SCENARIOS, STRATEGIES, planning_demand, IMBALANCE

META=[dict(sku=i,product_id=i,first_category_id=i%10,shelf_days=1+i%5,
           cost=5.+i%7,price=12.+i%9,abc='A') for i in range(40)]

class TestConfig(unittest.TestCase):
    def test_unit_scale(self): self.assertEqual(UNIT_SCALE,10)
    def test_stores(self): self.assertEqual(CFG['store_ids'],[18,235,263])
    def test_city(self): self.assertEqual(CFG['city_id'],0)
    def test_lanes_six_directed(self): self.assertEqual(len(LANES),6)
    def test_license(self): self.assertEqual(CFG['license'],'CC BY 4.0')

class TestRestorationMath(unittest.TestCase):
    def test_nb_cond_ge_c(self):
        self.assertTrue((nb_cond_expectation([5.,1.,10.],[3,0,8],3)>=[3,0,8]).all())
    def test_nb_cond_zero_c_is_mu(self):
        self.assertAlmostEqual(nb_cond_expectation([2.0],[0],3)[0],2.0)
    def test_nb_cond_increasing_c(self):
        v=nb_cond_expectation([5,5,5],[1,5,10],3); self.assertTrue(v[0]<v[1]<v[2])
    def test_hourshare_no_stockout_identity(self):
        d=np.arange(16.); prof=np.ones(16)/16
        np.testing.assert_allclose(hourshare_restore_day(d,np.zeros(16,bool),prof),d)
    def test_hourshare_restores_afternoon(self):
        prof=np.ones(16)/16; d=np.ones(16); d[8:]=0; so=np.zeros(16,bool); so[8:]=True
        r=hourshare_restore_day(d,so,prof); self.assertAlmostEqual(r.sum(),16,places=5)
    def test_wape_zero(self): self.assertEqual(wape([1,2],[1,2]),0)
    def test_bias_sign(self): self.assertLess(bias_pct([10],[5]),0)

class TestSimulator(unittest.TestCase):
    def setUp(self): self.sim=Simulator(META).reset(np.full(120,20.),np.random.default_rng(0))
    def test_sales_capped_by_stock(self):
        r=self.sim.step(np.full(120,100.),np.zeros(120),{})
        self.assertLessEqual(r['sales'],2400+1e-6)
    def test_shortage_accounting(self):
        r=self.sim.step(np.full(120,10.),np.zeros(120),{})
        self.assertAlmostEqual(r['sales']+r['shortage'],r['demand'])
    def test_expiry_waste(self):
        sim=Simulator(META).reset(np.full(120,10.),np.random.default_rng(0))
        sim.lots[:]=0; sim.lots[:,0]=10
        r=sim.step(np.zeros(120),np.zeros(120),{})
        self.assertAlmostEqual(r['waste'],1200)
    def test_fifo_oldest_first(self):
        sim=Simulator(META).reset(np.zeros(120),np.random.default_rng(0))
        sim.lots[:,0]=5; sim.lots[:,5]=5
        sim.step(np.full(120,5.),np.zeros(120),{})
        self.assertAlmostEqual(sim.lots[:,4].sum(),600)  # aged from bucket5
    def test_order_lead_one_epoch(self):
        sim=Simulator(META).reset(np.zeros(120),np.random.default_rng(0))
        sim.step(np.zeros(120),np.full(120,10.),{})
        self.assertEqual(sim.inv.sum(),0)
        sim.step(np.zeros(120),np.zeros(120),{})
        self.assertGreater(sim.inv.sum(),0)
    def test_transfer_moves_stock(self):
        sim=Simulator(META).reset(np.concatenate([np.full(40,30.),np.zeros(80)]),np.random.default_rng(0))
        q=np.full(40,10.); r=sim.step(np.zeros(120),np.zeros(120),{0:q})
        self.assertEqual(r['trips'],1); self.assertGreater(sim.inv[40:80].sum(),0)
    def test_transfer_cost_fixed_plus_var(self):
        sim=Simulator(META).reset(np.concatenate([np.full(40,30.),np.zeros(80)]),np.random.default_rng(0))
        r=sim.step(np.zeros(120),np.zeros(120),{0:np.full(40,1.)})
        self.assertAlmostEqual(r['transfer_cost'],8+0.6*40)
    def test_finalize_fill_rate_bounds(self):
        self.sim.step(np.full(120,10.),np.zeros(120),{})
        f=self.sim.finalize(); self.assertTrue(0<=f['fill_rate']<=1)
    def test_age_profile_shape(self):
        self.assertEqual(self.sim.age_profile().shape,(120,AGE_BUCKETS))
    def test_conservation(self):
        sim=Simulator(META).reset(np.full(120,20.),np.random.default_rng(0))
        init=sim.inv.sum(); r=sim.step(np.full(120,5.),np.zeros(120),{})
        self.assertAlmostEqual(init,sim.inv.sum()+r['sales']+r['waste'],places=4)

class TestORModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.m=ORModel(META,horizon=4,allow_transfer=True)
    def solve(self,init=20.,dem=8.):
        sim=Simulator(META).reset(np.full(120,init),np.random.default_rng(0))
        return self.m.solve(np.full((4,120),dem),sim.age_profile(),sim.pending)
    def test_solve_feasible(self):
        o,tr,fun=self.solve(); self.assertTrue(np.isfinite(fun))
    def test_order_nonneg(self):
        o,_,_=self.solve(); self.assertTrue((o>=-1e-6).all())
    def test_transfer_min_shipment_or_zero(self):
        _,tr,_=self.solve(init=0.)
        for v in tr.values(): self.assertTrue(v.sum()==0 or v.sum()>=MIN_SHIPMENT*0.98)
    def test_no_transfer_variant(self):
        m=ORModel(META,horizon=4,allow_transfer=False)
        sim=Simulator(META).reset(np.concatenate([np.full(40,60.),np.zeros(80)]),np.random.default_rng(0))
        _,tr,_=m.solve(np.full((4,120),8.),sim.age_profile(),sim.pending)
        self.assertTrue(all(v.sum()==0 for v in tr.values()))
    def test_transfer_used_when_imbalanced(self):
        sim=Simulator(META).reset(np.concatenate([np.full(40,60.),np.zeros(80)]),np.random.default_rng(0))
        _,tr,_=self.m.solve(np.full((4,120),8.),sim.age_profile(),sim.pending)
        self.assertGreater(sum(v.sum() for v in tr.values()),100)
    def test_trip_binary_lane_level(self):
        # exactly 6 trip binaries per epoch
        self.assertEqual(int(self.m.integrality.sum()),6*4)
    def test_dc_cap_respected(self):
        o,_,_=self.solve(init=0.,dem=50.); self.assertLessEqual(o.sum(),1500+1e-4)
    def test_solve_time_recorded(self):
        self.solve(); self.assertGreater(len(self.m.solve_times),0)
    def test_zero_demand_no_order(self):
        o,_,_=self.solve(init=50.,dem=0.); self.assertLess(o.sum(),1)

class TestBacktestUnits(unittest.TestCase):
    def test_epoch_series_shape(self):
        self.assertEqual(epoch_series(np.zeros((120,90,16))).shape,(120,360))
    def test_epoch_series_sums(self):
        x=np.ones((2,1,16)); self.assertEqual(epoch_series(x).sum(),32)
    def test_scenarios_eight(self):
        self.assertEqual(len(SCENARIOS),8)
        for s in IMBALANCE: self.assertIn(s,SCENARIOS)
    def test_strategies_seven_with_static_control(self):
        self.assertEqual(len(STRATEGIES),7)
        self.assertIn('B2_static_profile',STRATEGIES)
    def test_ablation_order(self):
        self.assertTrue(STRATEGIES[0].startswith('B0')); self.assertTrue(STRATEGIES[-1].startswith('B5'))

class TestRestorationSelection(unittest.TestCase):
    def test_k_fitted_from_uncensored(self):
        rng=np.random.default_rng(0)
        # NB with true k=2, mu varying by series-hour
        mu=rng.uniform(0.5,4,(120,1,16))*np.ones((1,60,1))
        y=rng.poisson(rng.gamma(2.0,mu/2.0)).astype(float)
        so=np.zeros_like(y,bool)
        k=fit_nb_dispersion(y,so,train_days=60)
        self.assertTrue(1.0<k<4.5,k)
    def test_auto_select_excludes_upper_bound_and_naive(self):
        masking={'naive_masked':dict(afternoon_wape=0.1,afternoon_bias_pct=0.),
                 'hourshare':dict(afternoon_wape=0.81,afternoon_bias_pct=1.5),
                 'discard':dict(afternoon_wape=0.84,afternoon_bias_pct=2.4),
                 'tobit_em_nb':dict(afternoon_wape=0.85,afternoon_bias_pct=6.3),
                 'ipw':dict(afternoon_wape=0.84,afternoon_bias_pct=1.9),
                 UPPER_BOUND:dict(afternoon_wape=0.70,afternoon_bias_pct=1.0)}
        method,scores=select_restoration_method(masking)
        self.assertEqual(method,'hourshare')
        self.assertNotIn(UPPER_BOUND,scores); self.assertNotIn('naive_masked',scores)
    def test_abc_pareto_by_sales(self):
        import pandas as pd
        chosen=pd.DataFrame({'volume_total':[70.,15.,10.,5.]},index=[1,2,3,4])
        abc=abc_pareto(chosen)
        self.assertEqual(abc[1][0],'A'); self.assertEqual(abc[2][0],'B'); self.assertEqual(abc[4][0],'C')
        self.assertAlmostEqual(abc[1][1],0.7)

class TestORPendingAndCaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.m=ORModel(META,horizon=4,allow_transfer=True)
    def test_age_buckets_unified(self):
        self.assertEqual(self.m.B,AGE_BUCKETS); self.assertEqual(AGE_BUCKETS,7)
    def test_pending_t1_not_available_epoch0(self):
        # demand only at epoch0, no stock: pending arriving epoch1 cannot
        # cover it (objective carries shortage), pending_t0 can.
        sim=Simulator(META).reset(np.zeros(120),np.random.default_rng(0))
        dem=np.zeros((4,120)); dem[0]=10.
        _,_,fun_t0=self.m.solve(dem,sim.age_profile(),np.full(120,10.),np.zeros(120))
        _,_,fun_t1=self.m.solve(dem,sim.age_profile(),np.zeros(120),np.full(120,10.))
        self.assertGreater(fun_t1,fun_t0+1000)
    def test_pending_t1_covers_epoch1(self):
        sim=Simulator(META).reset(np.zeros(120),np.random.default_rng(0))
        dem=np.zeros((4,120)); dem[1]=10.
        order,_,_=self.m.solve(dem,sim.age_profile(),np.zeros(120),np.full(120,10.))
        self.assertLess(order.sum(),1)
    def test_dc_cap_by_store_zero(self):
        sim=Simulator(META).reset(np.zeros(120),np.random.default_rng(0))
        order,_,_=self.m.solve(np.full((4,120),8.),sim.age_profile(),sim.pending,
                               dc_cap_by_store=[np.inf,0.0,np.inf])
        self.assertLess(order[40:80].sum(),1e-6)
        self.assertGreater(order[:40].sum()+order[80:].sum(),0)
    def test_lead2_model_builds_and_solves(self):
        m=ORModel(META,horizon=4,allow_transfer=True,lead_epochs=2)
        sim=Simulator(META).reset(np.full(120,20.),np.random.default_rng(0))
        order,_,fun=m.solve(np.full((4,120),8.),sim.age_profile(),sim.pending,sim.pending2)
        self.assertTrue(np.isfinite(fun)); self.assertTrue((order>=-1e-6).all())

class TestPlanningBuffer(unittest.TestCase):
    def test_buffer_is_sqrt_cumulative_not_linear(self):
        mu=np.zeros((4,3)); sigma=np.full((4,3),2.0)
        dem=planning_demand(mu,sigma)
        total=dem.sum(0)
        # cumulative buffer z*sqrt(4*sigma^2)=z*2*sigma, not 4*z*sigma
        np.testing.assert_allclose(total,SAFETY_Z*2*2.0)
        self.assertLess(total[0],4*SAFETY_Z*2.0)
    def test_buffer_increments_decreasing(self):
        dem=planning_demand(np.zeros((4,1)),np.ones((4,1)))
        self.assertTrue(np.all(np.diff(dem[:,0])<0))


# generated boundary tests
for _i,_dem in enumerate([0.,1.,5.,20.,100.]):
    def _make(d=_dem):
        def test(self):
            sim=Simulator(META).reset(np.full(120,30.),np.random.default_rng(0))
            r=sim.step(np.full(120,d),np.zeros(120),{})
            self.assertAlmostEqual(r['sales']+r['shortage'],120*d)
        return test
    setattr(TestSimulator,f'test_demand_level_{_i}',_make())
for _i,_c in enumerate([0,1,2,5,10,20]):
    def _make(c=_c):
        def test(self):
            v=nb_cond_expectation([4.],[c],3)[0]; self.assertGreaterEqual(v,c)
        return test
    setattr(TestRestorationMath,f'test_nb_censor_{_i}',_make())
if __name__=='__main__': unittest.main()
