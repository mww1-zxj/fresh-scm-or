"""Ablation backtest x 8 scenarios x seeds, paired.
Demand stream: restored real demand, test days 75-84 (10 days), 4 epochs/day.
Seed variation: NB resampling around restored stream + initial stock jitter.

Forecast wiring (attribution ladder):
- B0/B1: static pre-test epoch-of-day profile of OBSERVED sales (biased).
- B2_static_profile: static profile of RESTORED demand (control group;
  B1->B2_static isolates restoration, B2_static->B2 isolates forecasting).
- B2/B3/B4: daily rolling forecast (forecast.rolling_epoch_forecast:
  Poisson mean + P90 quantile refit each test day on restored series),
  stored by forecast origin.  A decision at epoch t consumes only the
  version issued at the start of t's day (forecast_window), including
  for horizon spill-over into the next day -- later origins never
  overwrite the forecast an earlier decision used.
  Planning demand adds a cumulative safety buffer z*sqrt(sum sigma^2)
  spread over the horizon as sqrt-increments, NOT z*sigma per epoch
  linearly accumulated (that inflated B4 inventory ~4x in v1).
- B5 oracle sees realised demand.
Initial stock is sized from pre-burn-in history only (days 55-64, before
the day-65 burn-in start), never from the test window; the burn-in
policy likewise uses a profile estimated on pre-burn-in data only.
Independent-warehouse baselines (B0/B1/B2_static/B2) get the same
lead-time information as the OR model: their order-up-to cover is
lead+1 epochs (an order placed at t arrives at t+lead and must cover
demand through t+lead), so supply_delay (lead=2) widens baseline cover
to 3 epochs instead of leaving it fixed at 2 while B3/B4 replan with
the new lead parameter.
Scenarios: 6 balanced + 2 warehouse-imbalance (local surge at store 0,
DC cutoff at store 1) to test same-city transfer under imbalance while
keeping the honest balanced-scenario negative result.
Semi-physical layer: costs/capacity/transfer fees are stated assumptions.
"""
import numpy as np
from .config import DC_CAP_PER_EPOCH, SELECT_END, N_SKU, SAFETY_Z
from .simulator import Simulator
from .or_model import ORModel

SCENARIOS = {
 'normal':      dict(demand=1.0, fc=1.0, lead=1, dc=1.0, init=1.0),
 'demand_up20': dict(demand=1.2, fc=1.0, lead=1, dc=1.0, init=1.0),
 'heatwave':    dict(demand=1.25, fc=1.08, lead=1, dc=1.0, init=1.0),
 'supply_delay':dict(demand=1.0, fc=1.0, lead=2, dc=0.5, init=1.0),
 'promo':       dict(demand=1.35, fc=1.35, lead=1, dc=1.0, init=1.0),
 'high_stockout':dict(demand=1.1, fc=1.0, lead=1, dc=1.0, init=0.3),
 # warehouse imbalance: store 0 local surge +80% demand, forecast only
 # sees +30% (partial promo signal), store 0 stock already depleted to
 # 15% at event onset while other stores hold 120%, and store 0 DC
 # replenishment is throttled to 30% of the epoch cap (local logistics
 # congestion during the surge). This is a constructed stress scenario.
 'local_surge_store0': dict(demand=1.0, fc=1.0, lead=1, dc=1.0, init=1.0,
                            demand_by_store=[1.8,1.0,1.0], fc_by_store=[1.3,1.0,1.0],
                            inv_mult_by_store=[0.15,1.2,1.2],
                            dc_by_store=[0.3,1.0,1.0]),
 # warehouse imbalance: store 1 DC supply cut off entirely (orders to
 # store 1 capped at 0); same-city transfer is the only replenishment.
 'dc_cutoff_store1': dict(demand=1.0, fc=1.0, lead=1, dc=1.0, init=1.0,
                          dc_by_store=[1.0,0.0,1.0]),
}
BALANCED = ['normal','demand_up20','heatwave','supply_delay','promo','high_stockout']
IMBALANCE = ['local_surge_store0','dc_cutoff_store1']
STRATEGIES = ['B0_sS_naive','B1_no_restore_indep','B2_static_profile',
              'B2_restore_indep','B3_restore_joint_notransfer','B4_full_or','B5_oracle']
OR_STRATEGIES = ('B3_restore_joint_notransfer','B4_full_or','B5_oracle')

def epoch_series(hourly):
    """S x D x 16 -> S x (D*4) epochs of 4h."""
    S,D,H=hourly.shape
    return hourly.reshape(S,D,4,4).sum(3).transpose(0,1,2).reshape(S,D*4)

BURN_EPOCHS = 40  # 10-day burn-in immediately before the test window

def profiles(data, restored):
    obs_ep=epoch_series(data['observed'].astype(float))
    res_ep=epoch_series(restored.astype(float))
    # static profile by epoch-of-day from data before `pre` epochs, per series
    def prof(ep,pre):
        p=np.zeros((ep.shape[0],4))
        for e in range(4): p[:,e]=ep[:,e:pre:4].mean(1)
        return p
    pre_test=SELECT_END*4
    pre_burn=pre_test-BURN_EPOCHS
    return (obs_ep, res_ep, prof(obs_ep,pre_test), prof(res_ep,pre_test),
            prof(res_ep,pre_burn))

def initial_inventory(res_ep, init_mult, rng):
    """Initial stock at burn-in start (day SELECT_END-10), sized from the
    10 days *before* burn-in only.  The previous version averaged the
    10 test days themselves, leaking future demand into the starting
    state of every strategy."""
    hist=res_ep[:,SELECT_END*4-2*BURN_EPOCHS:SELECT_END*4-BURN_EPOCHS]
    daily=hist.reshape(hist.shape[0],10,4).sum(2).mean(1)
    return daily*1.2*init_mult*rng.lognormal(0,0.25,hist.shape[0])

def forecast_window(mu_by_origin, sigma_by_origin, t, length):
    """Forecast version available to a decision at test epoch t: the
    origin issued at the start of t's day, epochs t..t+length-1 of that
    version (length<=5 fits the 8-epoch origin window at any offset).
    Returns (mu, sigma) each length x S.  Later origins are never read."""
    origin, offset = divmod(t,4)
    assert offset+length<=mu_by_origin.shape[2], (t,length,mu_by_origin.shape)
    return (mu_by_origin[:,origin,offset:offset+length].T,
            sigma_by_origin[:,origin,offset:offset+length].T)

def planning_demand(mu_h, sigma_h, z=SAFETY_Z):
    """Horizon planning demand: mu plus cumulative safety buffer
    z*sqrt(sum_{i<=h} sigma_i^2) allocated as sqrt-increments, so the
    total buffer over the horizon is z*sigma_cumulative, not the linear
    sum of per-epoch buffers. mu_h/sigma_h: H x S."""
    cum=np.sqrt(np.cumsum(sigma_h**2,axis=0))
    incr=np.diff(cum,axis=0,prepend=np.zeros_like(cum[:1]))
    return mu_h+z*incr

def make_ctx(data, restored, fc, params=None, only=None, trace_orders=False):
    obs_ep,res_ep,prof_obs,prof_res,prof_res_burn=profiles(data,restored)
    ctx=dict(res_ep=res_ep,prof_obs=prof_obs,prof_res=prof_res,
             prof_res_burn=prof_res_burn,sku_meta=data['sku_meta'],
             fc_mu_by_origin=fc['mu_by_origin'],
             fc_sigma_by_origin=fc['sigma_by_origin'])
    if params: ctx['params']=params
    if only: ctx['only']=only
    if trace_orders: ctx['trace_orders']=True
    return ctx

_CACHE={}
def _model(meta,allow,params,lead):
    key=(allow,params.get('penalty_mult'),params.get('transfer_mult',1.0),
         params.get('min_shipment'),params.get('shelf_scale'),lead)
    if key not in _CACHE:
        _CACHE[key]=ORModel(meta,horizon=4,allow_transfer=allow,
            penalty_mult=params.get('penalty_mult'),
            transfer_mult=params.get('transfer_mult',1.0),
            min_shipment=params.get('min_shipment'),lead_epochs=lead)
    m=_CACHE[key]; m.solve_times=[]; m.lp_fallbacks=0; return m

def run_one(args):
    scen_name, seed, ctx = args
    sc=SCENARIOS[scen_name]; rng=np.random.default_rng(seed)
    res_ep=ctx['res_ep']; test=res_ep[:,SELECT_END*4:SELECT_END*4+40]  # S x 40 epochs = 10 test days
    S,T=test.shape
    store_of=np.repeat(np.arange(3),N_SKU)
    dem_mult=sc['demand']*np.array(sc.get('demand_by_store',[1,1,1]),float)[store_of]
    fc_mult=sc['fc']*np.array(sc.get('fc_by_store',[1,1,1]),float)[store_of]
    mean=test*dem_mult[:,None]
    k=4.0
    demand=rng.poisson(rng.gamma(k,mean/k)).astype(float)
    init=initial_inventory(res_ep,sc['init'],rng)
    # static-profile forecast series (control / B0 / B1)
    def static_series(prof):
        p=prof*sc['fc']
        return np.stack([p[:,t%4] for t in range(T+4)],axis=1)
    fc_static={'obs':static_series(ctx['prof_obs']),
               'res':static_series(ctx['prof_res'])}
    # rolling forecast by origin (B2/B3/B4), scenario-adjusted
    fc_mu=ctx['fc_mu_by_origin']*fc_mult[:,None,None]
    fc_sigma=ctx['fc_sigma_by_origin']*fc_mult[:,None,None]
    cover=sc['lead']+1  # order-up-to cover epochs, same lead info as OR
    dc_cap=DC_CAP_PER_EPOCH*sc['dc']
    dc_by_store=None
    if 'dc_by_store' in sc:
        # dc_by_store entries are multipliers of the epoch DC cap;
        # >=1 means no per-store cap beyond the global one
        dc_by_store=[np.inf if m>=1 else dc_cap*m for m in sc['dc_by_store']]
    out={}
    params=ctx.get('params',{})
    meta=ctx['sku_meta']
    if params.get('shelf_scale'):
        meta=[dict(m,shelf_days=max(1,round(m['shelf_days']*params['shelf_scale']))) for m in meta]
    for strat in ctx.get('only',STRATEGIES):
        sim=Simulator(meta,penalty_mult=params.get('penalty_mult'),
                      transfer_mult=params.get('transfer_mult',1.0)).reset(init.copy(),np.random.default_rng(seed+999))
        # 10-day burn-in on pre-test restored demand -> realistic age profile
        # (identical static-profile policy for every strategy: fair start;
        # profile estimated on pre-burn-in data only, so burn-in decisions
        # do not read the burn-in window itself)
        burn=res_ep[:,SELECT_END*4-BURN_EPOCHS:SELECT_END*4]
        prof_burn=ctx['prof_res_burn']*sc['fc']
        for bt in range(BURN_EPOCHS):
            f=prof_burn[:,bt%4]
            tgt=f+prof_burn[:,(bt+1)%4]+np.sqrt(np.maximum(f,1))
            ip=sim.inv+sim.pending+sim.pending2
            sim.step(burn[:,bt],np.maximum(tgt-ip,0),{},lead_epochs=1)
        if 'inv_mult_by_store' in sc:
            for fdc,mult in enumerate(sc['inv_mult_by_store']):
                sim.lots[fdc*N_SKU:(fdc+1)*N_SKU]*=mult
        sim.tot={kk:0. for kk in sim.tot}
        model=None
        if strat in OR_STRATEGIES:
            model=_model(meta,strat!='B3_restore_joint_notransfer',params,sc['lead'])
        orders_trace=[]
        for t in range(T):
            if model is not None:
                if strat=='B5_oracle':
                    dem_fc=np.stack([demand[:,min(t+h,T-1)] for h in range(4)])
                else:
                    mu_h,sigma_h=forecast_window(fc_mu,fc_sigma,t,4)
                    dem_fc=planning_demand(mu_h,sigma_h)
                order,transfer,_=model.solve(dem_fc,sim.age_profile(),
                    sim.pending,sim.pending2,
                    dc_cap=dc_cap,dc_cap_by_store=dc_by_store)
            else:
                ip=sim.inv+sim.pending+sim.pending2
                if strat=='B2_restore_indep':
                    # rolling forecast (origin version for t's day),
                    # lead+1 epoch cover + sqrt safety buffer
                    mu_h,sigma_h=forecast_window(fc_mu,fc_sigma,t,cover)
                    target=(mu_h.sum(0)
                            +SAFETY_Z*np.sqrt((sigma_h**2).sum(0)))
                    order=np.maximum(target-ip,0)
                else:
                    kind='obs' if strat in ('B0_sS_naive','B1_no_restore_indep') else 'res'
                    f=fc_static[kind]
                    cover_fc=f[:,t:t+cover].sum(1)
                    target=cover_fc+1.0*np.sqrt(np.maximum(cover_fc,1))
                    if strat=='B0_sS_naive':
                        order=np.where(ip<0.6*target,np.maximum(target-ip,0),0)
                    else:
                        order=np.maximum(target-ip,0)
                if dc_by_store is not None:
                    for fdc in range(3):
                        seg=order[fdc*N_SKU:(fdc+1)*N_SKU]
                        if np.isfinite(dc_by_store[fdc]) and seg.sum()>dc_by_store[fdc]:
                            order[fdc*N_SKU:(fdc+1)*N_SKU]=seg*dc_by_store[fdc]/max(seg.sum(),1e-9)
                if order.sum()>dc_cap: order*=dc_cap/order.sum()
                transfer={}
            if ctx.get('trace_orders'): orders_trace.append(np.asarray(order,float).copy())
            sim.step(demand[:,t],order,transfer,lead_epochs=sc['lead'])
        r=sim.finalize(); r['scenario']=scen_name; r['seed']=seed; r['strategy']=strat
        if ctx.get('trace_orders'): r['orders']=orders_trace
        if model is not None:
            r['solve_time_mean']=float(np.mean(model.solve_times)); r['lp_fallbacks']=model.lp_fallbacks
        out[strat]=r
    return out

def _run_tasks(tasks, workers):
    if workers>1:
        from multiprocessing import Pool
        out=[]
        with Pool(workers) as pool:
            for i,res in enumerate(pool.imap(run_one,tasks,chunksize=1),1):
                out.append(res)
                if i%5==0 or i==len(tasks):
                    print(f'  backtest tasks {i}/{len(tasks)}',flush=True)
        return out
    return [run_one(t) for t in tasks]

def run_backtest(data, restored, fc, seeds=range(10), workers=4):
    ctx=make_ctx(data,restored,fc)
    tasks=[(s,1000+seed,ctx) for s in SCENARIOS for seed in seeds]
    results=_run_tasks(tasks,workers)
    return [r for out in results for r in out.values()]

def paired_by_seed(rows, a, b, key, scenarios):
    """Equal-weight fixed scenarios within seed, then resample whole seeds.

    Reusing a seed across scenarios makes those rows dependent. A seed
    contributes once to each bootstrap draw, with all its scenarios intact.
    """
    scenarios = tuple(scenarios)
    values = {}
    for row in rows:
        if row['scenario'] not in scenarios or row['strategy'] not in (a, b):
            continue
        idx = (row['seed'], row['scenario'], row['strategy'])
        if idx in values:
            raise ValueError(f'duplicate paired row: {idx}')
        values[idx] = row[key]
    seeds = sorted({r['seed'] for r in rows})
    if not seeds or not scenarios or len(values) != 2 * len(seeds) * len(scenarios):
        raise ValueError('incomplete strategy x scenario x seed panel')
    d = np.array([[values[seed, sc, a] - values[seed, sc, b] for sc in scenarios]
                  for seed in seeds], dtype=float).mean(axis=1)
    if not np.isfinite(d).all():
        raise ValueError('non-finite paired difference')
    ci = boot = None
    if len(d) > 1:
        se = d.std(ddof=1) / np.sqrt(len(d))
        ci = [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]
        draws = np.random.default_rng(1).choice(d, size=(2000, len(d))).mean(axis=1)
        boot = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(mean_diff=float(d.mean()), ci95=ci, bootstrap_ci95=boot,
                n=len(seeds) * len(scenarios), n_seeds=len(seeds),
                mean_diff_by_seed={str(k): float(v) for k, v in zip(seeds, d)},
                note='Paired within each scenario. Resample seeds as blocks with fixed scenario weights. Simulation uncertainty only.')


def summarize(rows):
    strategies=[s for s in STRATEGIES if any(r['strategy']==s for r in rows)]
    agg={}
    for strat in strategies:
        rs=[r for r in rows if r['strategy']==strat]
        agg[strat]={k:float(np.mean([r[k] for r in rs])) for k in
            ['fill_rate','waste_rate','net_cost','gross_cost','trips','stockout_series_epoch_rate','avg_inventory']}
    by_scen={}
    for scen in SCENARIOS:
        by_scen[scen]={}
        for strat in strategies:
            rs=[r for r in rows if r['scenario']==scen and r['strategy']==strat]
            if rs:
                by_scen[scen][strat]={k:float(np.mean([r[k] for r in rs])) for k in ['fill_rate','waste_rate','net_cost','trips','avg_inventory']}
    def paired(a,b,key,scens=None):
        return paired_by_seed(rows, a, b, key, scens or SCENARIOS)
    pairs=[('B4_full_or','B1_no_restore_indep'),('B4_full_or','B2_restore_indep'),
           ('B4_full_or','B3_restore_joint_notransfer'),
           ('B2_restore_indep','B2_static_profile'),
           ('B2_static_profile','B1_no_restore_indep')]
    paired_out={}
    for a,b in pairs:
        if a in strategies and b in strategies:
            paired_out[f'{a}_vs_{b}']={k:paired(a,b,k) for k in ['net_cost','fill_rate','waste_rate']}
    # transfer value split: balanced vs imbalance scenarios
    transfer_split={}
    for label,scens in [('balanced',BALANCED),('imbalance',IMBALANCE)]:
        transfer_split[label]={k:paired('B4_full_or','B3_restore_joint_notransfer',k,scens)
                               for k in ['net_cost','fill_rate','trips']}
    decision_slices = {}
    for name, group in [('normal', ['normal']),
                        ('excluding_cutoff', [sc for sc in SCENARIOS if sc != 'dc_cutoff_store1'])]:
        decision_slices[name] = {
            baseline: {metric: paired('B4_full_or', baseline, metric, group)
                       for metric in ('net_cost', 'fill_rate')}
            for baseline in ('B2_restore_indep', 'B3_restore_joint_notransfer')}
    solve=[r['solve_time_mean'] for r in rows if 'solve_time_mean' in r]
    return dict(overall=agg,by_scenario=by_scen,paired=paired_out,
                transfer_value_split=transfer_split, decision_slices=decision_slices,
                solve_time_mean=float(np.mean(solve)) if solve else None,
                lp_fallbacks=int(sum(r.get('lp_fallbacks',0) for r in rows)))

def sensitivity(data, restored, fc, seeds=range(3), workers=4):
    """One-factor-at-a-time grid: penalty ratio, transfer cost, shelf life,
    min shipment (MOQ). Normal scenario, B2 vs B4."""
    grids=[('penalty_mult',[1.6,3.0,5.0]),('transfer_mult',[0.5,1.0,2.0]),
           ('shelf_scale',[0.6,1.0,1.6]),('min_shipment',[10,20,40])]
    tasks=[]; keys=[]
    for name,values in grids:
        for v in values:
            ctx=make_ctx(data,restored,fc,params={name:v},
                         only=['B2_restore_indep','B4_full_or'])
            for seed in seeds:
                tasks.append(('normal',2000+seed,ctx)); keys.append((name,str(v)))
    results=_run_tasks(tasks,workers)
    grouped={}
    for (name,v),res in zip(keys,results):
        grouped.setdefault((name,v),[]).append(res)
    out={}
    for (name,v),rows in grouped.items():
        out.setdefault(name,{})[v]={strat:{k:float(np.mean([r[strat][k] for r in rows]))
            for k in ['fill_rate','waste_rate','net_cost','trips']}
            for strat in ['B2_restore_indep','B4_full_or']}
    return out
