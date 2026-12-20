"""Ablation backtest B0-B5 x 6 scenarios x seeds, paired.
Demand stream: restored real demand, test days 75-84 (10 days), 4 epochs/day.
Seed variation: NB resampling around restored stream + initial stock jitter.
Forecast: pre-test epoch profile (days<75); B1 uses observed-biased profile,
B2+ restored profile, B5 oracle sees realised demand. Semi-physical layer:
costs/capacity/transfer fees are stated assumptions."""
import numpy as np
from .config import DC_CAP_PER_EPOCH, SELECT_END, N_DAYS
from .simulator import Simulator
from .or_model import ORModel

SCENARIOS = {
 'normal':      dict(demand=1.0, fc=1.0, lead=1, dc=1.0, init=1.0),
 'demand_up20': dict(demand=1.2, fc=1.0, lead=1, dc=1.0, init=1.0),
 'heatwave':    dict(demand=1.25, fc=1.08, lead=1, dc=1.0, init=1.0),
 'supply_delay':dict(demand=1.0, fc=1.0, lead=2, dc=0.5, init=1.0),
 'promo':       dict(demand=1.35, fc=1.35, lead=1, dc=1.0, init=1.0),
 'high_stockout':dict(demand=1.1, fc=1.0, lead=1, dc=1.0, init=0.3),
}
STRATEGIES = ['B0_sS_naive','B1_no_restore_indep','B2_restore_indep',
              'B3_restore_joint_notransfer','B4_full_or','B5_oracle']

def epoch_series(hourly):
    """S x D x 16 -> S x (D*4) epochs of 4h."""
    S,D,H=hourly.shape
    return hourly.reshape(S,D,4,4).sum(3).transpose(0,1,2).reshape(S,D*4)

def profiles(data, restored):
    obs_ep=epoch_series(data['observed'].astype(float))
    res_ep=epoch_series(restored.astype(float))
    pre=SELECT_END*4
    # profile by epoch-of-day from pre-test period, per series
    def prof(ep):
        p=np.zeros((ep.shape[0],4))
        for e in range(4): p[:,e]=ep[:,e:pre:4].mean(1)
        return p
    return obs_ep, res_ep, prof(obs_ep), prof(res_ep)

_CACHE={}
def _model(meta,allow,params):
    key=(allow,params.get('penalty_mult'),params.get('transfer_mult',1.0),params.get('min_shipment'),params.get('shelf_scale'))
    if key not in _CACHE:
        _CACHE[key]=ORModel(meta,horizon=4,allow_transfer=allow,penalty_mult=params.get('penalty_mult'),transfer_mult=params.get('transfer_mult',1.0),min_shipment=params.get('min_shipment'))
    m=_CACHE[key]; m.solve_times=[]; m.lp_fallbacks=0; return m
def run_one(args):
    scen_name, seed, ctx = args
    sc=SCENARIOS[scen_name]; rng=np.random.default_rng(seed)
    res_ep=ctx['res_ep']; test=res_ep[:,SELECT_END*4:SELECT_END*4+40]  # S x 40 epochs = 10 test days
    S,T=test.shape
    mean=test*sc['demand']
    k=4.0
    demand=rng.poisson(rng.gamma(k,mean/k)).astype(float)
    daily=test.reshape(S,10,4).sum(2).mean(1)
    init=daily*1.2*sc['init']*rng.lognormal(0,0.25,S)
    fc_prof={'obs':ctx['prof_obs']*sc['fc'],'res':ctx['prof_res']*sc['fc']}
    def fc_series(kind):
        p=fc_prof[kind]; return np.stack([p[:,t%4] for t in range(T+4)],axis=1)
    fc={'obs':fc_series('obs'),'res':fc_series('res')}
    out={}
    params=ctx.get('params',{})
    meta=ctx['sku_meta']
    if params.get('shelf_scale'):
        meta=[dict(m,shelf_days=max(1,round(m['shelf_days']*params['shelf_scale']))) for m in meta]
    for strat in ctx.get('only',STRATEGIES):
        sim=Simulator(meta,penalty_mult=params.get('penalty_mult'),
                      transfer_mult=params.get('transfer_mult',1.0)).reset(init.copy(),np.random.default_rng(seed+999))
        # 10-day burn-in on pre-test restored demand -> realistic age profile
        burn=res_ep[:,SELECT_END*4-40:SELECT_END*4]
        for bt in range(40):
            f=fc['res'][:,bt%4]
            tgt=f+fc['res'][:,(bt+1)%4]+np.sqrt(np.maximum(f,1))
            ip=sim.inv+sim.pending+sim.pending2
            sim.step(burn[:,bt],np.maximum(tgt-ip,0),{},lead_epochs=1)
        sim.tot={k:0. for k in sim.tot}; sim.tot['trips']=0; sim.tot['stockout_epochs']=0; sim.tot['series_epochs']=0; sim.tot['epochs']=0; sim.tot['fifo_violations']=0
        model=None
        if strat in ('B3_restore_joint_notransfer','B4_full_or','B5_oracle'):
            model=_model(meta,strat!='B3_restore_joint_notransfer',params)
        for t in range(T):
            kind='obs' if strat in ('B0_sS_naive','B1_no_restore_indep') else 'res'
            f=fc[kind]
            if model is not None:
                if strat=='B5_oracle':
                    dem_fc=np.stack([demand[:,min(t+h,T-1)] for h in range(4)])
                else:
                    base=np.stack([f[:,t+h] for h in range(4)])
                    # dynamic safety buffer: residual-quantile approx z=0.8, NB var
                    dem_fc=base+0.8*np.sqrt(np.maximum(base*(1+base/4.0),0))
                order,transfer,_=model.solve(dem_fc,sim.age_profile(),sim.pending+sim.pending2,
                                              dc_cap=DC_CAP_PER_EPOCH*sc['dc'])
            else:
                target=f[:,t]+f[:,t+1]+1.0*np.sqrt(np.maximum(f[:,t]+f[:,t+1],1))
                ip=sim.inv+sim.pending+sim.pending2
                if strat=='B0_sS_naive':
                    order=np.where(ip<0.6*target,np.maximum(target-ip,0),0)
                else:
                    order=np.maximum(target-ip,0)
                cap=DC_CAP_PER_EPOCH*sc['dc']
                if order.sum()>cap: order*=cap/order.sum()
                transfer={}
            sim.step(demand[:,t],order,transfer,lead_epochs=sc['lead'])
        r=sim.finalize(); r['scenario']=scen_name; r['seed']=seed; r['strategy']=strat
        if model is not None:
            r['solve_time_mean']=float(np.mean(model.solve_times)); r['lp_fallbacks']=model.lp_fallbacks
        out[strat]=r
    return out

def run_backtest(data, restored, seeds=range(10), workers=4):
    obs_ep,res_ep,prof_obs,prof_res=profiles(data,restored)
    ctx=dict(res_ep=res_ep,prof_obs=prof_obs,prof_res=prof_res,sku_meta=data['sku_meta'])
    tasks=[(s,1000+seed,ctx) for s in SCENARIOS for seed in seeds]
    if workers>1:
        from multiprocessing import Pool
        with Pool(workers) as pool: results=pool.map(run_one,tasks)
    else:
        results=[run_one(t) for t in tasks]
    rows=[r for out in results for r in out.values()]
    return rows

def summarize(rows):
    import collections
    agg={}
    for strat in STRATEGIES:
        rs=[r for r in rows if r['strategy']==strat]
        agg[strat]={k:float(np.mean([r[k] for r in rs])) for k in
            ['fill_rate','waste_rate','net_cost','gross_cost','trips','stockout_series_epoch_rate','avg_inventory']}
    by_scen={}
    for scen in SCENARIOS:
        by_scen[scen]={}
        for strat in STRATEGIES:
            rs=[r for r in rows if r['scenario']==scen and r['strategy']==strat]
            by_scen[scen][strat]={k:float(np.mean([r[k] for r in rs])) for k in ['fill_rate','waste_rate','net_cost','trips']}
    # paired B4 vs B1 / B2 / B3
    def paired(a,b,key):
        diffs=[]
        for scen in SCENARIOS:
            for seed in sorted(set(r['seed'] for r in rows)):
                ra=[r for r in rows if r['scenario']==scen and r['seed']==seed and r['strategy']==a][0]
                rb=[r for r in rows if r['scenario']==scen and r['seed']==seed and r['strategy']==b][0]
                diffs.append(ra[key]-rb[key])
        d=np.array(diffs); se=d.std(ddof=1)/np.sqrt(len(d))
        rng=np.random.default_rng(1)
        boots=[np.mean(rng.choice(d,len(d),replace=True)) for _ in range(2000)]
        return dict(mean_diff=float(d.mean()),ci95=[float(d.mean()-1.96*se),float(d.mean()+1.96*se)],
                    bootstrap_ci95=[float(np.quantile(boots,0.025)),float(np.quantile(boots,0.975))],n=int(len(d)),
                    note='seed/scenario paired CI; does not represent business variance across periods')
    paired_out={f'B4_vs_{b}':{k:paired('B4_full_or',b,k) for k in ['net_cost','fill_rate','waste_rate']}
                for b in ['B1_no_restore_indep','B2_restore_indep','B3_restore_joint_notransfer']}
    rng=np.random.default_rng(0)
    for key in paired_out:
        for metric in paired_out[key]:
            pass
    solve=[r['solve_time_mean'] for r in rows if 'solve_time_mean' in r]
    return dict(overall=agg,by_scenario=by_scen,paired=paired_out,
                solve_time_mean=float(np.mean(solve)) if solve else None,
                lp_fallbacks=int(sum(r.get('lp_fallbacks',0) for r in rows)))

def sensitivity(data, restored, seeds=range(3)):
    """One-factor-at-a-time grid: penalty ratio, transfer cost, shelf life,
    min shipment (MOQ). Normal scenario, B2 vs B4 only via full run filtered."""
    obs_ep,res_ep,prof_obs,prof_res=profiles(data,restored)
    grids=[('penalty_mult',[1.6,3.0,5.0]),('transfer_mult',[0.5,1.0,2.0]),
           ('shelf_scale',[0.6,1.0,1.6]),('min_shipment',[10,20,40])]
    out={}
    for name,values in grids:
        out[name]={}
        for v in values:
            ctx=dict(res_ep=res_ep,prof_obs=prof_obs,prof_res=prof_res,
                     sku_meta=data['sku_meta'],params={name:v},only=['B2_restore_indep','B4_full_or'])
            rows=[]
            for seed in seeds:
                r=run_one(('normal',2000+seed,ctx))
                rows.append(r)
            out[name][str(v)]={strat:{k:float(np.mean([r[strat][k] for r in rows]))
                for k in ['fill_rate','waste_rate','net_cost','trips']}
                for strat in ['B2_restore_indep','B4_full_or']}
    return out
