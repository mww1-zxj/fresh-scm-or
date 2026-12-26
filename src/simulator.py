"""Semi-physical fulfillment simulator on the real demand stream.
Demand = restored real demand (test period) resampled per seed/scenario.
Inventory lots tracked by remaining epochs (FIFO), expiry = full loss.
Transfer decided at epoch start arrives same epoch (0.5-2h < 4h epoch);
DC order lead time 1 epoch (4h) unless scenario delays it.
Costs are stated assumptions (see config/docs), not publisher data."""
import numpy as np
from .config import LANES, MIN_SHIPMENT, HOLDING_RATE, WASTE_DISPOSAL, SHORTAGE_PENALTY_MULT, TERMINAL_CREDIT, AGE_BUCKETS

MAX_R = 40  # remaining-epoch buckets

class Simulator:
    def __init__(self, sku_meta, n_fdc=3, penalty_mult=None, transfer_mult=1.0):
        self.transfer_mult=transfer_mult
        self.meta=sku_meta; self.n_fdc=n_fdc; self.n_sku=len(sku_meta)
        self.S=n_fdc*self.n_sku
        self.cost=np.tile([m['cost'] for m in sku_meta],n_fdc)
        self.price=np.tile([m['price'] for m in sku_meta],n_fdc)
        self.shelf_ep=np.tile([m['shelf_days']*4 for m in sku_meta],n_fdc)
        self.short_pen=(self.price-self.cost)*(SHORTAGE_PENALTY_MULT if penalty_mult is None else penalty_mult)
    def reset(self, init_inv, rng):
        self.lots=np.zeros((self.S,MAX_R))
        for i in range(self.S):
            # spread initial stock over remaining-life buckets
            r=int(self.shelf_ep[i]); w=rng.dirichlet(np.ones(r))
            self.lots[i,:r]=init_inv[i]*w
        self.pending=np.zeros(self.S)  # arrives at next step() start (= OR pending_t0)
        self.pending2=np.zeros(self.S) # arrives one epoch later (= OR pending_t1)
        self.tot=dict(sales=0.,demand=0.,shortage=0.,waste=0.,purchase_cost=0.,
            transfer_cost=0.,holding_cost=0.,shortage_cost=0.,waste_cost=0.,
            trips=0,stockout_epochs=0,series_epochs=0,inv_sum=0.,epochs=0,fifo_violations=0)
        return self
    @property
    def inv(self): return self.lots.sum(1)
    def age_profile(self):
        """AGE_BUCKETS=7 buckets r=1..6 remaining epochs + long (>6), for OR model."""
        prof=np.zeros((self.S,AGE_BUCKETS)); prof[:,:6]=self.lots[:,:6]; prof[:,6]=self.lots[:,6:].sum(1)
        return prof
    def step(self, demand, order, transfer, lead_epochs=1):
        """transfer: dict lane_idx -> per-SKU qty array (K,) executed FIFO
        oldest-first, or per-SKU x age-bucket array (K, AGE_BUCKETS)
        executed lot-exactly as the OR model planned (bucket b = remaining
        b+1 epochs, last bucket = long >6, taken oldest-first within the
        long tail).  Same remaining life into dest either way.
        Returns epoch record."""
        # arrivals
        arr=self.pending.copy(); self.pending=self.pending2.copy(); self.pending2=np.zeros(self.S)
        for i in range(self.S):
            if arr[i]>0: self.lots[i,min(int(self.shelf_ep[i])-1,MAX_R-1)]+=arr[i]
        # transfers
        tcost=0.; trips=0
        for li,(u,v,hrs,fixed,var) in enumerate(LANES):
            q=np.asarray(transfer.get(li,np.zeros(self.n_sku)),float)
            if q.sum()<=0: continue
            trips+=1; tcost+=(fixed+var*q.sum())*self.transfer_mult
            for k in range(self.n_sku):
                src=u*self.n_sku+k; dst=v*self.n_sku+k
                if q.ndim==2:
                    for bb in range(q.shape[1]):
                        need=q[k,bb]
                        cols=range(bb,MAX_R) if bb==AGE_BUCKETS-1 else (bb,)
                        for b in cols:
                            if need<=1e-9: break
                            take=min(self.lots[src,b],need)
                            self.lots[src,b]-=take; self.lots[dst,b]+=take; need-=take
                else:
                    need=q[k]
                    for b in range(MAX_R):
                        if need<=1e-9: break
                        take=min(self.lots[src,b],need)
                        self.lots[src,b]-=take; self.lots[dst,b]+=take; need-=take
        # demand FIFO
        sales=np.minimum(demand,self.inv); rem=sales.copy()
        for b in range(MAX_R):
            take=np.minimum(self.lots[:,b],rem); self.lots[:,b]-=take; rem-=take
        shortage=demand-sales
        # expiry: r=1 bucket leftover, then age
        waste=self.lots[:,0].copy(); self.lots=np.roll(self.lots,-1,axis=1); self.lots[:,-1]=0
        # orders placed now
        order=np.maximum(np.asarray(order,float),0)
        if lead_epochs<=1: self.pending+=order
        else: self.pending2+=order
        hold=float((self.inv*self.cost*HOLDING_RATE).sum())
        rec=dict(sales=float(sales.sum()),demand=float(demand.sum()),
            shortage=float(shortage.sum()),waste=float(waste.sum()),
            purchase_cost=float((order*self.cost).sum()),transfer_cost=float(tcost),
            holding_cost=hold,shortage_cost=float((shortage*self.short_pen).sum()),
            waste_cost=float(waste.sum()*WASTE_DISPOSAL),trips=trips,
            stockout_epochs=int((shortage>0.01).sum()),series_epochs=self.S,
            inv_sum=float(self.inv.sum()),epochs=1)
        for k,v in rec.items(): self.tot[k]+=v
        return rec
    def finalize(self):
        t=self.tot; term=float((self.inv*self.cost*TERMINAL_CREDIT).sum())
        gross=t['purchase_cost']+t['transfer_cost']+t['holding_cost']+t['shortage_cost']+t['waste_cost']
        return dict(fill_rate=t['sales']/max(t['demand'],1e-9),
            stockout_series_epoch_rate=t['stockout_epochs']/max(t['series_epochs'],1),
            waste_rate=t['waste']/max(t['sales']+t['waste'],1e-9),
            waste_units=t['waste'],trips=t['trips'],
            purchase_cost=t['purchase_cost'],transfer_cost=t['transfer_cost'],
            holding_cost=t['holding_cost'],shortage_cost=t['shortage_cost'],
            gross_cost=gross,terminal_credit=term,net_cost=gross-term,
            avg_inventory=t['inv_sum']/max(t['epochs'],1),
            demand_units=t['demand'],sales_units=t['sales'])
