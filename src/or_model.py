"""MPC MILP: multi-warehouse joint replenishment + same-city transfer.
Solver scipy.optimize.milp (HiGHS); LP relaxation fallback counted.
Trip binary z(u->v) is lane-level pooled across SKUs (6 directed lanes),
min shipment also lane-level. Age buckets r=1..6 remaining epochs + long;
cumulative FIFO constraints force oldest stock to be sold/wasted first.
Constraint matrix is built once; per-solve only RHS/objective bounds change.
"""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import milp, LinearConstraint, Bounds
from .config import LANES, MIN_SHIPMENT, MAX_SHIPMENT, FDC_CAPACITY, DC_CAP_PER_EPOCH, HOLDING_RATE, WASTE_DISPOSAL, TERMINAL_CREDIT, SHORTAGE_PENALTY_MULT

class ORModel:
    def __init__(self, sku_meta, horizon=4, n_fdc=3, allow_transfer=True, penalty_mult=None, transfer_mult=1.0, min_shipment=None):
        self.penalty_mult=SHORTAGE_PENALTY_MULT if penalty_mult is None else penalty_mult
        self.transfer_mult=transfer_mult; self.min_shipment=MIN_SHIPMENT if min_shipment is None else min_shipment
        self.meta=sku_meta; self.H=horizon; self.F=n_fdc; self.K=len(sku_meta)
        self.S=n_fdc*self.K; self.L=len(LANES); self.allow_transfer=allow_transfer
        S,K,L,H=self.S,self.K,self.L,horizon
        # offsets per epoch
        self.o_order=0; self.o_trans=S; self.o_trip=S+L*K; self.B=4; self.o_inv=S+L*K+L
        self.o_sales=self.o_inv+S*self.B; self.o_short=self.o_sales+S; self.o_waste=self.o_short+S
        self.NV=self.o_waste+S; self.n=self.NV*H
        self.cost=np.tile([m['cost'] for m in sku_meta],n_fdc)
        self.price=np.tile([m['price'] for m in sku_meta],n_fdc)
        self.shelf_ep=np.tile([m['shelf_days']*4 for m in sku_meta],n_fdc)
        self.short_pen=(self.price-self.cost)*self.penalty_mult
        self._build()
        self.solve_times=[]; self.lp_fallbacks=0
    def _build(self):
        S,K,L,H,NV=self.S,self.K,self.L,self.H,self.NV
        rows=[];cols=[];vals=[]; self.rhs_kind=[]  # (kind, epoch, series/lane)
        r=0
        def add(terms,kind):
            nonlocal r
            for c,v in terms: rows.append(r);cols.append(c);vals.append(v)
            self.rhs_kind.append(kind); r+=1
        for t in range(H):
            b=t*NV
            for s in range(S):
                add([(b+self.o_sales+s,1),(b+self.o_short+s,1)],('demand',t,s))
                # total balance
                terms=[(b+self.o_inv+s*self.B+j,1) for j in range(self.B)]
                terms+=[(b+self.o_sales+s,1),(b+self.o_waste+s,1)]
                if t>0:
                    pb=(t-1)*NV
                    terms+=[(pb+self.o_inv+s*self.B+j,-1) for j in range(self.B)]
                    terms+=[(pb+self.o_order+s,-1)]
                # transfer net: out +, in -
                fdc,sku=s//K,s%K
                for li,(u,v,_,_,_) in enumerate(LANES):
                    if u==fdc: terms.append((b+self.o_trans+li*K+sku,1))
                    if v==fdc: terms.append((b+self.o_trans+li*K+sku,-1))
                add(terms,('balance',t,s))
                # cumulative FIFO/aging: end_cum_j + sales + waste >= start_cum_{j+1}
                for j in range(self.B-1):
                    terms=[(b+self.o_inv+s*self.B+jj,1) for jj in range(j+1)]
                    terms+=[(b+self.o_sales+s,1),(b+self.o_waste+s,1)]
                    for li,(u,v,_,_,_) in enumerate(LANES):
                        if u==s//K: terms.append((b+self.o_trans+li*K+s%K,1))
                    if t>0:
                        pb=(t-1)*NV
                        terms+=[(pb+self.o_inv+s*self.B+jj,-1) for jj in range(min(j+2,self.B))]
                    add(terms,('fifo',t,s,j))
                # waste only from r=1 stock (+transfer in)
                terms=[(b+self.o_waste+s,1)]
                if t>0: terms.append(((t-1)*NV+self.o_inv+s*self.B,-1))
                for li,(u,v,_,_,_) in enumerate(LANES):
                    if v==fdc: terms.append((b+self.o_trans+li*K+sku,-1))
                add(terms,('wastecap',t,s))
                # transfer out <= start stock + arrivals + transfer in
                terms=[]
                for li,(u,v,_,_,_) in enumerate(LANES):
                    if u==fdc: terms.append((b+self.o_trans+li*K+sku,1))
                    if v==fdc: terms.append((b+self.o_trans+li*K+sku,-1))
                if t>0:
                    pb=(t-1)*NV
                    terms+=[(pb+self.o_inv+s*self.B+j,-1) for j in range(self.B)]
                    terms+=[(pb+self.o_order+s,-1)]
                add(terms,('transcap',t,s))
            for li in range(L):
                add([(b+self.o_trans+li*K+k,1) for k in range(K)]+[(b+self.o_trip+li,-MAX_SHIPMENT)],('tripmax',t,li))
                add([(b+self.o_trans+li*K+k,1) for k in range(K)]+[(b+self.o_trip+li,-self.min_shipment)],('tripmin',t,li))
            for f in range(self.F):
                terms=[]
                for s in range(f*K,(f+1)*K):
                    terms+=[(b+self.o_inv+s*self.B+j,1) for j in range(self.B)]
                add(terms,('capacity',t,f))
            add([(b+self.o_order+s,1) for s in range(S)],('dccap',t,0))
        self.A=sparse.csr_matrix((vals,(rows,cols)),shape=(r,self.n))
        self.ncons=r
        # objective (constant)
        c=np.zeros(self.n)
        for t in range(H):
            b=t*NV
            c[b+self.o_order:b+self.o_order+S]=self.cost
            for li,(u,v,hrs,fixed,var) in enumerate(LANES):
                c[b+self.o_trans+li*K:b+self.o_trans+(li+1)*K]=var*self.transfer_mult
                c[b+self.o_trip+li]=fixed*self.transfer_mult
            for s in range(S):
                for j in range(self.B):
                    hold=self.cost[s]*HOLDING_RATE
                    term=0
                    if t==H-1:
                        term=-self.cost[s]*TERMINAL_CREDIT*(j/(self.B-1))  # older stock worth less
                    c[b+self.o_inv+s*self.B+j]=hold+term
            c[b+self.o_short:b+self.o_short+S]=self.short_pen
            c[b+self.o_waste:b+self.o_waste+S]=WASTE_DISPOSAL
        self.c=c
        self.integrality=np.zeros(self.n)
        for t in range(H):
            self.integrality[t*NV+self.o_trip:t*NV+self.o_trip+L]=1
    def solve(self, demand_fc, init_profile, pending, dc_cap=DC_CAP_PER_EPOCH, time_limit=20):
        """demand_fc H x S; init_profile S x 7; pending S arriving epoch0."""
        H,S,NV=self.H,self.S,self.NV
        lb=np.full(self.ncons,-np.inf); ub=np.full(self.ncons,np.inf)
        if init_profile.shape[1]>self.B:
            init_profile=np.concatenate([init_profile[:,:self.B-1],init_profile[:,self.B-1:].sum(1,keepdims=True)],axis=1)
        init_total=init_profile.sum(1)
        for i,kind in enumerate(self.rhs_kind):
            name,t=kind[0],kind[1]
            if name=='demand':
                s=kind[2]; lb[i]=ub[i]=max(demand_fc[t,s],0)
            elif name=='balance':
                s=kind[2]
                if t==0: lb[i]=ub[i]=init_total[s]+pending[s]
                else: lb[i]=ub[i]=0
            elif name=='fifo':
                s,j=kind[2],kind[3]
                lb[i]=init_profile[s,:j+2].sum() if t==0 else 0
            elif name=='wastecap':
                s=kind[2]; ub[i]=init_profile[s,0] if t==0 else 0
            elif name=='transcap':
                s=kind[2]; ub[i]=init_total[s]+pending[s] if t==0 else 0
            elif name=='tripmax': ub[i]=0
            elif name=='tripmin': lb[i]=0
            elif name=='capacity': ub[i]=FDC_CAPACITY[kind[2]]
            elif name=='dccap': ub[i]=dc_cap
        bounds=Bounds(np.zeros(self.n),np.full(self.n,np.inf))
        if not self.allow_transfer:
            ubv=np.full(self.n,np.inf)
            for t in range(H):
                ubv[t*NV+self.o_trans:t*NV+self.o_trip+self.L]=0
            bounds=Bounds(np.zeros(self.n),ubv)
        t0=time.time()
        res=milp(self.c,integrality=self.integrality,bounds=bounds,
                 constraints=LinearConstraint(self.A,lb,ub),
                 options={'time_limit':time_limit,'mip_rel_gap':0.08})
        if not res.success or res.x is None:
            self.lp_fallbacks+=1
            res=milp(self.c,integrality=np.zeros(self.n),bounds=bounds,
                     constraints=LinearConstraint(self.A,lb,ub),
                     options={'time_limit':time_limit})
        self.solve_times.append(time.time()-t0)
        x=np.maximum(res.x,0)
        order=x[self.o_order:self.o_order+S]
        transfer={li:x[self.o_trans+li*self.K:self.o_trans+(li+1)*self.K] for li in range(self.L)}
        # clean tiny transfers / enforce min shipment in execution
        for li in list(transfer):
            if transfer[li].sum()<self.min_shipment*0.98: transfer[li]=np.zeros(self.K)
        return order, transfer, float(res.fun)
