"""MPC MILP: multi-warehouse joint replenishment + same-city transfer.
Solver scipy.optimize.milp (HiGHS); LP relaxation fallback counted.
Trip binary z(u->v) is lane-level pooled across SKUs (6 directed lanes),
min shipment also lane-level. Age buckets B=AGE_BUCKETS=7 (remaining
epochs r=1..6 + long), identical to Simulator.age_profile and the docs.

Age conservation is enforced by cumulative FIFO constraints in *both*
directions for every bucket threshold j=0..B-2 (end-of-epoch stock with
remaining life <= j+1 epochs is e_cum_j; start-of-epoch stock is a_*;
transfers are decided per age bucket, trans_in_b / trans_out_b):
  lower: e_cum_j + sales + waste + trans_out_{b<=j+1}
           >= a_cum_{j+1} + trans_in_{b<=j+1}
              (+ arrivals whose end bucket is <= j)
  upper: e_cum_j + trans_out_{1<=b<=j+1} - trans_in_{1<=b<=j+1}
           <= a_{1..j+1} (+ arrivals whose end bucket is in [0, j])
The lower bound alone (the previous formulation) let r=1 stock that
should expire at epoch end persist in the r=1 bucket and satisfy next
epoch's demand, so the optimiser ordered 0 in the minimal case
(init r=1:10, demand 0 then 10, lead 1, order cost 10, shortage 30).
The upper bound is the aging identity: end stock aged <=j+1 can only
come from start buckets 1..j+1 (start r=1 stock is sold, transferred
out, or wasted -- never carried), plus transfers in of matching age
minus transfers out of those same buckets, and fresh arrivals placed at their shelf-life end bucket
min(shelf_ep-2, long), matching Simulator.step, which ages lots one
bucket per epoch and wastes the r=1 leftover.  Together with the waste
cap (waste <= start r=1 + net transfers of r=1) this forces expiry waste
exactly as the simulator does.  Per-bucket transfer-out caps
(trans_out_b <= start bucket b + same-epoch arrival in bucket b, with
no credit for transfers in) also rule out phantom circular transfers
inflating a lane to the minimum shipment or rejuvenating old stock.

Pipeline arrivals are split by epoch: pending_t0 arrives at epoch 0,
pending_t1 at epoch 1 (never merged into epoch 0). DC order lead time is
a model parameter (lead_epochs): an order placed at epoch t enters the
balance at epoch t+lead_epochs. Transfer is decided for the current
epoch only (replanned every epoch) and returned per age bucket so the
simulator executes exactly the lots the optimiser planned to move.
Default mip_rel_gap=0.02: at 8% the solver tolerance swallowed the
marginal transfer benefit entirely (pilot: balanced-scenario trips 0 at
gap 8%, positive at gap 2%). Constraint matrix is built once per
parameter set; per-solve only RHS/bounds change.
"""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import milp, LinearConstraint, Bounds
from .config import (LANES, MIN_SHIPMENT, MAX_SHIPMENT, FDC_CAPACITY,
                     DC_CAP_PER_EPOCH, HOLDING_RATE, WASTE_DISPOSAL,
                     TERMINAL_CREDIT, SHORTAGE_PENALTY_MULT, AGE_BUCKETS)

class ORModel:
    def __init__(self, sku_meta, horizon=4, n_fdc=3, allow_transfer=True,
                 penalty_mult=None, transfer_mult=1.0, min_shipment=None,
                 lead_epochs=1, mip_rel_gap=0.02):
        self.penalty_mult = SHORTAGE_PENALTY_MULT if penalty_mult is None else penalty_mult
        self.transfer_mult = transfer_mult
        self.min_shipment = MIN_SHIPMENT if min_shipment is None else min_shipment
        self.lead_epochs = int(lead_epochs); self.mip_rel_gap = mip_rel_gap
        self.meta = sku_meta; self.H = horizon; self.F = n_fdc; self.K = len(sku_meta)
        self.S = n_fdc * self.K; self.L = len(LANES); self.allow_transfer = allow_transfer
        S, K, L, H = self.S, self.K, self.L, horizon
        self.B = AGE_BUCKETS
        # offsets per epoch; transfer variables are per lane x SKU x age bucket
        self.o_order = 0; self.o_trans = S; self.o_trip = S + L * K * self.B
        self.o_inv = self.o_trip + L
        self.o_sales = self.o_inv + S * self.B; self.o_short = self.o_sales + S
        self.o_waste = self.o_short + S
        self.NV = self.o_waste + S; self.n = self.NV * H
        self.cost = np.tile([m['cost'] for m in sku_meta], n_fdc)
        self.price = np.tile([m['price'] for m in sku_meta], n_fdc)
        self.shelf_ep = np.tile([m['shelf_days'] * 4 for m in sku_meta], n_fdc)
        # age bucket of a fresh arrival at epoch start / epoch end
        self.arr_start_bucket = np.minimum(self.shelf_ep - 1, AGE_BUCKETS - 1)
        self.arr_bucket = np.minimum(self.shelf_ep - 2, AGE_BUCKETS - 1)
        self.short_pen = (self.price - self.cost) * self.penalty_mult
        self._build()
        self.solve_times = []; self.lp_fallbacks = 0

    def _arrival_order_epoch(self, t):
        """Epoch whose DC order arrives at epoch t, or None."""
        src = t - self.lead_epochs
        return src if src >= 0 else None

    def _trans_idx(self, b, li, sku, bucket):
        return b + self.o_trans + (li * self.K + sku) * self.B + bucket

    def _build(self):
        S, K, L, H, NV, B = self.S, self.K, self.L, self.H, self.NV, self.B
        rows = []; cols = []; vals = []; self.rhs_kind = []
        r = 0
        def add(terms, kind):
            nonlocal r
            for c, v in terms: rows.append(r); cols.append(c); vals.append(v)
            self.rhs_kind.append(kind); r += 1
        for t in range(H):
            b = t * NV; arr = self._arrival_order_epoch(t)
            for s in range(S):
                fdc, sku = s // K, s % K
                ab = int(self.arr_bucket[s]); asb = int(self.arr_start_bucket[s])
                lanes_out = [li for li, (u, v, *_ ) in enumerate(LANES) if u == fdc]
                lanes_in = [li for li, (u, v, *_ ) in enumerate(LANES) if v == fdc]
                add([(b + self.o_sales + s, 1), (b + self.o_short + s, 1)],
                    ('demand', t, s))
                # total balance: end_inv + sales + waste + trans_out - trans_in
                #   = start_inv + arrivals(pending RHS + order placed t-lead)
                terms = [(b + self.o_inv + s * B + j, 1) for j in range(B)]
                terms += [(b + self.o_sales + s, 1), (b + self.o_waste + s, 1)]
                if t > 0:
                    pb = (t - 1) * NV
                    terms += [(pb + self.o_inv + s * B + j, -1) for j in range(B)]
                if arr is not None:
                    terms += [(arr * NV + self.o_order + s, -1)]
                for li in lanes_out:
                    terms += [(self._trans_idx(b, li, sku, bb), 1) for bb in range(B)]
                for li in lanes_in:
                    terms += [(self._trans_idx(b, li, sku, bb), -1) for bb in range(B)]
                add(terms, ('balance', t, s))
                # cumulative FIFO/aging, both directions (module docstring)
                for j in range(B - 1):
                    terms = [(b + self.o_inv + s * B + jj, 1) for jj in range(j + 1)]
                    terms += [(b + self.o_sales + s, 1), (b + self.o_waste + s, 1)]
                    for li in lanes_out:
                        terms += [(self._trans_idx(b, li, sku, bb), 1)
                                  for bb in range(j + 2)]
                    for li in lanes_in:
                        terms += [(self._trans_idx(b, li, sku, bb), -1)
                                  for bb in range(j + 2)]
                    if t > 0:
                        pb = (t - 1) * NV
                        terms += [(pb + self.o_inv + s * B + jj, -1)
                                  for jj in range(min(j + 2, B))]
                    if arr is not None and ab <= j:
                        terms += [(arr * NV + self.o_order + s, -1)]
                    add(terms, ('fifo', t, s, j))
                    terms = [(b + self.o_inv + s * B + jj, 1) for jj in range(j + 1)]
                    # Carry-over can only come from non-expiring lots
                    # still present AFTER transfer. Bucket zero expires now.
                    for li in lanes_out:
                        terms += [(self._trans_idx(b, li, sku, bb), 1)
                                  for bb in range(1, j + 2)]
                    for li in lanes_in:
                        terms += [(self._trans_idx(b, li, sku, bb), -1)
                                  for bb in range(1, j + 2)]
                    if t > 0:
                        pb = (t - 1) * NV
                        terms += [(pb + self.o_inv + s * B + jj, -1)
                                  for jj in range(1, min(j + 2, B))]
                    if arr is not None and 0 <= ab <= j:
                        terms += [(arr * NV + self.o_order + s, -1)]
                    add(terms, ('fifo_upper', t, s, j))
                # waste only from r=1 stock (start, transferred in, or a
                # shelf-life-1-epoch arrival expiring the epoch it lands)
                terms = [(b + self.o_waste + s, 1)]
                if t > 0: terms.append(((t - 1) * NV + self.o_inv + s * B, -1))
                for li in lanes_out:
                    terms.append((self._trans_idx(b, li, sku, 0), 1))
                for li in lanes_in:
                    terms.append((self._trans_idx(b, li, sku, 0), -1))
                if arr is not None and ab < 0:
                    terms.append((arr * NV + self.o_order + s, -1))
                add(terms, ('wastecap', t, s))
                # transfer out per age bucket <= start bucket stock +
                # same-epoch arrival in that bucket (no trans_in credit:
                # phantom circular transfers cannot inflate a lane)
                for bb in range(B):
                    terms = [(self._trans_idx(b, li, sku, bb), 1) for li in lanes_out]
                    if t > 0:
                        terms.append(((t - 1) * NV + self.o_inv + s * B + bb, -1))
                    if arr is not None and bb == asb:
                        terms.append((arr * NV + self.o_order + s, -1))
                    add(terms, ('transcap', t, s, bb))
            for li in range(L):
                lane_vars = [(b + self.o_trans + (li * K + k) * B + bb, 1)
                             for k in range(K) for bb in range(B)]
                add(lane_vars + [(b + self.o_trip + li, -MAX_SHIPMENT)],
                    ('tripmax', t, li))
                add(lane_vars + [(b + self.o_trip + li, -self.min_shipment)],
                    ('tripmin', t, li))
            for f in range(self.F):
                terms = []
                for s in range(f * K, (f + 1) * K):
                    terms += [(b + self.o_inv + s * B + j, 1) for j in range(B)]
                add(terms, ('capacity', t, f))
                add([(b + self.o_order + s, 1) for s in range(f * K, (f + 1) * K)],
                    ('dccap_store', t, f))
            add([(b + self.o_order + s, 1) for s in range(S)], ('dccap', t, 0))
        self.A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, self.n))
        self.ncons = r
        # objective (constant)
        c = np.zeros(self.n)
        for t in range(H):
            b = t * NV
            c[b + self.o_order:b + self.o_order + S] = self.cost
            for li, (u, v, hrs, fixed, var) in enumerate(LANES):
                lo = b + self.o_trans + li * K * B
                c[lo:lo + K * B] = var * self.transfer_mult
                c[b + self.o_trip + li] = fixed * self.transfer_mult
            for s in range(S):
                for j in range(B):
                    hold = self.cost[s] * HOLDING_RATE
                    term = 0
                    if t == H - 1:
                        term = -self.cost[s] * TERMINAL_CREDIT * (j / (B - 1))
                    c[b + self.o_inv + s * B + j] = hold + term
            c[b + self.o_short:b + self.o_short + S] = self.short_pen
            c[b + self.o_waste:b + self.o_waste + S] = WASTE_DISPOSAL
        self.c = c
        self.integrality = np.zeros(self.n)
        for t in range(H):
            self.integrality[t * NV + self.o_trip:t * NV + self.o_trip + L] = 1

    def solve(self, demand_fc, init_profile, pending_t0, pending_t1=None,
              dc_cap=DC_CAP_PER_EPOCH, dc_cap_by_store=None, time_limit=20):
        """demand_fc H x S; init_profile S x AGE_BUCKETS;
        pending_t0 S arriving epoch 0, pending_t1 S arriving epoch 1;
        dc_cap_by_store: optional per-store DC order cap (units/epoch).
        Returns (order S, transfer {lane: K x AGE_BUCKETS}, objective)."""
        H, S, NV = self.H, self.S, self.NV
        if pending_t1 is None: pending_t1 = np.zeros(S)
        lb = np.full(self.ncons, -np.inf); ub = np.full(self.ncons, np.inf)
        assert init_profile.shape[1] == self.B, (init_profile.shape, self.B)
        init_total = init_profile.sum(1)
        for i, kind in enumerate(self.rhs_kind):
            name, t = kind[0], kind[1]
            if name == 'demand':
                s = kind[2]; lb[i] = ub[i] = max(demand_fc[t, s], 0)
            elif name == 'balance':
                s = kind[2]
                if t == 0: lb[i] = ub[i] = init_total[s] + pending_t0[s]
                elif t == 1: lb[i] = ub[i] = pending_t1[s]
                else: lb[i] = ub[i] = 0
            elif name == 'fifo':
                s, j = kind[2], kind[3]; ab = self.arr_bucket[s]
                if t == 0:
                    lb[i] = init_profile[s, :j + 2].sum() + (pending_t0[s] if ab <= j else 0)
                elif t == 1:
                    lb[i] = pending_t1[s] if ab <= j else 0
                else: lb[i] = 0
            elif name == 'fifo_upper':
                s, j = kind[2], kind[3]; ab = self.arr_bucket[s]
                if t == 0:
                    ub[i] = init_profile[s, 1:j + 2].sum() + (pending_t0[s] if 0 <= ab <= j else 0)
                elif t == 1:
                    ub[i] = pending_t1[s] if 0 <= ab <= j else 0
                else: ub[i] = 0
            elif name == 'wastecap':
                s = kind[2]; ab = self.arr_bucket[s]
                if t == 0: ub[i] = init_profile[s, 0] + (pending_t0[s] if ab < 0 else 0)
                elif t == 1: ub[i] = pending_t1[s] if ab < 0 else 0
                else: ub[i] = 0
            elif name == 'transcap':
                s, bb = kind[2], kind[3]; asb = self.arr_start_bucket[s]
                if t == 0:
                    ub[i] = init_profile[s, bb] + (pending_t0[s] if bb == asb else 0)
                elif t == 1:
                    ub[i] = pending_t1[s] if bb == asb else 0
                else: ub[i] = 0
            elif name == 'tripmax': ub[i] = 0
            elif name == 'tripmin': lb[i] = 0
            elif name == 'capacity': ub[i] = FDC_CAPACITY[kind[2]]
            elif name == 'dccap': ub[i] = dc_cap
            elif name == 'dccap_store':
                ub[i] = np.inf if dc_cap_by_store is None else dc_cap_by_store[kind[2]]
        ubv = np.full(self.n, np.inf)
        # Transfer is decided for the current epoch only and replanned every
        # epoch (receding horizon); future-epoch transfer/trip variables are
        # fixed at 0, which also cuts the binary count from 6*H to 6.
        for t in range(1, H):
            ubv[t * NV + self.o_trans:t * NV + self.o_trip + self.L] = 0
        if not self.allow_transfer:
            ubv[self.o_trans:self.o_trip + self.L] = 0
        bounds = Bounds(np.zeros(self.n), ubv)
        t0 = time.time()
        res = milp(self.c, integrality=self.integrality, bounds=bounds,
                   constraints=LinearConstraint(self.A, lb, ub),
                   options={'time_limit': time_limit, 'mip_rel_gap': self.mip_rel_gap})
        if not res.success or res.x is None:
            self.lp_fallbacks += 1
            res = milp(self.c, integrality=np.zeros(self.n), bounds=bounds,
                       constraints=LinearConstraint(self.A, lb, ub),
                       options={'time_limit': time_limit})
        self.solve_times.append(time.time() - t0)
        if res.x is None:
            raise RuntimeError(f'OR solve failed (MILP and LP fallback): {res.message}')
        x = np.maximum(res.x, 0)
        order = x[self.o_order:self.o_order + S]
        transfer = {li: x[self.o_trans + li * self.K * self.B:
                          self.o_trans + (li + 1) * self.K * self.B].reshape(self.K, self.B)
                    for li in range(self.L)}
        # clean tiny transfers / enforce min shipment in execution
        for li in list(transfer):
            if transfer[li].sum() < self.min_shipment * 0.98:
                transfer[li] = np.zeros((self.K, self.B))
        return order, transfer, float(res.fun)
