"""Real data base: FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0).
Extract city_id=0, stores [18,235,263], 40 SKUs common to all 3 stores,
core window hours [6:22] only (night stock status is unreliable:
stock_hour6_22_cnt=0 days still show night status=1).
SKU selection and ABC classes use the TRAIN period only (first TRAIN_DAYS
dates): scoring a SKU on full-period volume/stockout would leak the
selection/test period into the sample definition.  ABC is by sales
*volume* contribution: sale_amount is exactly sum(hours_sale) (verified
on the extracted rows, max abs diff ~1e-15) in publisher-scaled units --
the dataset carries no price, so it cannot be revenue, and earlier docs
calling it 销售额 (revenue) were wrong.
hours_sale is publisher-scaled; multiplied by unit_scale=10 -> business units.
Download: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
"""
import os, hashlib
import numpy as np
from .config import CITY_ID, STORE_IDS, N_SKU, UNIT_SCALE, CORE, TRAIN_DAYS

HF_URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet"

def download(dest):
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        urllib.request.urlretrieve(HF_URL, dest)
    h = hashlib.sha256(open(dest,'rb').read()).hexdigest()
    return h

def select_skus(sub, n=N_SKU, train_days=TRAIN_DAYS):
    """Common SKUs ranked by 0.7*volume pct + 0.3*stockout pct, computed on
    the first `train_days` dates only (no selection/test leakage)."""
    dates = sorted(sub.dt.unique().tolist())
    tr = sub[sub.dt.isin(dates[:train_days])]
    g = tr.groupby(['store_id','product_id']).size().unstack(0)
    common = g.dropna(); common = common[(common==train_days).all(axis=1)]
    cs = tr[tr.product_id.isin(common.index)]
    agg = cs.groupby('product_id').agg(volume=('sale_amount','mean'),
            volume_total=('sale_amount','sum'),
            so=('stock_hour6_22_cnt','mean'), cat=('first_category_id','first'),
            cat2=('second_category_id','first'))
    agg['score'] = 0.7*agg.volume.rank(pct=True) + 0.3*agg.so.rank(pct=True)
    chosen = agg.sort_values('score', ascending=False).head(n)
    return chosen, len(common)

def abc_pareto(chosen, a_share=0.70, b_share=0.90):
    """ABC by train-period sales-volume Pareto (sale_amount = sum of
    hours_sale, scaled units, not revenue): A = smallest set of SKUs
    covering >=a_share of train volume, B = next SKUs until >=b_share,
    C = rest.  Returns {product_id: (abc, train_volume_share)}."""
    tot = chosen['volume_total'].sort_values(ascending=False)
    share = tot/tot.sum(); cum = share.cumsum()
    out = {}
    for pid in tot.index:
        prev = cum[pid]-share[pid]
        abc = 'A' if prev < a_share else ('B' if prev < b_share else 'C')
        out[pid] = (abc, float(share[pid]))
    return out

def extract(parquet_path):
    import pyarrow.dataset as ds, pyarrow.compute as pc
    d = ds.dataset(parquet_path)
    filt = (pc.field('city_id')==CITY_ID) & pc.field('store_id').isin(STORE_IDS)
    sub = d.to_table(filter=filt).to_pandas()
    chosen, n_common = select_skus(sub)
    abc = abc_pareto(chosen)
    sku_ids = sorted(chosen.index.tolist())
    sub = sub[sub.product_id.isin(sku_ids)].sort_values(['store_id','product_id','dt'])
    dates = sorted(sub.dt.unique().tolist())
    assert len(dates) == 90
    S, D = 3*N_SKU, 90
    obs = np.zeros((S,D,16)); status = np.zeros((S,D,16),dtype=np.int8)
    cov = {k: np.zeros((S,D)) for k in ['discount','holiday','activity','precpt','temp','humidity','wind']}
    sku_meta = []
    for si, store in enumerate(STORE_IDS):
        for ki, pid in enumerate(sku_ids):
            rows = sub[(sub.store_id==store)&(sub.product_id==pid)].sort_values('dt')
            assert len(rows)==90, (store,pid,len(rows))
            i = si*N_SKU+ki
            obs[i] = np.stack(rows.hours_sale.values)[:,CORE]*UNIT_SCALE
            status[i] = np.stack(rows.hours_stock_status.values)[:,CORE]
            cov['discount'][i]=rows.discount.values; cov['holiday'][i]=rows.holiday_flag.values
            cov['activity'][i]=rows.activity_flag.values; cov['precpt'][i]=rows.precpt.values
            cov['temp'][i]=rows.avg_temperature.values; cov['humidity'][i]=rows.avg_humidity.values
            cov['wind'][i]=rows.avg_wind_level.values
            if si==0:
                r = chosen.loc[pid]
                sku_meta.append(dict(sku=ki, product_id=int(pid), first_category_id=int(r['cat']),
                    second_category_id=int(r['cat2']), mean_daily_volume_scaled=float(r['volume']),
                    mean_stockout_hours=float(r['so']),
                    abc=abc[pid][0], train_volume_share=abc[pid][1]))
    # assumed cost/shelf by category (stated assumption, semi-physical layer)
    rng = np.random.default_rng(7)
    for m in sku_meta:
        c = m['first_category_id']
        m['shelf_days'] = int(1 + (c*7) % 5)          # 1..5 days assumed
        m['cost'] = float(3 + (c*13) % 17 + rng.uniform(0,2))
        m['price'] = float(m['cost']*rng.uniform(1.5,2.1))
    night=np.stack(sub.hours_sale.values)
    night_share=float(np.concatenate([night[:,:6],night[:,22:]],1).sum()/max(night.sum(),1e-9))
    return dict(night_sales_share=night_share, observed=obs.astype(np.float32), stockout=status.astype(bool),
                covariates={k:v.astype(np.float32) for k,v in cov.items()},
                sku_meta=sku_meta, sku_ids=sku_ids, dates=dates, n_common=n_common,
                store_ids=STORE_IDS)

def summary(data):
    obs, so = data['observed'], data['stockout']
    return dict(series=int(obs.shape[0]), days=int(obs.shape[1]), core_hours=16,
        rows=int(obs.size), core_stockout_rate=float(so.mean()),
        mean_units_per_core_hour=float(obs.mean()),
        zero_stockout_day_share=float((~so.any(2)).mean()),
        n_common_skus=int(data['n_common']))
