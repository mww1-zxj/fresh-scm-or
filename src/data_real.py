"""Real data base: FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0).
Extract city_id=0, stores [18,235,263], 40 SKUs common to all 3 stores with
full 90-day attendance, core window hours [6:22] only (night stock status is
unreliable: stock_hour6_22_cnt=0 days still show night status=1).
hours_sale is publisher-scaled; multiplied by unit_scale=10 -> business units.
Download: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
"""
import os, hashlib
import numpy as np
from .config import CITY_ID, STORE_IDS, N_SKU, UNIT_SCALE, CORE

HF_URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet"

def download(dest):
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        urllib.request.urlretrieve(HF_URL, dest)
    h = hashlib.sha256(open(dest,'rb').read()).hexdigest()
    return h

def select_skus(sub, n=N_SKU):
    """Common full-attendance SKUs ranked by 0.7*sales pct + 0.3*stockout pct."""
    g = sub.groupby(['store_id','product_id']).size().unstack(0)
    common = g.dropna(); common = common[(common==90).all(axis=1)]
    cs = sub[sub.product_id.isin(common.index)]
    agg = cs.groupby('product_id').agg(sales=('sale_amount','mean'),
            so=('stock_hour6_22_cnt','mean'), cat=('first_category_id','first'),
            cat2=('second_category_id','first'))
    agg['score'] = 0.7*agg.sales.rank(pct=True) + 0.3*agg.so.rank(pct=True)
    chosen = agg.sort_values('score', ascending=False).head(n)
    return chosen, len(common)

def extract(parquet_path):
    import pyarrow.dataset as ds, pyarrow.compute as pc
    d = ds.dataset(parquet_path)
    filt = (pc.field('city_id')==CITY_ID) & pc.field('store_id').isin(STORE_IDS)
    sub = d.to_table(filter=filt).to_pandas()
    chosen, n_common = select_skus(sub)
    sku_ids = sorted(chosen.index.tolist())
    sub = sub[sub.product_id.isin(sku_ids)].sort_values(['store_id','product_id','dt'])
    dates = sorted(sub.dt.unique().tolist())
    assert len(dates) == 90
    S, D = N_FDC if False else 3*N_SKU, 90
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
                    second_category_id=int(r['cat2']), mean_daily_sales_scaled=float(r['sales']),
                    mean_stockout_hours=float(r['so'])))
    # assumed cost/shelf by category (stated assumption, semi-physical layer)
    rng = np.random.default_rng(7)
    for m in sku_meta:
        c = m['first_category_id']
        m['shelf_days'] = int(1 + (c*7) % 5)          # 1..5 days assumed
        m['cost'] = float(3 + (c*13) % 17 + rng.uniform(0,2))
        m['price'] = float(m['cost']*rng.uniform(1.5,2.1))
        m['abc'] = 'A' if m['sku']%5 in (0,1) else ('B' if m['sku']%5 in (2,3) else 'C')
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
