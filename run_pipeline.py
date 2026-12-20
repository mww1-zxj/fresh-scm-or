"""End-to-end pipeline: real data -> restoration (k fitted, Masking
auto-selection) -> forecast evaluation + daily rolling forecast ->
ablation backtest (8 scenarios) -> sensitivity -> metrics/charts/docs.

Usage: python3 run_pipeline.py [--parquet PATH] [--seeds N]
       [--skip-sensitivity] [--workers N]
"""
import argparse, json, os, time, csv
import numpy as np
from src.data_real import extract, summary, download
from src.restoration import (Restorer, masking_experiment, masking_patterns,
                             select_restoration_method)
from src.forecast import run_forecast, rolling_epoch_forecast
from src.backtest import run_backtest, summarize, sensitivity
from src.dashboard import render
from src import charts, docs_gen

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--parquet',default='data/frn_train.parquet')
    ap.add_argument('--seeds',type=int,default=10); ap.add_argument('--skip-sensitivity',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args(); t0=time.time()
    os.makedirs('outputs',exist_ok=True); os.makedirs('data',exist_ok=True)
    sha=download(a.parquet)
    data=extract(a.parquet)
    print('data',summary(data),'night_share',data['night_sales_share'],flush=True)
    restorer=Restorer().fit(data)
    print('restorer fitted k',restorer.k,flush=True)
    masking=masking_experiment(data,restorer)
    patterns=masking_patterns(data,restorer)
    method,scores=select_restoration_method(masking)
    print('masking done, auto-selected restoration method',method,scores,
          round(time.time()-t0),flush=True)
    restored=restorer.restore(data,method)
    uplift={m:float(restorer.restore(data,m).sum()/data['observed'].sum())
            for m in ['naive','discard','hourshare','tobit_em_nb','ipw']}
    forecast=run_forecast(data,restored)
    print('forecast eval done',round(time.time()-t0),flush=True)
    fc=rolling_epoch_forecast(data,restored,max_iter=forecast['chosen_max_iter'])
    print('rolling forecast done',fc['mu'].shape,round(time.time()-t0),flush=True)
    rows=run_backtest(data,restored,fc,seeds=range(a.seeds),workers=a.workers)
    bt=summarize(rows)
    print('backtest done',round(time.time()-t0),flush=True)
    json.dump(dict(backtest=bt,masking=masking,forecast=forecast),open('outputs/partial.json','w'),ensure_ascii=False)
    sens={} if a.skip_sensitivity else sensitivity(data,restored,fc,workers=a.workers)
    print('sensitivity done',round(time.time()-t0),flush=True)
    metrics=dict(data={**summary(data),'night_sales_share':data['night_sales_share'],
                       'parquet_sha256':sha,'dates':[data['dates'][0],data['dates'][-1]]},
        restoration_selection=dict(method=method,scores=scores,
            k_fitted=float(restorer.k),k_source=restorer.k_source,
            criterion='masking afternoon WAPE + |BiasPct|/100 (selection window days 60-74)'),
        restoration_uplift=uplift,masking=masking,masking_patterns=patterns,
        forecast=forecast,
        rolling_forecast={k:v for k,v in fc.items() if k not in ('mu','sigma')},
        backtest=bt,sensitivity=sens,
        runtime_sec=time.time()-t0)
    json.dump(metrics,open('outputs/metrics.json','w'),ensure_ascii=False,indent=1)
    with open('outputs/backtest_rows.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*[r.keys() for r in rows])),extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with open('data/sku_master.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data['sku_meta'][0].keys())); w.writeheader(); w.writerows(data['sku_meta'])
    np.savez_compressed('data/extract_core16h.npz',observed=data['observed'],
        stockout=data['stockout'],restored=restored,sku_ids=data['sku_ids'])
    render(metrics,'dashboard.html')
    print('charts',charts.generate())
    docs_gen.generate()
    print(json.dumps(bt['overall'],indent=1)); print('total',round(time.time()-t0),'s')
if __name__=='__main__': main()
