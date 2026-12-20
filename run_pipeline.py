"""End-to-end pipeline. Usage: PYTHONPATH=deps:. python3 run_pipeline.py [--parquet PATH]"""
import argparse, json, os, time, csv
import numpy as np
from src.data_real import extract, summary, download
from src.restoration import Restorer, masking_experiment, masking_patterns
from src.forecast import run_forecast
from src.backtest import run_backtest, summarize, sensitivity
from src.dashboard import render

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--parquet',default='data/frn_train.parquet')
    ap.add_argument('--seeds',type=int,default=10); ap.add_argument('--skip-sensitivity',action='store_true')
    a=ap.parse_args(); t0=time.time()
    os.makedirs('outputs',exist_ok=True); os.makedirs('data',exist_ok=True)
    sha=download(a.parquet)
    data=extract(a.parquet)
    print('data',summary(data),'night_share',data['night_sales_share'],flush=True)
    restorer=Restorer().fit(data)
    restored=restorer.restore(data,'tobit_em_nb')
    uplift={m:float(restorer.restore(data,m).sum()/data['observed'].sum())
            for m in ['naive','discard','hourshare','tobit_em_nb','ipw']}
    masking=masking_experiment(data,restorer)
    patterns=masking_patterns(data,restorer)
    print('masking done',round(time.time()-t0),flush=True)
    forecast=run_forecast(data,restored)
    print('forecast done',round(time.time()-t0),flush=True)
    rows=run_backtest(data,restored,seeds=range(a.seeds),workers=4)
    bt=summarize(rows)
    print('backtest done',round(time.time()-t0),flush=True)
    json.dump(dict(backtest=bt,masking=masking,forecast=forecast),open('outputs/partial.json','w'),ensure_ascii=False)
    sens={} if a.skip_sensitivity else sensitivity(data,restored)
    metrics=dict(data={**summary(data),'night_sales_share':data['night_sales_share'],
                       'parquet_sha256':sha,'dates':[data['dates'][0],data['dates'][-1]]},
        restoration_uplift=uplift,masking=masking,masking_patterns=patterns,
        forecast=forecast,backtest=bt,sensitivity=sens,
        runtime_sec=time.time()-t0)
    json.dump(metrics,open('outputs/metrics.json','w'),ensure_ascii=False,indent=1)
    with open('outputs/backtest_rows.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*[r.keys() for r in rows])),extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with open('data/sku_master.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data['sku_meta'][0].keys())); w.writeheader(); w.writerows(data['sku_meta'])
    np.savez_compressed('data/extract_core16h.npz',observed=data['observed'],
        stockout=data['stockout'],restored=restored,sku_ids=data['sku_ids'])
    render(metrics,'dashboard.html')
    print(json.dumps(bt['overall'],indent=1)); print('total',round(time.time()-t0),'s')
if __name__=='__main__': main()
