"""End-to-end pipeline: real data -> restoration (k fitted, Masking
auto-selection) -> forecast evaluation + daily rolling forecast ->
ablation backtest (8 scenarios) -> sensitivity -> metrics/charts/docs.

Usage: python3 run_pipeline.py [--parquet PATH] [--seeds N]
       [--skip-sensitivity] [--workers N] [--resume]
--resume reuses outputs/checkpoint_stage1.{json,npz} (restoration +
forecast + rolling forecast) and outputs/checkpoint_backtest_age_v2.json /
checkpoint_sensitivity_age_v2.json when present, so an interrupted multi-hour
run does not restart from zero.  Checkpoints are written on every run.
"""
import argparse, json, os, platform, time, csv
import numpy as np
from src.data_real import extract, summary, download
from src.restoration import (Restorer, masking_experiment, masking_patterns,
                             select_restoration_method)
from src.forecast import run_forecast, rolling_epoch_forecast
from src.backtest import run_backtest, summarize, sensitivity
from src.dashboard import render
from src import charts, docs_gen

CK1_JSON = 'outputs/checkpoint_stage1.json'
CK1_NPZ = 'outputs/checkpoint_stage1.npz'
CK_BT = 'outputs/checkpoint_backtest_age_v2.json'
CK_SENS = 'outputs/checkpoint_sensitivity_age_v2.json'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parquet', default='data/frn_train.parquet')
    ap.add_argument('--seeds', type=int, default=10); ap.add_argument('--skip-sensitivity', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(); t0 = time.time()
    os.makedirs('outputs', exist_ok=True); os.makedirs('data', exist_ok=True)
    sha = download(a.parquet)
    data = extract(a.parquet)
    print('data', summary(data), 'night_share', data['night_sales_share'], flush=True)
    if a.resume and os.path.exists(CK1_JSON) and os.path.exists(CK1_NPZ):
        ck = json.load(open(CK1_JSON)); z = np.load(CK1_NPZ)
        assert ck['parquet_sha256'] == sha, 'checkpoint parquet mismatch'
        masking, patterns = ck['masking'], ck['masking_patterns']
        method, scores = ck['method'], ck['scores']
        forecast, uplift = ck['forecast'], ck['uplift']
        k_fitted, k_source = ck['k_fitted'], ck['k_source']
        restored = z['restored']
        fc = dict(mu_by_origin=z['mu_by_origin'], sigma_by_origin=z['sigma_by_origin'],
                  **ck['rolling_forecast'])
        print('resumed stage1 checkpoint: method', method, flush=True)
    else:
        restorer = Restorer().fit(data)
        print('restorer fitted k', restorer.k, flush=True)
        masking = masking_experiment(data, restorer)
        patterns = masking_patterns(data, restorer)
        method, scores = select_restoration_method(masking)
        print('masking done, auto-selected restoration method', method, scores,
              round(time.time() - t0), flush=True)
        restored = restorer.restore(data, method)
        uplift = {m: float(restorer.restore(data, m).sum() / data['observed'].sum())
                  for m in ['naive', 'discard', 'hourshare', 'tobit_em_nb', 'ipw']}
        forecast = run_forecast(data, restored)
        print('forecast eval done', round(time.time() - t0), flush=True)
        fc = rolling_epoch_forecast(data, restored, max_iter=forecast['chosen_max_iter'])
        print('rolling forecast done (S x origins x epochs)', fc['mu_by_origin'].shape,
              round(time.time() - t0), flush=True)
        k_fitted, k_source = float(restorer.k), restorer.k_source
        json.dump(dict(parquet_sha256=sha, masking=masking, masking_patterns=patterns,
                       method=method, scores=scores, forecast=forecast, uplift=uplift,
                       k_fitted=k_fitted, k_source=k_source,
                       rolling_forecast={k: v for k, v in fc.items()
                                         if k not in ('mu_by_origin', 'sigma_by_origin')}),
                  open(CK1_JSON, 'w'), ensure_ascii=False)
        np.savez_compressed(CK1_NPZ, restored=restored,
                            mu_by_origin=fc['mu_by_origin'],
                            sigma_by_origin=fc['sigma_by_origin'])
        print('stage1 checkpoint written', round(time.time() - t0), flush=True)
    cache_key = dict(source=sha, seeds=a.seeds, method=method, model='age_v2')
    if a.resume and os.path.exists(CK_BT) and json.load(open(CK_BT)).get('key') == cache_key:
        rows = json.load(open(CK_BT))['rows']
        print('resumed backtest checkpoint:', len(rows), 'rows', flush=True)
    else:
        rows = run_backtest(data, restored, fc, seeds=range(a.seeds), workers=a.workers)
        json.dump(dict(rows=rows, key=cache_key), open(CK_BT, 'w'), ensure_ascii=False)
    bt = summarize(rows)
    print('backtest done', round(time.time() - t0), flush=True)
    json.dump(dict(backtest=bt, masking=masking, forecast=forecast),
              open('outputs/partial.json', 'w'), ensure_ascii=False)
    if a.skip_sensitivity:
        sens = {}
    elif a.resume and os.path.exists(CK_SENS) and json.load(open(CK_SENS)).get('key') == cache_key:
        sens = json.load(open(CK_SENS))['values']
        print('resumed sensitivity checkpoint', flush=True)
    else:
        sens = sensitivity(data, restored, fc, workers=a.workers)
        json.dump(dict(values=sens, key=cache_key), open(CK_SENS, 'w'), ensure_ascii=False)
    print('sensitivity done', round(time.time() - t0), flush=True)
    metrics = dict(data={**summary(data), 'night_sales_share': data['night_sales_share'],
                         'parquet_sha256': sha, 'dates': [data['dates'][0], data['dates'][-1]]},
        restoration_selection=dict(method=method, scores=scores,
            k_fitted=k_fitted, k_source=k_source,
            criterion='masking afternoon WAPE + |BiasPct|/100 (selection window days 60-74)'),
        restoration_uplift=uplift, masking=masking, masking_patterns=patterns,
        forecast=forecast,
        rolling_forecast={k: v for k, v in fc.items()
                          if k not in ('mu_by_origin', 'sigma_by_origin')},
        backtest=bt, sensitivity=sens,
        environment=dict(python=platform.python_version(),
            **{m: __import__(m).__version__ for m in
               ('numpy', 'scipy', 'sklearn', 'pandas', 'pyarrow', 'matplotlib')}),
        runtime_sec=time.time() - t0)
    json.dump(metrics, open('outputs/metrics.json', 'w'), ensure_ascii=False, indent=1)
    with open('outputs/backtest_rows.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*[r.keys() for r in rows])),
                           extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with open('data/sku_master.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data['sku_meta'][0].keys()))
        w.writeheader(); w.writerows(data['sku_meta'])
    np.savez_compressed('data/extract_core16h.npz', observed=data['observed'],
        stockout=data['stockout'], restored=restored, sku_ids=data['sku_ids'])
    render(metrics, 'dashboard.html')
    print('charts', charts.generate())
    docs_gen.generate()
    print(json.dumps(bt['overall'], indent=1)); print('total', round(time.time() - t0), 's')

if __name__ == '__main__':
    main()
