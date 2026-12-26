"""Hourly quantile/mean forecasting, expanding window, selection/test split.
Origins: selection days 60,67 (forecast 7d each); pure test days 76,83.
Restorer is fit on days<60 only, before every origin. Targets: restored
series (estimate) vs observed; evaluation on uncensored hours (observed =
truth there) plus all hours vs restored pseudo-truth, labelled as such.
Weather features are lagged 7 days (features.build_features default);
run_forecast additionally reports a weather ablation (lag7 production vs
no-weather control vs target-day actual weather as a labelled leaky
upper bound that is never used for decisions).

rolling_epoch_forecast() is the production path consumed by the backtest:
for each test day (forecast origin) it refits (expanding window, train <
origin day) a Poisson mean model and a P90 quantile model on the restored
series, predicts that day and the next (MPC horizon spill-over), and
aggregates hours to 4h epochs.  Forecasts are stored *by origin* --
mu_by_origin[s, j, e] is the forecast issued at the start of day
first_day+j for the e-th epoch from that origin (e=0..7, covering the
origin day and the next).  A later origin never overwrites an earlier
origin's forecast: a decision taken on day d must use the version issued
on day d, including for its horizon spill-over into day d+1.  (The
previous flat target-indexed array let origin d+1 overwrite the day-d+1
forecast that day-d decisions had already consumed, leaking day-d
realised demand into day-d decisions.)  sigma_epoch comes from the
P90-mean spread, aggregated by root-sum-of-squares over the 4 hours of
an epoch.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .features import build_features
from .restoration import wape, bias_pct, _fit
from .config import SELECT_END

Z90 = 1.2816  # standard-normal 90th percentile
EPOCHS_PER_ORIGIN = 8  # origin day + next day, 4 epochs each

def pinball(y, p, q):
    d = y - p; return float(np.mean(np.maximum(q * d, (q - 1) * d)))

def _fit_q(X, y, mask, q, seed=0, max_iter=250):
    m = HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=max_iter,
        learning_rate=0.06, categorical_features=[0, 1, 2, 3], random_state=seed)
    idx = np.where(mask)[0]; m.fit(X[idx], np.maximum(y[idx], 0)); return m

def _origin_eval(X, t, sof, y_obs, y_res, origin, max_iter, target):
    train = t < origin; ev = (t >= origin) & (t < origin + 7)
    y = y_res if target == 'restored' else y_obs
    p50 = np.maximum(_fit_q(X, y, train, 0.5, 1, max_iter).predict(X), 0)
    p90 = np.maximum(_fit_q(X, y, train, 0.9, 2, max_iter).predict(X), 0)
    unc = ev & ~sof
    return dict(wape_uncensored=wape(y_obs[unc], p50[unc]),
        bias_uncensored_pct=bias_pct(y_obs[unc], p50[unc]),
        pinball50_uncensored=pinball(y_obs[unc], p50[unc], 0.5),
        pinball90_uncensored=pinball(y_obs[unc], p90[unc], 0.9),
        coverage90_uncensored=float((y_obs[unc] <= p90[unc]).mean()),
        wape_vs_restored_all=wape(y_res[ev], p50[ev]),
        censored_bias_vs_restored_pct=bias_pct(y_res[ev & sof], p50[ev & sof]))

def _arrays(data, restored, weather='lag7'):
    obs = data['observed'].astype(float); so = data['stockout']; S, D, H = obs.shape
    X, _ = build_features(data, restored, weather=weather)
    t = np.tile(np.repeat(np.arange(D), H), (S, 1)).reshape(-1)
    return X, t, so.reshape(-1), obs.reshape(-1), restored.reshape(-1).astype(float)

def select_max_iter(data, restored, candidates=(150, 300), origins=(60, 67)):
    """Selection-window-only choice of max_iter (never reads test days)."""
    X, t, sof, y_obs, y_res = _arrays(data, restored)
    sel = {}
    for cfg in candidates:
        rs = [_origin_eval(X, t, sof, y_obs, y_res, o, cfg, 'restored') for o in origins]
        sel[cfg] = float(np.mean([r['wape_uncensored'] for r in rs]))
    return min(sel, key=sel.get), sel

def run_forecast(data, restored):
    obs = data['observed'].astype(float); so = data['stockout']; S, D, H = obs.shape
    X, t, sof, y_obs, y_res = _arrays(data, restored)          # lag7 production
    best, sel = select_max_iter(data, restored)
    def agg(rs): return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    sel_lag7 = agg([_origin_eval(X, t, sof, y_obs, y_res, o, best, 'restored')
                    for o in (60, 67)])
    test_res = agg([_origin_eval(X, t, sof, y_obs, y_res, o, best, 'restored')
                    for o in (76, 83)])
    test_obs = agg([_origin_eval(X, t, sof, y_obs, y_res, o, best, 'observed')
                    for o in (76, 83)])
    # weather ablation at the chosen max_iter, restored target: production
    # lag7 vs no-weather control vs target-day actual weather (leaky upper
    # bound, reported only to size what the old feature set was borrowing).
    weather_ablation = {'lag7_production': dict(selection=sel_lag7, test=test_res)}
    for mode, label in (('none', 'none_control'),
                        ('actual', 'actual_leaky_upper_bound')):
        Xw, tw, sofw, y_obsw, y_resw = _arrays(data, restored, weather=mode)
        weather_ablation[label] = dict(
            selection=agg([_origin_eval(Xw, tw, sofw, y_obsw, y_resw, o, best,
                                        'restored') for o in (60, 67)]),
            test=agg([_origin_eval(Xw, tw, sofw, y_obsw, y_resw, o, best,
                                   'restored') for o in (76, 83)]))
    # seasonal naive baseline on test origins (lag 7d restored)
    lag = np.zeros_like(restored); lag[:, 7:] = restored[:, :-7]
    ev_days = np.concatenate([np.arange(76, 83), np.arange(83, 90)])
    m = np.zeros((S, D, H), bool); m[:, ev_days] = True; unc = m & ~so
    naive = dict(wape_uncensored=wape(obs[unc], lag[unc].astype(float)))
    return dict(selection_wape_by_max_iter={str(k): v for k, v in sel.items()},
                chosen_max_iter=int(best), test_restored_target=test_res,
                test_observed_target=test_obs, seasonal_naive=naive,
                weather='lag7 (precpt/temp/humidity lagged 7 days; actual '
                        'target-day weather only in the labelled leaky '
                        'upper-bound ablation)',
                weather_ablation=weather_ablation)

def rolling_epoch_forecast(data, restored, first_day=SELECT_END, n_days=10,
                           max_iter=150):
    """Daily rolling refits for the backtest test window, versioned by origin.

    For origin day d in [first_day, first_day+n_days): fit Poisson mean +
    P90 quantile on restored hours with day < d, predict days d and d+1.
    Returns dict with mu_by_origin/sigma_by_origin arrays of shape
    (S, n_days, 8) in 4h epochs (epoch 0 = first epoch of the origin day),
    plus provenance metadata.  No target-indexed flat array is returned:
    consumers must pick the version issued at or before their decision
    epoch (see backtest.forecast_window), so a fresher origin can never
    rewrite the forecast an earlier decision consumed.
    """
    S, D, H = restored.shape
    X, _ = build_features(data, restored)
    t = np.tile(np.repeat(np.arange(D), H), (S, 1)).reshape(-1)
    y = restored.reshape(-1).astype(float)
    mu_h = np.zeros((S, n_days, 2, H)); sig_h = np.zeros((S, n_days, 2, H))
    for j in range(n_days):
        origin = first_day + j
        train = t < origin
        mu_model = _fit(X, y, train, seed=11, max_iter=max_iter)
        p90_model = _fit_q(X, y, train, 0.9, seed=12, max_iter=max_iter)
        for k, dd in enumerate((origin, origin + 1)):
            rows = (t == dd)
            mu = np.maximum(mu_model.predict(X[rows]), 0).reshape(S, H)
            p90 = np.maximum(p90_model.predict(X[rows]), 0).reshape(S, H)
            mu_h[:, j, k] = mu
            sig_h[:, j, k] = np.maximum(p90 - mu, 0) / Z90
    # aggregate 16 core hours -> 4 epochs of 4h; sigma by root-sum-of-squares
    mu_ep = mu_h.reshape(S, n_days, 2, 4, 4).sum(4).reshape(S, n_days, EPOCHS_PER_ORIGIN)
    sig_ep = np.sqrt((sig_h.reshape(S, n_days, 2, 4, 4) ** 2).sum(4)).reshape(
        S, n_days, EPOCHS_PER_ORIGIN)
    return dict(mu_by_origin=mu_ep, sigma_by_origin=sig_ep,
                first_day=int(first_day), n_days=int(n_days),
                epochs_per_origin=EPOCHS_PER_ORIGIN,
                max_iter=int(max_iter),
                method='daily rolling refit (train<origin): Poisson mean + P90 '
                       'quantile on restored series, weather lagged 7 days, '
                       'hours aggregated to 4h epochs, stored by forecast '
                       'origin (never overwritten by later origins)')
