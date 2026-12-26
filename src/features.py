"""Features from information available before the forecast origin only.

Calendar and the published plan covariates (discount/holiday/activity,
treated as known in advance -- a stated assumption) enter at their target
day.  Weather is different: the dataset carries the *realised* daily
weather of the target day, which no forecaster can know when issuing a
forecast for that day (let alone for the next day, which the rolling
backtest forecast also covers).  The production default is therefore
``weather='lag7'``: precpt/temp/humidity lagged 7 days, consistent with
the >=7-day lag applied to demand features, so a 7-day horizon never
reads realised future weather.  ``weather='actual'`` (target-day realised
weather) exists only as a labelled leaky upper-bound ablation and
``weather='none'`` as the no-weather control; neither is used for
decisions.  No latent truth exists in real data; the restored series is
an estimate produced by pre-origin models.
"""
import numpy as np
from .config import N_FDC, N_SKU

WEATHER_MODES = ('lag7', 'actual', 'none')

def build_features(data, hist, weather='lag7'):
    """hist: S x D x 16 observed/restored. Returns X (S*D*16, F), names."""
    if weather not in WEATHER_MODES:
        raise ValueError(f'weather must be one of {WEATHER_MODES}, got {weather!r}')
    S, D, H = hist.shape
    flat = hist.reshape(S, D * H)
    lag7d = np.zeros_like(flat); lag7d[:, 7 * H:] = flat[:, :-7 * H]
    lag14d = np.zeros_like(flat); lag14d[:, 14 * H:] = flat[:, :-14 * H]
    sh = np.zeros_like(flat); cnt = np.zeros(D * H)
    for L in (7 * H, 14 * H, 21 * H, 28 * H):
        sh[:, L:] += flat[:, :-L]; cnt[L:] += 1
    sh = sh / np.maximum(cnt, 1)[None, :]
    day = np.repeat(np.arange(D), H); hour = np.tile(np.arange(6, 22), D)
    cat = np.tile([m['first_category_id'] for m in data['sku_meta']], N_FDC)
    fdc = np.repeat(np.arange(N_FDC), N_SKU)
    cov = data['covariates']
    def daycol(name): return np.repeat(cov[name], H, axis=1)
    def weathercol(name):
        c = cov[name].astype(float)               # S x D, realised daily weather
        if weather == 'actual':
            out = c
        elif weather == 'none':
            out = np.zeros_like(c)
        else:                                      # lag7: NaN for the first week
            out = np.full_like(c, np.nan); out[:, 7:] = c[:, :-7]
        return np.repeat(out, H, axis=1)
    cols = [np.repeat(cat[:, None], D * H, 1), np.repeat(fdc[:, None], D * H, 1),
            np.tile(hour, (S, 1)), np.tile(day % 7, (S, 1)),
            np.tile(np.sin(2 * np.pi * hour / 24), (S, 1)),
            np.tile(np.cos(2 * np.pi * hour / 24), (S, 1)),
            daycol('discount'), daycol('holiday'), daycol('activity'),
            weathercol('precpt'), weathercol('temp'), weathercol('humidity'),
            lag7d, lag14d, sh]
    names = ["cat", "fdc", "hour", "dow", "hour_sin", "hour_cos", "discount",
             "holiday", "activity",
             f"precpt_{weather}", f"temp_{weather}", f"humidity_{weather}",
             "lag7d", "lag14d", "same_hour_4wk"]
    return np.stack([c.reshape(-1) for c in cols], axis=1).astype(np.float32), names
