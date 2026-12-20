"""Features from information available before the forecast origin only:
calendar, daily covariates as published (discount/activity plan, weather of
the day treated as forecast proxy - flagged in docs), lagged demand >= 7 days
so a 7-day horizon never reads the future. No latent truth exists in real
data; restored series is an estimate produced by pre-origin models."""
import numpy as np
from .config import N_FDC, N_SKU

def build_features(data, hist):
    """hist: S x D x 16 observed/restored. Returns X (S*D*16, F), names."""
    S,D,H = hist.shape
    flat = hist.reshape(S, D*H)
    lag7d = np.zeros_like(flat); lag7d[:,7*H:] = flat[:,:-7*H]
    lag14d = np.zeros_like(flat); lag14d[:,14*H:] = flat[:,:-14*H]
    sh = np.zeros_like(flat); cnt=np.zeros(D*H)
    for L in (7*H,14*H,21*H,28*H):
        sh[:,L:] += flat[:,:-L]; cnt[L:]+=1
    sh = sh/np.maximum(cnt,1)[None,:]
    day = np.repeat(np.arange(D),H); hour = np.tile(np.arange(6,22),D)
    cat = np.tile([m['first_category_id'] for m in data['sku_meta']],N_FDC)
    fdc = np.repeat(np.arange(N_FDC),N_SKU)
    cov = data['covariates']
    def daycol(name): return np.repeat(cov[name],H,axis=1)
    cols=[np.repeat(cat[:,None],D*H,1),np.repeat(fdc[:,None],D*H,1),
          np.tile(hour,(S,1)),np.tile(day%7,(S,1)),
          np.tile(np.sin(2*np.pi*hour/24),(S,1)),np.tile(np.cos(2*np.pi*hour/24),(S,1)),
          daycol('discount'),daycol('holiday'),daycol('activity'),
          daycol('precpt'),daycol('temp'),daycol('humidity'),
          lag7d,lag14d,sh]
    names=["cat","fdc","hour","dow","hour_sin","hour_cos","discount","holiday",
           "activity","precpt","temp","humidity","lag7d","lag14d","same_hour_4wk"]
    return np.stack([c.reshape(-1) for c in cols],axis=1).astype(np.float32), names
