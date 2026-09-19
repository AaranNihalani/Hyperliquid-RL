import numpy as np, pandas as pd
from pathlib import Path
GR = Path("data/binance/grids")
DAYS = ["2025-12-15","2025-12-16","2025-12-17","2025-12-18","2025-12-19"]
COINS = ["BTC","ETH","SOL"]
def lg(v): return np.log(v)
def load(coin, day, dt):
    b = pd.read_parquet(GR/f"bn_{coin}_{day}_{dt}.parquet"); h = pd.read_parquet(GR/f"hl_{coin}_{day}_{dt}.parquet")
    return b, h
def bad_mask(coin, day, thr_bps=20, dilate=30):
    """LOB-v2 data-quality mask: seconds where HL book mid differs from the HL last-trade price by >thr bps, dilated +-dilate s."""
    m = pd.read_parquet(GR/f"hlmid_{coin}_{day}_1000.parquet"); h = pd.read_parquet(GR/f"hl_{coin}_{day}_1000.parquet")
    d = ((m["mid"].reindex(h.index).ffill() - h["last"]) / h["last"] * 1e4).abs() > thr_bps
    d = d.rolling(2*dilate+1, center=True, min_periods=1).max().astype(bool)
    return d | gap_mask(d.index)
def gap_mask(index, margin_s=60):
    """True inside the trade-feed outages of data/processed/trade_gaps.csv (all coins alike) from their start to margin_s after their end."""
    g = pd.read_csv("data/processed/trade_gaps.csv", parse_dates=["start", "end"]).drop_duplicates(["start", "end"])
    m = np.zeros(len(index), bool)
    for s, e in zip(g.start, g.end): m |= (index >= s) & (index <= e + pd.Timedelta(seconds=margin_s))
    return pd.Series(m, index=index)
def mask_for(index, coin, day):
    """Boolean array on any grid `index`: the 1 s data-quality mask (book/trade divergence union trade-feed outages) carried onto the grid."""
    m = bad_mask(coin, day); return m.reindex(index, method="ffill").fillna(False).values.astype(bool)
def load_mid(coin, day):
    """HL 1s book mid frame on the UTC-day grid (index 00:00..24:00); masked (NaN) in bad windows."""
    m = pd.read_parquet(GR/f"hlmid_{coin}_{day}_1000.parquet")
    h = pd.read_parquet(GR/f"hl_{coin}_{day}_1000.parquet")
    m = m.reindex(h.index)
    bm = bad_mask(coin, day); m.loc[bm.values] = np.nan
    return m
def ols_hac(y, X, L, add_const=True):
    """OLS with Newey-West (Bartlett, L lags) covariance. Returns beta, cov, resid, R2."""
    if add_const: X = np.column_stack([np.ones(len(y)), X])
    XtX = X.T @ X; b = np.linalg.solve(XtX, X.T @ y); e = y - X @ b
    u = X * e[:, None]; S = u.T @ u
    for j in range(1, L+1):
        G = u[j:].T @ u[:-j]; S += (1 - j/(L+1)) * (G + G.T)
    A = np.linalg.inv(XtX); cov = A @ S @ A
    r2 = 1 - (e @ e) / (((y - y.mean())**2).sum())
    return b, cov, e, r2
def wald(b, cov, idx):
    from scipy import stats
    bb = b[idx]; c = cov[np.ix_(idx, idx)]; w = float(bb @ np.linalg.solve(c, bb))
    return w, float(stats.chi2.sf(w, len(idx)))
def lagmat(r, K):
    """columns r[t-1..t-K] aligned to rows t=K..n-1 ; returns X (n-K,K)"""
    n = len(r); return np.column_stack([r[K-k:n-k] for k in range(1, K+1)])
