"""
Avellaneda-Stoikov benchmark, step 1: pilot the kappa/A (order-arrival intensity) calibration
on one day before scaling. Adapts Hummingbot's TradingIntensityIndicator methodology
(hummingbot/strategy/__utils__/trailing_indicators/trading_intensity.pyx): for each trade,
compute its distance from the prevailing mid-price, aggregate traded volume by distance, and
fit lambda(delta) = A * exp(-k * delta) via nonlinear least squares (not log-linear regression --
Hummingbot fits the raw (unlogged) intensity directly with bounds keeping A, k >= 0, which is
more numerically robust than a log-linear fit when some distance bins have zero volume).

Adapted, not copied verbatim: Hummingbot operates on a live rolling window over streaming
trades; this operates on a full historical day at once, and pools bid/ask distances into one
symmetric curve (same simplification Hummingbot itself makes).

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent
TRADES = REPO / 'data' / 'trades'
FIG_DIR = REPO / 'notebooks' / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from read_data import read_trades
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#EBEBEB', 'grid.linewidth': 0.5,
    'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 120, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})

DATE = '2025-12-15'
COIN = 'BTC'
N_BINS = 60  # distance buckets spanning the observed range


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_kappa_A(df, n_bins=N_BINS):
    """df must have columns: px, sz, time. Returns (A, k, bin_centers, bin_volumes, r2)."""
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
    mid_1s = df.set_index('time')['px'].resample('1s').last().ffill()
    mid_at_trade = mid_1s.reindex(df['time'], method='ffill').values
    distance = np.abs(df['px'].values - mid_at_trade)

    valid = distance > 0  # zero-distance trades (mid==trade px, e.g. first trade of a second) excluded
    distance, volume = distance[valid], df['sz'].values[valid]

    bins = np.linspace(0, np.percentile(distance, 99), n_bins + 1)  # trim top 1% tail (outlier prints)
    bin_idx = np.digitize(distance, bins) - 1
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_volumes = np.array([volume[bin_idx == i].sum() for i in range(n_bins)])

    keep = bin_volumes > 0
    params, _ = curve_fit(
        lambda d, A, k: A * np.exp(-k * d),
        bin_centers[keep], bin_volumes[keep],
        p0=(bin_volumes[keep].max(), 1.0 / bin_centers[keep].mean()),
        method='dogbox', bounds=([0, 0], [np.inf, np.inf]), maxfev=10000,
    )
    A, k = params
    pred = A * np.exp(-k * bin_centers[keep])
    ss_res = ((bin_volumes[keep] - pred) ** 2).sum()
    ss_tot = ((bin_volumes[keep] - bin_volumes[keep].mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot

    return A, k, bin_centers[keep], bin_volumes[keep], r2


if __name__ == '__main__':
    log(f"Loading {COIN} trades for {DATE}...")
    df = read_trades(str(TRADES), date=DATE, coins=[COIN])
    log(f"  {len(df):,} trades")

    A, k, centers, vols, r2 = fit_kappa_A(df)
    log(f"Fitted: A={A:.2f}, k={k:.6f}, R^2={r2:.3f}")
    log(f"At k={k:.6f}, half-life distance (delta where intensity halves) = {np.log(2)/k:.2f} USD")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(centers, vols, s=20, color='#2980B9', alpha=0.7, label='empirical (binned volume)')
    d_fit = np.linspace(centers.min(), centers.max(), 200)
    ax.plot(d_fit, A * np.exp(-k * d_fit), color='black', lw=1.5, ls='--',
            label=f'fit: A={A:.0f}, k={k:.4f}')
    ax.set_xlabel('distance from mid-price (USD)')
    ax.set_ylabel('traded volume (BTC) in bin')
    ax.set_title(f'Order-Arrival Intensity Calibration — {COIN} {DATE}')
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / '10_as_intensity_calibration.png')
    log("saved 10_as_intensity_calibration.png")

    # Log-scale check: does it look like a genuine exponential (straight line in semi-log)?
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(centers, vols, s=20, color='#2980B9', alpha=0.7)
    ax.plot(d_fit, A * np.exp(-k * d_fit), color='black', lw=1.5, ls='--')
    ax.set_yscale('log')
    ax.set_xlabel('distance from mid-price (USD)')
    ax.set_ylabel('traded volume (BTC) in bin, log scale')
    ax.set_title(f'Semi-log check — {COIN} {DATE}')
    plt.tight_layout()
    plt.savefig(FIG_DIR / '11_as_intensity_semilog.png')
    log("saved 11_as_intensity_semilog.png")
