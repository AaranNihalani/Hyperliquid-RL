"""
Empirical check for the encoder's window_ticks/horizon_ticks at 1-second resolution (Report 03
Section 2 revision, per-professor feedback on encoder input frequency). The previous values
(28/5) were carried over unchanged from the original 30-second-tick design, where they meant
~14 min / ~2.5 min, derived from Report 01's order-flow persistence horizon -- a statistic about
a different question (aggregate order-flow autocorrelation) than what this window should actually
be sized to (how far back the 1-second mid-price series itself carries genuinely predictive
information). This computes the mid-price log-return autocorrelation function at 1s resolution,
same methodology as Report 01's trade-sign ACF (2/sqrt(n) significance bound), to find the real
decorrelation timescale in SECONDS, for all three coins, on one representative day each (one of
the encoder corpus's own days, so this uses exactly the data the encoder will train on).

Run from repo root.
"""

import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
SNAP_DIR = REPO / 'data' / 'processed' / 'lob_snapshots_highfreq'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

MAX_LAG_S = 300  # 5 minutes ceiling -- if genuine autocorrelation survives past this at 1s
                 # resolution that would itself be a notable finding, not expected a priori
REPRESENTATIVE_DAY = {'BTC': '2025-12-01', 'ETH': '2025-12-01', 'SOL': '2025-12-01'}


def log(msg):
    print(msg, flush=True)


def acf(x, max_lag):
    n = len(x)
    xc = x - x.mean()
    var = (xc ** 2).sum()
    out = np.empty(max_lag)
    for lag in range(1, max_lag + 1):
        out[lag - 1] = (xc[:-lag] * xc[lag:]).sum() / var
    return out


for coin, date in REPRESENTATIVE_DAY.items():
    df = pd.read_parquet(SNAP_DIR / f'{date}_{coin}_1000ms.parquet')
    mid = (df['bid_px_0'] + df['ask_px_0']) / 2
    mid = mid.ffill().bfill()
    ret = np.log(mid).diff().dropna().to_numpy()
    n = len(ret)

    a = acf(ret, MAX_LAG_S)
    sig_bound = 2 / np.sqrt(n)
    valid = np.abs(a) > sig_bound
    first_invalid = int(np.argmax(~valid)) if not valid.all() else MAX_LAG_S

    log(f"{coin} {date}: n={n:,} returns, sig_bound=+/-{sig_bound:.4f}")
    log(f"  ACF at lag 1s: {a[0]:+.4f}, lag 2s: {a[1]:+.4f}, lag 5s: {a[4]:+.4f}, "
        f"lag 10s: {a[9]:+.4f}, lag 30s: {a[29]:+.4f}")
    log(f"  first lag where |ACF| drops below significance: {first_invalid}s")
    log("")
