"""
Gamma-ceiling re-fit (Report 01 Section 9): re-fits the 7 day-coin trade-sign ACF power-law
exponents that hit `order_flow_full.py`'s MAX_LAG=5000 ceiling without the ACF crossing its
significance bound, using a raised ceiling of 20,000, to check whether the ceiling was
materially truncating the true decay. Reuses order_flow_full.py's own acf_power_law_fit
unchanged (just a higher max_lag), rather than a separate implementation.

Run from repo root. Writes data/processed/of_gamma_ceiling_corrections.csv.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

import pandas as pd
import numpy as np
from src.data.read_data import read_trades
from src.research.order_flow.order_flow_full import acf_power_law_fit, TRADES

CEILING_HITS = [
    ('2025-12-07', 'BTC'), ('2025-12-07', 'ETH'), ('2025-12-09', 'SOL'),
    ('2025-12-02', 'BTC'), ('2025-12-01', 'BTC'), ('2025-12-17', 'BTC'),
    ('2025-12-19', 'BTC'),
]
RAISED_CEILING = 20000


def refit(date, coin):
    df = read_trades(str(TRADES), date=date, coins=[coin])
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
    sign = np.where(df['side'].values == 'B', 1.0, -1.0)
    fit = acf_power_law_fit(sign, max_lag=RAISED_CEILING)
    return dict(date=date, coin=coin, gamma_corrected=fit['gamma'],
                n_sig_lags_corrected=fit['n_sig_lags'],
                hit_ceiling_again=fit['n_sig_lags'] >= RAISED_CEILING)


if __name__ == '__main__':
    rows = [refit(date, coin) for date, coin in CEILING_HITS]
    out = pd.DataFrame(rows)
    print(out)
    out.to_csv(REPO / 'data' / 'processed' / 'of_gamma_ceiling_corrections.csv', index=False)
