"""
What distinguishes high-gamma days (Report 01 Section 9, "What distinguishes high-$\\gamma$ days"):
Spearman correlation between each day-coin's trade-sign ACF power-law exponent (gamma, ceiling-
corrected where order_flow_gamma_ceiling_refit.py's re-fit applies) and that same day's realized
volatility / notional volume, across all 31 days and three coins.

Run from repo root.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

import pandas as pd
from scipy.stats import spearmanr

PROC = REPO / 'data' / 'processed'


def load_gamma_with_corrections():
    acf = pd.read_parquet(PROC / 'of_daily_acf_fit.parquet')
    corr = pd.read_csv(PROC / 'of_gamma_ceiling_corrections.csv')
    acf['date'] = pd.to_datetime(acf['date'])
    corr['date'] = pd.to_datetime(corr['date'])
    acf = acf.merge(corr[['date', 'coin', 'gamma_corrected']], on=['date', 'coin'], how='left')
    acf['gamma_final'] = acf['gamma_corrected'].fillna(acf['gamma'])
    return acf


def load_daily_notional_and_vol():
    hourly = pd.read_parquet(PROC / 'of_hourly.parquet')
    hourly['date'] = pd.to_datetime(hourly['date'])
    return hourly.groupby(['date', 'coin']).agg(
        notional=('notional', 'sum'),
        realized_vol=('realized_vol', lambda s: (s ** 2).sum() ** 0.5),
    ).reset_index()


if __name__ == '__main__':
    gamma = load_gamma_with_corrections()
    daily = load_daily_notional_and_vol()
    merged = gamma.merge(daily, on=['date', 'coin'], how='left')

    for coin in ['BTC', 'ETH', 'SOL']:
        sub = merged[merged['coin'] == coin]
        rv_rho = spearmanr(sub['gamma_final'], sub['realized_vol']).correlation
        notional_rho = spearmanr(sub['gamma_final'], sub['notional']).correlation
        print(f"{coin}: gamma vs realized_vol Spearman={rv_rho:.3f}, "
              f"gamma vs notional Spearman={notional_rho:.3f} (n={len(sub)})")

    top5_btc = merged[merged['coin'] == 'BTC'].sort_values('gamma_final', ascending=False).head(5)
    top5_btc = top5_btc.assign(dow=top5_btc['date'].dt.day_name())
    n_sat = (top5_btc['dow'] == 'Saturday').sum()
    print(f"\nBTC top-5 highest-gamma days: {n_sat} of 5 are Saturdays")
    print(top5_btc[['date', 'gamma_final', 'dow']].to_string(index=False))
