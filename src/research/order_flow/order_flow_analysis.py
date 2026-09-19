"""
Order-flow regime analysis: turns the raw extraction in data/processed/of_*.parquet
(produced by order_flow_full.py) into the statistically-tested findings and figures for
Report 01. Every claim here is backed by an explicit test, not a visual impression:

  - intraday periodicity: Kruskal-Wallis across hour-of-day groups (24 groups x 31 days)
  - weekly seasonality: Kruskal-Wallis across day-of-week groups (7 groups x ~4-5 weeks)
  - volatility regime: tercile split + autocorrelation of the regime label (persistence,
    not just an arbitrary cut)
  - order-flow autocorrelation exponent (gamma) stability: coefficient of variation across
    days per coin, plus Kruskal-Wallis across coins

Run from repo root.
"""

import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'figures' / 'order_flow'
FIG_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
from scipy import stats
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
COIN_COLORS = {'BTC': '#F7931A', 'ETH': '#627EEA', 'SOL': '#14F195'}
COINS = ['BTC', 'ETH', 'SOL']


def hdr(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


hourly = pd.read_parquet(OUT_DIR / 'of_hourly.parquet')
acf_fit = pd.read_parquet(OUT_DIR / 'of_daily_acf_fit.parquet')
minute_int = pd.read_parquet(OUT_DIR / 'of_minute_intensity.parquet')
hourly['date'] = pd.to_datetime(hourly['date'])
hourly['dow'] = hourly['date'].dt.dayofweek  # 0=Mon
acf_fit['date'] = pd.to_datetime(acf_fit['date'])
# Use the ceiling-corrected exponent and significant-lag count where a refit exists (Report 01, Section 9):
# fits that hit the 5,000-lag ceiling were refitted to a larger maximum lag.
_corr = pd.read_csv(OUT_DIR / 'of_gamma_ceiling_corrections.csv')
_corr['date'] = pd.to_datetime(_corr['date'])
acf_fit = acf_fit.merge(_corr[['date', 'coin', 'gamma_corrected', 'n_sig_lags_corrected']], on=['date', 'coin'], how='left')
acf_fit['gamma'] = acf_fit['gamma_corrected'].fillna(acf_fit['gamma'])
acf_fit['n_sig_lags'] = acf_fit['n_sig_lags_corrected'].fillna(acf_fit['n_sig_lags'])

# ---------------------------------------------------------------------------
# 1. Intraday periodicity
# ---------------------------------------------------------------------------
hdr("1. INTRADAY PERIODICITY")
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
for ax, coin in zip(axes, COINS):
    sub = hourly[hourly['coin'] == coin]
    grouped = sub.groupby('hour')['notional']
    mean, sem = grouped.mean(), grouped.sem()
    ax.errorbar(mean.index, mean.values / 1e6, yerr=sem.values / 1e6,
                color=COIN_COLORS[coin], lw=1.5, capsize=2, marker='o', ms=3)
    ax.set_title(coin)
    ax.set_xlabel('hour (UTC)')
    if coin == COINS[0]:
        ax.set_ylabel('notional volume ($M, mean ± SEM across 31 days)')

    groups = [sub[sub['hour'] == h]['notional'].values for h in range(24)]
    H, p = stats.kruskal(*groups)
    peak_h, trough_h = mean.idxmax(), mean.idxmin()
    print(f"{coin}: Kruskal-Wallis across 24 hour-of-day groups: H={H:.1f}, p={p:.2e}")
    print(f"  peak hour {peak_h:02d}:00 UTC (${mean[peak_h]/1e6:.1f}M mean), "
          f"trough hour {trough_h:02d}:00 UTC (${mean[trough_h]/1e6:.1f}M mean), "
          f"ratio={mean[peak_h]/mean[trough_h]:.2f}x")
fig.suptitle('Hourly Notional Volume — Full Month, Mean ± SEM Across 31 Days', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / '01_intraday_periodicity.png')
plt.close()

# ---------------------------------------------------------------------------
# 2. Weekly seasonality
# ---------------------------------------------------------------------------
hdr("2. WEEKLY SEASONALITY")
daily = hourly.groupby(['date', 'coin', 'dow'])['notional'].sum().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
for ax, coin in zip(axes, COINS):
    sub = daily[daily['coin'] == coin]
    grouped = sub.groupby('dow')['notional']
    mean, sem = grouped.mean(), grouped.sem()
    n = grouped.count()
    ax.bar(mean.index, mean.values / 1e6, yerr=sem.values / 1e6,
           color=COIN_COLORS[coin], alpha=0.85, capsize=3)
    ax.set_xticks(range(7))
    ax.set_xticklabels(dow_labels)
    ax.set_title(coin)
    if coin == COINS[0]:
        ax.set_ylabel('daily notional volume ($M, mean ± SEM)')

    groups = [sub[sub['dow'] == d]['notional'].values for d in range(7)]
    H, p = stats.kruskal(*groups)
    print(f"{coin}: Kruskal-Wallis across 7 day-of-week groups (n per group: "
          f"{dict(n)}): H={H:.2f}, p={p:.3f}")
fig.suptitle('Daily Notional Volume by Day of Week', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / '02_weekly_seasonality.png')
plt.close()

# ---------------------------------------------------------------------------
# 3. Volume troughs / natural day boundary
# ---------------------------------------------------------------------------
hdr("3. VOLUME TROUGH / NATURAL DAY BOUNDARY")
for coin in COINS:
    sub = hourly[hourly['coin'] == coin]
    mean = sub.groupby('hour')['notional'].mean()
    trough_h = mean.idxmin()
    print(f"{coin}: trough at hour {trough_h:02d}:00 UTC")

# ---------------------------------------------------------------------------
# 4. Volatility regimes
# ---------------------------------------------------------------------------
hdr("4. VOLATILITY REGIMES")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, coin in zip(axes, COINS):
    sub = hourly[hourly['coin'] == coin]['realized_vol'].dropna()
    q1, q2 = sub.quantile([1 / 3, 2 / 3])
    ax.hist(sub, bins=40, color=COIN_COLORS[coin], alpha=0.85)
    ax.axvline(q1, color='k', ls='--', lw=1)
    ax.axvline(q2, color='k', ls='--', lw=1)
    ax.set_title(coin)
    ax.set_xlabel('hourly realized volatility')
    print(f"{coin}: tercile cuts at {q1:.5f} / {q2:.5f} "
          f"(low/med/high regime boundaries), n={len(sub)}")

    # regime persistence: label each hour low/med/high, check lag-1 autocorrelation
    # of the *regime label* in chronological order (evidence regimes cluster, not scattered)
    sub_sorted = hourly[hourly['coin'] == coin].sort_values(['date', 'hour'])
    vol_sorted = sub_sorted['realized_vol'].dropna()
    regime = pd.cut(vol_sorted, [-np.inf, q1, q2, np.inf], labels=[0, 1, 2]).astype(float)
    regime_c = regime - regime.mean()
    acf1 = (regime_c.values[:-1] * regime_c.values[1:]).sum() / (regime_c ** 2).sum()
    print(f"  lag-1 autocorrelation of hourly regime label: {acf1:.3f}")
plt.tight_layout()
plt.savefig(FIG_DIR / '03_volatility_regimes.png')
plt.close()

# ---------------------------------------------------------------------------
# 5. Rolling intensity
# ---------------------------------------------------------------------------
hdr("5. ROLLING MESSAGE INTENSITY")
sample_date = '2025-12-15'
fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
for ax, coin in zip(axes, COINS):
    sub = minute_int[(minute_int['coin'] == coin) & (minute_int['date'] == sample_date)]
    sub = sub.set_index('minute')['event_count'].sort_index()
    roll1 = sub
    roll10 = sub.rolling('10min').mean()
    roll60 = sub.rolling('60min').mean()
    ax.plot(roll1.index, roll1.values, color='#CCCCCC', lw=0.5, label='1-min')
    ax.plot(roll10.index, roll10.values, color=COIN_COLORS[coin], lw=1.2, alpha=0.7, label='10-min MA')
    ax.plot(roll60.index, roll60.values, color=COIN_COLORS[coin], lw=2.0, label='60-min MA')
    ax.set_title(f'{coin} — {sample_date}')
    ax.set_ylabel('events/min')
    ax.legend(frameon=False, loc='upper right')
fig.suptitle('Message Intensity — Rolling Means, Example Day', y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / '04_rolling_intensity.png')
plt.close()

full_month_1min = minute_int.groupby('coin')['event_count'].agg(['mean', 'std', 'max'])
print(full_month_1min)

# ---------------------------------------------------------------------------
# 6. Order-flow autocorrelation exponent stability
# ---------------------------------------------------------------------------
hdr("6. ACF POWER-LAW EXPONENT STABILITY")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
gamma_by_coin = []
for coin in COINS:
    sub = acf_fit[acf_fit['coin'] == coin]['gamma']
    gamma_by_coin.append(sub.values)
    cv = sub.std() / sub.mean()
    print(f"{coin}: gamma mean={sub.mean():.3f}, std={sub.std():.3f}, CV={cv:.3f}, "
          f"min={sub.min():.3f}, max={sub.max():.3f}, n_days={len(sub)}")
ax.boxplot(gamma_by_coin, tick_labels=COINS)
ax.set_ylabel('gamma (power-law exponent)')
ax.set_title('Daily gamma by coin (31 days each)')

H, p = stats.kruskal(*gamma_by_coin)
print(f"Kruskal-Wallis across coins: H={H:.2f}, p={p:.3f}")

ax = axes[1]
for coin in COINS:
    sub = acf_fit[acf_fit['coin'] == coin].sort_values('date')
    ax.plot(sub['date'], sub['gamma'], color=COIN_COLORS[coin], marker='o', ms=3, label=coin)
ax.set_ylabel('gamma')
ax.set_title('Daily gamma over the month')
ax.legend(frameon=False)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(FIG_DIR / '05_gamma_stability.png')
plt.close()

# convert n_sig_lags (event-time) to wall-clock minutes using each day's average trade rate
acf_fit['avg_trade_rate_per_min'] = acf_fit['n_trades'] / (24 * 60)
acf_fit['persistence_minutes'] = acf_fit['n_sig_lags'] / acf_fit['avg_trade_rate_per_min']
print("\nEvent-time -> wall-clock persistence horizon (n_sig_lags / avg trades-per-minute):")
print(acf_fit.groupby('coin')['persistence_minutes'].describe()[['mean', 'std', 'min', 'max']])

print("\nDONE")
