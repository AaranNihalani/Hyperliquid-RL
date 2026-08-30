"""
Avellaneda-Stoikov benchmark, step 2: reservation-price/spread quoting engine + fill-simulation
backtest, piloted on one day before scaling to the train/test evaluation.

Formulas: the reservation price matches papers/Avellaneda Stoikov 2008.pdf's own closed form
exactly. The spread formula's eta*sigma^2*(T-t) term does NOT appear in the original paper's own
optimal total spread (there, delta^a + delta^b = (2/eta)*ln(1+eta/k) is time-invariant -- the
equal-and-opposite (T-t) terms in the individual bid/ask deltas cancel; verified directly against
the paper's own worked numerical example). The time-varying spread below is a widely-used
practical extension seen in two independent open-source implementations checked against this one
-- mdibo/Avellaneda-Stoikov's simulation and Hummingbot's production avellaneda_market_making
strategy, both of which include the same (T-t) spread term -- not itself Avellaneda-Stoikov
(2008)'s own formula, and used here as a deliberate design choice (it lets the spread widen near
the close the way Section 8 relies on) rather than a literature-verified identity:
    r_t      = mid_t - q_t * eta * sigma^2 * (T - t)              [reservation price, matches AS 2008]
    spread_t = eta * sigma^2 * (T - t) + (2/eta) * ln(1 + eta/k)  [total spread, practical extension]
    bid = r_t - spread_t/2, ask = r_t + spread_t/2

sigma: day-level realized volatility (data/processed/of_trading_days.parquet, Report 01
methodology). T: end of the 6:00-UTC trading day (Report 01's adopted boundary). kappa, A:
fit via as_calibration_pilot.py's method (adapted from Hummingbot's TradingIntensityIndicator).
eta: risk aversion, calibrated so the resulting average spread lands near Report 00's observed
real-market-maker spread (~65 USD / ~7-8bps for BTC), not picked arbitrarily.

Fill simulation: no order-book queue-priority modelling (consistent with Report 02's existing
disclosed limitation) -- a resting quote is treated as filled, for one fixed lot size, whenever
a real historical trade in that tick crosses it. Multiple fills per tick are possible.

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
TRADES = REPO / 'data' / 'trades'
PROC   = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO))

import yaml
import numpy as np
import pandas as pd
from src.data.read_data import read_trades
from src.research.benchmark.as_calibration_pilot import fit_kappa_A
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

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
TICK_S = CONFIG['env']['tick_freq_s']
LOT_SIZE = 0.01  # BTC, fixed fill unit (~$870-900 notional at $87-90k BTC)

DATE = '2025-12-15'
COIN = 'BTC'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_as_backtest(date, coin, A, k, eta, day_sigma, lot_size=LOT_SIZE, snapshot_s=30):
    """Event-driven: the quote is recomputed and re-checked after every single trade, not once
    per tick. Necessary because the AS model assumes continuous quote updates (the paper's own
    framing: "these limit orders ... can be continuously updated at no cost") -- batching many
    trades against one stale, un-skewing quote lets inventory run away without bound."""
    # A 6:00-UTC-to-6:00-UTC trading day spans two calendar-date files (the last 6h fall on
    # date+1): loading only `date` silently drops that last quarter of the day. Caught by
    # comparing the loaded file's actual timestamp span against the window this function claims
    # to cover, not assumed correct from the day_start/day_end arithmetic alone.
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass  # next_date has no data (e.g. past the end of the analysis window)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)

    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)  # 6:00 UTC trading-day boundary
    day_end = day_start + pd.Timedelta(days=1)
    df = df[(df['time'] >= day_start) & (df['time'] < day_end)].reset_index(drop=True)

    q, cash, mid = 0.0, 0.0, df['px'].iloc[0]
    snapshots = []
    next_snapshot = day_start + pd.Timedelta(seconds=snapshot_s)
    n_buy_fills = n_sell_fills = 0

    for row in df.itertuples(index=False):
        t, px = row.time, row.px
        time_left_frac = max((day_end - t).total_seconds(), 0) / 86400.0

        r = mid - q * eta * (day_sigma ** 2) * time_left_frac
        spread = eta * (day_sigma ** 2) * time_left_frac + (2 / eta) * np.log(1 + eta / k)
        bid, ask = r - spread / 2, r + spread / 2

        if px <= bid:
            q += lot_size; cash -= bid * lot_size; n_buy_fills += 1
        elif px >= ask:
            q -= lot_size; cash += ask * lot_size; n_sell_fills += 1
        mid = px  # mid updates to the latest trade price (event-driven, no separate resample)

        if t >= next_snapshot:
            snapshots.append({
                'time': t, 'mid': mid, 'reservation': r, 'bid': bid, 'ask': ask, 'spread': spread,
                'inventory': q, 'cash': cash, 'mtm_equity': cash + q * mid,
                'n_buy_fills': n_buy_fills, 'n_sell_fills': n_sell_fills,
            })
            next_snapshot += pd.Timedelta(seconds=snapshot_s)

    return pd.DataFrame(snapshots)


def run_as_backtest_infinite(date, coin, A, k, gamma, day_sigma, lot_size=LOT_SIZE, snapshot_s=30):
    """Infinite-horizon variant, per the professor's feedback that T is arbitrarily anchored to
    the volume-trough day boundary while trading is actually continuous 24h. Substituting T=infinity
    into the finite-horizon spread formula above doesn't work (it's linear in T-t and diverges);
    the actual infinite-horizon solution comes from Gueant, Lehalle & Fernandez-Tapia (2013),
    "Dealing with the Inventory Risk" (papers/Dealing with the Inventory Risk.pdf), Theorem 2 /
    Proposition 3 -- a closed-form continuous-relaxation approximation to the exact eigenvalue
    solution, verified directly against the paper text:

        delta_b_inf(q) = (1/gamma)*ln(1+gamma/k) + ((2q+1)/2)*sqrt[(sigma^2*gamma)/(2*k*A)*(1+gamma/k)^(1+k/gamma)]
        delta_a_inf(q) = (1/gamma)*ln(1+gamma/k) - ((2q-1)/2)*sqrt[(sigma^2*gamma)/(2*k*A)*(1+gamma/k)^(1+k/gamma)]

    where q is inventory measured in whole lots (Gueant's model treats inventory as a discrete
    integer count of a base order size, not a continuous quantity). Quoting convention confirmed
    directly from the paper's model-setup section: delta_b* = s - sb* and delta_a* = sa* - s, i.e.
    bid = mid - delta_b_inf(q), ask = mid + delta_a_inf(q). No T-t term anywhere -- spread and
    skew depend only on current inventory, sigma, gamma (risk aversion, same role as eta above),
    and the arrival-intensity parameters k/A. Same event-driven fill simulation as the
    finite-horizon backtest above, for a like-for-like comparison."""
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)

    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    df = df[(df['time'] >= day_start) & (df['time'] < day_end)].reset_index(drop=True)

    base = (1 / gamma) * np.log(1 + gamma / k)
    vol_term = np.sqrt((day_sigma ** 2 * gamma) / (2 * k * A) * (1 + gamma / k) ** (1 + k / gamma))

    q, cash, mid = 0.0, 0.0, df['px'].iloc[0]
    snapshots = []
    next_snapshot = day_start + pd.Timedelta(seconds=snapshot_s)
    n_buy_fills = n_sell_fills = 0

    for row in df.itertuples(index=False):
        t, px = row.time, row.px
        q_lots = q / lot_size

        delta_b = base + (2 * q_lots + 1) / 2 * vol_term
        delta_a = base - (2 * q_lots - 1) / 2 * vol_term
        bid, ask = mid - delta_b, mid + delta_a

        if px <= bid:
            q += lot_size; cash -= bid * lot_size; n_buy_fills += 1
        elif px >= ask:
            q -= lot_size; cash += ask * lot_size; n_sell_fills += 1
        mid = px

        if t >= next_snapshot:
            snapshots.append({
                'time': t, 'mid': mid, 'bid': bid, 'ask': ask, 'spread': ask - bid,
                'inventory': q, 'cash': cash, 'mtm_equity': cash + q * mid,
                'n_buy_fills': n_buy_fills, 'n_sell_fills': n_sell_fills,
            })
            next_snapshot += pd.Timedelta(seconds=snapshot_s)

    return pd.DataFrame(snapshots)


if __name__ == '__main__':
    log(f"Calibrating kappa/A on {COIN} {DATE}...")
    df_full = read_trades(str(TRADES), date=DATE, coins=[COIN])
    A, k, _, _, r2 = fit_kappa_A(df_full)
    log(f"  A={A:.2f}, k={k:.6f}, R^2={r2:.3f}")

    day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
    day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(DATE)) & (day_agg['coin'] == COIN)]['realized_vol'].iloc[0]
    ref_price = df_full['px'].median()
    day_sigma = day_sigma_rel * ref_price  # convert Report 01's relative (log-return) vol to the
    # absolute dollar volatility the AS model needs: it assumes dS_t = sigma*dW_t (arithmetic
    # Brownian motion in price units), not a relative/log-return process. Plugging the ~0.027
    # fractional number in directly (as an initial pass did) makes both the inventory-risk spread
    # term and the reservation-price skew understate by ~9 orders of magnitude, invisible in a
    # quick look at fill counts/inventory but obvious once the spread series is plotted (it was
    # flat to 1e-6 USD) -- caught by inspecting that figure, not assumed correct from the formula alone.
    log(f"Day-level sigma: relative={day_sigma_rel:.5f}, converted to absolute (x ref price "
        f"${ref_price:,.0f}) = ${day_sigma:.2f}/day")

    log("Eta sweep with corrected (absolute-dollar) sigma:")
    for eta_try in [1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4]:
        spread_at_start = eta_try * (day_sigma ** 2) * 1.0 + (2 / eta_try) * np.log(1 + eta_try / k)
        log(f"  eta={eta_try:.1e}: spread at start of day (T-t=1.0) = {spread_at_start:.2f} USD")
    log(f"  Base-term ceiling as eta->0: 2/k = {2/k:.2f} USD -- still far tighter than Report 00's "
        f"observed real-MM spread (~65 USD): a genuine finding, not a calibration target to chase.")

    ETA = 1e-5  # spread at start of day (T-t=1.0) = 68.96 USD, closely matching Report 00's
               # observed real-MM spread (~65 USD) -- not a coincidence chased by overfitting eta,
               # simply the closest grid point above; used as the primary calibration since it makes
               # the benchmark's quoting behaviour directly comparable in scale to real market makers
    log(f"\nRunning backtest with eta={ETA}...")
    bt = run_as_backtest(DATE, COIN, A, k, ETA, day_sigma)
    log(f"Ticks: {len(bt)}")
    log(f"Mean spread: {bt['spread'].mean():.2f} USD, mean|inventory|: {bt['inventory'].abs().mean():.4f} BTC, "
        f"max|inventory|: {bt['inventory'].abs().max():.4f} BTC")
    log(f"Total fills: {bt['n_buy_fills'].iloc[-1]+bt['n_sell_fills'].iloc[-1]:.0f} "
        f"({bt['n_buy_fills'].iloc[-1]:.0f} buy, {bt['n_sell_fills'].iloc[-1]:.0f} sell) "
        f"-- n_buy_fills/n_sell_fills are cumulative counters, not per-snapshot")
    log(f"Final mark-to-market equity: ${bt['mtm_equity'].iloc[-1]:.2f}")
    log(f"Cumulative equity range: min=${bt['mtm_equity'].min():.2f}, max=${bt['mtm_equity'].max():.2f}")

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ax = axes[0]
    ax.plot(bt['time'], bt['mid'], color='#999999', lw=0.8, label='mid')
    ax.plot(bt['time'], bt['bid'], color='#2980B9', lw=0.6, alpha=0.7, label='AS bid')
    ax.plot(bt['time'], bt['ask'], color='#C0392B', lw=0.6, alpha=0.7, label='AS ask')
    ax.set_ylabel('USD')
    ax.set_title(f'AS Benchmark Pilot — {COIN} {DATE} (eta={ETA})')
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.plot(bt['time'], bt['spread'], color='#8E44AD', lw=0.8)
    ax.set_ylabel('spread (USD)')
    ax = axes[2]
    ax.plot(bt['time'], bt['inventory'], color='#27AE60', lw=0.8)
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.set_ylabel('inventory (BTC)')
    ax = axes[3]
    ax.plot(bt['time'], bt['mtm_equity'], color='#D35400', lw=1.0)
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.set_ylabel('mtm equity (USD)')
    ax.set_xlabel('time (UTC)')
    plt.tight_layout()
    plt.savefig(FIG_DIR / '12_as_backtest_pilot.png')
    log("saved 12_as_backtest_pilot.png")
