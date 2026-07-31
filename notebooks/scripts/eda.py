"""
EDA script — Hyperliquid Dec 2025 BTC/ETH/SOL order flow.
Saves all figures to notebooks/figures/. Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO      = Path(__file__).resolve().parent.parent.parent
DATA      = REPO / 'data'
ORDERS    = DATA / 'order_statuses'
BOOKDIFFS = DATA / 'book_diffs'
TRADES    = DATA / 'trades'
MAPDIR    = DATA / 'mapdir'
FIG_DIR   = REPO / 'notebooks' / 'figures' / 'eda'
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from tqdm import tqdm

from read_data import (
    read_orders, read_trades, read_book_diffs,
    list_available_dates, list_available_trade_dates,
    list_available_book_diff_dates,
)

plt.rcParams.update({
    'figure.facecolor':  'white',  'axes.facecolor':    'white',
    'axes.spines.top':   False,    'axes.spines.right': False,
    'axes.grid':         True,     'grid.color':        '#EBEBEB',
    'grid.linewidth':    0.5,      'font.family':       'sans-serif',
    'font.size':         10,       'axes.titlesize':    11,
    'axes.titleweight':  'bold',   'axes.labelsize':    10,
    'xtick.labelsize':   9,        'ytick.labelsize':   9,
    'legend.fontsize':   9,        'figure.dpi':        120,
    'savefig.dpi':       150,      'savefig.bbox':      'tight',
})

C      = {'BTC': '#1B9E77', 'ETH': '#D95F02', 'SOL': '#7570B3'}
COINS  = ['BTC', 'ETH', 'SOL']
SAMPLE = '2025-12-15'

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def save(name):
    path = FIG_DIR / name
    plt.savefig(path)
    plt.close()
    log(f"  -> saved {name}")


# ── 1. Data overview ────────────────────────────────────────────────
log("=" * 60)
log("SECTION 1: Data overview")
log("=" * 60)

order_dates = list_available_dates(ORDERS, coin='btc')
book_dates  = list_available_book_diff_dates(BOOKDIFFS)
trade_dates = list_available_trade_dates(TRADES)

log(f"Order statuses : {len(order_dates)} days  ({order_dates[0]} – {order_dates[-1]})")
log(f"Book diffs     : {len(book_dates)} days  ({book_dates[0]} – {book_dates[-1]})")
log(f"Trades         : {len(trade_dates)} days  ({trade_dates[0]} – {trade_dates[-1]})")

for label, path in [('order_statuses', ORDERS), ('book_diffs', BOOKDIFFS), ('trades', TRADES)]:
    total = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
    log(f"  {label:<20s}  {total/1e9:.1f} GB on disk")


# ── 2. Price & volume — full month ──────────────────────────────────
log("")
log("=" * 60)
log("SECTION 2: Price & volume — full month BTC/ETH/SOL")
log("=" * 60)

records = []
for date in tqdm(trade_dates, desc="Loading daily trades"):
    try:
        df = read_trades(TRADES, date=date, coins=COINS)
        date_dt = pd.to_datetime(date, format='%Y%m%d')
        for coin in COINS:
            sub = df[df['coin'] == coin]
            if len(sub) == 0:
                continue
            records.append({
                'date':     date_dt,
                'coin':     coin,
                'open':     sub['px'].iloc[0],
                'close':    sub['px'].iloc[-1],
                'high':     sub['px'].max(),
                'low':      sub['px'].min(),
                'volume':   (sub['px'] * sub['sz']).sum(),
                'n_trades': len(sub),
            })
    except Exception as e:
        log(f"  WARNING: {date} failed — {e}")

ohlcv = pd.DataFrame(records)
log(f"Loaded OHLCV for {len(trade_dates)} days × {len(COINS)} coins")

# Plot: price time series
log("Plotting price time series...")
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
for ax, coin in zip(axes, COINS):
    sub = ohlcv[ohlcv['coin'] == coin].sort_values('date')
    ax.fill_between(sub['date'], sub['low'], sub['high'], alpha=0.18, color=C[coin])
    ax.plot(sub['date'], sub['close'], color=C[coin], lw=1.5)
    ax.set_ylabel('USD')
    ax.set_title(coin)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
fig.suptitle('Daily Close Price with High/Low Band — December 2025', fontsize=12, fontweight='bold')
fig.autofmt_xdate(rotation=0, ha='center')
plt.tight_layout()
save('01_price_series.png')

# Plot: daily volume
log("Plotting daily volume...")
dates_sorted = sorted(ohlcv['date'].unique())
x = np.arange(len(dates_sorted))
w = 0.25
fig, ax = plt.subplots(figsize=(13, 4))
for i, coin in enumerate(COINS):
    sub = ohlcv[ohlcv['coin'] == coin].sort_values('date')
    ax.bar(x + i * w, sub['volume'] / 1e6, w, color=C[coin], label=coin, alpha=0.85)
ax.set_xticks(x + w)
ax.set_xticklabels([d.strftime('%d') for d in dates_sorted], fontsize=7)
ax.set_xlabel('December 2025')
ax.set_ylabel('Notional Volume (USDC millions)')
ax.set_title('Daily Notional Volume by Coin')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:.0f}M'))
ax.legend(frameon=False)
plt.tight_layout()
save('02_daily_volume.png')


# ── 3. Intraday patterns & trade size — sample day ──────────────────
log("")
log("=" * 60)
log(f"SECTION 3: Intraday patterns — {SAMPLE}")
log("=" * 60)

log(f"Loading all trades for {SAMPLE}...")
df_trades_sample = read_trades(TRADES, date=SAMPLE, coins=COINS)
log(f"  {len(df_trades_sample):,} trades loaded")
df_trades_sample['hour']     = df_trades_sample['time'].dt.hour
df_trades_sample['notional'] = df_trades_sample['px'] * df_trades_sample['sz']

log("Plotting intraday volume pattern...")
hourly_vol = df_trades_sample.groupby(['hour', 'coin'])['notional'].sum().reset_index()
fig, ax = plt.subplots(figsize=(12, 4))
for coin in COINS:
    sub = hourly_vol[hourly_vol['coin'] == coin].sort_values('hour')
    ax.plot(sub['hour'], sub['notional'] / 1e6, color=C[coin], lw=1.5,
            marker='o', ms=4, label=coin)
ax.set_xlabel('Hour (UTC)')
ax.set_ylabel('Notional Volume (USDC millions)')
ax.set_title(f'Intraday Volume Pattern — {SAMPLE}')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:.0f}M'))
ax.set_xticks(range(0, 24))
ax.legend(frameon=False)
plt.tight_layout()
save('03_intraday_volume.png')

log("Plotting trade size distributions...")
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, coin in zip(axes, COINS):
    sub = df_trades_sample[df_trades_sample['coin'] == coin]['sz']
    sub = sub[sub > 0]
    log_sz = np.log10(sub)
    ax.hist(log_sz, bins=60, color=C[coin], alpha=0.85, edgecolor='none')
    ax.set_title(coin)
    ax.set_xlabel('log₁₀(trade size)')
    if coin == 'BTC':
        ax.set_ylabel('Count')
    p50, p95 = sub.quantile(0.5), sub.quantile(0.95)
    ax.axvline(np.log10(p50), color='#333', lw=1.2, ls='--', label=f'p50={p50:.4f}')
    ax.axvline(np.log10(p95), color='#333', lw=1.2, ls=':',  label=f'p95={p95:.3f}')
    ax.legend(fontsize=8, frameon=False)
    log(f"  {coin}: {len(sub):,} trades, median={p50:.5f}, p95={p95:.4f}")
fig.suptitle(f'Trade Size Distribution — {SAMPLE}', fontsize=12, fontweight='bold')
plt.tight_layout()
save('04_trade_size_dist.png')


# ── 4. Order flow — BTC, sample day ─────────────────────────────────
log("")
log("=" * 60)
log(f"SECTION 4: Order flow — BTC, {SAMPLE}")
log("=" * 60)

log("Loading BTC order statuses (all 24 hours)...")
t0 = time.time()
frames = []
for h in tqdm(range(24), desc="BTC order status hours"):
    try:
        df_h = read_orders(
            ORDERS, MAPDIR, date=SAMPLE, hour=h, coin='btc',
            columns=['ts', 'statusId', 'orderTypeId', 'tifId', 'isAsk', 'limitPx', 'sz', 'origSz'],
        )
        frames.append(df_h)
    except Exception as e:
        log(f"  WARNING: hour {h} failed — {e}")

df_ord = pd.concat(frames, ignore_index=True)
log(f"  {len(df_ord):,} records loaded in {time.time()-t0:.1f}s  ({df_ord.memory_usage(deep=True).sum()/1e6:.0f} MB)")

log("Status distribution:")
for s, n in df_ord['status'].value_counts().items():
    log(f"  {s:<35s}  {n:>12,}  ({n/len(df_ord):.1%})")

log("Plotting order status & type breakdown...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
status_counts = df_ord['status'].value_counts()
ax = axes[0]
bars = ax.barh(status_counts.index[::-1], status_counts.values[::-1], color='#2D6A9F', alpha=0.85)
ax.set_xlabel('Count')
ax.set_title('Order Status Distribution')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
for bar, val in zip(bars, status_counts.values[::-1]):
    ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
            f'{val/1e6:.2f}M', va='center', fontsize=8)

ot_counts = df_ord['orderType'].value_counts().head(8)
ax = axes[1]
bars = ax.barh(ot_counts.index[::-1], ot_counts.values[::-1], color='#5B8DB8', alpha=0.85)
ax.set_xlabel('Count')
ax.set_title('Order Type Distribution')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
for bar, val in zip(bars, ot_counts.values[::-1]):
    ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
            f'{val/1e6:.2f}M', va='center', fontsize=8)
fig.suptitle(f'BTC Order Flow Breakdown — {SAMPLE}', fontsize=12, fontweight='bold')
plt.tight_layout()
save('05_order_breakdown.png')

log("Plotting order arrival rate by side...")
df_ord['hour'] = df_ord['ts'].dt.hour
hourly = df_ord.groupby(['hour', 'isAsk']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(12, 4))
if False in hourly.columns:
    ax.step(hourly.index, hourly[False] / 3600, where='mid', color='#2980B9', lw=1.5, label='Bid (buy)')
if True in hourly.columns:
    ax.step(hourly.index, hourly[True] / 3600, where='mid', color='#C0392B', lw=1.5, label='Ask (sell)')
ax.set_xlabel('Hour (UTC)')
ax.set_ylabel('Orders per second')
ax.set_title(f'BTC Order Arrival Rate by Side — {SAMPLE}')
ax.set_xticks(range(0, 24))
ax.legend(frameon=False)
plt.tight_layout()
save('06_order_arrival_rate.png')

log("Plotting order size distribution by side...")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (side, label, col) in zip(axes, [
    (False, 'Bid (Buy)',  '#2980B9'),
    (True,  'Ask (Sell)', '#C0392B'),
]):
    sub = df_ord[df_ord['isAsk'] == side]['origSz']
    sub = sub[(sub > 0) & (sub <= sub.quantile(0.99))]
    ax.hist(sub, bins=80, color=col, alpha=0.85, edgecolor='none')
    ax.set_title(label)
    ax.set_xlabel('Original order size (BTC)')
    ax.set_ylabel('Count' if side is False else '')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
    median = sub.median()
    ax.axvline(median, color='#333', lw=1.2, ls='--', label=f'median={median:.4f}')
    ax.legend(fontsize=8, frameon=False)
    log(f"  {label}: median size = {median:.5f} BTC")
fig.suptitle(f'Original Order Size by Side (BTC, {SAMPLE}, <p99)', fontsize=12, fontweight='bold')
plt.tight_layout()
save('07_order_size_dist.png')


# ── 5. LOB structure — BTC, sample day hours 10–15 ──────────────────
log("")
log("=" * 60)
log(f"SECTION 5: LOB structure — BTC, {SAMPLE}, hours 10–15")
log("=" * 60)

log("Loading BTC book diffs...")
frames = []
for h in tqdm(range(10, 16), desc="Book diff hours"):
    df_h = read_book_diffs(BOOKDIFFS, date=SAMPLE, hour=h, coins=['BTC'])
    df_h['hour'] = h
    frames.append(df_h)
    log(f"  hour {h}: {len(df_h):,} records")

df_bd = pd.concat(frames, ignore_index=True)
df_bd['px'] = pd.to_numeric(df_bd['px'], errors='coerce')
log(f"Total: {len(df_bd):,} book diff records")
log("Diff type breakdown:")
for dt, n in df_bd['diff_type'].value_counts().items():
    log(f"  {dt:<10s}  {n:>10,}  ({n/len(df_bd):.1%})")

log("Plotting LOB event types & hourly rate...")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
dt_counts  = df_bd['diff_type'].value_counts()
ev_colors  = {'new': '#2E86AB', 'remove': '#A23B72', 'update': '#F18F01'}
ax = axes[0]
bars = ax.bar(dt_counts.index, dt_counts.values,
              color=[ev_colors.get(k, '#888') for k in dt_counts.index],
              alpha=0.85, edgecolor='none')
ax.set_ylabel('Count')
ax.set_title('LOB Event Types (hours 10–15)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
for bar, val in zip(bars, dt_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f'{val/1e6:.2f}M', ha='center', va='bottom', fontsize=9)

hourly_ev = df_bd.groupby(['hour', 'diff_type']).size().unstack(fill_value=0)
ax = axes[1]
bottom = np.zeros(len(hourly_ev))
for dt in ['new', 'remove', 'update']:
    if dt in hourly_ev.columns:
        vals = hourly_ev[dt].values / 3600
        ax.bar(hourly_ev.index, vals, bottom=bottom, color=ev_colors[dt], label=dt, alpha=0.85)
        bottom = bottom + vals
ax.set_xlabel('Hour (UTC)')
ax.set_ylabel('LOB events / second')
ax.set_title('LOB Event Rate by Hour')
ax.legend(frameon=False)
fig.suptitle(f'BTC Limit Order Book Activity — {SAMPLE}', fontsize=12, fontweight='bold')
plt.tight_layout()
save('08_lob_activity.png')

log("Plotting order placement relative to mid...")
new_orders = df_bd[df_bd['diff_type'] == 'new'].copy()
bids = new_orders[new_orders['side'] == 'B']['px'].dropna()
asks = new_orders[new_orders['side'] == 'A']['px'].dropna()
mid_est = (bids.median() + asks.median()) / 2
bid_bps = (bids - mid_est) / mid_est * 1e4
ask_bps = (asks - mid_est) / mid_est * 1e4
fig, ax = plt.subplots(figsize=(12, 4))
ax.hist(bid_bps.clip(-500, 0), bins=100, color='#2980B9', alpha=0.7, label='Bid orders', density=True)
ax.hist(ask_bps.clip(0, 500),  bins=100, color='#C0392B', alpha=0.7, label='Ask orders', density=True)
ax.axvline(0, color='#333', lw=1, ls='--', label='Mid estimate')
ax.set_xlabel('Distance from mid (bps)')
ax.set_ylabel('Density')
ax.set_title(f'New Resting Order Placement Relative to Mid (BTC, {SAMPLE}, hrs 10–15)')
ax.set_xlim(-500, 500)
ax.legend(frameon=False)
plt.tight_layout()
save('09_order_placement_vs_mid.png')

near_bid = bid_bps[bid_bps >= -20].median()
near_ask = ask_bps[ask_bps <=  20].median()
log(f"Near-touch bid placement : {near_bid:.2f} bps from mid")
log(f"Near-touch ask placement : {near_ask:.2f} bps from mid")
log(f"Implied half-spread proxy: ~{(near_ask - near_bid)/2:.2f} bps")


# ── 6. Summary stats ─────────────────────────────────────────────────
log("")
log("=" * 60)
log("SECTION 6: Summary statistics for RL environment design")
log("=" * 60)

btc_t  = df_trades_sample[df_trades_sample['coin'] == 'BTC']
btc_ov = ohlcv[ohlcv['coin'] == 'BTC']

stats = [
    ("Trades per day (BTC, Dec 15)",          f"{len(btc_t):,}"),
    ("Trades per second (BTC)",               f"{len(btc_t)/86400:.1f}"),
    ("Median trade size (BTC)",               f"{btc_t['sz'].median():.5f} BTC"),
    ("p95 trade size (BTC)",                  f"{btc_t['sz'].quantile(0.95):.4f} BTC"),
    ("Median notional per trade",             f"${(btc_t['px']*btc_t['sz']).median():,.0f}"),
    ("Orders per day (BTC, Dec 15)",          f"{len(df_ord):,}"),
    ("Orders per second (BTC)",               f"{len(df_ord)/86400:.0f}"),
    ("Median original order size (BTC)",      f"{df_ord['origSz'].median():.5f} BTC"),
    ("Bid share",                             f"{(~df_ord['isAsk']).mean():.3f}"),
    ("BTC price range (Dec 2025)",            f"${btc_ov['low'].min():,.0f} – ${btc_ov['high'].max():,.0f}"),
    ("Avg daily BTC volume (Dec 2025)",       f"${btc_ov['volume'].mean()/1e6:.0f}M USDC"),
    ("LOB events/sec (BTC, hrs 10-15)",       f"{len(df_bd)//(6*3600):,}"),
    ("New order fraction",                    f"{(df_bd['diff_type']=='new').mean():.1%}"),
    ("Implied half-spread proxy (BTC)",       f"~{(near_ask - near_bid)/2:.2f} bps"),
]

log("")
for k, v in stats:
    log(f"  {k:<45s}  {v}")

log("")
log("=" * 60)
log(f"EDA complete. {len(list(FIG_DIR.glob('*.png')))} figures saved to {FIG_DIR}")
log("=" * 60)
log("")
log(">>> Next: tell Claude about the market maker identification task.")
