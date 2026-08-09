"""
Quote-footprint exemplar plots: for a handful of hand-picked addresses (top BTC candidates
by mm_score + one low-score contrast address), reconstruct their actual resting bid/ask quote
prices over one day from book_diffs and plot against the day's trade price. Visual sanity
check that high-scoring addresses really do look like market makers (tight two-sided quoting)
versus the contrast address (one-sided/sparse). Run from repo root.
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
FIG_DIR   = REPO / 'notebooks' / 'figures' / 'market_makers'
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from read_data import read_orders, read_trades, read_book_diffs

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

DATE = '2025-12-15'
COIN = 'BTC'
CONTRAST_ADDR = '0x5306cb5adfbaf940ce3dba0ac41d903dc70a766e'
CACHE_PATH = DATA / 'processed' / f'mm_footprint_quotes_{COIN}_{DATE}.parquet'

# Top 3 BTC candidates by mm_score, plus one contrast address excluded by the quoting-activity
# floor (quote_uptime == 0 -- never once rested a visible order).
EXEMPLARS = {
    '0x4e614a1dc65a06d55203e55ac33b295a068d4684': 'top candidate #1 (score=0.950)',
    '0x1dd4af3383fce2ee4a40d9fb6766cbfcce2ddbce': 'top candidate #2 (score=0.945)',
    '0xadcbc1f36213b15399e0497508c50a1cda7bf08f': 'top candidate #3 (score=0.942)',
    CONTRAST_ADDR: 'contrast: excluded by activity floor (quote_uptime = 0)',
}

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


if CACHE_PATH.exists():
    log(f"Loading cached resting-quote placements from {CACHE_PATH}...")
    new_quotes = pd.read_parquet(CACHE_PATH)
    log(f"  {len(new_quotes):,} cached resting-quote placements")
else:
    log(f"Loading book diffs for {COIN} {DATE} (24h), filtering to {len(EXEMPLARS)} exemplar addresses...")
    bd_frames = []
    for h in tqdm(range(24), desc="Book diff hours"):
        bd_h = read_book_diffs(BOOKDIFFS, date=DATE, hour=h, coins=[COIN])
        bd_h = bd_h[bd_h['user'].isin(EXEMPLARS)]
        if len(bd_h):
            bd_h['hour'] = h
            bd_frames.append(bd_h)
    bd = pd.concat(bd_frames, ignore_index=True)
    log(f"  {len(bd):,} book-diff records for exemplar addresses")

    relevant_oids = set(bd['oid'].unique())
    log(f"  {len(relevant_oids):,} distinct oids to resolve timestamps for")

    log("Loading order statuses (24h) and filtering to relevant oids...")
    orders = read_orders(
        ORDERS, MAPDIR, date=DATE, coin=COIN.lower(),
        columns=['ts', 'oid', 'statusId', 'isAsk'],
        apply_labels=False,
    )
    orders = orders[orders['oid'].isin(relevant_oids)]
    log(f"  {len(orders):,} matching order-status records")
    orders_sorted = orders.sort_values('ts', kind='mergesort')
    first = orders_sorted.groupby('oid').first()
    last  = orders_sorted.groupby('oid').last()
    open_ts_lookup     = first['ts'].astype('int64')
    terminal_ts_lookup = last['ts'].astype('int64')

    bd['ts'] = np.where(bd['diff_type'] == 'new',
                         bd['oid'].map(open_ts_lookup),
                         bd['oid'].map(terminal_ts_lookup))
    bd = bd.dropna(subset=['ts'])
    bd['ts'] = pd.to_datetime(bd['ts'].astype('int64'))
    bd = bd[bd['diff_type'].isin(['new', 'remove'])]  # 'new' gives the resting price; use those only
    new_quotes = bd[bd['diff_type'] == 'new'].copy()
    log(f"  {len(new_quotes):,} resting-quote placements resolved with timestamps")
    new_quotes.to_parquet(CACHE_PATH)
    log(f"  cached -> {CACHE_PATH}")

log(f"Loading trades for {COIN} {DATE} (price reference line + contrast address's own fills)...")
trades = read_trades(TRADES, date=DATE, coins=[COIN], flatten_side_info=True)
trades = trades.sort_values('time')
contrast_trades = trades[(trades['side0_user'] == CONTRAST_ADDR) | (trades['side1_user'] == CONTRAST_ADDR)]
log(f"  {len(contrast_trades):,} trades involving the contrast address")

log("Plotting quote footprints...")
fig, axes = plt.subplots(len(EXEMPLARS), 1, figsize=(13, 4 * len(EXEMPLARS)), sharex=True)
for ax, (addr, label) in zip(axes, EXEMPLARS.items()):
    ax.plot(trades['time'], trades['px'], color='#999999', lw=0.6, alpha=0.7, label='trade price', zorder=1)
    sub = new_quotes[new_quotes['user'] == addr]
    bids = sub[sub['side'] == 'B']
    asks = sub[sub['side'] == 'A']
    ax.scatter(bids['ts'], bids['px'], s=4, color='#2980B9', alpha=0.5, label='bid quote', zorder=2)
    ax.scatter(asks['ts'], asks['px'], s=4, color='#C0392B', alpha=0.5, label='ask quote', zorder=2)
    if addr == CONTRAST_ADDR:
        ax.scatter(contrast_trades['time'], contrast_trades['px'], s=10, color='#333333',
                   marker='x', alpha=0.6, label='own trade (taker fill)', zorder=3)
        ax.set_title(f"{addr[:10]}...  —  {label}  "
                     f"({len(sub):,} new quotes, {len(contrast_trades):,} taker fills this day)")
    else:
        ax.set_title(f"{addr[:10]}...  —  {label}  ({len(sub):,} new quotes this day)")
    ax.set_ylabel('USD')
    ax.legend(frameon=False, loc='upper right', markerscale=3)
axes[-1].set_xlabel('time (UTC)')
fig.suptitle(f'Quote Footprint vs. Trade Price — {COIN} {DATE}', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / '05_quote_footprint_exemplars.png')
plt.close()
log("  -> saved 05_quote_footprint_exemplars.png")

log("")
log("QUOTE FOOTPRINT COMPLETE")
