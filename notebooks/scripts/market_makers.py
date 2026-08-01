"""
Market maker identification — Hyperliquid order flow.
Pilot scope: BTC, 2025-12-15 (order statuses + trades: full day; book diffs: hours 10-15,
matching the EDA sample window). Scale DATES/COINS/BOOK_DIFF_HOURS up once the pilot is
validated. Saves a per-address feature table and sanity-check figures.
Run from repo root.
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
OUT_DIR   = REPO / 'data' / 'processed'
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from read_data import read_orders, read_trades, read_book_diffs, load_user_map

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

# ── Pilot scope — widen these once validated ─────────────────────────
DATE            = '2025-12-15'
COIN             = 'BTC'
BOOK_DIFF_HOURS  = range(10, 16)   # matches EDA's sample window
MIN_ORDERS       = 20              # activity floor for the pilot (loosened vs. final)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def save(name):
    path = FIG_DIR / name
    plt.savefig(path)
    plt.close()
    log(f"  -> saved {name}")


# ── 1. Load raw data ─────────────────────────────────────────────────
log("=" * 60)
log(f"SECTION 1: Loading data — {COIN} {DATE}")
log("=" * 60)

log("Loading order statuses (24h)...")
orders = read_orders(
    ORDERS, MAPDIR, date=DATE, coin=COIN.lower(),
    columns=['ts', 'userId', 'statusId', 'isAsk', 'oid', 'timestampDiff',
             'orderTypeId', 'tifId'],
    apply_labels=True,
)
log(f"  {len(orders):,} order-status records, {orders['oid'].nunique():,} unique oids")

user_map = load_user_map(MAPDIR)
orders['address'] = orders['userId'].map(user_map)

log("Loading trades (24h)...")
trades = read_trades(TRADES, date=DATE, coins=[COIN], flatten_side_info=True)
log(f"  {len(trades):,} trades")

log(f"Loading book diffs (hours {BOOK_DIFF_HOURS.start}-{BOOK_DIFF_HOURS.stop - 1})...")
bd_frames = []
for h in tqdm(BOOK_DIFF_HOURS, desc="Book diff hours"):
    bd_frames.append(read_book_diffs(BOOKDIFFS, date=DATE, hour=h, coins=[COIN]))
book_diffs = pd.concat(bd_frames, ignore_index=True)
log(f"  {len(book_diffs):,} book diff records")


# ── 2. Per-order static attributes (oid is the join key everywhere) ──
log("")
log("=" * 60)
log("SECTION 2: Per-order attributes")
log("=" * 60)

orders_sorted = orders.sort_values('ts', kind='mergesort')  # stable: preserves file order on ns ties
first_per_oid = orders_sorted.groupby('oid').first()
last_per_oid  = orders_sorted.groupby('oid').last()

# isAsk/address/tif/orderType are static for an oid's whole lifecycle -> take from first event.
order_attrs = first_per_oid[['address', 'isAsk', 'tif', 'orderType', 'userId']].copy()
order_attrs['open_ts']     = first_per_oid['ts'].astype('int64')   # ns since epoch
order_attrs['terminal_ts'] = last_per_oid['ts'].astype('int64')
order_attrs['status']      = last_per_oid['status']
# timestampDiff at the terminal event = ms since original submission (order lifetime).
order_attrs['lifetime_ms'] = np.where(
    last_per_oid['status'].isin(['canceled', 'filled']),
    last_per_oid['timestampDiff'], np.nan,
)
log(f"  {len(order_attrs):,} distinct orders resolved")


# ── 3. Order-level heuristics: post-only usage, churn, quote lifetime ─
log("")
log("=" * 60)
log("SECTION 3: Order-level heuristics (post-only, churn, lifetime)")
log("=" * 60)

order_heur = order_attrs.groupby('address').agg(
    order_count=('isAsk', 'count'),  # any always-present column works; oid is the index here
    alo_frac=('tif', lambda s: (s == 'Alo').mean()),
    limit_frac=('orderType', lambda s: (s == 'Limit').mean()),
    cancel_frac=('status', lambda s: (s == 'canceled').mean()),
    median_lifetime_ms=('lifetime_ms', 'median'),
    mean_lifetime_ms=('lifetime_ms', 'mean'),
)
log(f"  computed for {len(order_heur):,} addresses")
log(f"  order_count>={MIN_ORDERS}: {(order_heur['order_count'] >= MIN_ORDERS).sum():,} addresses")


# ── 4. Maker/taker resolution + trade-level heuristics ────────────────
log("")
log("=" * 60)
log("SECTION 4: Maker/taker resolution")
log("=" * 60)

isask_lookup = order_attrs['isAsk']
trades['side0_isAsk'] = trades['side0_oid'].map(isask_lookup)
trades['side1_isAsk'] = trades['side1_oid'].map(isask_lookup)

resolved = trades['side0_isAsk'].notna() & trades['side1_isAsk'].notna()
consistent = resolved & (trades['side0_isAsk'] != trades['side1_isAsk'])
log(f"  oid resolved on both legs : {resolved.mean():.1%}")
log(f"  bid/ask sides consistent  : {consistent.mean():.1%}  (of resolved)"
    if resolved.sum() else "  no resolved rows")

# side == 'A' -> sell aggressor -> taker's own order isAsk=True, maker isAsk=False. Vice versa for 'B'.
maker_isAsk_expected = np.where(trades['side'] == 'A', False, True)
trades['side0_is_maker'] = consistent & (trades['side0_isAsk'] == maker_isAsk_expected)
trades['side1_is_maker'] = consistent & (trades['side1_isAsk'] == maker_isAsk_expected)

# TWAP execution slices never generate an order_statuses record (confirmed empirically: twap_id
# is set on a leg iff that leg's oid is absent from order_statuses), so they can never resolve
# via the isAsk join above. Hyperliquid TWAPs execute via periodic marketable clips rather than
# resting on the book (papers/Impact and Adverse Selection on Hyperliquid.pdf), so treat a
# TWAP-tagged leg as the taker whenever the other leg resolves normally -- this recovers trades
# that would otherwise be dropped entirely from maker_ratio.
side0_only = trades['side0_isAsk'].notna() & trades['side1_isAsk'].isna() & trades['side1_twap_id'].notna()
side1_only = trades['side1_isAsk'].notna() & trades['side0_isAsk'].isna() & trades['side0_twap_id'].notna()
check0 = trades.loc[side0_only, 'side0_isAsk'] == maker_isAsk_expected[side0_only.to_numpy()]
check1 = trades.loc[side1_only, 'side1_isAsk'] == maker_isAsk_expected[side1_only.to_numpy()]
log(f"  TWAP-recovered trades (side0 resolved): {side0_only.sum():,}, "
    f"aggressor-rule consistent: {check0.mean():.1%}" if side0_only.sum() else "  TWAP-recovered (side0): none")
log(f"  TWAP-recovered trades (side1 resolved): {side1_only.sum():,}, "
    f"aggressor-rule consistent: {check1.mean():.1%}" if side1_only.sum() else "  TWAP-recovered (side1): none")

trades.loc[side0_only, 'side0_is_maker'] = True
trades.loc[side0_only, 'side1_is_maker'] = False
trades.loc[side1_only, 'side1_is_maker'] = True
trades.loc[side1_only, 'side0_is_maker'] = False
consistent = consistent | side0_only | side1_only
log(f"  total usable trades (normal + TWAP-recovered): {consistent.mean():.1%}")

trades['notional'] = trades['px'] * trades['sz']

records = []
for leg in (0, 1):
    sub = trades[consistent][[f'side{leg}_user', f'side{leg}_is_maker', f'side{leg}_start_pos', 'notional']].copy()
    sub.columns = ['address', 'is_maker', 'start_pos', 'notional']
    records.append(sub)
legs = pd.concat(records, ignore_index=True)
legs['start_pos'] = pd.to_numeric(legs['start_pos'], errors='coerce')

trade_heur = legs.groupby('address').agg(
    trade_count=('is_maker', 'count'),
    maker_ratio=('is_maker', 'mean'),
    avg_abs_start_pos=('start_pos', lambda s: s.abs().mean()),
    avg_notional=('notional', 'mean'),
)
trade_heur['inventory_turnover_ratio'] = trade_heur['avg_abs_start_pos'] / (trade_heur['avg_notional'] / trades['px'].median())
log(f"  computed for {len(trade_heur):,} addresses")


# ── 5. Book-diff based two-sided coverage & quote uptime ──────────────
log("")
log("=" * 60)
log("SECTION 5: Two-sided coverage & quote uptime (book diffs)")
log("=" * 60)

window_start = pd.Timestamp(DATE) + pd.Timedelta(hours=BOOK_DIFF_HOURS.start)
window_end   = pd.Timestamp(DATE) + pd.Timedelta(hours=BOOK_DIFF_HOURS.stop)
window_start_ns, window_end_ns = window_start.value, window_end.value

new_mask = book_diffs['diff_type'] == 'new'
rem_mask = book_diffs['diff_type'] == 'remove'

open_ts_lookup     = order_attrs['open_ts']
terminal_ts_lookup = order_attrs['terminal_ts']

bd = book_diffs[new_mask | rem_mask].copy()
bd['ts'] = np.where(bd['diff_type'] == 'new',
                     bd['oid'].map(open_ts_lookup),
                     bd['oid'].map(terminal_ts_lookup))
n_unresolved = bd['ts'].isna().sum()
log(f"  book-diff events with no oid->ts match: {n_unresolved:,} / {len(bd):,} "
    f"({n_unresolved / len(bd):.1%}) — dropped")
bd = bd.dropna(subset=['ts'])
bd['ts'] = bd['ts'].astype('int64')
bd['ts'] = bd['ts'].clip(window_start_ns, window_end_ns)

starts = bd[bd['diff_type'] == 'new'][['user', 'side', 'oid', 'ts']].rename(columns={'ts': 'start'})
ends   = bd[bd['diff_type'] == 'remove'][['user', 'side', 'oid', 'ts']].rename(columns={'ts': 'end'})
intervals = starts.merge(ends, on=['user', 'side', 'oid'], how='outer')
intervals['start'] = intervals['start'].fillna(window_start_ns).astype('int64')
intervals['end']   = intervals['end'].fillna(window_end_ns).astype('int64')
intervals = intervals[intervals['end'] > intervals['start']]
log(f"  {len(intervals):,} resting-order intervals reconstructed "
    f"({intervals['user'].nunique():,} addresses)")

def merge_intervals(starts_ends):
    """Coalesce overlapping (start,end) pairs into a non-overlapping union."""
    arr = sorted(starts_ends)
    merged = []
    for s, e in arr:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

def intersect_duration(a, b):
    """Total overlap duration (ns) between two lists of non-overlapping (start,end) intervals."""
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo < hi:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total

log("Reconstructing per-address bid/ask presence intervals...")
presence_rows = []
for address, g in tqdm(intervals.groupby('user'), desc="Addresses"):
    bid = merge_intervals(list(zip(g.loc[g['side'] == 'B', 'start'], g.loc[g['side'] == 'B', 'end'])))
    ask = merge_intervals(list(zip(g.loc[g['side'] == 'A', 'start'], g.loc[g['side'] == 'A', 'end'])))
    both_dur = intersect_duration(bid, ask)
    any_union = merge_intervals(bid + ask)
    any_dur = sum(e - s for s, e in any_union)
    presence_rows.append((address, both_dur, any_dur))

presence = pd.DataFrame(presence_rows, columns=['address', 'both_ns', 'any_ns']).set_index('address')
window_ns = window_end_ns - window_start_ns
presence['two_sided_coverage'] = presence['both_ns'] / window_ns
presence['quote_uptime']       = presence['any_ns'] / window_ns
log(f"  computed for {len(presence):,} addresses")


# ── 6. Merge feature table ────────────────────────────────────────────
log("")
log("=" * 60)
log("SECTION 6: Merged feature table")
log("=" * 60)

features = order_heur.join(trade_heur, how='outer').join(presence, how='outer')
features = features[features['order_count'].fillna(0) >= MIN_ORDERS]
log(f"  {len(features):,} addresses pass activity floor (order_count >= {MIN_ORDERS})")

out_path = OUT_DIR / f'market_maker_features_pilot_{COIN}_{DATE}.parquet'
features.to_parquet(out_path)
log(f"  saved -> {out_path}")


# ── 7. Sanity-check figures ───────────────────────────────────────────
log("")
log("=" * 60)
log("SECTION 7: Sanity-check figures")
log("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes[0, 0].hist(features['maker_ratio'].dropna(), bins=50, color='#2D6A9F', alpha=0.85)
axes[0, 0].set_title('Maker ratio'); axes[0, 0].set_xlabel('fraction of trades as maker')

axes[0, 1].hist(features['two_sided_coverage'].dropna(), bins=50, color='#2D6A9F', alpha=0.85)
axes[0, 1].set_title('Two-sided coverage (hrs 10-15)'); axes[0, 1].set_xlabel('fraction of window')

axes[1, 0].hist(features['alo_frac'].dropna(), bins=50, color='#2D6A9F', alpha=0.85)
axes[1, 0].set_title('Post-only (ALO) fraction'); axes[1, 0].set_xlabel('fraction of orders')

med_life = features['median_lifetime_ms'].dropna()
axes[1, 1].hist(np.log10(med_life[med_life > 0]), bins=50, color='#2D6A9F', alpha=0.85)
axes[1, 1].set_title('log10(median order lifetime, ms)'); axes[1, 1].set_xlabel('log10(ms)')

fig.suptitle(f'Pilot Heuristic Distributions — {COIN} {DATE}', fontsize=12, fontweight='bold')
plt.tight_layout()
save('00_pilot_heuristic_distributions.png')

log("")
log("=" * 60)
log("PILOT COMPLETE")
log("=" * 60)
log(f"Feature table: {out_path}  ({len(features):,} addresses)")
log(f"Figures: {FIG_DIR}")
