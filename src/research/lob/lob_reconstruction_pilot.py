"""
LOB depth-snapshot reconstruction, step 1: validate the live-book-state mechanics on one
quiet hour before committing to the full-month build. Target output format follows DeepLOB's
standard 10-level snapshot (Zhang, Zohren & Roberts 2019, adapted per the existing-code search
for AMM-ORL/Guo et al.): bid/ask price and aggregated volume at the top 10 price levels per
side, 40 values per snapshot -- not a full order-by-order book, a much lighter target than
that would be.

book_diffs has no per-row timestamp and 'remove' events carry no size (only 'new' and 'update'
do): the live book is reconstructed by tracking each order's current size in a dict (oid ->
size), updated on 'new'/'update' and consumed on 'remove'. Row order within an hour file is
trusted as chronological (oids are sequential integers, confirmed consecutive in a 'new'-event
sample), avoiding a per-row timestamp join back to order_statuses for this validation pass.

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
BOOKDIFFS = REPO / 'data' / 'book_diffs'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from src.data.read_data import read_book_diffs

DATE, HOUR, COIN = '2025-12-15', 6, 'BTC'
N_LEVELS = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_snapshot(bid_book, ask_book, n_levels=N_LEVELS):
    """bid_book/ask_book: {price: size}. Returns a 4*n_levels array: bid_px, bid_sz, ask_px,
    ask_sz at each of the top n_levels (highest bids, lowest asks), NaN-padded if fewer exist."""
    bid_prices = sorted(bid_book.keys(), reverse=True)[:n_levels]
    ask_prices = sorted(ask_book.keys())[:n_levels]
    snap = np.full(4 * n_levels, np.nan)
    for i, p in enumerate(bid_prices):
        snap[2 * i], snap[2 * i + 1] = p, bid_book[p]
    for i, p in enumerate(ask_prices):
        snap[2 * n_levels + 2 * i], snap[2 * n_levels + 2 * i + 1] = p, ask_book[p]
    return snap


log(f"Loading {COIN} book_diffs, {DATE} hour {HOUR}...")
bd = read_book_diffs(str(BOOKDIFFS), date=DATE, hour=HOUR, coins=[COIN])
log(f"  {len(bd):,} rows ({bd['diff_type'].value_counts().to_dict()})")

order_size = {}          # oid -> current resting size
order_side_px = {}       # oid -> (side, px), needed at remove time
bid_book, ask_book = {}, {}  # price -> aggregated size

snapshots = []
snapshot_points = set(np.linspace(0, len(bd) - 1, 20, dtype=int))  # 20 evenly-spaced checkpoints

t0 = time.time()
for i, row in enumerate(bd.itertuples(index=False)):
    book = bid_book if row.side == 'B' else ask_book
    if row.diff_type == 'new':
        if row.oid in order_size:
            # oid reuse (confirmed on real full-day data, see lob_reconstruction_full.py):
            # close out the stale prior instance before opening the new one.
            stale_sz = order_size[row.oid]
            stale_side, stale_px = order_side_px[row.oid]
            stale_book = bid_book if stale_side == 'B' else ask_book
            stale_book[stale_px] = stale_book.get(stale_px, 0.0) - stale_sz
            if stale_book[stale_px] <= 1e-12:
                del stale_book[stale_px]
        order_size[row.oid] = row.sz
        order_side_px[row.oid] = (row.side, row.px)
        book[row.px] = book.get(row.px, 0.0) + row.sz
    elif row.diff_type == 'update':
        if row.oid in order_size:
            old = order_size[row.oid]
            book[row.px] = book.get(row.px, 0.0) + (row.new_sz - old)
            order_size[row.oid] = row.new_sz
        # else: order predates this window (no 'new' seen); skip rather than fabricate a
        # baseline -- see lob_reconstruction_full.py for the full explanation of why this
        # matters (a later 'remove' would otherwise subtract a size never credited).
    elif row.diff_type == 'remove':
        sz = order_size.pop(row.oid, None)
        side_px = order_side_px.pop(row.oid, None)
        if sz is not None and side_px is not None:
            _, px = side_px
            book[px] = book.get(px, 0.0) - sz
            if book[px] <= 1e-12:
                del book[px]

    if i in snapshot_points:
        snap = extract_snapshot(bid_book, ask_book)
        best_bid, best_ask = snap[0], snap[20]
        snapshots.append({'row_idx': i, 'best_bid': best_bid, 'best_ask': best_ask,
                           'n_bid_levels': len(bid_book), 'n_ask_levels': len(ask_book)})

log(f"Processed {len(bd):,} rows in {time.time()-t0:.1f}s")
log("")
log("Sanity check: 20 evenly-spaced snapshots through the hour")
snaps_df = pd.DataFrame(snapshots)
log(snaps_df.to_string(index=False))

violations = (snaps_df['best_bid'] >= snaps_df['best_ask']).sum()
log(f"\nCrossed-book violations (best_bid >= best_ask): {violations} / {len(snaps_df)}")
log(f"Final live book size: {len(bid_book)} bid levels, {len(ask_book)} ask levels")
log(f"Final best bid/ask: {max(bid_book.keys()):.2f} / {min(ask_book.keys()):.2f}")
