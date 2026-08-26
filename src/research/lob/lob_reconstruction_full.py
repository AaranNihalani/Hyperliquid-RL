"""
LOB depth-snapshot reconstruction, full scale: builds DeepLOB-format 10-level snapshots
(bid/ask price+volume at 10 levels per side, 40 values, Zhang/Zohren/Roberts 2019 format --
see the existing-code search in reports/tex/02_training-design.tex Section 4) at a fixed tick
frequency for every trading day in the pretrain window (Section 6.2, week 1: 2025-12-01
through 2025-12-05), across all 3 coins.

Rewritten from scratch (2026-08-17) after five rounds of incremental patching left a residual
of correctness bugs that kept partially reappearing. Full debugging history below; the design
that finally holds is simpler than any of the intermediate versions, not more complex.

MECHANICS (validated first on a one-hour pilot, lob_reconstruction_pilot.py: zero crossed-book
violations across 20 checkpoints). book_diffs gives per-order events, not price-level deltas:
'new' (has size), 'update' (partial fill/resize, has old+new size), 'remove' (order gone --
carries NO size at all, so the size to subtract must already be known). A dict tracks each
currently-open order's size and (side, price); book_diffs' own price field always matches an
order's 'new'-event price for every later event on that oid (checked directly: zero mismatches
across 543,949 updates and 34.66M removes on one real day), so price never needs re-tracking.

TWO REAL DATA CHARACTERISTICS THAT BROKE A NAIVE IMPLEMENTATION, both confirmed directly against
raw data, not assumed:

1. Order-id reuse. The same oid gets reused for logically different orders within one day --
   383,307 duplicate 'new' events for the same oid on one BTC day alone. A naive tracker
   silently overwrites its record of the previous instance when a reused oid's 'new' arrives
   again, permanently orphaning that instance's contribution to its price level. Fixed: a repeat
   'new' for an oid still marked open first closes out the stale instance (subtracts its size
   from its price level) before opening the new one.

2. book_diffs occasionally does not report every price level a large trade consumed in one
   sweep. Confirmed by direct trace: an order at a specific price received 12,474 real book_diffs
   events throughout a day, all correctly processed, and then genuinely no further event for
   hours, while real trades kept printing far below that price the entire time (485k trades that
   day crossed at or below it). Hyperliquid's own docs say 'remove' covers both cancellation and
   complete fill, so this isn't a general reliability problem (thousands of clean fill-driven
   removes exist elsewhere) -- it's a rare gap, most plausible exactly when many price levels get
   consumed near-instantly (e.g. a fast crash). No per-row logic fix addresses a genuinely
   missing event; the trades feed is used as a corrective signal instead: at every 30-second
   tick, before taking the snapshot, every real trade with a timestamp before that tick is
   applied as a sweep (any resting bid above the trade price, or ask below it, is cleared, since
   a print at that price is impossible while a better-priced resting order on the swept side
   still exists). Clearing a price level also retires every oid that was resting there from the
   tracking dict, so a later, redundant book_diffs 'remove' for one of them can't double-subtract
   against a price already cleared.

WHY THE SWEEP RUNS AT TICK BOUNDARIES, NOT INTERLEAVED EVENT-BY-EVENT WITH BOOK_DIFFS: an
earlier version tried to merge book_diffs and trades into one precisely time-ordered stream,
which needed book_diffs' own events (no per-row timestamp in the raw data) to be assigned an
accurate wall-clock time. That took five rounds of increasingly fragile fixes -- resolving
timestamps via order_statuses, discovered to freeze on failed lookups; replaced with whole-hour
linear interpolation, too crude during bursty periods; replaced with anchor-based interpolation
using order_statuses timestamps, which then broke on the SAME oid-reuse characteristic above
(a single oid->timestamp dict silently mismatches a reused oid's later occurrences to an
earlier, wrong instance's real open time, and did so badly enough in one traced hour to collapse
102,595 consecutive rows onto one identical interpolated timestamp) -- and a fix for that
(restricting the timestamp resolution to only a reused oid's first occurrence) reduced anchor
density enough to introduce a different, smaller set of misorderings elsewhere rather than
reaching zero. The pattern across all of this: fine-grained event-level ordering between two
independently-produced data feeds is fragile at a precision this data cannot reliably support.

The fix is to stop needing that precision. The sweep only ever needs to answer "did this trade
happen before or after this 30-second tick" -- trades carry real timestamps, so that comparison
against a fixed tick boundary is exact, with no interpolation involved at all. book_diffs' own
row order is still trusted as chronological within an hour (each hour-file inherently spans one
wall-clock hour, per the one-hour pilot's validation), so a simple whole-hour linear spread is
enough to bucket book_diffs rows into roughly the right tick -- it no longer needs to be
precise, because the tick-boundary sweep independently guarantees the crossed-book invariant
regardless of book_diffs' own timing accuracy.

WARNING -- this is likely the single heaviest job in the whole project. A single hour of
book_diffs was measured at up to 6.0M rows / 53.5s (busy) and 1.7M rows / 13.2s (quiet);
reading a full day (24h) for one coin is therefore roughly 10-20 minutes, and the live-book
state-machine adds further per-row processing on top of the read itself. Profile one day before
committing to the 5-day pretrain window across all 3 coins; do not run this in the foreground.

Run from repo root.
"""

import sys
import time
import argparse
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
BOOKDIFFS = REPO / 'data' / 'book_diffs'
TRADES = REPO / 'data' / 'trades'
OUT_DIR = REPO / 'data' / 'processed' / 'lob_snapshots'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))

import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.data.read_data import read_book_diffs, read_trades

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
TICK_S = CONFIG['env']['tick_freq_s']
N_LEVELS = 10
PRETRAIN_DATES = ['2025-12-01', '2025-12-02', '2025-12-03', '2025-12-04', '2025-12-05']
COINS = ['BTC', 'ETH', 'SOL']


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_snapshot(bid_book, ask_book, n_levels=N_LEVELS):
    bid_prices = sorted(bid_book.keys(), reverse=True)[:n_levels]
    ask_prices = sorted(ask_book.keys())[:n_levels]
    snap = np.full(4 * n_levels, np.nan)
    for i, p in enumerate(bid_prices):
        snap[2 * i], snap[2 * i + 1] = p, bid_book[p]
    for i, p in enumerate(ask_prices):
        snap[2 * n_levels + 2 * i], snap[2 * n_levels + 2 * i + 1] = p, ask_book[p]
    return snap


def process_day_coin(date, coin):
    t0 = time.time()
    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    day_hours = [(date, h) for h in range(6, 24)] + [(next_date, h) for h in range(0, 6)]

    bd_frames = []
    for d, h in tqdm(day_hours, desc=f'{date} {coin}: reading book_diffs', unit='hour'):
        try:
            bd_h = read_book_diffs(str(BOOKDIFFS), date=d, hour=h, coins=[coin])
        except ValueError:
            continue
        hour_start = pd.Timestamp(d) + pd.Timedelta(hours=h)
        n = len(bd_h)
        if not n:
            continue
        bd_h = bd_h.copy()
        # row order within an hour-file is trusted as chronological (validated on the one-hour
        # pilot); a whole-hour linear spread is only needed to bucket rows into roughly the
        # right 30-second tick -- it does not need to be precise, because the tick-boundary
        # trade-sweep below independently guarantees the crossed-book invariant regardless of
        # book_diffs' own timing accuracy (see module docstring for why this is safe).
        row_time_ns = hour_start.value + np.arange(n) / n * 3.6e12
        bd_h['row_time'] = pd.to_datetime(row_time_ns.astype(np.int64))
        bd_frames.append(bd_h)
    bd = pd.concat(bd_frames, ignore_index=True)
    log(f"  [{date} {coin}] {len(bd):,} book_diff rows loaded, {time.time()-t0:.1f}s")

    tr_frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        tr_frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    trades = pd.concat(tr_frames, ignore_index=True)
    trades = trades[(trades['time'] >= day_start) & (trades['time'] < day_end)]
    trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)
    log(f"  [{date} {coin}] {len(trades):,} trades loaded, {time.time()-t0:.1f}s")

    ticks = pd.date_range(day_start, day_end, freq=f'{TICK_S}s', inclusive='left')
    order_size, order_side_px = {}, {}
    bid_book, ask_book = {}, {}
    # reverse index (side, px) -> set(oid): needed so a trade-sweep can retire every order
    # resting at a cleared price level from order_size/order_side_px too, not just zero out the
    # book total -- otherwise a redundant book_diffs 'remove' for one of those same oids,
    # arriving later, double-subtracts against a price the sweep already cleared and creates a
    # fresh phantom negative exactly where the sweep just fixed one.
    price_oids = {}
    snapshots = []
    tick_idx = 0

    def register(oid, side, px):
        price_oids.setdefault((side, px), set()).add(oid)

    def unregister(oid, side, px):
        oids = price_oids.get((side, px))
        if oids is not None:
            oids.discard(oid)
            if not oids:
                del price_oids[(side, px)]

    def safe_next(it):
        try:
            return next(it)
        except StopIteration:
            return None

    def apply_sweep(p):
        # book_diffs occasionally drops a removal event for a price level consumed when one
        # order sweeps several resting levels at once (rare, confirmed via direct trace -- see
        # module docstring), so a print at price p is impossible while a better-priced resting
        # order on the swept side still exists in reality even if our diff stream never told us.
        # Clear anything left stranded above/below it, and retire every oid that was resting
        # there so a later, redundant 'remove' for one of them can't double-subtract against a
        # price we've already cleared.
        for k in [k for k in bid_book if k > p]:
            del bid_book[k]
            for oid in price_oids.pop(('B', k), ()):
                order_size.pop(oid, None)
                order_side_px.pop(oid, None)
        for k in [k for k in ask_book if k < p]:
            del ask_book[k]
            for oid in price_oids.pop(('A', k), ()):
                order_size.pop(oid, None)
                order_side_px.pop(oid, None)

    tr_iter = iter(trades.itertuples(index=False))
    next_tr = safe_next(tr_iter)

    pbar = tqdm(total=len(bd), desc=f'{date} {coin}: reconstructing book', unit='row')
    bd_iter = iter(bd.itertuples(index=False))
    next_bd = safe_next(bd_iter)
    n_processed = 0
    while next_bd is not None:
        row = next_bd
        cur_time = row.row_time
        book = bid_book if row.side == 'B' else ask_book
        if row.diff_type == 'new':
            if row.oid in order_size:
                # oid reuse: confirmed on real data (383k/day for BTC alone) -- the exchange
                # or data pipeline recycles oid values for logically different orders over a
                # full day. Our dict still holds stale state from the prior use of this oid
                # that was never explicitly closed out; treat this 'new' as an implicit close
                # of that stale instance first, or its contribution would sit as a permanent
                # phantom at its (possibly different) price level forever.
                stale_sz = order_size[row.oid]
                stale_side, stale_px = order_side_px[row.oid]
                stale_book = bid_book if stale_side == 'B' else ask_book
                stale_book[stale_px] = stale_book.get(stale_px, 0.0) - stale_sz
                if stale_book[stale_px] <= 1e-12:
                    del stale_book[stale_px]
                unregister(row.oid, stale_side, stale_px)
            order_size[row.oid] = row.sz
            order_side_px[row.oid] = (row.side, row.px)
            register(row.oid, row.side, row.px)
            book[row.px] = book.get(row.px, 0.0) + row.sz
        elif row.diff_type == 'update':
            if row.oid in order_size:
                old = order_size[row.oid]
                book[row.px] = book.get(row.px, 0.0) + (row.new_sz - old)
                order_size[row.oid] = row.new_sz
            # else: order predates this window, no true baseline size -- skip rather than
            # fabricate one (see module docstring for why this matters).
        elif row.diff_type == 'remove':
            sz = order_size.pop(row.oid, None)
            side_px = order_side_px.pop(row.oid, None)
            if sz is not None and side_px is not None:
                _, px = side_px
                book[px] = book.get(px, 0.0) - sz
                if book[px] <= 1e-12:
                    del book[px]
                unregister(row.oid, side_px[0], px)
        next_bd = safe_next(bd_iter)
        n_processed += 1
        if n_processed % 200_000 == 0:
            pbar.update(200_000)

        while tick_idx < len(ticks) and cur_time >= ticks[tick_idx]:
            # apply every trade with a real timestamp strictly before this tick, in order, so
            # each one's sweep sees the book state left by the ones before it -- exact, since
            # trades carry real timestamps and ticks are exact fixed boundaries; no
            # interpolation involved in this decision at all.
            while next_tr is not None and next_tr.time < ticks[tick_idx]:
                apply_sweep(next_tr.px)
                next_tr = safe_next(tr_iter)
            snap = extract_snapshot(bid_book, ask_book)
            snapshots.append((ticks[tick_idx], *snap))
            tick_idx += 1
    pbar.n = len(bd)
    pbar.refresh()
    pbar.close()

    # drain any remaining trades (after the last book_diffs row but still within the day)
    # against any ticks not yet reached
    while tick_idx < len(ticks):
        while next_tr is not None and next_tr.time < ticks[tick_idx]:
            apply_sweep(next_tr.px)
            next_tr = safe_next(tr_iter)
        snap = extract_snapshot(bid_book, ask_book)
        snapshots.append((ticks[tick_idx], *snap))
        tick_idx += 1

    cols = (['tick_time']
            + [f'bid_{v}_{lvl}' for lvl in range(N_LEVELS) for v in ['px', 'sz']]
            + [f'ask_{v}_{lvl}' for lvl in range(N_LEVELS) for v in ['px', 'sz']])
    snap_df = pd.DataFrame(snapshots, columns=cols)
    snap_df['coin'], snap_df['date'] = coin, date
    log(f"  [{date} {coin}] {len(snap_df)} snapshots, {time.time()-t0:.1f}s total")
    return snap_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-one-day', type=str, default=None)
    parser.add_argument('--coin', type=str, default='BTC')
    parser.add_argument('--dates', type=str, default=None,
                         help="comma-separated dates to build, overriding PRETRAIN_DATES -- e.g. "
                              "the 11 weekend/festival days outside the RL-relevant 19-day "
                              "universe, added to the encoder pretraining corpus specifically "
                              "since they were never allocated to RL-train/test in the first "
                              "place and their real data is otherwise sitting unused")
    parser.add_argument('--pairs', type=str, default=None,
                         help="comma-separated date:coin pairs for exact targeted builds "
                              "(e.g. 2025-12-17:BTC,2025-12-10:ETH), instead of --dates' "
                              "all-3-coins-per-date behaviour")
    args = parser.parse_args()

    if args.profile_one_day:
        df = process_day_coin(args.profile_one_day, args.coin)
        out = OUT_DIR / f'profile_{args.profile_one_day}_{args.coin}.parquet'
        df.to_parquet(out)
        log(f"Profiling run complete: {len(df):,} snapshots -> {out}")
        return

    if args.pairs:
        pairs = [p.split(':') for p in args.pairs.split(',')]
        log(f"WARNING: running {len(pairs)} targeted (date, coin) pair(s) sequentially in the foreground.")
        for date, coin in pairs:
            df = process_day_coin(date, coin)
            df.to_parquet(OUT_DIR / f'{date}_{coin}.parquet')
        return

    dates = args.dates.split(',') if args.dates else PRETRAIN_DATES
    log(f"WARNING: running {len(dates)} day(s) x 3 coins sequentially in the foreground. "
        "Profile one day first (--profile-one-day) to size expected runtime before this.")
    for date in dates:
        for coin in COINS:
            df = process_day_coin(date, coin)
            df.to_parquet(OUT_DIR / f'{date}_{coin}.parquet')


if __name__ == '__main__':
    main()
