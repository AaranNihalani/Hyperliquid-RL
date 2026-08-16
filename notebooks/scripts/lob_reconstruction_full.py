"""
LOB depth-snapshot reconstruction, full scale: builds DeepLOB-format 10-level snapshots
(bid/ask price+volume at 10 levels per side, 40 values, Zhang/Zohren/Roberts 2019 format --
see the existing-code search in reports/tex/02_training-design.tex Section 4) at a fixed tick
frequency for every trading day in the pretrain window (Section 6.2, week 1: 2025-12-01
through 2025-12-05), across all 3 coins.

Mechanics validated in lob_reconstruction_pilot.py on one quiet hour (zero crossed-book
violations across 20 checkpoints, sensible price evolution): a live per-order size dict is
maintained (book_diffs' 'remove' events carry no size, only 'new'/'update' do) and aggregated
into per-price-level books.

Snapshot timing: an earlier version resolved each row's wall-clock time via 'new'-event
timestamps joined back to order_statuses (the approach used in episode_construction_full.py).
That produced a real bug at full-day scale -- book_diffs is loaded one hour-file at a time
(each hour-file inherently spans exactly one wall-clock hour), and whenever an oid's open
timestamp failed to resolve (which happens often enough over 24h, e.g. orders resting from
before day_start), current_time simply froze while book mutations kept being applied
underneath it; once a resolvable timestamp finally arrived, a burst of ticks got stamped with
whatever book state happened to exist at that moment, and any order that appeared during the
freeze (including economically negligible dust orders, seen down to 0.0001s of a coin) could
transiently become the best bid/ask. Confirmed via a full-day BTC profiling run: 2,186 / 2,880
ticks showed a crossed book, always with tiny (<0.001) residual sizes at the crossing side --
not a book-state corruption, a snapshot-timing artefact.

Fixed by dropping the order_statuses join entirely and linearly interpolating wall-clock time
across each hour-file's own row range instead (row i of n in the hour=6 file gets
06:00 + i/n * 1h): this can never freeze, matches the same row-order-is-chronological trust the
one-hour pilot already validated, and needs one fewer raw data source.

Two further bugs were found and fixed while chasing a persistently high crossed-book rate that
neither of the above explained (still 2,159-2,081/2,880 ticks crossed after both fixes above):
(1) untracked pre-existing orders receiving an 'update' then a later 'remove' produced a phantom
debit at their price level (fixed: skip 'update' for oids never seen via 'new'); (2) oid reuse
(confirmed at 383k/day for BTC alone) let a repeat 'new' silently overwrite tracking state for a
still-open oid, orphaning the earlier instance's contribution forever (fixed: treat a repeat
'new' as an implicit close of the stale instance first).

Neither fix meaningfully moved the violation rate, so the actual mechanism was traced directly:
instrumenting every touch to one specific frozen price level showed the state machine was
faithfully reproducing every book_diffs event for that price, and then genuinely received no
further events for the rest of the day, while real trades kept printing far below it (485k
trades that day crossed at or below that exact price, starting 4 seconds into the day). This is
not a logic bug: book_diffs' 'remove' events do not reliably fire for every price level consumed
when one incoming order sweeps through several resting levels at once (most plausible during the
highest-load periods, e.g. a fast crash) -- book_diffs alone is an incomplete record of fills.

Fixed by using the trades feed as an authoritative sweep signal, merged into the same
chronological stream as book_diffs: after every real trade at price P, any resting bid above P
or ask below P is cleared outright, since a print at P is impossible while a better-priced
resting order on the swept side still exists. This is the standard approach for L2/L3 book
reconstruction from a diff feed that cannot be trusted to report every removal on its own.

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

REPO = Path(__file__).resolve().parent.parent.parent
BOOKDIFFS = REPO / 'data' / 'book_diffs'
TRADES = REPO / 'data' / 'trades'
OUT_DIR = REPO / 'data' / 'processed' / 'lob_snapshots'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / 'scripts'))

import yaml
import numpy as np
import pandas as pd
from read_data import read_book_diffs, read_trades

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

    # Each hour-file inherently spans exactly one wall-clock hour; interpolate current_time
    # linearly across each hour-file's own row range (row i of n in the hour=6 file gets
    # 06:00 + i/n*1h) instead of resolving per-oid timestamps -- see module docstring for why.
    bd_frames = []
    for d, hours in [(date, range(6, 24)), (next_date, range(0, 6))]:
        for h in hours:
            try:
                bd_h = read_book_diffs(str(BOOKDIFFS), date=d, hour=h, coins=[coin])
            except ValueError:
                continue
            hour_start = pd.Timestamp(d) + pd.Timedelta(hours=h)
            n = len(bd_h)
            if n:
                bd_h = bd_h.copy()
                bd_h['row_time'] = hour_start + pd.to_timedelta(
                    np.arange(n) / n * 3600, unit='s')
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
    snapshots = []
    tick_idx = 0

    def safe_next(it):
        try:
            return next(it)
        except StopIteration:
            return None

    bd_iter = iter(bd.itertuples(index=False))
    tr_iter = iter(trades.itertuples(index=False))
    next_bd = safe_next(bd_iter)
    next_tr = safe_next(tr_iter)

    while next_bd is not None or next_tr is not None:
        if next_tr is None or (next_bd is not None and next_bd.row_time <= next_tr.time):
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
                order_size[row.oid] = row.sz
                order_side_px[row.oid] = (row.side, row.px)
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
            next_bd = safe_next(bd_iter)
        else:
            row = next_tr
            cur_time = row.time
            # trade-sweep: book_diffs' 'remove' events do not reliably fire for every price
            # level consumed when one order sweeps several levels at once (see module
            # docstring). A print at row.px is impossible while a better-priced resting order
            # on the swept side still exists, so clear anything left stranded above/below it.
            p = row.px
            for k in [k for k in bid_book if k > p]:
                del bid_book[k]
            for k in [k for k in ask_book if k < p]:
                del ask_book[k]
            next_tr = safe_next(tr_iter)

        while tick_idx < len(ticks) and cur_time >= ticks[tick_idx]:
            snap = extract_snapshot(bid_book, ask_book)
            snapshots.append((ticks[tick_idx], *snap))
            tick_idx += 1

    cols = ['tick_time'] + [f'{s}_{v}_{lvl}' for s in ['bid', 'ask'] for lvl in range(N_LEVELS)
                             for v in ['px', 'sz']]
    # column order must match extract_snapshot's layout: bid_px0,bid_sz0,...,ask_px0,ask_sz0,...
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
    args = parser.parse_args()

    if args.profile_one_day:
        df = process_day_coin(args.profile_one_day, args.coin)
        out = OUT_DIR / f'profile_{args.profile_one_day}_{args.coin}.parquet'
        df.to_parquet(out)
        log(f"Profiling run complete: {len(df):,} snapshots -> {out}")
        return

    log("WARNING: running all 5 pretrain days x 3 coins sequentially in the foreground. "
        "Profile one day first (--profile-one-day) to size expected runtime before this.")
    for date in PRETRAIN_DATES:
        for coin in COINS:
            df = process_day_coin(date, coin)
            df.to_parquet(OUT_DIR / f'{date}_{coin}.parquet')


if __name__ == '__main__':
    main()
