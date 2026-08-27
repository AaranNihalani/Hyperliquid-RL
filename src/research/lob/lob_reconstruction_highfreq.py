"""
High-frequency LOB depth-snapshot reconstruction, for encoder pretraining specifically (Report
03 Section 2, per-professor feedback): the original pretraining corpus (lob_reconstruction_full.py)
samples the book at the RL environment's own 30-second decision frequency, but there is no reason
the encoder's own pretraining data needs to match that -- book_diffs supports reconstructing the
book at arbitrary precision, and this project's own measured block time (Report 00 Section on
timestamp granularity: median gap between distinct timestamps 83.2ms busy, 88.8ms quiet) is the
natural sampling timescale, matching what Guo et al.'s own FastLOB module does. Running the
encoder's pretraining corpus at 30-second resolution instead very plausibly loses far more
predictive signal than data volume does.

Same validated correctness logic as lob_reconstruction_full.py, unchanged: order-id reuse
handling and the trade-sweep correction for book_diffs' occasional missing removal events (see
that module's docstring for the full derivation and validation). The one real change is the book
data structure: a plain dict's O(P log P) full re-sort on every snapshot (P = current book depth,
several hundred price levels) is fine at 2,880 snapshots/day (30s ticks) but becomes the dominant
cost at high frequency -- swapped for sortedcontainers.SortedDict, which keeps price levels
incrementally ordered (O(log P) per insert/remove) so taking the top N_LEVELS is O(log P + N)
regardless of tick frequency. Tick frequency is an explicit CLI parameter here, decoupled from
configs/base.yaml's env.tick_freq_s (the RL decision frequency), since these no longer need to
be the same value.

--profile-one-hour is the required first step before committing to any full-day run: this is
already the heaviest job in the project at 30-second resolution (10-20 min/day just to read
book_diffs), and tick frequency multiplies the snapshot-extraction cost on top of that unchanged
read cost -- profile before guessing at what's actually feasible overnight.

Run from repo root, in tmux for anything beyond a one-hour profile.
"""

import sys
import time
import argparse
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = Path(__file__).resolve().parent.parent.parent.parent
BOOKDIFFS = REPO / 'data' / 'book_diffs'
TRADES = REPO / 'data' / 'trades'
OUT_DIR = REPO / 'data' / 'processed' / 'lob_snapshots_highfreq'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from tqdm import tqdm
from sortedcontainers import SortedDict
from src.data.read_data import read_book_diffs, read_trades

N_LEVELS = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_snapshot(bid_book: SortedDict, ask_book: SortedDict, n_levels=N_LEVELS):
    # SortedDict keeps keys in ascending order already -- top bids are the LAST n_levels keys
    # (reversed for highest-first), top asks are the FIRST n_levels keys. O(log P + n_levels)
    # via the underlying sorted-list index, not a full O(P log P) re-sort every call.
    bid_prices = bid_book.keys()[-n_levels:][::-1] if len(bid_book) else []
    ask_prices = ask_book.keys()[:n_levels] if len(ask_book) else []
    snap = np.full(4 * n_levels, np.nan)
    for i, p in enumerate(bid_prices):
        snap[2 * i], snap[2 * i + 1] = p, bid_book[p]
    for i, p in enumerate(ask_prices):
        snap[2 * n_levels + 2 * i], snap[2 * n_levels + 2 * i + 1] = p, ask_book[p]
    return snap


def process_day_coin(date, coin, tick_ms, hour_range=None, quiet=False):
    """hour_range: optional (date, [hours]) restriction for --profile-one-hour; None processes
    the full 6:00-UTC-to-6:00-UTC trading day. quiet=True disables the per-row tqdm bars --
    required when running multiple day-coin pairs in parallel worker processes, since several
    tqdm bars writing to the same stdout/log file at once garbles into unreadable interleaved
    output (the single-process case keeps them, for interactive profiling)."""
    t0 = time.time()
    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    if hour_range is not None:
        day_hours = hour_range
        window_start, window_end = day_hours[0][0], None  # set from actual data below
    else:
        day_hours = [(date, h) for h in range(6, 24)] + [(next_date, h) for h in range(0, 6)]

    bd_frames = []
    for d, h in tqdm(day_hours, desc=f'{date} {coin}: reading book_diffs', unit='hour', disable=quiet):
        try:
            bd_h = read_book_diffs(str(BOOKDIFFS), date=d, hour=h, coins=[coin])
        except ValueError:
            continue
        hour_start = pd.Timestamp(d) + pd.Timedelta(hours=h)
        n = len(bd_h)
        if not n:
            continue
        bd_h = bd_h.copy()
        row_time_ns = hour_start.value + np.arange(n) / n * 3.6e12
        bd_h['row_time'] = pd.to_datetime(row_time_ns.astype(np.int64))
        bd_frames.append(bd_h)
    bd = pd.concat(bd_frames, ignore_index=True)
    log(f"  [{date} {coin}] {len(bd):,} book_diff rows loaded, {time.time()-t0:.1f}s")

    if hour_range is not None:
        window_start = pd.Timestamp(day_hours[0][0]) + pd.Timedelta(hours=day_hours[0][1])
        window_end = pd.Timestamp(day_hours[-1][0]) + pd.Timedelta(hours=day_hours[-1][1] + 1)
    else:
        window_start, window_end = day_start, day_end

    tr_frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        tr_frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    trades = pd.concat(tr_frames, ignore_index=True)
    trades = trades[(trades['time'] >= window_start) & (trades['time'] < window_end)]
    trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)
    log(f"  [{date} {coin}] {len(trades):,} trades loaded, {time.time()-t0:.1f}s")

    ticks = pd.date_range(window_start, window_end, freq=f'{tick_ms}ms', inclusive='left')
    order_size, order_side_px = {}, {}
    bid_book, ask_book = SortedDict(), SortedDict()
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

    pbar = tqdm(total=len(bd), desc=f'{date} {coin}: reconstructing book', unit='row',
                mininterval=5.0, disable=quiet)
    bd_iter = iter(bd.itertuples(index=False))
    next_bd = safe_next(bd_iter)
    n_processed = 0
    while next_bd is not None:
        row = next_bd
        cur_time = row.row_time
        book = bid_book if row.side == 'B' else ask_book
        if row.diff_type == 'new':
            if row.oid in order_size:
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
            while next_tr is not None and next_tr.time < ticks[tick_idx]:
                apply_sweep(next_tr.px)
                next_tr = safe_next(tr_iter)
            snap = extract_snapshot(bid_book, ask_book)
            snapshots.append((ticks[tick_idx], *snap))
            tick_idx += 1
    pbar.n = len(bd)
    pbar.refresh()
    pbar.close()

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
    log(f"  [{date} {coin}] {len(snap_df):,} snapshots at {tick_ms}ms resolution, "
        f"{time.time()-t0:.1f}s total")
    return snap_df


def _build_and_save(date, coin, tick_ms):
    """Top-level, picklable wrapper for ProcessPoolExecutor: builds one day-coin pair quietly
    and saves it, returning only a short status string (not the dataframe itself) so results
    don't need to be pickled back through the pool -- each worker writes its own output file."""
    df = process_day_coin(date, coin, tick_ms, quiet=True)
    out = OUT_DIR / f'{date}_{coin}_{tick_ms}ms.parquet'
    df.to_parquet(out)
    return f'{date} {coin}: {len(df):,} snapshots -> {out.name}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-one-hour', type=str, default=None,
                         help="date to profile a single hour on, e.g. 2025-12-01")
    parser.add_argument('--hour', type=int, default=12)
    parser.add_argument('--coin', type=str, default='BTC')
    parser.add_argument('--tick-ms', type=int, default=1000,
                         help="snapshot frequency in milliseconds (default 1000ms = 1s, the "
                              "conservative end of the professor's suggested ~70ms-1s natural "
                              "block-time range)")
    parser.add_argument('--dates', type=str, default=None,
                         help="comma-separated dates to build at full-day scale")
    parser.add_argument('--workers', type=int, default=1,
                         help="parallel day-coin pairs to build at once via ProcessPoolExecutor "
                              "(each pair is fully independent -- separate book_diffs read, "
                              "separate output file). Size from measured per-pair peak RSS "
                              "(--profile-one-hour reports this) against free RAM, same as "
                              "episode_construction_full.py's N_WORKERS.")
    args = parser.parse_args()

    if args.profile_one_hour:
        t0 = time.time()
        df = process_day_coin(args.profile_one_hour, args.coin, args.tick_ms,
                               hour_range=[(args.profile_one_hour, args.hour)])
        out = OUT_DIR / f'profile_{args.profile_one_hour}_h{args.hour}_{args.coin}_{args.tick_ms}ms.parquet'
        df.to_parquet(out)
        log(f"Profiling run complete: {len(df):,} snapshots, {time.time()-t0:.1f}s total -> {out}")
        log(f"Extrapolated full-day estimate at this rate: {(time.time()-t0)*24:.0f}s "
            f"({(time.time()-t0)*24/60:.1f} min) -- book_diffs read cost does not scale exactly "
            f"linearly with hour count (some hours are busier than others), so treat this as a "
            f"rough guide, not an exact prediction")
        return

    if not args.dates:
        log("ERROR: --dates required for a full run (or use --profile-one-hour first)")
        return
    dates = args.dates.split(',')
    coins = ['BTC', 'ETH', 'SOL']
    tasks = [(d, c) for d in dates for c in coins]
    log(f"Running {len(dates)} day(s) x {len(coins)} coins at {args.tick_ms}ms resolution, "
        f"{args.workers} worker(s).")

    if args.workers == 1:
        for date, coin in tasks:
            df = process_day_coin(date, coin, args.tick_ms)
            df.to_parquet(OUT_DIR / f'{date}_{coin}_{args.tick_ms}ms.parquet')
        return

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_build_and_save, d, c, args.tick_ms): (d, c) for d, c in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            log(f"  progress: {i}/{len(tasks)} -- {result}")


if __name__ == '__main__':
    main()
