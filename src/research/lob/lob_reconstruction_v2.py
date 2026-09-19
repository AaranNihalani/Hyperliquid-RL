"""
LOB reconstruction v2: 1-second, 10-level, full-depth snapshots with the same schema/file layout
as lob_reconstruction_highfreq.py, but built with the corrected logic of
src/research/time_travel/data_builder.py (imported, not modified):
  * row times from align_row_times (trade-oid anchored piecewise-linear interpolation),
  * the 'uncross' rule (a new resting order deletes stale opposite-side orders it would cross)
    instead of the trade-sweep applied at interpolated times,
  * 3-hour warm-up before the 06:00 UTC day start.
new/update/remove semantics and oid reuse are handled by data_builder.Book.apply (identical to
lob_reconstruction_full.py). Book holds the FULL book (aggregated volume per price level); the
top-two restriction in data_builder is only in its event recorder, not in the Book.
No lookahead: the snapshot at tick T reflects exactly those rows whose aligned time is <= T.
Output: data/processed/lob_snapshots_highfreq_v2/<date>_<COIN>_1000ms.parquet
"""
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import islice

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.research.time_travel.data_builder import Book, _hour_stream, TICK, SZ_SCALE

OUT_DIR = REPO / 'data' / 'processed' / 'lob_snapshots_highfreq_v2'
N_LEVELS = 10


def snapshot_into(out, i, book, tick):
    """Write top-10 levels of both sides into row i of out (cols: 10x(bpx,bsz) then 10x(apx,asz))."""
    b, a = book.bid, book.ask
    nb = min(len(b), N_LEVELS)
    for j in range(nb):
        p, v = b.peekitem(-1 - j)
        out[i, 2 * j] = p * tick
        out[i, 2 * j + 1] = v / SZ_SCALE
    na = min(len(a), N_LEVELS)
    for j in range(na):
        p, v = a.peekitem(j)
        out[i, 2 * N_LEVELS + 2 * j] = p * tick
        out[i, 2 * N_LEVELS + 2 * j + 1] = v / SZ_SCALE


def run_stream(hour_streams, book, tick, tick_ns, start_ns, n_ticks):
    """hour_streams: iterable of lists of (t_ns, oid, side, px_tick, kind, sz_int), globally time
    ordered. Returns (n_ticks, 40) array of snapshots at start_ns + k*tick_ns."""
    out = np.full((n_ticks, 4 * N_LEVELS), np.nan)
    k = 0
    for rows in hour_streams:
        for (t, oid, side, p, kind, sz) in rows:
            while k < n_ticks and start_ns + k * tick_ns < t:
                snapshot_into(out, k, book, tick); k += 1
            book.apply(oid, side, p, kind, sz)
        if k >= n_ticks:
            break
    while k < n_ticks:
        snapshot_into(out, k, book, tick); k += 1
    return out


def build_day_coin(date, coin, tick_ms=1000, warmup_h=3, max_hours=None, log=print):
    tick = TICK[coin]
    nxt = str(np.datetime64(date) + 1)
    hours = [(date, h) for h in range(6 - warmup_h, 24)] + [(nxt, h) for h in range(0, 6)]
    if max_hours is not None:
        hours = hours[:warmup_h + max_hours]
    start_ns = int(np.datetime64(f'{date}T06:00:00', 'ns').astype(np.int64))
    tick_ns = tick_ms * 1_000_000
    n_ticks = (86_400_000 // tick_ms) if max_hours is None else (max_hours * 3_600_000 // tick_ms)
    book = Book(tick, uncross_mode=True, trade_sweep=False)
    t0 = time.time()

    def gen():
        for (d, h) in hours:
            rows, _trs = _hour_stream(d, h, coin, tick)
            log(f'[{date} {coin}] {d} h{h:02d}: {len(rows):,} rows, {time.time()-t0:.0f}s')
            yield rows
    arr = run_stream(gen(), book, tick, tick_ns, start_ns, n_ticks)
    cols = (['tick_time'] + [f'bid_{v}_{l}' for l in range(N_LEVELS) for v in ('px', 'sz')]
            + [f'ask_{v}_{l}' for l in range(N_LEVELS) for v in ('px', 'sz')])
    df = pd.DataFrame(arr, columns=cols[1:])
    df.insert(0, 'tick_time', pd.Timestamp(date) + pd.Timedelta(hours=6)
              + pd.to_timedelta(np.arange(n_ticks) * tick_ms, unit='ms'))
    df['tick_time'] = df['tick_time'].astype('datetime64[us]')
    df['coin'], df['date'] = coin, date
    return df


def _job(date, coin, tick_ms, out_dir):
    out = Path(out_dir) / f'{date}_{coin}_{tick_ms}ms.parquet'
    t0 = time.time()
    df = build_day_coin(date, coin, tick_ms, log=lambda m: None)
    tmp = out.with_suffix('.tmp')
    df.to_parquet(tmp); tmp.rename(out)
    return f'{date} {coin}: {len(df):,} snaps, {time.time()-t0:.0f}s -> {out.name}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', required=True)
    ap.add_argument('--coins', default='BTC,ETH,SOL')
    ap.add_argument('--tick-ms', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out-dir', default=str(OUT_DIR))
    ap.add_argument('--max-hours', type=int, default=None)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    tasks = [(d, c) for d in a.dates.split(',') for c in a.coins.split(',')]
    print(f'{len(tasks)} tasks, {a.workers} workers', flush=True)
    if a.max_hours is not None:
        for d, c in tasks:
            df = build_day_coin(d, c, a.tick_ms, max_hours=a.max_hours, log=lambda m: print(m, flush=True))
            df.to_parquet(Path(a.out_dir) / f'profile_{d}_{c}.parquet')
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_job, d, c, a.tick_ms, a.out_dir) for d, c in tasks
                if not (Path(a.out_dir) / f'{d}_{c}_{a.tick_ms}ms.parquet').exists()]
        for i, f in enumerate(as_completed(futs), 1):
            print(f'[{time.strftime("%H:%M:%S")}] {i}/{len(futs)} {f.result()}', flush=True)


if __name__ == '__main__':
    main()
