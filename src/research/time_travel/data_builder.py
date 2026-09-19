"""
Event-level top-two-levels LOB stream builder for the time-travel replication
(Ragel & Challet, arXiv:2408.02322).

TIME INDEX t: an *event index*. An event is (a) any book_diffs row that changes the top-two
price levels (price or volume) on either side, or (b) any trade print. Trades are emitted as their
own events (carrying price/size/aggressor side) so the environment can apply the paper's three
fill rules. This mirrors the paper (tick = one event at the first two price queues).

Adaptations vs the raw data:
 * book_diffs rows have no timestamp: row time is interpolated uniformly within the hour
   (same convention as src/research/lob/lob_reconstruction_highfreq.py). Trade rows carry true
   times and are merged by that interpolated clock.
 * 'remove' rows carry no size: per-order state machine (oid -> size, side, px), oid reuse on
   'new' handled by deleting the stale entry first, and trade sweeps (a trade at px p deletes
   bids > p and asks < p, which the diff stream sometimes never removes), all as in
   lob_reconstruction_full.py.
 * Sizes are held as integers (1e-8 units) so the book has no float drift.
 * Warm-up: three hours before the 06:00 UTC day start are replayed (no output) so that
   long-lived resting orders exist in the book at the first emitted event.
Day convention follows the repo: 06:00 UTC of `date` to 06:00 UTC of the next day.
"""
import gzip, json, sys, time, argparse
from pathlib import Path
from array import array
import numpy as np
from sortedcontainers import SortedDict

REPO = Path(__file__).resolve().parents[3]
BOOKDIFFS = REPO / 'data' / 'book_diffs'
TRADES = REPO / 'data' / 'trades'
EVENT_DIR = REPO / 'experiments' / 'time_travel' / 'events'
TICK = {'BTC': 1.0, 'ETH': 0.1, 'SOL': 0.01}   # price tick per coin (stated adaptation)
LOT = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 1.0}      # one-lot order size in coin units
SZ_SCALE = 1e8
HOUR_NS = 3_600_000_000_000


class Book:
    """Per-order state machine book that tracks the top two price levels of each side."""

    def __init__(self, tick, uncross_mode=True, trade_sweep=False):
        self.tick = tick
        self.uncross_mode = uncross_mode
        self.trade_sweep = trade_sweep
        self.bid, self.ask = SortedDict(), SortedDict()   # price_tick -> int volume
        self.osz, self.opx = {}, {}
        self.poids = {}
        self.top = self._top()

    def _reg(self, oid, side, p):
        self.poids.setdefault((side, p), set()).add(oid)

    def _unreg(self, oid, side, p):
        s = self.poids.get((side, p))
        if s is not None:
            s.discard(oid)
            if not s:
                del self.poids[(side, p)]

    def _side_top(self, book, bid):
        n = len(book)
        if bid:
            a = book.peekitem(-1) if n >= 1 else (0, 0)
            b = book.peekitem(-2) if n >= 2 else (0, 0)
        else:
            a = book.peekitem(0) if n >= 1 else (0, 0)
            b = book.peekitem(1) if n >= 2 else (0, 0)
        return (a[0], a[1], b[0], b[1])

    def _top(self):
        return self._side_top(self.bid, True) + self._side_top(self.ask, False)

    def _add(self, book, p, dv):
        v = book.get(p, 0) + dv
        if v <= 0:
            book.pop(p, None)
        else:
            book[p] = v

    def apply(self, oid, side, p, kind, sz):
        """kind: 0 new (sz), 1 update (sz=new size), 2 remove. p in ticks, sz int units."""
        book = self.bid if side == 'B' else self.ask
        if kind == 0:
            if oid in self.osz:
                ssz = self.osz[oid]
                sside, spx = self.opx[oid]
                self._add(self.bid if sside == 'B' else self.ask, spx, -ssz)
                self._unreg(oid, sside, spx)
            self.osz[oid] = sz
            self.opx[oid] = (side, p)
            self._reg(oid, side, p)
            self._add(book, p, sz)
            if self.uncross_mode:
                self.uncross(side, p)
        elif kind == 1:
            if oid in self.osz:
                self._add(book, p, sz - self.osz[oid])
                self.osz[oid] = sz
        else:
            sz0 = self.osz.pop(oid, None)
            sp = self.opx.pop(oid, None)
            if sz0 is not None and sp is not None:
                self._add(self.bid if sp[0] == 'B' else self.ask, sp[1], -sz0)
                self._unreg(oid, sp[0], sp[1])

    def sweep(self, p, lo_side_gt=True):
        """Drop stale levels: bids strictly above p and asks strictly below p."""
        for k in [k for k in self.bid if k > p]:
            del self.bid[k]
            for oid in self.poids.pop(('B', k), ()):
                self.osz.pop(oid, None); self.opx.pop(oid, None)
        for k in [k for k in self.ask if k < p]:
            del self.ask[k]
            for oid in self.poids.pop(('A', k), ()):
                self.osz.pop(oid, None); self.opx.pop(oid, None)

    def uncross(self, side, p):
        """A resting order at price p on `side` cannot coexist with opposite-side orders that
        would match it; those are stale (their removal row is missing from book_diffs)."""
        if side == 'B':
            for k in [k for k in self.ask.irange(maximum=p)]:
                del self.ask[k]
                for oid in self.poids.pop(('A', k), ()):
                    self.osz.pop(oid, None); self.opx.pop(oid, None)
        else:
            for k in [k for k in self.bid.irange(minimum=p)]:
                del self.bid[k]
                for oid in self.poids.pop(('B', k), ()):
                    self.osz.pop(oid, None); self.opx.pop(oid, None)


class EventRecorder:
    def __init__(self):
        self.t = array('q'); self.typ = array('b'); self.tpx = array('q')
        self.tsz = array('d'); self.tside = array('b')
        self.top = [array('q') for _ in range(8)]

    def add(self, t, typ, tpx, tsz, tside, top):
        self.t.append(t); self.typ.append(typ); self.tpx.append(tpx)
        self.tsz.append(tsz); self.tside.append(tside)
        for a, v in zip(self.top, top):
            a.append(v)

    def to_arrays(self, tick):
        d = dict(t_ns=np.frombuffer(self.t, np.int64).copy(),
                 typ=np.frombuffer(self.typ, np.int8).copy(),
                 tpx=np.frombuffer(self.tpx, np.int64).copy(),
                 tsz=np.frombuffer(self.tsz, np.float64).copy().astype(np.float32),
                 tside=np.frombuffer(self.tside, np.int8).copy())
        names = ['b1', 'vb1', 'b2', 'vb2', 'c1', 'vc1', 'c2', 'vc2']
        for n, a in zip(names, self.top):
            arr = np.frombuffer(a, np.int64).copy()
            d[n] = arr.astype(np.int64) if n[0] in 'bc' and n[1] != 'b' and n[1] != 'c' else arr
        for n in ['vb1', 'vb2', 'vc1', 'vc2']:
            d[n] = (d[n] / SZ_SCALE).astype(np.float32)
        d['tick'] = np.float64(tick)
        return d


def replay(book_rows, trade_rows, book, rec, t_emit_start_ns):
    """book_rows: iterable of (t_ns, oid, side, px_tick, kind, sz_int) in stream order.
    trade_rows: iterable of (t_ns, px_tick, sz_float, aggressor_sign) sorted by time.
    Emits events (top-two changes and trades) with t >= t_emit_start_ns."""
    trs = iter(trade_rows)
    nt = next(trs, None)
    last_top = book.top

    def do_trades(upto):
        nonlocal nt, last_top
        while nt is not None and nt[0] <= upto:
            if book.trade_sweep:
                book.sweep(nt[1])
            top = book._top()
            last_top = top
            if nt[0] >= t_emit_start_ns:
                rec.add(nt[0], 1, nt[1], nt[2], nt[3], top)
            nt = next(trs, None)

    for (t, oid, side, p, kind, sz) in book_rows:
        if nt is not None and nt[0] <= t:
            do_trades(t)
        book.apply(oid, side, p, kind, sz)
        if side == 'B':
            new = book._side_top(book.bid, True) + last_top[4:]
        else:
            new = last_top[:4] + book._side_top(book.ask, False)
        if new != last_top:
            last_top = new
            book.top = new
            if t >= t_emit_start_ns:
                rec.add(t, 0, 0, 0.0, 0, new)
    do_trades(1 << 62)


def _read_hour_rows(date, hour, coin, tick):
    path = BOOKDIFFS / date.replace('-', '') / f'ex{hour}.gz'
    if not path.exists():
        return []
    key = f'"coin":"{coin}"'.encode()
    out = []
    with gzip.open(path, 'rb') as f:
        for line in f:
            if key not in line:
                continue
            r = json.loads(line)
            d = r['raw_book_diff']
            p = int(round(float(r['px']) / tick))
            if d == 'remove':
                out.append((r['oid'], r['side'], p, 2, 0))
            elif 'new' in d:
                out.append((r['oid'], r['side'], p, 0, int(round(float(d['new']['sz']) * SZ_SCALE))))
            else:
                out.append((r['oid'], r['side'], p, 1, int(round(float(d['update']['newSz']) * SZ_SCALE))))
    return out


def _read_hour_trades(date, hour, coin, tick):
    """-> list of (t_ns, px_tick, sz, aggressor_sign, (oid, oid)) sorted by time."""
    path = TRADES / date.replace('-', '') / f'{hour}.gz'
    if not path.exists():
        return []
    key = f'"coin":"{coin}"'.encode()
    out = []
    with gzip.open(path, 'rb') as f:
        for line in f:
            if key not in line:
                continue
            r = json.loads(line)
            oids = tuple(x['oid'] for x in r.get('side_info', []))
            out.append((r['time'], int(round(float(r['px']) / tick)), float(r['sz']),
                        1 if r['side'] == 'B' else -1, oids))
    if not out:
        return []
    ts = np.array([o[0] for o in out], dtype='datetime64[ns]').astype(np.int64)
    res = [(int(ts[i]),) + out[i][1:] for i in range(len(out))]
    res.sort(key=lambda x: x[0])
    return res


def align_row_times(rows, trades, hour_start_ns):
    """Row times for book_diffs rows (which carry no timestamp).

    Base clock: uniform interpolation across the hour (repo convention). Refinement (adaptation):
    every trade names the resting (maker) order oid it filled; the matching update/remove row of
    that oid at the trade price is an anchor (row index -> true trade time). Row times are then
    piecewise-linear between monotone anchors, which keeps trades and book rows mutually
    consistent (without it only ~12% of trade prints fall inside the prevailing spread)."""
    n = len(rows)
    base = hour_start_ns + np.arange(n) / max(n, 1) * HOUR_NS
    if n == 0 or not trades:
        return base.astype(np.int64)
    from collections import defaultdict
    tr_by = defaultdict(list)          # (oid, px) -> [trade times]
    for (t, px, sz, sg, oids) in trades:
        for o in oids:
            tr_by[(o, px)].append(t)
    rw_by = defaultdict(list)          # (oid, px) -> [row idx of update/remove]
    for i, (oid, side, p, kind, sz) in enumerate(rows):
        if kind != 0 and (oid, p) in tr_by:
            rw_by[(oid, p)].append(i)
    ai, at = [], []
    for k, ts in tr_by.items():
        rs = rw_by.get(k)
        if not rs:
            continue
        for j in range(min(len(ts), len(rs))):
            ai.append(rs[j]); at.append(ts[j])
    if len(ai) < 2:
        return base.astype(np.int64)
    order = np.argsort(ai, kind='stable')
    ai = np.array(ai)[order]; at = np.array(at, dtype=np.float64)[order]
    # robust monotone anchors: drop anchors whose time is not within the hour +- 2 min, then
    # keep those consistent with a running median filter, then enforce monotonicity
    ok = (at > hour_start_ns - 120e9) & (at < hour_start_ns + HOUR_NS + 120e9)
    ai, at = ai[ok], at[ok]
    if len(ai) < 2:
        return base.astype(np.int64)
    w = 51
    med = np.array([np.median(at[max(0, i - w):i + w + 1]) for i in range(len(at))]) if len(at) < 20000 else None
    if med is None:
        from scipy.ndimage import median_filter
        med = median_filter(at, size=2 * w + 1, mode='nearest')
    keep = np.abs(at - med) < 2e9
    ai, at = ai[keep], at[keep]
    at = np.maximum.accumulate(at)
    ai_u, first = np.unique(ai, return_index=True)
    at_u = at[first]
    ts = np.interp(np.arange(n), ai_u, at_u)   # flat extrapolation at the ends
    ts = np.maximum.accumulate(ts)
    return ts.astype(np.int64)


def _hour_stream(date, hour, coin, tick):
    rows = _read_hour_rows(date, hour, coin, tick)
    trs = _read_hour_trades(date, hour, coin, tick)
    h0 = int(np.datetime64(f'{date}T{hour:02d}:00:00', 'ns').astype(np.int64))
    times = align_row_times(rows, trs, h0)
    brs = [(int(times[i]),) + rows[i] for i in range(len(rows))]
    return brs, [(t, px, sz, sg) for (t, px, sz, sg, _o) in trs]


def build_day(date, coin, out_path=None, warmup_h=3, max_hours=None, log=print):
    tick = TICK[coin]
    d0 = np.datetime64(date)
    nxt = str(d0 + 1)
    hours = [(date, h) for h in range(6 - warmup_h, 24)] + [(nxt, h) for h in range(0, 6)]
    if max_hours is not None:
        hours = hours[:warmup_h + max_hours]
    start_ns = int(np.datetime64(f'{date}T06:00:00', 'ns').astype(np.int64))
    book = Book(tick)
    rec = EventRecorder()
    t0 = time.time()
    for (d, h) in hours:
        rows, trs = _hour_stream(d, h, coin, tick)
        replay(rows, trs, book, rec, start_ns)
        log(f'[{date} {coin}] {d} h{h:02d}: {len(rows):,} rows {len(trs):,} trades '
            f'-> {len(rec.t):,} events, {time.time()-t0:.0f}s')
    arrs = rec.to_arrays(tick)
    if out_path is not None:
        np.savez(out_path, **arrs)
    return arrs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', required=True)
    ap.add_argument('--coin', default='BTC')
    ap.add_argument('--max-hours', type=int, default=None)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    for date in a.dates.split(','):
        build_day(date, a.coin, EVENT_DIR / f'{date}_{a.coin}{a.tag}.npz', max_hours=a.max_hours,
                  log=lambda m: print(m, flush=True))
