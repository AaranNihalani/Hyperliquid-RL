"""
Episode construction v2 (1-second ticks, causal features, exact own-quote reconstruction, RAW quantities).

Replaces src/research/episodes/episode_construction_full.py (70 ms design, audited defective).
Output: data/processed/episodes_v2/<date>_<COIN>_h<HH>_1s.parquet, one file per (trading day, coin,
UTC hour), HH = UTC hour of the tick (a trading day date D spans D 06:00 .. D+1 06:00 UTC, so it has
files h06..h23 stamped D and h00..h05 whose ticks fall on D+1 but which still carry date=D).

Timing convention (no lookahead).  Row at tick t (t = date 06:00 + k s) contains ONLY information
with timestamp <= t:
  * mid, best_bid, best_ask: state of data/processed/lob_snapshots_highfreq_v2 at t (rows <= t).
    Fallback (--allow-trade-mid, dev only): last trade price <= t.
  * recent_vol: sqrt(sum of squared 1-min log returns of the last-trade price sampled at
    t, t-60s, t-120s, ...), over the ceil(VOL_WINDOW_MIN) most recent 1-min returns ending at t.
  * recent_intensity: number of order_statuses events with timestamp in (t - W, t], W = round(60 *
    VOL_WINDOW_MIN) seconds.
  * own_bid/own_ask: live resting quotes of the address after replaying all order_statuses events
    with ts <= t (max live bid price / min live ask price, plus total own size at that level).
  * fills in the row are those with time in (t-1s, t] (a fill exactly at t is in row t).  The row is
    therefore the transition INTO t: trading_pnl_raw and holding_pnl_raw are marked at mid_t and
    are the realised outcome of the quote held during (t-1, t].  Row 0 of each hour has no fills and
    inventory 0 (fills in the last second before an hour boundary are dropped, ~1/3600 of fills).
Everything the agent owns (inventory) resets at every hour boundary.

Raw-only: no floors, winsorisation, dampening, OCR or reward column.

Run from repo root:  python src/research/episodes/episode_construction_v2.py --help
"""
import sys
import gzip
import json
import time
import heapq
import argparse
import os
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.data.read_data import RECORD_DTYPE

DATA = REPO / 'data'
TRADES = DATA / 'trades'
ORDERS = DATA / 'order_statuses'
MAPDIR = DATA / 'mapdir'
PROC = DATA / 'processed'
SNAP_V2 = PROC / 'lob_snapshots_highfreq_v2'
OUT_DIR = Path(os.environ.get('EP_OUT', PROC / 'episodes_v2'))   # EP_OUT / EP_CANDS: build episodes for an alternative address list
CAND_PATH = Path(os.environ.get('EP_CANDS', PROC / 'market_maker_candidates.csv'))
VOL_CUTS_PATH = OUT_DIR / 'vol_cuts.json'

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
FEE_BPS = float(CONFIG['env']['transaction_cost_bps'])
COINS = CONFIG['data']['coins']

DATES = ['2025-12-01', '2025-12-02', '2025-12-03', '2025-12-04', '2025-12-05',
         '2025-12-08', '2025-12-09', '2025-12-10', '2025-12-11', '2025-12-12',
         '2025-12-15', '2025-12-16', '2025-12-17', '2025-12-18', '2025-12-19',
         '2025-12-22', '2025-12-23', '2025-12-26', '2025-12-29']
VOL_CUT_DAYS = DATES[:3]  # train days of fold 0 (precede every test day): tercile cuts source
VOL_WINDOW_MIN = {'BTC': 10.4, 'ETH': 13.6, 'SOL': 14.2}

TICK_S = 1
HOUR_S = 3600
DAY_S = 86400
WARMUP_H = 6            # statuses replayed from date 00:00 (day starts 06:00)
POWERS = 10.0 ** np.arange(8)

# order_statuses statusId groups
ST_OPEN, ST_FILLED = 1, 5
ST_REMOVE = {2, 7, 10, 11, 12, 13, 14, 16}   # cancel variants: order leaves the book


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- raw readers
def decode_px64(enc):
    """float64 decode of the uint32 fixed-point encoding (SCHEMA.md)."""
    enc = np.asarray(enc, dtype=np.uint32)
    return (enc & 0x1FFFFFFF).astype(np.float64) / POWERS[enc >> 29]


def read_status_hour(date, coin, hour, user_ids=None):
    """Reads one hourly accepted-orders file. Returns (all_sec_bins, events) where all_sec_bins is
    int64 ceil(ts_ns/1e9) of EVERY event (for intensity) and events is a dict of numpy arrays for
    rows whose userId is in user_ids (file order == time order preserved)."""
    fp = ORDERS / date.replace('-', '') / f'{coin.lower()}_{hour:02d}.data.gz'
    if not fp.exists():
        return None, None
    with gzip.open(fp, 'rb') as f:
        raw = f.read()
    n = len(raw) // RECORD_DTYPE.itemsize
    if n == 0:
        return None, None
    d = np.frombuffer(raw, dtype=RECORD_DTYPE, count=n)
    ts = d['ts'].astype(np.int64)
    bins = -((-ts) // 1_000_000_000)                     # ceil to whole seconds
    if user_ids is None:
        return bins, None
    m = np.isin(d['userId'], user_ids)
    ev = {'ts': ts[m], 'uid': d['userId'][m].astype(np.int64), 'st': d['statusId'][m].astype(np.int64),
          'ask': d['isAsk'][m].copy(), 'px': decode_px64(d['limitPx'][m]), 'sz': decode_px64(d['sz'][m]),
          'oid': d['oid'][m].astype(np.int64), 'trig': d['isTrigger'][m].copy(),
          'tif': d['tifId'][m].astype(np.int64)}
    return bins, ev


def read_trades_coin(date, coin, hours):
    """Trades for one coin: time (ns int64), px, sz, buyer(side0)/seller(side1) user+oid.
    Convention verified against order_statuses: side_info[0] is always the buy order, side_info[1]
    the sell order.  Deduplicated on (time, px, sz, oid0, oid1)."""
    key = f'"coin":"{coin}"'
    rows = []
    for h in hours:
        fp = TRADES / date.replace('-', '') / f'{h}.gz'
        if not fp.exists():
            continue
        with gzip.open(fp, 'rt') as f:
            for line in f:
                if key not in line[:20]:
                    continue
                t = json.loads(line)
                if t['coin'] != coin:
                    continue
                si = t['side_info']
                rows.append((t['time'], float(t['px']), float(t['sz']), si[0]['user'], si[0]['oid'],
                              si[1]['user'], si[1]['oid']))
    df = pd.DataFrame(rows, columns=['time', 'px', 'sz', 'buyer', 'buyer_oid', 'seller', 'seller_oid'])
    if len(df):
        df['time'] = pd.to_datetime(df['time'])
        df = df.drop_duplicates(subset=['time', 'px', 'sz', 'buyer_oid', 'seller_oid'])
        df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------- causal market features
def last_trade_px_at(ticks_ns, trade_ns, trade_px):
    """Price of the last trade with time <= t (NaN before the first trade)."""
    idx = np.searchsorted(trade_ns, ticks_ns, side='right') - 1
    out = np.where(idx >= 0, trade_px[np.maximum(idx, 0)], np.nan)
    return out


def trailing_vol(ticks_ns, trade_ns, trade_px, w_min):
    """sqrt(sum_{j=0}^{n-1} (log P(t-60j) - log P(t-60(j+1)))^2), n = ceil(w_min), P = last trade
    price <= its argument time.  Uses only trades with time <= t."""
    n = int(np.ceil(w_min))
    lp = [np.log(last_trade_px_at(ticks_ns - 60_000_000_000 * j, trade_ns, trade_px)) for j in range(n + 1)]
    ss = np.zeros(len(ticks_ns))
    for j in range(n):
        ss += (lp[j] - lp[j + 1]) ** 2
    return np.sqrt(ss)


def trailing_intensity(tick_sec, cum_counts, base_sec, w_sec):
    """Events with ts in (t - W, t], from cumulative per-second counts (bin = ceil(ts))."""
    hi = cum_counts[tick_sec - base_sec]
    lo = cum_counts[tick_sec - w_sec - base_sec]
    return (hi - lo).astype(np.float64)


# ----------------------------------------------------------------------------- own quote reconstruction
def reconstruct_quotes(ts, st, ask, px, sz, oid, trig, tick_ns, tif=None):
    """Exact live resting quotes of ONE address from its order_statuses events (time ordered).
    Live set of oid -> (side, px, sz). open adds (trigger orders skipped), filled sets remaining sz
    (removes at 0), cancel-type statuses remove. Returns arrays (bid_px, bid_sz, ask_px, ask_sz) of the
    state after all events with ts <= t, NaN when a side has no live order.
    IOC / market TIFs (2, 4, 5) never rest: their unfilled remainder is cancelled silently (no
    status event is emitted), so they are excluded from the live set."""
    n = len(ts)
    live = {}
    lvl = ({}, {})       # per side: px -> [count, size]
    heaps = ([], [])     # bids: -px ; asks: px  (lazy deletion)
    bb = np.full(n, np.nan); bs = np.full(n, np.nan); ab = np.full(n, np.nan); asz = np.full(n, np.nan)
    ts_l, st_l, ask_l, px_l, sz_l, oid_l, trig_l = (a.tolist() for a in (ts, st, ask, px, sz, oid, trig))
    tif_l = tif.tolist() if tif is not None else [0] * n

    def add(side, p, s):
        L = lvl[side]
        e = L.get(p)
        if e is None or e[0] == 0:
            L[p] = [1, s]
            heapq.heappush(heaps[side], -p if side == 0 else p)
        else:
            e[0] += 1
            e[1] += s

    def rem(side, p, s):
        e = lvl[side][p]
        e[0] -= 1
        e[1] -= s
        if e[0] == 0:
            e[1] = 0.0

    for i in range(n):
        s_id = st_l[i]
        o = oid_l[i]
        if s_id == ST_OPEN:
            if trig_l[i] or tif_l[i] in (2, 4, 5):
                pass
            else:
                if o in live:
                    sd, p0, s0 = live.pop(o)
                    rem(sd, p0, s0)
                sd = 1 if ask_l[i] else 0
                live[o] = (sd, px_l[i], sz_l[i])
                add(sd, px_l[i], sz_l[i])
        elif s_id == ST_FILLED:
            if o in live:
                sd, p0, s0 = live[o]
                rem(sd, p0, s0)
                if sz_l[i] > 0:
                    live[o] = (sd, p0, sz_l[i])
                    add(sd, p0, sz_l[i])
                else:
                    del live[o]
        elif s_id in ST_REMOVE:
            if o in live:
                sd, p0, s0 = live.pop(o)
                rem(sd, p0, s0)
        for side in (0, 1):
            h = heaps[side]
            L = lvl[side]
            while h:
                p = -h[0] if side == 0 else h[0]
                e = L.get(p)
                if e is not None and e[0] > 0:
                    break
                heapq.heappop(h)
            if h:
                p = -h[0] if side == 0 else h[0]
                if side == 0:
                    bb[i] = p; bs[i] = L[p][1]
                else:
                    ab[i] = p; asz[i] = L[p][1]
    idx = np.searchsorted(np.asarray(ts, dtype=np.int64), tick_ns, side='right') - 1
    ok = idx >= 0
    j = np.maximum(idx, 0)
    out = []
    for arr in (bb, bs, ab, asz):
        out.append(np.where(ok, arr[j], np.nan) if n else np.full(len(tick_ns), np.nan))
    return tuple(out)


# ----------------------------------------------------------------------------- fills / accounting
def fill_arrays(ticks0_ns, trades_ns, px, sz, is_buy):
    """Per-tick aggregates for one address. Row k covers fills in (t_k - 1s, t_k]; fills whose
    hour-row is 0 (bucket ending exactly on an hour boundary) are dropped."""
    k = -((-(trades_ns - ticks0_ns)) // (TICK_S * 1_000_000_000))       # ceil
    ok = (k >= 0) & (k < DAY_S) & (k % HOUR_S != 0)
    k, px, sz, is_buy = k[ok], px[ok], sz[ok], is_buy[ok]
    z = lambda w: np.bincount(k, weights=w, minlength=DAY_S)[:DAY_S]
    b = is_buy.astype(float)
    buy_sz, sell_sz = z(sz * b), z(sz * (1 - b))
    buy_nt, sell_nt = z(sz * px * b), z(sz * px * (1 - b))
    return buy_sz, sell_sz, buy_nt, sell_nt


def account(mid, buy_sz, sell_sz, buy_nt, sell_nt):
    """Inventory (coin units, hourly reset) and raw PnL terms over a 24h array (86400,)."""
    net = buy_sz - sell_sz
    inv = np.cumsum(net.reshape(-1, HOUR_S), axis=1).reshape(-1)
    inv_prev = np.concatenate([[0.0], inv[:-1]]).reshape(-1, HOUR_S)
    inv_prev[:, 0] = 0.0
    inv_prev = inv_prev.reshape(-1)
    dmid = np.diff(mid, prepend=np.nan).reshape(-1, HOUR_S)
    dmid[:, 0] = 0.0
    dmid = dmid.reshape(-1)
    trading = net * mid - (buy_nt - sell_nt)
    holding = inv_prev * dmid
    fee = FEE_BPS / 1e4 * (buy_nt + sell_nt)
    return inv, trading, holding, fee


def load_vol_cuts():
    return json.load(open(VOL_CUTS_PATH))


# ----------------------------------------------------------------------------- per (date, coin)
def load_market(date, coin, need_events_for=None):
    """Loads trades + status data for the trading day incl. warmup. Returns dict."""
    d0 = pd.Timestamp(date)
    nxt = (d0 + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    day_start = d0 + pd.Timedelta(hours=6)
    trades = pd.concat([read_trades_coin(date, coin, range(5, 24)),
                        read_trades_coin(nxt, coin, range(0, 6))], ignore_index=True)
    trades = trades[trades['time'] <= day_start + pd.Timedelta(days=1)].reset_index(drop=True)
    base_sec = int(day_start.value // 10**9) - WARMUP_H * HOUR_S
    n_sec = (WARMUP_H + 24) * HOUR_S + 1
    counts = np.zeros(n_sec, dtype=np.int64)
    evs = []
    for dd, hrs in ((date, range(0, 24)), (nxt, range(0, 6))):
        for h in hrs:
            bins, ev = read_status_hour(dd, coin, h, need_events_for)
            if bins is None:
                continue
            rel = bins - base_sec
            rel = rel[(rel >= 0) & (rel < n_sec)]
            counts += np.bincount(rel, minlength=n_sec)
            if ev is not None and len(ev['ts']):
                evs.append(ev)
    events = ({k: np.concatenate([e[k] for e in evs]) for k in evs[0]} if evs else None)
    return dict(trades=trades, counts=counts, base_sec=base_sec, events=events, day_start=day_start)


def market_features(date, coin, trades, counts, base_sec, day_start):
    tick_ns = day_start.value + np.arange(DAY_S, dtype=np.int64) * TICK_S * 1_000_000_000
    t_ns = trades['time'].values.astype('datetime64[ns]').astype(np.int64)
    t_px = trades['px'].values
    w = VOL_WINDOW_MIN[coin]
    vol = trailing_vol(tick_ns, t_ns, t_px, w)
    tick_sec = tick_ns // 1_000_000_000
    inten = trailing_intensity(tick_sec, np.cumsum(counts), base_sec, int(round(60 * w)))
    last_px = last_trade_px_at(tick_ns, t_ns, t_px)
    return tick_ns, vol, inten, last_px


def load_book(date, coin, allow_trade_mid, last_px):
    fp = SNAP_V2 / f'{date}_{coin}_1000ms.parquet'
    if fp.exists():
        s = pd.read_parquet(fp, columns=['tick_time', 'bid_px_0', 'ask_px_0'])
        if len(s) != DAY_S:
            raise RuntimeError(f'{fp}: {len(s)} rows')
        bb, ba = s['bid_px_0'].values, s['ask_px_0'].values
        mid = (bb + ba) / 2
        return bb, ba, mid, 'book'
    if not allow_trade_mid:
        raise FileNotFoundError(fp)
    log(f'WARNING {fp} missing: using last-trade price as mid (DEV ONLY)')
    return np.full(DAY_S, np.nan), np.full(DAY_S, np.nan), last_px.copy(), 'trade'


def process_day_coin(date, coin, allow_trade_mid=False, out_dir=OUT_DIR, addr_limit=None):
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = pd.read_csv(CAND_PATH)
    addrs = sorted(cands.loc[cands['coin'] == coin, 'address'])
    if addr_limit:
        addrs = addrs[:addr_limit]
    umap = pd.read_csv(MAPDIR / 'users.csv', header=None, names=['address', 'id'])
    a2u = dict(zip(umap['address'], umap['id']))
    uid_arr = np.array([a2u[a] for a in addrs], dtype=np.int64)
    M = load_market(date, coin, uid_arr)
    day_start = M['day_start']
    tick_ns, vol, inten, last_px = market_features(date, coin, M['trades'], M['counts'], M['base_sec'], day_start)
    bb_mkt, ba_mkt, mid, mid_src = load_book(date, coin, allow_trade_mid, last_px)
    ticks = pd.DatetimeIndex(tick_ns.astype('datetime64[ns]'))
    lo, hi = load_vol_cuts()[coin]
    vol_regime = np.where(np.isnan(vol), np.nan, np.where(vol <= lo, 0.0, np.where(vol <= hi, 1.0, 2.0)))
    rec_ret = np.log(mid[1:] / mid[:-1])
    recent_return = np.concatenate([[np.nan], rec_ret])
    hour_utc = ticks.hour.values
    hr_idx = np.arange(DAY_S) // HOUR_S
    tie = (np.arange(DAY_S) % HOUR_S).astype(np.float64)
    tr = M['trades']
    tr_ns = tr['time'].values.astype('datetime64[ns]').astype(np.int64)
    ev = M['events']
    writers, n_written, tmp_paths = {}, {}, {}

    def out_path(h):
        return out_dir / f'{date}_{coin}_h{int(h):02d}_1s.parquet'

    for addr, uid in zip(addrs, uid_arr):
        if ev is None:
            break
        m = ev['uid'] == uid
        if not m.any():
            continue
        e = {k: v[m] for k, v in ev.items()}
        bid_px, bid_sz, ask_px, ask_sz = reconstruct_quotes(
            e['ts'], e['st'], e['ask'], e['px'], e['sz'], e['oid'], e['trig'], tick_ns, e['tif'])
        is_b = (tr['buyer'].values == addr)
        is_s = (tr['seller'].values == addr)
        sel = is_b | is_s
        f_ns = np.concatenate([tr_ns[is_b], tr_ns[is_s]])
        f_px = np.concatenate([tr['px'].values[is_b], tr['px'].values[is_s]])
        f_sz = np.concatenate([tr['sz'].values[is_b], tr['sz'].values[is_s]])
        f_buy = np.concatenate([np.ones(is_b.sum(), bool), np.zeros(is_s.sum(), bool)])
        buy_sz, sell_sz, buy_nt, sell_nt = fill_arrays(tick_ns[0], f_ns, f_px, f_sz, f_buy)
        inv, trading, holding, fee = account(mid, buy_sz, sell_sz, buy_nt, sell_nt)
        has_b, has_a = ~np.isnan(bid_px), ~np.isnan(ask_px)
        two = has_b & has_a
        # hours in which the address is active (any live quote tick or fill)
        act = (has_b | has_a | (buy_sz > 0) | (sell_sz > 0)).reshape(-1, HOUR_S).any(axis=1)
        if not act.any():
            continue
        with np.errstate(invalid='ignore', divide='ignore'):
            resv = np.where(two, ((bid_px + ask_px) / 2 - mid) / mid * 1e4, np.nan)
            half = np.where(two, (ask_px - bid_px) / 2 / mid * 1e4, np.nan)
            vwb = np.where(buy_sz > 0, buy_nt / buy_sz, np.nan)
            vws = np.where(sell_sz > 0, sell_nt / sell_sz, np.nan)
        df = pd.DataFrame({
            'tick_time': ticks.values.astype('datetime64[us]'),
            'address': addr, 'coin': coin, 'date': date,
            'episode_id': np.repeat([f'{addr}|{coin}|{date}|h{int(hour_utc[i * HOUR_S]):02d}' for i in range(24)], HOUR_S),
            'time_in_episode_s': tie, 'hour': hour_utc.astype(np.int64), 'dow': ticks.dayofweek.values.astype(np.int64),
            'mid': mid, 'best_bid': bb_mkt, 'best_ask': ba_mkt, 'mid_source': mid_src,
            'recent_vol': vol, 'recent_intensity': inten, 'recent_return': recent_return, 'vol_regime': vol_regime,
            'inventory': inv,
            'own_bid_px': bid_px, 'own_bid_sz': bid_sz, 'own_ask_px': ask_px, 'own_ask_sz': ask_sz,
            'quote_state': (has_b.astype(np.int64) + 2 * has_a.astype(np.int64)),
            'one_sided': has_b ^ has_a,
            'reservation_offset_bps': resv, 'half_spread_bps': half,
            'fill_buy_sz': buy_sz, 'fill_sell_sz': sell_sz, 'fill_buy_vwap': vwb, 'fill_sell_vwap': vws,
            'trading_pnl_raw': trading, 'holding_pnl_raw': holding, 'fee_raw': fee,
        })
        df['mid_source'] = df['mid_source'].astype('category')
        for hi_, on in enumerate(act):
            if not on:
                continue
            chunk = df.iloc[hi_ * HOUR_S:(hi_ + 1) * HOUR_S]
            h = int(chunk['hour'].iloc[0])
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if h not in writers:
                tmp_paths[h] = out_path(h).with_suffix('.parquet.tmp')
                writers[h] = pq.ParquetWriter(str(tmp_paths[h]), table.schema, compression='zstd')
            writers[h].write_table(table.cast(writers[h].schema))
            n_written[h] = n_written.get(h, 0) + len(chunk)
    for h, w in writers.items():
        w.close()
        tmp_paths[h].rename(out_path(h))
    total = sum(n_written.values())
    log(f'[{date} {coin}] {total:,} rows, {len(writers)} hour-files, mid={mid_src}, {time.time()-t0:.0f}s')
    return total, [str(out_path(h)) for h in writers]


# ----------------------------------------------------------------------------- vol cuts / manifest
def compute_vol_cuts():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cuts = {}
    for coin in COINS:
        vs = []
        for date in VOL_CUT_DAYS:
            d0 = pd.Timestamp(date)
            nxt = (d0 + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            tr = pd.concat([read_trades_coin(date, coin, range(5, 24)),
                            read_trades_coin(nxt, coin, range(0, 6))], ignore_index=True)
            tick_ns = (d0 + pd.Timedelta(hours=6)).value + np.arange(DAY_S, dtype=np.int64) * 1_000_000_000
            vs.append(trailing_vol(tick_ns, tr['time'].values.astype('datetime64[ns]').astype(np.int64),
                                   tr['px'].values, VOL_WINDOW_MIN[coin]))
        v = np.concatenate(vs)
        v = v[~np.isnan(v)]
        cuts[coin] = [float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))]
        log(f'{coin} vol cuts {cuts[coin]} from {VOL_CUT_DAYS} ({len(v)} ticks)')
    json.dump(cuts, open(VOL_CUTS_PATH, 'w'), indent=1)


def build_manifest():
    old = pd.read_parquet(PROC / 'rolling_fold_manifest.parquet')
    rows = []
    for fid, g in old.groupby('fold_id'):
        days = sorted(g['date'].unique())
        built = all(any(OUT_DIR.glob(f'{d}_{c}_h*_1s.parquet')) for d in days for c in COINS)
        if not built:
            continue
        g = g.copy()
        g['file_path'] = [str(OUT_DIR / f'{d}_{c}_h{h:02d}_1s.parquet') for d, c, h in zip(g['date'], g['coin'], g['hour'])]
        g['file_exists'] = [Path(p).exists() for p in g['file_path']]
        rows.append(g)
    m = pd.concat(rows, ignore_index=True) if rows else old.iloc[:0]
    m.to_parquet(PROC / 'rolling_fold_manifest_v2.parquet', index=False)
    log(f'manifest v2: {len(m)} rows, folds {sorted(m["fold_id"].unique())}')


def _job(date, coin, allow_trade_mid):
    return process_day_coin(date, coin, allow_trade_mid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', nargs='*', default=None)
    ap.add_argument('--coins', nargs='*', default=COINS)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--allow-trade-mid', action='store_true', help='DEV ONLY: last-trade mid if v2 snapshot missing')
    ap.add_argument('--wait-snapshots', action='store_true', help='block until the v2 snapshot for each task exists')
    ap.add_argument('--vol-cuts', action='store_true')
    ap.add_argument('--manifest', action='store_true')
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args()
    if a.vol_cuts:
        compute_vol_cuts(); return
    if a.manifest:
        build_manifest(); return
    dates = a.dates or DATES
    tasks = [(d, c) for d in dates for c in a.coins]
    if a.skip_existing:
        tasks = [(d, c) for d, c in tasks if not any(OUT_DIR.glob(f'{d}_{c}_h*_1s.parquet'))]
    log(f'{len(tasks)} tasks, workers={a.workers}')
    pending = list(tasks)
    running = {}
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        while pending or running:
            # submit tasks whose snapshot exists (or when not waiting)
            for t in list(pending):
                if len(running) >= a.workers:
                    break
                snap = SNAP_V2 / f'{t[0]}_{t[1]}_1000ms.parquet'
                ready = snap.exists() or a.allow_trade_mid or not a.wait_snapshots
                if ready:
                    if a.wait_snapshots and snap.exists() and time.time() - snap.stat().st_mtime < 30:
                        continue  # file may still be being written
                    pending.remove(t)
                    running[ex.submit(_job, t[0], t[1], a.allow_trade_mid)] = t
            fin = [f for f in running if f.done()]
            for f in fin:
                t = running.pop(f)
                try:
                    f.result(); done += 1
                    log(f'done {t} ({done}/{len(tasks)})')
                except Exception as e:
                    log(f'FAILED {t}: {e!r}')
            time.sleep(5)
    log('all tasks finished')


if __name__ == '__main__':
    main()
