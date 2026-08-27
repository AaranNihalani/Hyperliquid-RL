"""
Report 02 full-scale episode construction: builds the (state, action, reward) tick table
for every Report 00 candidate (address, coin), every day in the analysis window, at
configs/base.yaml's tick_freq_s granularity. Methodology validated in episode_pilot.py
(one candidate, BTC, 2025-12-15) -- see reports/tex/02_training-design.tex Section 7.

WARNING -- this is the heaviest job in the whole project. book_diffs has no column-subsetting
fast path (scripts/read_data.py's read_book_diffs must fully json.loads() every line before any
field can be dropped, unlike order_statuses' binary format), and a single hour of book_diffs for
one coin, filtered to ~150-190 candidate addresses, was measured taking several minutes to parse
alone. Do not run this in the foreground. Profile one day first:

    /usr/bin/time -v python src/research/episodes/episode_construction_full.py --profile-one-day 2025-12-15

then size N_WORKERS from the measured peak RSS before running the full month.

Run from repo root.
"""

import sys
import time
import argparse
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO   = Path(__file__).resolve().parent.parent.parent.parent
DATA   = REPO / 'data'
TRADES = DATA / 'trades'
ORDERS = DATA / 'order_statuses'
BOOKDIFFS = DATA / 'book_diffs'
MAPDIR = DATA / 'mapdir'
PROC   = DATA / 'processed'
OUT_DIR = PROC / 'episodes'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))

import yaml
import numpy as np
import pandas as pd
from src.data.read_data import read_trades, read_orders, read_book_diffs

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
ENV = CONFIG['env']
COINS = CONFIG['data']['coins']
DATE_START = CONFIG['data']['date_start']
DATE_END = CONFIG['data']['date_end']
DATES = [d.strftime('%Y-%m-%d') for d in pd.date_range(DATE_START, DATE_END)]
TICK_S = ENV['tick_freq_s']

# Report 01 findings, used directly in feature construction (see report Section 4 for citations)
VOL_WINDOW_MIN = {'BTC': 10.4, 'ETH': 13.6, 'SOL': 14.2}  # Report 01's ceiling-corrected
# persistence horizon (mean minutes per coin, Section 9) -- an earlier pass used the
# pre-correction values (9/13/13); those only affected this constant, never any already-run
# full-scale extraction, since this script has not yet been executed
VOL_CUTS = {  # tercile cuts, hourly realized volatility, from Report 01 Section 6
    'BTC': (0.00266, 0.00428),
    'ETH': (0.00365, 0.00600),
    'SOL': (0.00433, 0.00660),
}
N_WORKERS = 6  # sized from --profile-one-day 2025-12-15: peak RSS 19.37GB/worker (measured via
# /usr/bin/time -v), 14:33 wall time for one day-coin. Machine has 128 cores / ~204GB available;
# 6 workers uses ~116GB, leaving headroom on this heavily shared machine (963 other users,
# load average ~37 at time of sizing) rather than maxing out purely on this box's own free RAM.

CANDIDATES = pd.read_csv(PROC / 'market_maker_candidates.csv')


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def process_day_coin(date, coin):
    """Builds tick-level state/action/reward for every candidate active in `coin` on `date`.

    The 6:00-UTC trading day spans two calendar-date files (the last 6h fall on the next
    date's hours 0-5): every raw source below (trades, order_statuses, book_diffs) is loaded
    from both `date` and `date`+1 and filtered to the exact [date+6h, date+1+6h) window. An
    earlier version only loaded `date`, silently dropping the last quarter of every trading
    day -- caught by comparing a loaded file's actual timestamp span against the window it was
    assumed to cover, not trusted from the day-boundary arithmetic alone."""
    t0 = time.time()
    addrs = set(CANDIDATES.loc[CANDIDATES['coin'] == coin, 'address'])
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)

    trade_frames = [read_trades(str(TRADES), date=date, coins=[coin], flatten_side_info=True)]
    try:
        trade_frames.append(read_trades(str(TRADES), date=next_date, coins=[coin], flatten_side_info=True))
    except ValueError:
        pass
    trades = pd.concat(trade_frames, ignore_index=True)
    trades = trades[(trades['time'] >= day_start) & (trades['time'] < day_end)]
    trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)

    order_frames = [read_orders(str(ORDERS), str(MAPDIR), date=date, coin=coin.lower(),
                                 columns=['ts', 'oid', 'isAsk'], apply_labels=False)]
    try:
        order_frames.append(read_orders(str(ORDERS), str(MAPDIR), date=next_date, coin=coin.lower(),
                                         columns=['ts', 'oid', 'isAsk'], apply_labels=False))
    except ValueError:
        pass
    orders = pd.concat(order_frames, ignore_index=True)
    isask_map = orders.drop_duplicates('oid').set_index('oid')['isAsk']

    bd_frames = []
    for d, hours in [(date, range(6, 24)), (next_date, range(0, 6))]:
        for h in hours:
            try:
                bd_h = read_book_diffs(str(BOOKDIFFS), date=d, hour=h, coins=[coin])
            except ValueError:
                continue
            bd_h = bd_h[bd_h['user'].isin(addrs) & (bd_h['diff_type'] == 'new')]
            if len(bd_h):
                bd_frames.append(bd_h)
    if not bd_frames:
        log(f"  [{date} {coin}] no book-diff quotes from any candidate, skipping")
        return pd.DataFrame()
    quotes = pd.concat(bd_frames, ignore_index=True)

    # Resolve quote timestamps via order_statuses (same approach as mm_quote_footprint.py);
    # reuses `orders` (already loaded above, spanning both calendar-date files) rather than
    # re-reading -- `orders` already carries 'ts', so no second read is needed.
    relevant_oids = set(quotes['oid'].unique())
    ts_orders = orders[orders['oid'].isin(relevant_oids)]
    open_ts = ts_orders.sort_values('ts', kind='mergesort').groupby('oid')['ts'].first()
    quotes['ts'] = pd.to_datetime(quotes['oid'].map(open_ts).astype('int64'))
    quotes = quotes.dropna(subset=['ts'])

    ticks = pd.date_range(day_start, day_end, freq=f'{TICK_S}s', inclusive='left')

    px_1s = trades.set_index('time')['px'].resample('1s').last().ffill()
    mid = px_1s.reindex(ticks, method='ffill')
    logret_1m = np.log(trades.set_index('time')['px'].resample('1min').last().ffill()).diff().dropna()
    w = VOL_WINDOW_MIN[coin]
    recent_vol = logret_1m.rolling(f'{w}min').apply(lambda x: np.sqrt((x**2).sum()), raw=True)
    recent_vol = recent_vol.reindex(ticks, method='ffill')
    lo_cut, hi_cut = VOL_CUTS[coin]

    episodes = []
    for addr in addrs & set(quotes['user'].unique()):
        addr_quotes = quotes[quotes['user'] == addr]
        bids = addr_quotes[addr_quotes['side'] == 'B'].groupby('ts')['px'].last()
        asks = addr_quotes[addr_quotes['side'] == 'A'].groupby('ts')['px'].last()
        own_bid = bids.reindex(ticks, method='ffill')
        own_ask = asks.reindex(ticks, method='ffill')
        if own_bid.isna().all() and own_ask.isna().all():
            continue

        is_side0 = trades['side0_user'] == addr
        is_side1 = trades['side1_user'] == addr
        own_tr = trades[is_side0 | is_side1].copy()
        if own_tr.empty:
            continue
        own_tr['own_oid'] = np.where(is_side0[is_side0 | is_side1], own_tr['side0_oid'], own_tr['side1_oid'])
        own_tr['own_isask'] = own_tr['own_oid'].map(isask_map)
        own_tr = own_tr.dropna(subset=['own_isask']).set_index('time').sort_index()
        own_tr['signed_sz'] = np.where(own_tr['own_isask'], -own_tr['sz'], own_tr['sz'])

        fills = pd.DataFrame(index=ticks)
        fills['signed_notional'] = own_tr['signed_sz'].mul(own_tr['px']).resample(
            f'{TICK_S}s', origin=day_start).sum().reindex(ticks, fill_value=0.0)
        fills['trading_pnl'] = (own_tr['signed_sz'] * (
            mid.reindex(own_tr.index, method='ffill') - own_tr['px']
        )).resample(f'{TICK_S}s', origin=day_start).sum().reindex(ticks, fill_value=0.0)
        fills['traded_notional'] = (own_tr['sz'] * own_tr['px']).resample(
            f'{TICK_S}s', origin=day_start).sum().reindex(ticks, fill_value=0.0)

        ep = pd.DataFrame(index=ticks)
        ep['address'], ep['coin'], ep['date'] = addr, coin, date
        ep['mid'] = mid
        ep['recent_vol'] = recent_vol
        ep['recent_return'] = np.log(mid).diff()
        ep['inventory'] = fills['signed_notional'].div(mid).cumsum()
        ep['time_in_episode_s'] = (ticks - day_start).total_seconds()
        ep['hour'] = ticks.hour
        ep['dow'] = ticks.dayofweek
        ep['vol_regime'] = pd.cut(ep['recent_vol'], [-np.inf, lo_cut, hi_cut, np.inf],
                                   labels=[0, 1, 2]).astype(float)
        ep['bid_offset'] = ep['mid'] - own_bid
        ep['ask_offset'] = own_ask - ep['mid']
        ep['quoted_spread'] = own_ask - own_bid
        ep['trading_pnl'] = fills['trading_pnl'].values
        ep['holding_pnl'] = ep['inventory'].shift(1).fillna(0) * ep['mid'].diff().fillna(0)
        ep['inventory_cost'] = -ENV['inventory_penalty'] * ep['inventory'] ** 2
        ep['spread_cost'] = -ENV['spread_penalty'] * ep['quoted_spread'].fillna(0)
        ep['txn_cost'] = -(ENV['transaction_cost_bps'] / 1e4) * fills['traded_notional'].values
        ep['reward'] = (ep['trading_pnl'] + ep['holding_pnl'] + ep['inventory_cost']
                         + ep['spread_cost'] + ep['txn_cost'])
        episodes.append(ep.reset_index(names='tick_time'))

    log(f"  [{date} {coin}] {len(episodes)} candidate-episodes, {time.time()-t0:.1f}s")
    return pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-one-day', type=str, default=None,
                         help='Run a single (date, BTC) pair only, for memory/timing profiling.')
    args = parser.parse_args()

    if args.profile_one_day:
        df = process_day_coin(args.profile_one_day, 'BTC')
        out = OUT_DIR / f'profile_{args.profile_one_day}_BTC.parquet'
        df.to_parquet(out)
        log(f"Profiling run complete: {len(df):,} rows -> {out}")
        return

    log(f"Dates: {DATES[0]} .. {DATES[-1]}, coins: {COINS}, workers: {N_WORKERS}")
    tasks = [(d, c) for d in DATES for c in COINS]
    frames = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(process_day_coin, d, c): (d, c) for d, c in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            frames.append(fut.result())
            log(f"  progress: {i}/{len(tasks)} (date, coin) pairs")

    full = pd.concat(frames, ignore_index=True)
    full.to_parquet(OUT_DIR / 'episodes_full.parquet')
    log(f"Saved episodes_full.parquet ({len(full):,} rows)")


if __name__ == '__main__':
    main()
