"""
Report 02 full-scale episode construction: builds the (state, action, reward) tick table
for every Report 00 candidate (address, coin), every day in the analysis window, at
configs/base.yaml's tick_freq_s granularity. Methodology validated in episode_pilot.py
(one candidate, BTC, 2025-12-15) -- see reports/tex/02_training-design.tex Section 7.

WARNING -- this is the heaviest job in the whole project. book_diffs has no column-subsetting
fast path (scripts/read_data.py's read_book_diffs must fully json.loads() every line before any
field can be dropped, unlike order_statuses' binary format), and a single hour of book_diffs for
one coin, filtered to ~150-190 candidate addresses, takes several minutes to parse alone. Do not
run this in the foreground. Profile one day first:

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
import pyarrow as pa
import pyarrow.parquet as pq
from src.data.read_data import read_trades, read_orders, read_book_diffs

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
ENV = CONFIG['env']
COINS = CONFIG['data']['coins']
# Report 01's 19-day clean weekday universe (Section 5): the 22 weekdays in the 30-day trading-day
# window, minus Dec 24/25 and the trading day covering Dec 31 (starts Dec 30), excluded for
# measured festival/holiday effects (bottom-tercile volume and volatility on all 3 coins).
DATES = ['2025-12-01', '2025-12-02', '2025-12-03', '2025-12-04', '2025-12-05',
         '2025-12-08', '2025-12-09', '2025-12-10', '2025-12-11', '2025-12-12',
         '2025-12-15', '2025-12-16', '2025-12-17', '2025-12-18', '2025-12-19',
         '2025-12-22', '2025-12-23', '2025-12-26', '2025-12-29']
DEFAULT_TICK_MS = ENV['episode_tick_ms']  # dedicated key, not the shared tick_freq_s (see
                                           # configs/base.yaml's comment on why these are separate)

# Report 01 findings, used directly in feature construction (see report Section 4 for citations)
VOL_WINDOW_MIN = {'BTC': 10.4, 'ETH': 13.6, 'SOL': 14.2}  # ceiling-corrected persistence horizon
                                                           # (mean minutes per coin, Section 9)
VOL_CUTS = {  # tercile cuts, hourly realized volatility, from Report 01 Section 6
    'BTC': (0.00266, 0.00428),
    'ETH': (0.00365, 0.00600),
    'SOL': (0.00433, 0.00660),
}
INVENTORY_SCALE = {  # per-coin IQR of |inventory| across fold 5's real candidate data, used to
    # normalize inventory before the quadratic inventory_cost penalty below (not the raw median,
    # which sits too close to zero to be a meaningful "typical scale"). BTC/ETH/SOL position
    # sizes differ by ~2 orders of magnitude, so an unnormalized penalty would let a small number
    # of large-position transitions dominate training.
    'BTC': 0.216753, 'ETH': 5.195773, 'SOL': 39.675122,
}
INVENTORY_SCALE_FLOOR = 1e-6  # underflow guard: if ever computed as ~0 for a coin, don't divide by it

MIN_HALF_SPREAD = {  # Per-coin floor on the quoted half-spread label (bps of mid): "never quote
    # tighter than this coin's own real historical distribution supports." BTC uses its own real
    # 75th percentile; ETH/SOL use their real median. spread_cost is monotonically cheapest at
    # half_spread=0, with nothing else in the reward pricing the adverse-selection risk of quoting
    # too tight, so this is enforced structurally on the training label (the CQL actor's own
    # action-scaler minimum fits to this floor) rather than as a reward-shaping term.
    'BTC': 15.6513, 'ETH': 6.4283, 'SOL': 7.0386,
}

# Per-coin (p0.1, p99.9) winsorization bounds for reservation_offset, and a p99.9 upper bound for
# half_spread (its lower bound is MIN_HALF_SPREAD above). An extreme minority of ticks --
# concentrated almost entirely in SOL -- carry reservation_offset/half_spread values far outside
# realistic quoting behaviour, which stretches the CQL actor's MinMaxActionScaler fitted range
# much wider than genuine behaviour requires; any time the actor's output saturates near its tanh
# boundary, the resulting real-dollar action becomes catastrophic rather than merely suboptimal.
# Winsorizing the label (not a runtime clip) means the actor's own action scaler fits its bounds
# to realistic behaviour directly.
RESV_OFFSET_CAP = {  # (p0.1, p99.9) bps of mid
    'BTC': (-519.618, 245.003), 'ETH': (-645.180, 522.029), 'SOL': (-986.432, 661.617),
}
HALF_SPREAD_CAP = {'BTC': 716.530, 'ETH': 682.384, 'SOL': 1685.177}  # p99.9 bps of mid, upper only

# trading_pnl and holding_pnl are genuine realized/mark-to-market dollar PnL (unlike
# inventory_cost, a pure regularizer) -- they must stay in real dollars to remain interpretable,
# so they are winsorized (capped) rather than rescaled: a no-op below the threshold, bounding only
# the rare extreme tail that would otherwise dominate training. Thresholds are the 99.9th
# percentile of each coin's own nonzero |value| (nonzero-restricted since these are exactly zero
# on most ticks, when no fill occurred or inventory was flat).
TRADING_PNL_CAP = {'BTC': 287.8495, 'ETH': 788.6636, 'SOL': 57.5140}
HOLDING_PNL_CAP = {'BTC': 995.7606, 'ETH': 2207.5214, 'SOL': 636.9586}
N_WORKERS = 6  # sized from --profile-one-day: peak RSS ~19.4GB/worker; 6 workers leaves headroom
               # on this shared machine rather than maxing out available RAM.

CANDIDATES = pd.read_csv(PROC / 'market_maker_candidates.csv')
INTENSITY = pd.read_parquet(PROC / 'of_minute_intensity.parquet')[['coin', 'minute', 'event_count']]
# A handful of minutes appear twice per coin (the 23:59:00 boundary minute, split across two
# adjacent calendar-day source files) -- summed so (coin, minute) is unique before indexing.
INTENSITY = INTENSITY.groupby(['coin', 'minute'], as_index=False)['event_count'].sum()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def process_day_coin(date, coin, tick_ms=None, hour_range=None):
    """Builds tick-level state/action/reward for every candidate active in `coin` on `date`.

    tick_ms: episode sampling resolution in milliseconds (default: configs/base.yaml's
    env.tick_freq_s, converted). hour_range: optional list of hours (0-23, in `date`'s own
    frame) to restrict to, for profiling a single hour before committing to a full-day build.

    The 6:00-UTC trading day spans two calendar-date files (the last 6h fall on the next date's
    hours 0-5): every raw source below (trades, order_statuses, book_diffs) is loaded from both
    `date` and `date`+1 and filtered to the exact [date+6h, date+1+6h) window."""
    t0 = time.time()
    tick_ms = tick_ms if tick_ms is not None else DEFAULT_TICK_MS
    freq = f'{tick_ms}ms'
    addrs = set(CANDIDATES.loc[CANDIDATES['coin'] == coin, 'address'])
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    window_start = day_start if hour_range is None else day_start + pd.Timedelta(hours=hour_range[0])
    window_end = day_end if hour_range is None else day_start + pd.Timedelta(hours=hour_range[-1] + 1)

    trade_frames = [read_trades(str(TRADES), date=date, coins=[coin], flatten_side_info=True)]
    try:
        trade_frames.append(read_trades(str(TRADES), date=next_date, coins=[coin], flatten_side_info=True))
    except ValueError:
        pass
    trades = pd.concat(trade_frames, ignore_index=True)
    # Duplicate trade records (~0.14% of a day's rows) inflate signed_notional/inventory if
    # double-counted through the cumulative sum below -- deduped on the fields that jointly
    # identify a real fill.
    trades = trades.drop_duplicates(subset=['time', 'px', 'sz', 'side0_oid', 'side1_oid'])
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

    all_day_hours = [(date, h) for h in range(6, 24)] + [(next_date, h) for h in range(0, 6)]
    day_hours = all_day_hours if hour_range is None else [all_day_hours[i] for i in hour_range]

    bd_frames = []
    for d, h in day_hours:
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

    # Resolve quote timestamps via order_statuses (reuses `orders`, already loaded above, rather
    # than re-reading).
    relevant_oids = set(quotes['oid'].unique())
    ts_orders = orders[orders['oid'].isin(relevant_oids)]
    open_ts = ts_orders.sort_values('ts', kind='mergesort').groupby('oid')['ts'].first()
    quotes['ts'] = pd.to_datetime(quotes['oid'].map(open_ts).astype('int64'))
    quotes = quotes.dropna(subset=['ts'])

    ticks = pd.date_range(window_start, window_end, freq=freq, inclusive='left')

    px_1s = trades.set_index('time')['px'].resample('1s').last().ffill()
    mid = px_1s.reindex(ticks, method='ffill')
    logret_1m = np.log(trades.set_index('time')['px'].resample('1min').last().ffill()).diff().dropna()
    w = VOL_WINDOW_MIN[coin]
    recent_vol = logret_1m.rolling(f'{w}min').apply(lambda x: np.sqrt((x**2).sum()), raw=True)
    recent_vol = recent_vol.reindex(ticks, method='ffill')
    lo_cut, hi_cut = VOL_CUTS[coin]

    # Recent order-flow intensity: trailing sum of order_statuses event count (opens, cancels,
    # fills, rejects), same rolling window as recent_vol for consistency. Filtered by the real
    # 'minute' timestamp, not the source parquet's own 'date' column (which reflects which
    # calendar file a row was read from, not the row's actual trading-day membership).
    intensity_window = INTENSITY[(INTENSITY['coin'] == coin) &
                                  (INTENSITY['minute'] >= window_start) &
                                  (INTENSITY['minute'] < window_end)]
    intensity_1m = intensity_window.set_index('minute')['event_count'].sort_index()
    full_minutes = pd.date_range(window_start, window_end, freq='1min', inclusive='left')
    intensity_1m = intensity_1m.reindex(full_minutes, fill_value=0)
    recent_intensity = intensity_1m.rolling(f'{w}min').sum()
    recent_intensity = recent_intensity.reindex(ticks, method='ffill')

    # Writes each hour's episodes to its own parquet file as soon as one candidate's data for
    # that hour is ready, instead of accumulating every candidate's full-window DataFrame in
    # memory before a single concat+write at the end -- holding all ~24 hours x ~60 candidates
    # simultaneously at 70ms resolution would exceed this machine's available RAM.
    n_written = {}
    writers = {}
    out_paths = {}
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
            freq, origin=window_start).sum().reindex(ticks, fill_value=0.0)
        fills['trading_pnl'] = (own_tr['signed_sz'] * (
            mid.reindex(own_tr.index, method='ffill') - own_tr['px']
        )).resample(freq, origin=window_start).sum().reindex(ticks, fill_value=0.0)
        fills['traded_notional'] = (own_tr['sz'] * own_tr['px']).resample(
            freq, origin=window_start).sum().reindex(ticks, fill_value=0.0)

        # Episodes are hour-long, not day-long (rolling train/test scheme: 72 one-hour episodes =
        # 3 days of training, next 24 = 1 day of test, slid forward through the clean-day
        # universe). Market state (mid, recent_vol, recent_return, vol_regime) stays computed
        # continuously across the whole day, since its rolling look-back needs continuity across
        # the hour boundary; only the agent's own accumulated state (inventory and everything
        # derived from it) resets at each hour boundary.
        hour_block = ticks.hour
        hour_start_ts = ticks.floor('h')

        ep = pd.DataFrame(index=ticks)
        ep['address'], ep['coin'], ep['date'] = addr, coin, date
        ep['episode_id'] = addr + '|' + coin + '|' + date + '|h' + pd.Series(
            hour_block, index=ticks).astype(str).str.zfill(2)
        ep['mid'] = mid
        ep['recent_vol'] = recent_vol
        ep['recent_intensity'] = recent_intensity
        ep['recent_return'] = np.log(mid).diff()
        ep['inventory'] = fills.groupby(hour_block)['signed_notional'].cumsum().div(mid)
        ep['time_in_episode_s'] = (ticks - hour_start_ts).total_seconds()
        ep['hour'] = hour_block
        ep['dow'] = ticks.dayofweek
        ep['vol_regime'] = pd.cut(ep['recent_vol'], [-np.inf, lo_cut, hi_cut, np.inf],
                                   labels=[0, 1, 2]).astype(float)
        # Action space: a reservation-price offset and a non-negative half-spread (Avellaneda-
        # Stoikov / AMM-ORL convention), in basis points of mid rather than raw dollars so the
        # policy's action scale is comparable across coins whose prices differ by orders of
        # magnitude. bid = reservation - half_spread <= reservation + half_spread = ask is an
        # algebraic identity given half_spread >= 0, enforced structurally via the CQL actor's own
        # action-scaler minimum rather than a runtime clip -- this rules out an inverted (crossed)
        # quote by construction, which an earlier independent (bid_offset, ask_offset)
        # parameterization could represent.
        #
        # quote_state: which side(s) the candidate actually had a live resting quote on at this
        # tick (0=neither, 1=bid only, 2=ask only, 3=both), independent of the continuous
        # reservation_offset/half_spread labels below (which collapse bid-only/ask-only/none into
        # an indistinguishable NaN, since none of those have a valid continuous two-sided action).
        # A stale/crossed own_ask<own_bid tick still counts as "both" here (a reconstruction-
        # timing artifact on which side updated last, not evidence of a one-sided quote).
        ep['quote_state'] = (own_bid.notna().astype(int) + 2 * own_ask.notna().astype(int))

        own_reservation = (own_bid + own_ask) / 2
        ep['reservation_offset'] = (own_reservation - ep['mid']) / ep['mid'] * 10000
        ep['half_spread'] = (own_ask - own_bid) / 2 / ep['mid'] * 10000
        # Floored at MIN_HALF_SPREAD, before winsorization, so the reward computed below stays
        # consistent with the actual (floored) action.
        ep['half_spread'] = ep['half_spread'].clip(lower=MIN_HALF_SPREAD[coin])
        # Winsorized at RESV_OFFSET_CAP/HALF_SPREAD_CAP -- caps the rare extreme tail that would
        # otherwise stretch the action scaler's fitted range far beyond realistic quoting
        # behaviour. A no-op for the vast majority of ticks inside the bound.
        resv_lo, resv_hi = RESV_OFFSET_CAP[coin]
        ep['reservation_offset'] = ep['reservation_offset'].clip(lower=resv_lo, upper=resv_hi)
        ep['half_spread'] = ep['half_spread'].clip(upper=HALF_SPREAD_CAP[coin])
        # A real historical own-quote can be inverted (own_ask < own_bid, on ~8.7% of ticks in a
        # real day): own_bid/own_ask are independently forward-filled from the candidate's last
        # quote update per side, so a fast mid move can leave one side stale relative to the
        # other. There is no valid (reservation, half_spread>=0) action that represents this, so
        # these ticks are NaN'd here and dropped downstream, matching the convention for one-
        # sided-quoting ticks.
        ep.loc[own_ask < own_bid, ['reservation_offset', 'half_spread']] = np.nan
        ep['trading_pnl'] = fills['trading_pnl'].values
        ep['holding_pnl'] = (ep.groupby(hour_block)['inventory'].shift(1).fillna(0)
                              * ep['mid'].diff().fillna(0))
        # Winsorized at this coin's own data-derived cap -- a no-op for the vast majority of
        # ticks, bounds the rare extreme tail (e.g. a candidate holding a very large real position
        # through a real price move).
        ep['trading_pnl'] = ep['trading_pnl'].clip(-TRADING_PNL_CAP[coin], TRADING_PNL_CAP[coin])
        ep['holding_pnl'] = ep['holding_pnl'].clip(-HOLDING_PNL_CAP[coin], HOLDING_PNL_CAP[coin])
        # AMM-ORL's asymmetric dampening (their eta), applied after winsorization, not instead of
        # it: dampening only reduces the positive tail (max(0, eta*HP_t) is zero whenever HP_t is
        # negative), so it does not by itself bound large adverse holding swings -- the two are
        # complementary.
        ep['holding_pnl'] = ep['holding_pnl'] - np.maximum(0, ENV['reward_dampening_eta'] * ep['holding_pnl'])
        # Open/close reward (AMM-ORL's OCR_t): rewards moving inventory away from zero when flat,
        # and back toward zero when already holding a position -- zero whenever the previous tick
        # was already flat.
        inv_prev = ep.groupby(hour_block)['inventory'].shift(1).fillna(0)
        ep['open_close_reward'] = ENV['open_close_weight'] * np.where(
            inv_prev == 0, 0.0, inv_prev.abs() - ep['inventory'].abs())
        # Normalized by this coin's own inventory scale (IQR of real |inventory|) -- not applied
        # to holding_pnl above, which is genuine dollar PnL and should stay in real economic
        # units; only this artificial regularization term is rescaled.
        inv_scale = max(INVENTORY_SCALE[coin], INVENTORY_SCALE_FLOOR)
        ep['inventory_cost'] = -ENV['inventory_penalty'] * (ep['inventory'] / inv_scale) ** 2
        # Penalizes the full quoted width (2*half_spread), already in bps of mid -- consistent
        # units with the action space itself. half_spread is NaN (dropped downstream) on invalid,
        # inverted-quote ticks, and non-negative by construction on every valid tick.
        ep['spread_cost'] = -ENV['spread_penalty'] * (2 * ep['half_spread']).fillna(0)
        ep['txn_cost'] = -(ENV['transaction_cost_bps'] / 1e4) * fills['traded_notional'].values
        ep['reward'] = (ep['trading_pnl'] + ep['holding_pnl'] + ep['open_close_reward']
                         + ep['inventory_cost'] + ep['spread_cost'] + ep['txn_cost'])
        ep = ep.reset_index(names='tick_time')

        # Split this one candidate's frame by hour and append each hour's rows to that hour's own
        # parquet writer -- this candidate's full-window frame goes out of scope once this loop
        # body finishes, before the next candidate's is built.
        for h, chunk in ep.groupby('hour'):
            if h not in writers:
                out_paths[h] = OUT_DIR / f'{date}_{coin}_h{int(h):02d}_{tick_ms}ms.parquet'
                table = pa.Table.from_pandas(chunk, preserve_index=False)
                writers[h] = pq.ParquetWriter(str(out_paths[h]), table.schema)
                writers[h].write_table(table)
            else:
                writers[h].write_table(pa.Table.from_pandas(chunk, preserve_index=False,
                                                              schema=writers[h].schema))
            n_written[h] = n_written.get(h, 0) + len(chunk)

    for w in writers.values():
        w.close()

    total_rows = sum(n_written.values())
    log(f"  [{date} {coin}] {total_rows:,} rows across {len(writers)} hour-files, "
        f"{time.time()-t0:.1f}s")
    return total_rows, list(out_paths.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-one-day', type=str, default=None,
                         help='Run a single (date, BTC) pair only, for memory/timing profiling.')
    parser.add_argument('--profile-one-hour', type=str, default=None,
                         help='Run a single hour of a single (date, coin) pair, for feasibility '
                              'profiling at a given --tick-ms before committing to a full build.')
    parser.add_argument('--hour', type=int, default=12,
                         help='Trading-day-relative hour (0=06:00-07:00 UTC) for --profile-one-hour.')
    parser.add_argument('--coin', type=str, default='BTC')
    parser.add_argument('--tick-ms', type=int, default=None,
                         help='Episode sampling resolution in ms (default: configs/base.yaml '
                              'env.tick_freq_s). Runs at the conservative end of the ~70ms-1s '
                              'natural block-time range, since the agent is meant to replicate '
                              'high-frequency traders.')
    args = parser.parse_args()

    if args.profile_one_hour:
        t0 = time.time()
        total_rows, paths = process_day_coin(args.profile_one_hour, args.coin, tick_ms=args.tick_ms,
                                              hour_range=[args.hour])
        log(f"Profiling run complete: {total_rows:,} rows, {time.time()-t0:.1f}s -> {paths}")
        log(f"Extrapolated full-day (24h) estimate: {(time.time()-t0)*24:.0f}s "
            f"({(time.time()-t0)*24/60:.1f} min) -- rough guide only, hours vary in busyness.")
        return

    if args.profile_one_day:
        total_rows, paths = process_day_coin(args.profile_one_day, 'BTC', tick_ms=args.tick_ms)
        log(f"Profiling run complete: {total_rows:,} rows across {len(paths)} hour-files")
        return

    log(f"Dates: {DATES[0]} .. {DATES[-1]} ({len(DATES)} clean days), coins: {COINS}, "
        f"tick_ms: {args.tick_ms or DEFAULT_TICK_MS}, workers: {N_WORKERS}")
    # Each task writes its own per-hour parquet files directly (see process_day_coin) rather than
    # returning a DataFrame to concatenate here, which would hold the entire month in memory at
    # once. Downstream training code reads the many small per-(date, coin, hour) files directly.
    tasks = [(d, c) for d in DATES for c in COINS]
    total_rows, total_files = 0, 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(process_day_coin, d, c, args.tick_ms): (d, c) for d, c in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            rows, paths = fut.result()
            total_rows += rows
            total_files += len(paths)
            log(f"  progress: {i}/{len(tasks)} (date, coin) pairs, "
                f"running total: {total_rows:,} rows across {total_files} files")

    log(f"Done: {total_rows:,} total rows across {total_files} per-hour parquet files in {OUT_DIR}")


if __name__ == '__main__':
    main()
