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
import pyarrow as pa
import pyarrow.parquet as pq
from src.data.read_data import read_trades, read_orders, read_book_diffs

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
ENV = CONFIG['env']
COINS = CONFIG['data']['coins']
# Report 01's 19-day clean weekday universe (Section 5): the 22 weekdays in the 30-day trading-day
# window, minus Dec 24/25 and the trading day covering Dec 31 (starts Dec 30), all three excluded
# for measured festival/holiday effects (bottom-tercile volume and volatility on all 3 coins).
# Previously this used the raw calendar month (pd.date_range over date_start/date_end, 31 days,
# 93 day-coin pairs) -- caught on review: that silently included weekends and festival days this
# project excludes everywhere else for good reason (thin, anomalous trading), and building RL
# episodes on days deliberately excluded from every other analysis in this project would
# contradict that same methodology rather than extend it.
DATES = ['2025-12-01', '2025-12-02', '2025-12-03', '2025-12-04', '2025-12-05',
         '2025-12-08', '2025-12-09', '2025-12-10', '2025-12-11', '2025-12-12',
         '2025-12-15', '2025-12-16', '2025-12-17', '2025-12-18', '2025-12-19',
         '2025-12-22', '2025-12-23', '2025-12-26', '2025-12-29']
DEFAULT_TICK_MS = ENV['episode_tick_ms']  # dedicated key, not the shared tick_freq_s (see
                                           # configs/base.yaml's comment on why these are separate)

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
INVENTORY_SCALE = {  # per-coin IQR of |inventory| across fold 5's real candidate data (measured
    # 2026-09-03 from data/processed/episodes/*, all ticks pooled) -- used to normalize inventory
    # before the quadratic inventory_cost penalty below, not the raw median (which sits too close
    # to zero to be a meaningful "typical scale" for a variable that spends most ticks near-flat).
    # Root cause this addresses: some real candidates trade at genuinely large scale (one
    # confirmed case: 34,982 units of SOL inventory within one hour), and BTC/ETH/SOL's typical
    # position sizes differ by ~2 orders of magnitude to begin with, so an unnormalized quadratic
    # penalty on raw units let a small number of transitions dominate CQL training by 6+ orders
    # of magnitude over normal ticks -- see REVISION_PLAN.md, 2026-09-02/03.
    'BTC': 0.216753, 'ETH': 5.195773, 'SOL': 39.675122,
}
INVENTORY_SCALE_FLOOR = 1e-6  # underflow guard: if ever computed as ~0 for a coin, don't divide by it

MIN_HALF_SPREAD = {  # per-coin 10th percentile of real half_spread (bps of mid), measured
    # 2026-09-12 from the corrected-action-space corpus (2025-12-11, all valid two-sided ticks) --
    # "never quote tighter than the tightest 10% of real historical market makers ever did".
    # Root cause this addresses: spread_cost = -spread_penalty*2*half_spread is monotonically
    # CHEAPEST at half_spread=0, with nothing in the reward pricing the adverse-selection risk of
    # quoting too tight (a textbook market-making result -- Glosten-Milgrom/Kyle-style adverse
    # selection is why a real spread exists at all). That downside does eventually show up in
    # holding_pnl once a bad fill's price keeps moving, but diffusely and with a lag, against a
    # dense, immediate, zero-risk reward for tightness -- exactly the asymmetry that let five
    # different inventory-penalty/reward-shaping attempts all converge to a near-zero half_spread
    # regardless of how the rest of the reward was tuned (confirmed: two different inventory-
    # penalty configs produced byte-identical fill counts, differing only in drift direction, once
    # the crossing exploit itself was closed -- see REVISION_PLAN.md 2026-09-12). Floored the same
    # way half_spread's own non-negativity is enforced -- structurally, via the training labels
    # feeding the CQL actor's action-scaler minimum -- rather than another reward-shaping term,
    # given the established track record that reward shaping alone has not closed a single one of
    # this reward's degenerate-quote failure modes this session.
    # 2026-09-14: raised from the p10 floor (BTC 1.1074, ETH 0.7708, SOL 1.8657, kept here for the
    # record) to each coin's real MEDIAN half_spread, to fairly re-test the fill-saturation
    # hypothesis (that excessive fill rate, not inventory_penalty, drives the runaway-inventory
    # problem) on a full 100k-step retrain -- an earlier load-time-only proxy re-clip of this same
    # value produced no change, but was confounded by both the scaler-collapse bug (since fixed,
    # see RESV_OFFSET_CAP/HALF_SPREAD_CAP below) and an inconsistent reward (spread_cost computed
    # from the OLD unfloored half_spread, not the re-clipped one). Floored here, before spread_cost
    # is computed below, so the reward stays consistent with the actual clipped action this time.
    # 2026-09-15: the median floor fixed ETH and SOL cleanly (final_inventory -5537.0 -> -423.2 and
    # -14,874.0 -> +18.0 respectively, full 100k-step retrain, real backtest) but left BTC
    # essentially unchanged (-1297.6 -> -1323.6). Checked and ruled out simple miscalibration --
    # BTC's own p75/p90 (15.65/98.97bps) are comparable to ETH's (20.0/105.4bps), so the floor
    # wasn't set unreasonably low by the same methodology; more likely BTC's much higher absolute
    # trade volume (459,105 trades on the test day) produces far more fill opportunities even at a
    # proportionally similar floor. Raising only BTC's entry to its own real p75 (~3x its median),
    # leaving ETH/SOL untouched since they're already working.
    'BTC': 15.6513, 'ETH': 6.4283, 'SOL': 7.0386,
}

# Per-coin (p0.1, p99.9) winsorization bounds for reservation_offset, and p99.9 upper bound for
# half_spread (its lower bound is already MIN_HALF_SPREAD above), measured 2026-09-13 from fold
# 5's train split (150-file sample, same manifest/seed as every other measurement in this file).
# Root cause this addresses: an extreme minority of ticks (~0.001-0.01% of the 360M-row corpus,
# concentrated almost entirely in SOL -- min reservation_offset -3106bps, max half_spread 4727bps,
# vs BTC/ETH's own tails staying under ~700bps) stretch the CQL actor's MinMaxActionScaler fitted
# range 3-15x wider than realistic quoting behaviour (typical p1-p99 is only a few hundred bps).
# Confirmed directly as the cause of a trained policy whose reservation_offset output saturated to
# exactly the scaler's fitted minimum (-2512.4bps) at one point in a real backtest day and stayed
# pinned there for the rest of the day -- shifting the entire quote so far below real price that
# every subsequent trade satisfied px >= ask unconditionally, a forced sell on every remaining
# tick (76,201 fills = every trade after the collapse point). This produced the same byte-identical
# backtest result across four genuinely different checkpoints (inventory_penalty at 3x/10x, the
# half_spread median-floor test), since none of those levers touch the scaler-range outlier
# problem -- see REVISION_PLAN.md, 2026-09-13. Winsorizing here (not a runtime clip) means the
# actor's own action scaler fits its bounds to realistic behaviour directly, the same structural-
# enforcement mechanism already used for half_spread's non-negativity and its floor.
RESV_OFFSET_CAP = {  # (p0.1, p99.9) bps of mid
    'BTC': (-519.618, 245.003), 'ETH': (-645.180, 522.029), 'SOL': (-986.432, 661.617),
}
HALF_SPREAD_CAP = {'BTC': 716.530, 'ETH': 682.384, 'SOL': 1685.177}  # p99.9 bps of mid, upper only

# trading_pnl and holding_pnl are genuine realized/mark-to-market dollar PnL (unlike
# inventory_cost, a pure artificial regularizer) -- they must stay in real dollars to remain
# interpretable and mutually consistent with each other in the reward sum, so they are
# winsorized (capped) rather than rescaled: capping is a no-op below the threshold, so it
# cannot alter reward for the >99.9% of ticks below it, only bound the rare extreme tail that
# would otherwise dominate training (verified: this drops the dataset's worst-case single-tick
# reward from -122,707 to -2,734, a hard, computable ceiling rather than a merely-less-likely
# extreme). Same technique CreditRL uses to handle anomalous real-world records, applied as a
# cap instead of an exclusion so no candidate or episode is discarded (Report 00's best,
# highest-volume market makers stay fully represented). Thresholds are the 99.9th percentile of
# each coin's own *nonzero* |value| (measured 2026-09-03 from fold 5's real data -- nonzero-
# restricted because trading_pnl/holding_pnl are exactly zero on most ticks, when no fill
# occurred or inventory was flat, so a naive percentile would be 0 and clip away real fills).
TRADING_PNL_CAP = {'BTC': 287.8495, 'ETH': 788.6636, 'SOL': 57.5140}
HOLDING_PNL_CAP = {'BTC': 995.7606, 'ETH': 2207.5214, 'SOL': 636.9586}
N_WORKERS = 6  # sized from --profile-one-day 2025-12-15: peak RSS 19.37GB/worker (measured via
# /usr/bin/time -v), 14:33 wall time for one day-coin. Machine has 128 cores / ~204GB available;
# 6 workers uses ~116GB, leaving headroom on this heavily shared machine (963 other users,
# load average ~37 at time of sizing) rather than maxing out purely on this box's own free RAM.

CANDIDATES = pd.read_csv(PROC / 'market_maker_candidates.csv')
# Report 01's own per-minute order-flow intensity series (message/event count, not price-based):
# reused directly rather than recomputed, since Report 01 already built it from order_statuses.
INTENSITY = pd.read_parquet(PROC / 'of_minute_intensity.parquet')[['coin', 'minute', 'event_count']]
# A handful of minutes (162 of ~134,004 rows) appear twice per coin -- the 23:59:00 boundary
# minute split across two adjacent calendar-day source files (a small real overlap in how
# of_minute_intensity.parquet's underlying order_statuses reads were partitioned, not a data
# error): sum them so (coin, minute) is unique before this is ever indexed on 'minute'.
INTENSITY = INTENSITY.groupby(['coin', 'minute'], as_index=False)['event_count'].sum()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def process_day_coin(date, coin, tick_ms=None, hour_range=None):
    """Builds tick-level state/action/reward for every candidate active in `coin` on `date`.

    tick_ms: episode sampling resolution in milliseconds (default: configs/base.yaml's
    env.tick_freq_s, converted). hour_range: optional list of hours (0-23, in `date`'s own
    frame) to restrict to, for profiling a single hour before committing to a full-day build.

    The 6:00-UTC trading day spans two calendar-date files (the last 6h fall on the next
    date's hours 0-5): every raw source below (trades, order_statuses, book_diffs) is loaded
    from both `date` and `date`+1 and filtered to the exact [date+6h, date+1+6h) window. An
    earlier version only loaded `date`, silently dropping the last quarter of every trading
    day -- caught by comparing a loaded file's actual timestamp span against the window it was
    assumed to cover, not trusted from the day-boundary arithmetic alone."""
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
    # Confirmed real duplicate trade records (0.14% of a day's rows in a spot-check, clustered in
    # a ~25s window, present even reading a single day's own file alone -- not a day-boundary
    # concat artifact) inflate signed_notional/inventory when double-counted through the
    # cumulative sum below. Exact-match dedup on the fields that jointly identify a real fill.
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

    # Resolve quote timestamps via order_statuses (same approach as mm_quote_footprint.py);
    # reuses `orders` (already loaded above, spanning both calendar-date files) rather than
    # re-reading -- `orders` already carries 'ts', so no second read is needed.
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
    # fills, rejects -- Report 01's own "environment busyness" measure, not a price-based
    # quantity), same rolling window as recent_vol above for consistency. Filtered by the real
    # 'minute' timestamp, not the source parquet's own 'date' column, since that column reflects
    # which calendar file a row was read from rather than the row's actual trading-day membership
    # (the same day-boundary distinction handled everywhere else in this project).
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
    # memory before a single concat+write at the end. Measured necessary at 70ms resolution: one
    # hour x 63 BTC candidates alone peaked at 16.4GB RSS, so holding all ~24 hours x ~63
    # candidates simultaneously (the original day-level design) would need on the order of
    # 24x that -- far beyond this machine's 251GB RAM. One candidate's own full-window frame
    # (built once, then split by hour below) costs a few tens of MB, not gigabytes, so this
    # keeps peak memory close to one hour's worth of writer buffers rather than the whole
    # window's worth of every candidate's data.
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

        # Episodes are hour-long, not day-long (revised per the professor's rolling train/test
        # scheme: 72 one-hour episodes = 3 days of training, next 24 = 1 day of test, slid
        # forward through the whole clean-day universe -- addresses the too-few-test-windows
        # problem a single fixed test week could not). market state (mid, recent_vol,
        # recent_return, vol_regime) stays computed continuously across the whole day, since
        # their rolling look-back windows need continuity across the hour boundary; only the
        # agent's OWN accumulated state (inventory and everything derived from it) resets at
        # each hour boundary, since each hour is now its own independent episode with a flat
        # starting position, the same convention as the day-level episode's start-of-day reset.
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
        # In basis points of mid, not raw dollars (2026-09-08 fix): a raw-dollar action space
        # gives BTC/ETH/SOL wildly different absolute scales (~700x apart) with nothing in the
        # observation to tell the policy which coin it's quoting (Report 02's state design has no
        # price-level feature) -- confirmed directly as the cause of a trained policy that varied
        # sensibly with inventory but produced nearly identical dollar offsets across all three
        # coins, catastrophic on BTC (near-zero relative spread, constant crossing) and inert on
        # SOL (huge relative spread, zero fills all day) for the same underlying reason. A spread
        # relative to mid is also the convention the AS benchmark itself already uses (delta is
        # relative to the reservation price, not an absolute dollar amount) -- this isn't a new
        # convention invented for this fix, it matches the benchmark already used throughout
        # Report 02. Basis points rather than a raw fraction (~0.0007) keeps this column's numeric
        # scale comparable to the other observation features, avoiding the kind of near-zero-
        # magnitude column that caused the degenerate-IQR scaler bug fixed 2026-09-07.
        # 2026-09-12: replaced independent (bid_offset, ask_offset) with a reservation-price +
        # half-spread parameterization (Avellaneda-Stoikov / AMM-ORL convention), after five
        # consecutive reward-shaping attempts (spread_cost floor, abs(), inventory_penalty scaled
        # up x5/x10, threshold-gated x3 -- see REVISION_PLAN.md) all failed to stop a degenerate
        # near-permanent-crossing exploit. Root cause was structural, not a matter of reward
        # weighting: two independently-learned offsets can represent an economically invalid,
        # inverted quote (own_ask < own_bid) that no aggregate "net spread" cost term can reliably
        # detect or price correctly (confirmed: a policy can be deeply aggressive on ONE side while
        # padding the OTHER side wide enough that the net spread looks unremarkable). Reparameterizing
        # as (reservation_offset, half_spread >= 0) makes bid = reservation - half_spread <=
        # reservation + half_spread = ask an ALGEBRAIC IDENTITY, not something any reward term has
        # to discourage -- the entire inverted-quote exploit class becomes unrepresentable rather
        # than merely costly. half_spread's non-negativity is enforced at the CQL actor's own
        # tanh-then-rescale action scaler (cql_trainer.py's _robust_bounds fits its minimum to 0
        # given clean, non-negative training labels here), not by a runtime clip.
        # quote_state (2026-09-15, added for a hierarchical/discrete-action feasibility check,
        # not yet used by the continuous [I] agent above): which side(s) the candidate actually
        # had a live resting quote on at this tick, independent of the reservation_offset/
        # half_spread pricing labels below (which collapse bid_only/ask_only/none into an
        # indistinguishable NaN, since none of them have a valid continuous two-sided action).
        # 0=neither side quoted, 1=bid only, 2=ask only, 3=both sides (including a stale/crossed
        # own_ask<own_bid tick -- that is a reconstruction-timing artifact on which side updated
        # last, not evidence the candidate wasn't attempting to quote both sides, so it is still
        # labeled "both" here even though its continuous reservation_offset/half_spread label is
        # NaN'd below).
        ep['quote_state'] = (own_bid.notna().astype(int) + 2 * own_ask.notna().astype(int))

        own_reservation = (own_bid + own_ask) / 2
        ep['reservation_offset'] = (own_reservation - ep['mid']) / ep['mid'] * 10000
        ep['half_spread'] = (own_ask - own_bid) / 2 / ep['mid'] * 10000
        # Floored at MIN_HALF_SPREAD (2026-09-12 fix, see the constant's own comment above): the
        # structural fix that closed the crossing exploit (half_spread>=0) did not address a
        # separate, still-exploitable incentive to quote arbitrarily tight, which the reward has no
        # mechanism to price against. Clipping the LABEL here (not a runtime clip at inference)
        # means the CQL actor's action scaler fits its minimum to this floor directly, the same
        # structural-enforcement mechanism already used for half_spread's own non-negativity.
        ep['half_spread'] = ep['half_spread'].clip(lower=MIN_HALF_SPREAD[coin])
        # Winsorized at RESV_OFFSET_CAP/HALF_SPREAD_CAP (2026-09-13 fix, see the constants' own
        # comment above) -- caps the rare extreme tail that was stretching the action scaler's
        # fitted range 3-15x wider than realistic behaviour and causing a real backtest collapse.
        # A no-op for the >99.8% of ticks inside the bound, same winsorization technique already
        # used for trading_pnl/holding_pnl below.
        resv_lo, resv_hi = RESV_OFFSET_CAP[coin]
        ep['reservation_offset'] = ep['reservation_offset'].clip(lower=resv_lo, upper=resv_hi)
        ep['half_spread'] = ep['half_spread'].clip(upper=HALF_SPREAD_CAP[coin])
        # A real historical own-quote can still be inverted (own_ask < own_bid, confirmed on 8.7%
        # of ticks in a real day -- own_bid/own_ask are independently ffilled from the candidate's
        # last quote update per side, so a fast mid move can leave one side stale before the other
        # catches up). There is no valid (reservation, half_spread>=0) decision that represents
        # this, so -- matching the existing convention for one-sided-quoting ticks just below (no
        # valid action to learn from) -- these ticks get NaN'd here and dropped downstream in
        # rl_dataset.py's dropna, rather than clipped or given a workaround cost term.
        ep.loc[own_ask < own_bid, ['reservation_offset', 'half_spread']] = np.nan
        ep['trading_pnl'] = fills['trading_pnl'].values
        ep['holding_pnl'] = (ep.groupby(hour_block)['inventory'].shift(1).fillna(0)
                              * ep['mid'].diff().fillna(0))
        # Winsorized at this coin's own data-derived cap (see TRADING_PNL_CAP/HOLDING_PNL_CAP
        # above) -- a no-op for the >99.9% of ticks below the threshold, bounds the rare extreme
        # tail (e.g. a candidate holding a very large real position through a real price move).
        ep['trading_pnl'] = ep['trading_pnl'].clip(-TRADING_PNL_CAP[coin], TRADING_PNL_CAP[coin])
        ep['holding_pnl'] = ep['holding_pnl'].clip(-HOLDING_PNL_CAP[coin], HOLDING_PNL_CAP[coin])
        # AMM-ORL's asymmetric dampening (their eta), applied AFTER the winsorization above, not
        # instead of it (2026-09-10 fix -- this term, and OCR below, were specified in Report 02's
        # own description of the reward formula, with exact formulas and a literature-cited eta
        # value, but were never actually wired into this computation until now, a real
        # discrepancy caught only once the reward formula was checked line-by-line against the
        # report's claims). Dampening ONLY reduces the positive tail (max(0, eta*HP_t) is zero
        # whenever HP_t is negative), so it does not by itself protect against the large adverse
        # holding swings the winsorization above exists for; the two are complementary, not
        # redundant, which is why winsorization runs first and dampening applies on top of the
        # already-winsorized value.
        ep['holding_pnl'] = ep['holding_pnl'] - np.maximum(0, ENV['reward_dampening_eta'] * ep['holding_pnl'])
        # Open/close reward (AMM-ORL's OCR_t): rewards moving inventory away from zero when flat,
        # and back toward zero when already holding a position -- zero whenever the previous tick
        # was already flat, matching AMM-ORL's own piecewise definition exactly rather than an
        # approximation.
        inv_prev = ep.groupby(hour_block)['inventory'].shift(1).fillna(0)
        ep['open_close_reward'] = ENV['open_close_weight'] * np.where(
            inv_prev == 0, 0.0, inv_prev.abs() - ep['inventory'].abs())
        # Normalized by this coin's own inventory scale (IQR of real |inventory|, see
        # INVENTORY_SCALE above) -- NOT applied to holding_pnl above, which is genuine dollar
        # PnL from holding a real position through a real price move and should stay in actual
        # economic units; only this artificial regularization term is rescaled.
        inv_scale = max(INVENTORY_SCALE[coin], INVENTORY_SCALE_FLOOR)
        ep['inventory_cost'] = -ENV['inventory_penalty'] * (ep['inventory'] / inv_scale) ** 2
        # spread_cost now penalizes the full quoted width (2*half_spread), already in bps of mid
        # -- consistent units with the action space itself (2026-09-12 fix in passing: the OLD
        # formula used raw-dollar quoted_spread here while actions were already in bps, silently
        # applying spread_penalty at wildly different effective scales per coin, ~700x apart, the
        # same class of scale-inconsistency the 2026-09-08 bps-action fix addressed elsewhere but
        # missed here). half_spread is NaN (and dropped downstream) on the invalid, inverted-quote
        # ticks handled above, and non-negative by construction on every valid tick -- no floor or
        # abs() needed: the five prior attempts at patching this term (see REVISION_PLAN.md) are
        # entirely superseded by the action-space fix above, not stacked on top of it.
        ep['spread_cost'] = -ENV['spread_penalty'] * (2 * ep['half_spread']).fillna(0)
        ep['txn_cost'] = -(ENV['transaction_cost_bps'] / 1e4) * fills['traded_notional'].values
        ep['reward'] = (ep['trading_pnl'] + ep['holding_pnl'] + ep['open_close_reward']
                         + ep['inventory_cost'] + ep['spread_cost'] + ep['txn_cost'])
        ep = ep.reset_index(names='tick_time')

        # split this one candidate's frame by hour and append each hour's rows to that hour's
        # own parquet writer -- this candidate's full-window frame is discarded (goes out of
        # scope) once this loop body finishes, before the next candidate's is built.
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
                              'env.tick_freq_s). The professor\'s guidance: episodes should run '
                              'at the conservative end of the ~70ms-1s natural block-time range '
                              '(Report 00\'s own measured median block time is ~83-89ms) since '
                              'the RL agent is meant to replicate high-frequency traders, not '
                              'the RL environment\'s previous 30s decision frequency.')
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
    # Each task writes its own per-hour parquet files directly (see process_day_coin) rather
    # than returning a DataFrame to concatenate here -- concatenating the whole corpus into one
    # episodes_full.parquet at the end would hold the entire month in memory at once, exactly
    # the problem the per-hour-file design was built to avoid. Downstream training code reads
    # the many small per-(date, coin, hour) files directly instead.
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
