"""
Evaluation harness for a trained CQL policy ([H] or [I]), reusing the exact event-driven
fill-simulation pattern already established for the AS benchmarks (as_benchmark_pilot.py,
as_encoder_signal.py): iterate over real historical trades in chronological order; at each trade,
re-quote from the policy's current predicted action, check whether the trade price crosses that
quote, and update simulated inventory/cash on a fill. Same fixed per-coin lot sizes as the AS
benchmark (0.01 BTC / 0.1 ETH / 2.0 SOL), since the action space omits size control (Report 02's
disclosed limitation, same as every other AS/RL variant in this project).

Unlike the AS benchmarks, the agent's own state (inventory, time_in_episode_s) is simulated here,
not read from a real candidate's historical episode data -- policy-driven inventory is exactly
what changes between "what a real market maker did" (training data) and "what our trained policy
would have done" (this backtest).

Market-level state features (mid, recent_vol, recent_intensity, recent_return, hour, dow,
vol_regime) ARE reused directly from the episode parquet files -- these don't depend on which
candidate/address, only on the market itself, so any one candidate's file for a given
(date, coin, hour) carries the same values for all of them.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
from src.agents.cql_trainer import assert_scaled_inputs_sane
import pandas as pd
import yaml

from src.data.read_data import read_trades
from src.agents.features import one_hot_calendar_features

TRADES = REPO / 'data' / 'trades'
EPISODES = REPO / 'data' / 'processed' / 'episodes'

LOT_SIZE = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}
FEE_BPS = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))['env']['transaction_cost_bps']  # maker fee, as in training's txn_cost


def _load_market_features(date: str, coin: str) -> pd.DataFrame:
    """One row per 70ms tick for the full trading day, market-level features only (no
    candidate-specific columns): mid, recent_vol, recent_intensity, recent_return, hour, dow,
    vol_regime, time_in_episode_s. Built from whichever single candidate file exists per hour
    (arbitrary choice among candidates -- these columns are identical across all of them)."""
    frames = []
    for hour_path in sorted(EPISODES.glob(f'{date}_{coin}_h*_*ms.parquet')):
        df = pd.read_parquet(hour_path, columns=['tick_time', 'address', 'mid', 'recent_vol',
                                                  'recent_intensity', 'recent_return', 'hour',
                                                  'dow', 'vol_regime', 'time_in_episode_s'])
        first_addr = df['address'].iloc[0]
        frames.append(df[df['address'] == first_addr].drop(columns='address'))
    if not frames:
        raise FileNotFoundError(f"No episode files found for {coin} {date}")
    market = pd.concat(frames, ignore_index=True).sort_values('tick_time').reset_index(drop=True)
    # mid/recent_vol/recent_return/vol_regime all need a rolling window of prior ticks (or, for
    # mid, a trade to have occurred yet), so the first ~60s of every trading day is NaN by
    # construction. Training never sees this (rl_dataset.py drops NaN rows before building
    # episodes), but the backtest starts exactly at the trading-day boundary and hits it every
    # time. Left unhandled, a NaN observation produces a NaN policy action, and Python's
    # max(0.0, float('nan')) silently returns 0.0 -- collapsing the quote to sit exactly at mid
    # regardless of the actual trained policy. All four columns are backward-filled from the
    # first valid value, matching the warm-up-gap convention in encoder_bridge.py's
    # broadcast_to_rl_ticks.
    market[['mid', 'recent_vol', 'recent_return', 'vol_regime']] = market[
        ['mid', 'recent_vol', 'recent_return', 'vol_regime']].bfill()
    return market


def _precompute_observation_components(trades: pd.DataFrame, market: pd.DataFrame, mode: str,
                                        order_book) -> tuple:
    """Vectorized precompute of everything in the observation EXCEPT inventory, for every trade
    at once -- these components (order-book/handcrafted features, time_in_episode_s, one-hot
    calendar, recent_vol, vol_regime) don't depend on the agent's own simulated position, only on
    real market data, so there's no need to recompute them one trade at a time.

    Returns (ob_components (n, D_ob) float32, tail_rest (n, 26) float32 = [time_in_episode_s] +
    one-hot(24) + [recent_vol, vol_regime]) -- everything state_builder.py's concatenation order
    needs except the [inventory] slot, which the caller inserts per-chunk (see
    run_policy_backtest: inventory is the only path-dependent piece, and only changes on a fill)."""
    pos = market.index.get_indexer(trades['time'], method='ffill')
    mkt = market.iloc[pos]

    if mode == 'primary':
        ob_pos = order_book.index.get_indexer(trades['time'], method='ffill')
        ob_components = np.stack(order_book.iloc[ob_pos].to_numpy()).astype(np.float32)
    else:
        ob_components = mkt[['recent_vol', 'recent_intensity', 'recent_return']].to_numpy(
            dtype=np.float32)

    one_hot = one_hot_calendar_features(mkt[['hour', 'dow']].astype(int))
    tail_rest = np.concatenate([
        mkt[['time_in_episode_s']].to_numpy(dtype=np.float32),
        one_hot.astype(np.float32),
        mkt[['recent_vol', 'vol_regime']].to_numpy(dtype=np.float32),
    ], axis=1)
    return ob_components, tail_rest


CHUNK_SIZE = 2000  # trades per speculative batch -- see run_policy_backtest's docstring


def run_policy_backtest(policy, date: str, coin: str, mode: str, encoder=None,
                         size_mean=None, size_std=None, size_max=None, device: str = 'cpu',
                         max_trades: int = None) -> dict:
    """Runs one trained policy against one real historical day, event-driven on real trades.
    mode: 'primary' or 'secondary', matching how `policy` was trained.
    Returns the same metric shape as the AS benchmark scripts (final_equity, n_fills,
    final_inventory), for direct comparison.

    Batched, not one .predict() call per trade -- exactly equivalent to the fully sequential
    version, not an approximation. Everything in the observation except `inventory` is
    market-data-derived and precomputed once, vectorized, for the whole day
    (_precompute_observation_components). `inventory` only changes on a fill, and fills are rare
    (~0.05% of trades in a healthy run), so each CHUNK_SIZE-trade chunk is speculatively
    batch-predicted assuming inventory stays at its value from the start of the chunk; walking
    the chunk sequentially afterward is then cheap pure-Python/numpy (no more NN calls) to detect
    fills and update cash/inventory. The moment a fill actually changes inventory partway through
    a chunk, the assumption behind the REMAINING precomputed predictions in that chunk is now
    stale, so they are discarded and a fresh chunk starts from the very next trade with the
    corrected inventory -- every prediction actually used was computed with the inventory value
    genuinely in effect at that trade, identical to calling .predict() one trade at a time, just
    without paying per-call overhead for the (common) long stretches between fills. Originally
    ~500K trades/day each triggering their own .predict() call, measured taking hours; this
    reduces the call count to roughly (n_trades / CHUNK_SIZE) in the common no-fill-clustering
    case, down to one call per fill in the worst case (fills every trade) -- never worse than the
    original.

    max_trades: process only the first N trades, for a quick sanity-check run instead of a full
    day (pilot purposes)."""
    market = _load_market_features(date, coin)
    market = market.set_index('tick_time')

    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    trades = pd.concat(frames, ignore_index=True)
    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    trades = trades[(trades['time'] >= day_start) & (trades['time'] < day_end)]
    trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)
    if max_trades is not None:
        trades = trades.iloc[:max_trades]

    # Trades before the first available market timestamp have no state to build an observation
    # from -- skipped, matching the original sequential version's `if pd.isna(idx): continue`.
    valid = market.index.get_indexer(trades['time'], method='ffill') >= 0
    trades = trades[valid].reset_index(drop=True)

    order_book = None
    if mode == 'primary':
        from src.agents.encoder_bridge import per_second_embeddings, broadcast_to_rl_ticks
        second_emb = per_second_embeddings(encoder, date, coin, size_mean, size_std,
                                            size_max=size_max, device=device)
        embeddings = broadcast_to_rl_ticks(second_emb, pd.DatetimeIndex(market.index))
        order_book = pd.Series(list(embeddings), index=market.index)

    ob_components, tail_rest = _precompute_observation_components(trades, market, mode, order_book)
    prices = trades['px'].to_numpy()
    n = len(trades)

    q, cash, mid = 0.0, 0.0, prices[0]
    lot_size = LOT_SIZE[coin]
    n_buy = n_sell = 0

    # Training inventory (and time_in_episode_s) reset at every hour boundary
    # (episode_construction_full.py groups by hour), so the simulated position does too: at each
    # boundary the open position is closed at the last price (mark-to-market into cash) and q
    # returns to zero. Chunks never straddle a boundary, since their predictions assume one q.
    hour_id = ((trades['time'] - day_start) // pd.Timedelta(hours=1)).to_numpy()
    fee = FEE_BPS / 10000.0

    i = 0
    cur_hour = hour_id[0] if n else 0
    while i < n:
        if hour_id[i] != cur_hour:
            cash += q * mid
            q = 0.0
            cur_hour = hour_id[i]
        hour_end = int(np.searchsorted(hour_id, cur_hour, side='right'))
        end = min(i + CHUNK_SIZE, n, hour_end)
        chunk_obs = np.concatenate([
            ob_components[i:end],
            np.full((end - i, 1), q, dtype=np.float32),
            tail_rest[i:end],
        ], axis=1)
        assert_scaled_inputs_sane(policy, chunk_obs)
        actions = policy.predict(chunk_obs)

        for j in range(i, end):
            action = actions[j - i]
            # Policy output is (reservation_offset, half_spread), both in basis points of mid
            # (see episode_construction_full.py). bid = reservation - half_spread <=
            # reservation + half_spread = ask is an algebraic identity given half_spread >= 0,
            # enforced structurally via the actor's action scaler (fit to a minimum of 0 on
            # clean, non-negative training labels). half_spread is floored here only as a
            # defensive guard against floating-point noise at the scaler's exact boundary. A
            # genuine NaN (see _load_market_features's docstring) is replaced with 0.0.
            resv_raw, hs_raw = float(action[0]), float(action[1])
            reservation_offset_bps = 0.0 if np.isnan(resv_raw) else resv_raw
            half_spread_bps = 0.0 if np.isnan(hs_raw) else max(0.0, hs_raw)
            reservation_offset, half_spread = (reservation_offset_bps / 10000 * mid,
                                                half_spread_bps / 10000 * mid)
            bid, ask = mid + reservation_offset - half_spread, mid + reservation_offset + half_spread
            px = prices[j]

            if px <= bid:
                q += lot_size; cash -= bid * lot_size * (1 + fee); n_buy += 1
                mid = px
                i = j + 1
                break  # inventory changed -- the rest of this chunk's predictions assumed the
                       # old q and are now stale; discard them, start a fresh chunk from here
            elif px >= ask:
                q -= lot_size; cash += ask * lot_size * (1 - fee); n_sell += 1
                mid = px
                i = j + 1
                break
            mid = px
        else:
            i = end  # no fill anywhere in this chunk -- every precomputed prediction was valid

    return dict(final_equity=cash + q * mid, n_fills=n_buy + n_sell, final_inventory=q)
