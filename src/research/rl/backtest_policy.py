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
import pandas as pd

from src.data.read_data import read_trades
from src.agents.features import one_hot_calendar_features

TRADES = REPO / 'data' / 'trades'
EPISODES = REPO / 'data' / 'processed' / 'episodes'

LOT_SIZE = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}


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
    return pd.concat(frames, ignore_index=True).sort_values('tick_time').reset_index(drop=True)


def _build_observation(market_row: pd.Series, inventory: float, mode: str,
                        order_book_component: np.ndarray) -> np.ndarray:
    """Assembles one observation vector matching state_builder.py's concatenation order exactly:
    [order_book_component] + [inventory, time_in_episode_s] + one-hot(31) + [recent_vol, vol_regime].
    order_book_component is precomputed by the caller (64-dim encoder embedding for primary,
    [recent_vol, recent_intensity, recent_return] for secondary) since it doesn't depend on
    simulated inventory."""
    # market_row is a Series pulled via .loc[single_index] from a mixed-dtype frame, so it has
    # ONE unified dtype (float) -- wrapping it straight into a DataFrame silently coerces hour/dow
    # to float, breaking one_hot_calendar_features' integer indexing. Cast explicitly.
    calendar_row = pd.DataFrame({'hour': [int(market_row['hour'])], 'dow': [int(market_row['dow'])]})
    one_hot = one_hot_calendar_features(calendar_row)[0]
    tail = np.concatenate([
        [inventory, market_row['time_in_episode_s']],
        one_hot,
        [market_row['recent_vol'], market_row['vol_regime']],
    ]).astype(np.float32)
    return np.concatenate([order_book_component, tail]).astype(np.float32)


def run_policy_backtest(policy, date: str, coin: str, mode: str, encoder=None,
                         size_mean=None, size_std=None, device: str = 'cpu',
                         max_trades: int = None) -> dict:
    """Runs one trained policy against one real historical day, event-driven on real trades.
    mode: 'primary' or 'secondary', matching how `policy` was trained.
    Returns the same metric shape as the AS benchmark scripts (final_equity, n_fills,
    final_inventory), for direct comparison.

    max_trades: process only the first N trades. Unlike the AS benchmarks (a cheap closed-form
    formula per trade), each trade here triggers a full policy.predict() neural-net forward pass
    -- a real BTC day has ~500K trades, so a full run can take hours under load, not the seconds
    a formula-based backtest takes. Use max_trades to sanity-check the mechanics quickly (pilot
    purposes); the full, final evaluation should not cap this, and may need a batched-prediction
    optimization pass before it's practical to run across the full 11-fold sweep."""
    market = _load_market_features(date, coin)
    market = market.set_index('tick_time')

    if mode == 'primary':
        from src.agents.encoder_bridge import per_second_embeddings, broadcast_to_rl_ticks
        second_emb = per_second_embeddings(encoder, date, coin, size_mean, size_std, device=device)
        embeddings = broadcast_to_rl_ticks(second_emb, pd.DatetimeIndex(market.index))
        order_book = pd.Series(list(embeddings), index=market.index)
    else:
        order_book = None  # computed per-tick below from market row directly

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

    q, cash, mid = 0.0, 0.0, trades['px'].iloc[0]
    lot_size = LOT_SIZE[coin]
    n_buy = n_sell = 0

    for row in trades.itertuples(index=False):
        t, px = row.time, row.px
        idx = market.index.asof(t)
        if pd.isna(idx):
            continue
        market_row = market.loc[idx]

        if mode == 'primary':
            ob_component = order_book.asof(t)
        else:
            ob_component = market_row[['recent_vol', 'recent_intensity', 'recent_return']].to_numpy(
                dtype=np.float32)

        obs = _build_observation(market_row, q, mode, ob_component)
        action = policy.predict(obs[None, :])[0]
        bid_offset, ask_offset = max(0.0, float(action[0])), max(0.0, float(action[1]))
        bid, ask = mid - bid_offset, mid + ask_offset

        if px <= bid:
            q += lot_size; cash -= bid * lot_size; n_buy += 1
        elif px >= ask:
            q -= lot_size; cash += ask * lot_size; n_sell += 1
        mid = px

    return dict(final_equity=cash + q * mid, n_fills=n_buy + n_sell, final_inventory=q)
