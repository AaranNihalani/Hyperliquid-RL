"""
Shared observation-vector assembly for the primary ([H]) and secondary ([I]) RL agents (Report 02
Section 4, State/Action/Reward Design). Both agents share the agent and calendar/regime feature
groups exactly; only the order-book representation differs (encoder embedding vs. handcrafted
features), so this module builds that shared part once and lets the order-book slot be swapped.

Concatenation order (not specified in Report 02 -- fixed here as one canonical choice, documented
rather than left implicit):
    [order_book_component] + [inventory, time_in_episode_s] + [one-hot hour (24)]
    + [recent_vol, vol_regime]

order_book_component is:
  - primary:   the 64-dim frozen LOB encoder embedding (src/agents/encoder_bridge.py), broadcast
               from its native 1s resolution onto the episode's 70ms ticks.
  - secondary: [recent_vol, recent_intensity, recent_return] (Report 02's exact handcrafted
               substitute list). Note this means recent_vol appears TWICE in the secondary
               agent's full vector -- once here, once in the calendar/regime group below -- this
               is what Report 02's text literally specifies ("keeping the same ... calendar/
               regime groups" while also substituting "recent volatility, recent order-flow
               intensity, recent mid-price return" for the encoder), not a bug introduced here.

Total dims: primary = 64 + 2 + 24 + 2 = 92. secondary = 3 + 2 + 24 + 2 = 31. (Day-of-week one-hot removed: Report 03 Sec 3.14.)
"""

import numpy as np
import pandas as pd

from src.agents.features import one_hot_calendar_features

PRIMARY_OBS_DIM = 92
SECONDARY_OBS_DIM = 31


def _shared_tail(df: pd.DataFrame) -> np.ndarray:
    """The [inventory, time_in_episode_s] + one-hot hour(24) + [recent_vol, vol_regime] block, common
    to both agents. Returns (len(df), 28) float32."""
    agent = df[['inventory', 'time_in_episode_s']].to_numpy(dtype=np.float32)
    calendar = one_hot_calendar_features(df)  # (n, 24)
    regime = df[['recent_vol', 'vol_regime']].to_numpy(dtype=np.float32)
    return np.concatenate([agent, calendar, regime], axis=1)


def build_secondary_observations(df: pd.DataFrame) -> np.ndarray:
    """Handcrafted-feature ([I]) observation vector. df must have the standard episode columns
    (recent_vol, recent_intensity, recent_return, inventory, time_in_episode_s, hour, dow,
    vol_regime) -- i.e. an episode parquet file loaded as-is, no extra computation needed.
    Returns (len(df), 31) float32."""
    handcrafted = df[['recent_vol', 'recent_intensity', 'recent_return']].to_numpy(dtype=np.float32)
    return np.concatenate([handcrafted, _shared_tail(df)], axis=1)


def build_primary_observations(df: pd.DataFrame, encoder, size_mean: float, size_std: float,
                                date: str, coin: str, size_max: float = None,
                                device: str = 'cpu') -> np.ndarray:
    """Encoder-embedding ([H]) observation vector. df must be one (address, coin, date, hour)
    episode's rows, sorted by tick_time (as episode parquet files already are). `date`/`coin`
    identify which 1-second LOB snapshot to compute embeddings from (encoder_bridge.py raises
    FileNotFoundError if none exists -- expected to always succeed, since all 19 RL
    clean-universe days have coverage). size_mean/size_std/size_max must come from the SAME
    get_size_scaler(coin) call, matching whichever NORM_SCHEME the loaded encoder checkpoint was
    trained under (see encoder_bridge.get_size_scaler's docstring).
    Returns (len(df), 92) float32."""
    from src.agents.encoder_bridge import per_second_embeddings, broadcast_to_rl_ticks
    second_embeddings = per_second_embeddings(encoder, date, coin, size_mean, size_std,
                                               size_max=size_max, device=device)
    rl_tick_times = pd.DatetimeIndex(df['tick_time'])
    embeddings = broadcast_to_rl_ticks(second_embeddings, rl_tick_times).astype(np.float32)
    return np.concatenate([embeddings, _shared_tail(df)], axis=1)
