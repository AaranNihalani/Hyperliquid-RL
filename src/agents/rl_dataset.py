"""
Builds a d3rlpy MDPDataset from one rolling-fold's episode data (data/processed/
rolling_fold_manifest.parquet + data/processed/episodes/*.parquet).

Each episode file (one (address, coin, date, hour) unit) has exactly 51,428 rows (one hour at
70ms ticks) -- confirmed uniform across the corpus. A fold's full train split is ~11,320
episodes, ~580M transition rows: too large to load densely (~200GB+ of observations alone), so
this subsamples at the EPISODE level (never splits a single episode's ticks across the
sample/no-sample boundary, since ticks within an episode are sequential transitions and episode
boundaries are exactly where `terminal=True` belongs -- see below).

terminal=True at the last tick of every episode, not per calendar day: `inventory` is computed
via `.groupby(hour_block).cumsum()` in episode_construction_full.py, i.e. it hard-resets to zero
at every hour boundary by construction. That is a genuine environment reset, not a wall-clock
timeout on an otherwise-continuous process, so there is nothing correct for CQL to bootstrap
through across it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from d3rlpy.constants import ActionSpace
from d3rlpy.dataset import MDPDataset

from src.agents.state_builder import build_primary_observations, build_secondary_observations

REPO = Path(__file__).resolve().parent.parent.parent
MANIFEST = REPO / 'data' / 'processed' / 'rolling_fold_manifest.parquet'
_CONFIGURED_SPREAD_PENALTY = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))['env']['spread_penalty']


def _sample_episode_files(fold_id: int, split: str, max_episodes: int, seed: int) -> pd.DataFrame:
    """One row per (coin, date, hour) file for this fold/split, randomly capped at max_episodes.
    Each file is itself one episode per address, but files are the unit we load -- returns the
    manifest rows to load, not yet split by address."""
    manifest = pd.read_parquet(MANIFEST)
    rows = manifest[(manifest['fold_id'] == fold_id) & (manifest['split'] == split)]
    assert rows['file_exists'].all(), f"fold {fold_id} {split}: some manifest files don't exist"
    # Each file contributes ~59 (address) episodes on average (varies by coin/hour); since we
    # subsample by FILE (all addresses in a kept file are kept, none from a dropped file), a
    # files-level cap approximates an episode-level cap without needing a second, finer pass
    # that would require opening every file just to count episodes first.
    if len(rows) > max_episodes:
        rows = rows.sample(n=max_episodes, random_state=seed)
    return rows.reset_index(drop=True)


def build_mdp_dataset(fold_id: int, split: str, mode: str, max_files: int = 40, seed: int = 42,
                       encoder=None, get_size_scaler=None, device: str = 'cpu',
                       candidate_keys: set = None, max_candidates_per_file: int = 8,
                       spread_penalty_override: float = None) -> MDPDataset:
    """mode: 'primary' (needs encoder + get_size_scaler, a callable coin -> (mean, std, size_max),
    from src.agents.encoder_bridge.get_size_scaler) or 'secondary' (handcrafted features only).

    max_files caps how many (coin, date, hour) files get loaded -- NOT a literal transition-count
    cap, since files vary in candidate count; sized so max_files=40 keeps a pilot run in the
    low-single-digit-millions of transitions (40 files x ~59 candidates/file x 51,428 ticks would
    be far too large -- see the loop below, which further subsamples CANDIDATES within each file
    for exactly this reason).

    candidate_keys: optional set of (address, coin) tuples. When given, only episodes belonging
    to these candidates are kept (per-file random subsampling still applies on top, at
    max_candidates_per_file) -- used to restrict training to the curated top-profit/long-lifetime
    subgroup identified in src/research/market_makers/spoofer_profitability_check.py, rather than
    the full unfiltered candidate pool."""
    if mode not in ('primary', 'secondary'):
        raise ValueError(f"mode must be 'primary' or 'secondary', got {mode!r}")
    if mode == 'primary' and (encoder is None or get_size_scaler is None):
        raise ValueError("mode='primary' requires encoder and get_size_scaler")

    files = _sample_episode_files(fold_id, split, max_files, seed)
    rng = np.random.default_rng(seed)

    all_obs, all_act, all_rew, all_term = [], [], [], []
    size_scaler_cache = {}

    for _, row in files.iterrows():
        df = pd.read_parquet(row['file_path'])
        coin = row['coin']
        if candidate_keys is not None:
            keep_addrs = {addr for addr, c in candidate_keys if c == coin}
            df = df[df['address'].isin(keep_addrs)]
            if df.empty:
                continue
        episode_ids = df['episode_id'].unique()
        # Cap candidates per file too (a single busy hour can have 60+ addresses; keeping all of
        # them from every sampled file would still blow past a reasonable pilot-run budget) --
        # keep at most max_candidates_per_file per file, randomly, consistent with the same
        # subsampling philosophy.
        keep_ids = rng.choice(episode_ids, size=min(max_candidates_per_file, len(episode_ids)),
                               replace=False)

        for eid in keep_ids:
            ep = df[df['episode_id'] == eid].sort_values('tick_time').reset_index(drop=True)
            # reservation_offset/half_spread are NaN whenever the real candidate wasn't quoting
            # both sides at a tick (Report 00 found only ~76% average two-sided coverage) or their
            # own quote was genuinely inverted (own_ask < own_bid, an async-staleness artifact --
            # see episode_construction_full.py) -- there is no valid (reservation, half_spread>=0)
            # action to learn from on either kind of tick, so both are dropped. Only genuine,
            # valid two-sided-quoting ticks count as decision points; the last surviving tick of
            # each episode still gets terminal=True below. recent_vol (and the vol_regime tercile
            # derived from it) also has real NaN gaps on some hours, a narrow market-data capture
            # gap rather than an error introduced here; dropped for the same reason.
            ep = ep.dropna(subset=['reservation_offset', 'half_spread', 'recent_vol']).reset_index(drop=True)
            if len(ep) == 0:
                continue

            if mode == 'secondary':
                obs = build_secondary_observations(ep)
            else:
                coin = row['coin']
                if coin not in size_scaler_cache:
                    size_scaler_cache[coin] = get_size_scaler(coin)
                size_mean, size_std, size_max = size_scaler_cache[coin]
                obs = build_primary_observations(ep, encoder, size_mean, size_std, size_max=size_max,
                                                  date=row['date'], coin=coin, device=device)

            actions = ep[['reservation_offset', 'half_spread']].to_numpy(dtype=np.float32)
            rewards = ep['reward'].to_numpy(dtype=np.float32)
            if spread_penalty_override is not None:
                # spread_cost = -spread_penalty * (2*half_spread) is linear in spread_penalty
                # (episode_construction_full.py), so it can be rescaled post-hoc from the stored
                # per-tick component without rebuilding the episode corpus: reward_new =
                # reward_old - spread_cost_old + spread_cost_old * (new/old).
                old_spread_cost = ep['spread_cost'].to_numpy(dtype=np.float32)
                scale = spread_penalty_override / _CONFIGURED_SPREAD_PENALTY
                rewards = rewards - old_spread_cost + old_spread_cost * scale
            terminals = np.zeros(len(ep), dtype=np.float32)
            terminals[-1] = 1.0

            all_obs.append(obs)
            all_act.append(actions)
            all_rew.append(rewards)
            all_term.append(terminals)

    observations = np.concatenate(all_obs, axis=0)
    actions = np.concatenate(all_act, axis=0)
    rewards = np.concatenate(all_rew, axis=0)
    terminals = np.concatenate(all_term, axis=0)

    # action_space passed explicitly rather than left to d3rlpy's auto-detection: d3rlpy infers
    # a discrete action space when all actions happen to be integer-valued, which can misfire at
    # certain unit/price scales -- explicit is more robust regardless.
    return MDPDataset(observations=observations, actions=actions, rewards=rewards,
                       terminals=terminals, action_space=ActionSpace.CONTINUOUS, action_size=2)
