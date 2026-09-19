"""
Critic state/action-sensitivity diagnostic, using d3rlpy's own public, documented predict_value()
API exclusively -- a first attempt at this using the internal q_func_forwarder directly produced
nonsensical Q values (millions in magnitude, non-monotonic), traced to a scaling mismatch between
raw actions and what the internal API expects; predict_value() handles the action/observation
scaling correctly and is the only path trusted here.

Reports two things, matching this project's own established conservative_weight calibration
methodology (git history: the 2026-09-11 sweep), but checked directly rather than inferred from
loss magnitude alone:
  1. Q(s, a) as a function of a (real reservation_offset, bps) at several fixed real states --
     is the critic action-sensitive at all?
  2. Q(s, actor's own action) as a function of s across many diverse real states -- is the critic
     state-sensitive at all?

A critic that has been over-conservatized flattens on BOTH axes simultaneously (the documented
2026-09-XX conservative_weight=5.0 failure, and the conservative_weight=0.1 flattening found on
this project's current pipeline state on 2026-09-18).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import d3rlpy

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

from src.agents.rl_dataset import MANIFEST
from src.agents.cql_trainer import assert_scaled_inputs_sane
from src.agents.state_builder import build_secondary_observations


def log(msg):
    print(msg, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--fold', type=int, default=5)
    p.add_argument('--candidate-filter', choices=['none', 'top_profit_long_lifetime'], default='none')
    p.add_argument('--n-states', type=int, default=5, help='states to sweep actions at')
    p.add_argument('--n-state-sensitivity-samples', type=int, default=2000)
    args = p.parse_args()

    candidate_keys = None
    if args.candidate_filter == 'top_profit_long_lifetime':
        labels = pd.read_csv(REPO / 'data' / 'processed' / 'market_maker_candidate_labels.csv')
        curated = labels[(labels['profit_tercile'] == 'top') & (labels['lifetime_tercile'] == 'long')]
        candidate_keys = set(zip(curated['address'], curated['coin']))

    manifest = pd.read_parquet(MANIFEST)
    rows = manifest[(manifest['fold_id'] == args.fold) & (manifest['split'] == 'train')]
    # uniform random files across coin/day/hour (manifest order is coin-by-day-by-hour, so .head()
    # would cover only one day's BTC hours)
    rows = rows.sample(n=min(15, len(rows)), random_state=0)
    obs_list = []
    for _, row in rows.iterrows():
        coin = row['coin']
        df = pd.read_parquet(row['file_path'])
        if candidate_keys is not None:
            keep = {a for a, c in candidate_keys if c == coin}
            df = df[df['address'].isin(keep)]
        df = df.dropna(subset=['reservation_offset', 'half_spread', 'recent_vol']).reset_index(drop=True)
        if df.empty:
            continue
        obs_list.append(build_secondary_observations(df))
    obs = np.concatenate(obs_list, axis=0)
    log(f"pooled real obs: {obs.shape}")

    cql = d3rlpy.load_learnable(args.checkpoint)
    log(f"checkpoint: {args.checkpoint}")

    rng = np.random.default_rng(0)
    state_idx = rng.choice(len(obs), size=args.n_states, replace=False)

    log(f"\n=== Q(s, a) vs reservation_offset (bps), half_spread fixed at 50bps, {args.n_states} real states ===")
    sweep = [-200, -100, -50, 0, 50, 100, 200]  # inside the data's support (winsorised training range is far narrower than +-500 bps)
    for si in state_idx:
        s = obs[si:si + 1].repeat(len(sweep), axis=0)
        actions = np.array([[a, 50.0] for a in sweep], dtype=np.float32)
        q = cql.predict_value(s, actions)
        log(f"  state {si}: " + "  ".join(f"a={a:+.0f}:Q={qi:.4f}" for a, qi in zip(sweep, q)))
        cv = abs(q.std() / q.mean()) if q.mean() != 0 else float('nan')
        log(f"    range={q.max()-q.min():.6f}  cv={cv:.6f}  -> {'FLAT (action-insensitive)' if cv < 1e-3 else 'action-sensitive'}")

    log(f"\n=== Q(s, actor's own action) across {args.n_state_sensitivity_samples} diverse real states ===")
    idx2 = rng.choice(len(obs), size=args.n_state_sensitivity_samples, replace=False)
    obs2 = obs[idx2]
    assert_scaled_inputs_sane(cql, obs2)
    actions2 = cql.predict(obs2)
    q2 = cql.predict_value(obs2, actions2)
    # median/IQR, not mean/std: a handful of extreme real states (bimodal inventory, rare
    # volatility/intensity spikes) can produce pathological Q outliers that swamp a mean-based
    # statistic without reflecting the network's behavior on the typical state distribution.
    med = np.median(q2)
    p10, p90 = np.percentile(q2, [10, 90])
    n_extreme = int((np.abs(q2 - med) > 100 * (p90 - p10 + 1e-9)).sum())
    log(f"  median={med:.6f}  p10={p10:.6f}  p90={p90:.6f}  (p90-p10)={p90-p10:.6f}  "
        f"n_extreme_outliers(>100x IQR from median)={n_extreme}/{len(q2)}")


if __name__ == '__main__':
    main()
