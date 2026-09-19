"""
Q-divergence diagnosis (inference only, no training). For a fixed sample of real states and each
saved checkpoint of one run, reports (a) the fraction of states whose Q(s, actor action) is in a
diverged regime, (b) how that fraction evolves over training, and (c) whether diverged states are
those with features outside the observation scaler's fitted [min, max] range, plus per-feature
correlation with Q. Uses only d3rlpy's public predict()/predict_value().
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
from src.agents.state_builder import build_secondary_observations

FEATURES = ['recent_vol', 'recent_intensity', 'recent_return', 'inventory', 'time_in_episode_s'] + \
           [f'hour{i}' for i in range(24)] + [f'dow{i}' for i in range(7)] + ['recent_vol2', 'vol_regime']


def load_obs(fold, split, n_files, curated, per_file):
    keys = None
    if curated:
        lab = pd.read_csv(REPO / 'data/processed/market_maker_candidate_labels.csv')
        c = lab[(lab['profit_tercile'] == 'top') & (lab['lifetime_tercile'] == 'long')]
        keys = set(zip(c['address'], c['coin']))
    m = pd.read_parquet(MANIFEST)
    rows = m[(m['fold_id'] == fold) & (m['split'] == split)].sample(n=n_files, random_state=1)
    out, src = [], []
    rng = np.random.default_rng(0)
    for _, r in rows.iterrows():
        df = pd.read_parquet(r['file_path'])
        if keys is not None:
            df = df[df['address'].isin({a for a, c in keys if c == r['coin']})]
        df = df.dropna(subset=['reservation_offset', 'half_spread', 'recent_vol']).reset_index(drop=True)
        if df.empty:
            continue
        o = build_secondary_observations(df)
        idx = rng.choice(len(o), size=min(per_file, len(o)), replace=False)
        out.append(o[idx])
        src.append(np.full(len(idx), r['coin']))
    return np.concatenate(out), np.concatenate(src)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--fold', type=int, default=5)
    p.add_argument('--split', default='train')
    p.add_argument('--curated', action='store_true')
    p.add_argument('--n-files', type=int, default=12)
    p.add_argument('--per-file', type=int, default=2000)
    p.add_argument('--thresh', type=float, default=1e5)
    args = p.parse_args()

    obs, coins = load_obs(args.fold, args.split, args.n_files, args.curated, args.per_file)
    print(f"states: {obs.shape}, coins: {dict(zip(*np.unique(coins, return_counts=True)))}")
    ckpts = sorted(Path(args.run_dir).glob('model_*.d3'), key=lambda p: int(p.stem.split('_')[1]))
    final = Path(args.run_dir).parent.parent / 'experiments'
    for ck in ckpts:
        cql = d3rlpy.load_learnable(str(ck))
        a = cql.predict(obs)
        q = cql.predict_value(obs, a)
        frac = float((np.abs(q) > args.thresh).mean())
        print(f"{ck.stem}: median_Q={np.median(q):.4g} p10={np.percentile(q,10):.4g} "
              f"p90={np.percentile(q,90):.4g} frac_diverged(|Q|>{args.thresh:g})={frac:.3f} "
              f"action_mean={a.mean(0).round(1)} action_std={a.std(0).round(2)}")
        last = (cql, q, a)
    cql, q, a = last
    sc = cql.observation_scaler
    lo, hi = np.asarray(sc.minimum).ravel(), np.asarray(sc.maximum).ravel()
    out = ((obs < lo) | (obs > hi))
    print("\nscaler bounds vs sampled-state range (per non-one-hot feature):")
    names = ['recent_vol', 'recent_intensity', 'recent_return', 'inventory', 'time_in_episode_s']
    cols = [0, 1, 2, 3, 4, obs.shape[1] - 2, obs.shape[1] - 1]
    names += ['recent_vol(tail)', 'vol_regime']
    div = np.abs(q) > args.thresh
    for n, c in zip(names[:5] + names[5:], cols):
        print(f"  {n:18s} scaler=[{lo[c]:.4g},{hi[c]:.4g}] data=[{obs[:,c].min():.4g},{obs[:,c].max():.4g}] "
              f"frac_outside={out[:,c].mean():.4f} corr(feature,logQ)="
              f"{np.corrcoef(obs[:,c], np.log10(np.abs(q)+1))[0,1]:.3f} "
              f"mean_feat[div]={obs[div,c].mean() if div.any() else float('nan'):.4g} "
              f"mean_feat[ok]={obs[~div,c].mean() if (~div).any() else float('nan'):.4g}")
    any_out = out.any(1)
    print(f"\nany-feature-outside-scaler-range: {any_out.mean():.4f}; "
          f"diverged | outside = {div[any_out].mean() if any_out.any() else float('nan'):.3f}; "
          f"diverged | inside = {div[~any_out].mean():.3f}")
    for coin in np.unique(coins):
        print(f"  {coin}: frac_diverged={div[coins==coin].mean():.3f} median_Q={np.median(q[coins==coin]):.4g}")


if __name__ == '__main__':
    main()
