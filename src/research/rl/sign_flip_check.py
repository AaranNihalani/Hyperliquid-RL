"""
Sign-flip diagnostic for a trained CQL/Cal-QL checkpoint: does the actor's predicted
reservation_offset actually flip sign (skew to reduce inventory) as real inventory goes from very
negative (short) to very positive (long), the same test this project has used throughout the [I]
investigation (git history: the conservative_weight calibration sweeps) but not previously
formalized into a committed script.

Bins by each episode's OWN inventory percentile rank (matching
spoofer_profitability_check.py's proven methodology), not a global percentile split: inventory is
bimodal (flat most of the time, large once a position opens), so a naive global percentile split
mostly captures noise around zero rather than the real short/long tails -- confirmed directly
by comparing the two approaches on this exact checkpoint before adopting this one.

Usage:
    python3 src/research/rl/sign_flip_check.py --agent secondary --checkpoint <path/to/policy.d3> \\
        --candidate-filter top_profit_long_lifetime
    python3 src/research/rl/sign_flip_check.py --agent primary --checkpoint <path/to/policy.d3>
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import pandas as pd
import d3rlpy

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

from src.agents.rl_dataset import MANIFEST
from src.agents.cql_trainer import assert_scaled_inputs_sane
from src.agents.state_builder import build_secondary_observations, build_primary_observations

N_BINS = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--agent', choices=['primary', 'secondary'], required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--fold', type=int, default=5)
    p.add_argument('--max-files', type=int, default=40)
    p.add_argument('--candidate-filter', choices=['none', 'top_profit_long_lifetime'], default='none')
    p.add_argument('--encoder-checkpoint', default=str(
        REPO / 'experiments' / '20260919_103324_lob_encoder_pretrain_paper_zscore_p999norm'
        / 'encoder_best.pt'))
    args = p.parse_args()

    candidate_keys = None
    if args.candidate_filter == 'top_profit_long_lifetime':
        labels = pd.read_csv(REPO / 'data' / 'processed' / 'market_maker_candidate_labels.csv')
        curated = labels[(labels['profit_tercile'] == 'top') & (labels['lifetime_tercile'] == 'long')]
        candidate_keys = set(zip(curated['address'], curated['coin']))
        log(f"candidate filter: {len(candidate_keys)} candidates")

    encoder, get_size_scaler = None, None
    if args.agent == 'primary':
        from src.agents.encoder_bridge import load_encoder, get_size_scaler as gss
        encoder = load_encoder(args.encoder_checkpoint, device='cpu')
        get_size_scaler = gss
        log(f"encoder loaded from {args.encoder_checkpoint}")

    cql = d3rlpy.load_learnable(args.checkpoint)
    log(f"checkpoint loaded from {args.checkpoint}")

    manifest = pd.read_parquet(MANIFEST)
    rows = manifest[(manifest['fold_id'] == args.fold) & (manifest['split'] == 'train')]
    # shuffle so the first max_files span coins/days/hours (manifest order is coin-by-day-by-hour,
    # so taking the head would sample only the first day's BTC/ETH)
    rows = rows.sample(frac=1.0, random_state=42)

    resv_sum = np.zeros(N_BINS)
    resv_n = np.zeros(N_BINS, dtype=np.int64)
    hs_sum = np.zeros(N_BINS)
    size_scaler_cache = {}

    n_files, n_episodes = 0, 0
    rng = np.random.default_rng(42)
    for _, row in rows.iterrows():
        coin = row['coin']
        if args.agent == 'primary' and coin not in size_scaler_cache:
            size_scaler_cache[coin] = get_size_scaler(coin)

        df = pd.read_parquet(row['file_path'])
        if candidate_keys is not None:
            keep_addrs = {addr for addr, c in candidate_keys if c == coin}
            df = df[df['address'].isin(keep_addrs)]
            if df.empty:
                continue
        df = df.dropna(subset=['reservation_offset', 'half_spread', 'recent_vol']).reset_index(drop=True)
        if len(df) == 0:
            continue

        episode_ids = df['episode_id'].unique()
        keep_ids = rng.choice(episode_ids, size=min(8, len(episode_ids)), replace=False)

        for eid in keep_ids:
            ep = df[df['episode_id'] == eid].sort_values('tick_time').reset_index(drop=True)
            if len(ep) < 10:
                continue
            inv = ep['inventory'].to_numpy()
            n_ep = len(inv)
            if np.ptp(inv) == 0:
                continue  # constant inventory has no inventory variation to condition on; a stable
                          # argsort would rank its ties by time and smear time-of-hour effects across bins
            # average ranks: tied inventory values share one rank instead of being ordered by time
            ranks = (rankdata(inv, method='average') - 1) / max(n_ep - 1, 1) * 100.0
            bins = np.clip((ranks / (100.0 / N_BINS)).astype(int), 0, N_BINS - 1)

            if args.agent == 'secondary':
                obs = build_secondary_observations(ep)
            else:
                size_mean, size_std, size_max = size_scaler_cache[coin]
                obs = build_primary_observations(ep, encoder, size_mean, size_std, size_max=size_max,
                                                  date=row['date'], coin=coin, device='cpu')
            assert_scaled_inputs_sane(cql, obs)
            actions = cql.predict(obs)
            for b in range(N_BINS):
                mask = bins == b
                cnt = mask.sum()
                if cnt == 0:
                    continue
                resv_sum[b] += actions[mask, 0].sum()
                hs_sum[b] += actions[mask, 1].sum()
                resv_n[b] += cnt
            n_episodes += 1

        n_files += 1
        if n_files % 10 == 0:
            log(f"  {n_files} files, {n_episodes} episodes so far")
        if n_files >= args.max_files:
            break

    log(f"{n_files} files, {n_episodes} episodes, {resv_n.sum()} ticks total")
    log(f"{'decile':>7} {'n':>10} {'mean_pred_resv_offset(bps)':>28} {'mean_pred_half_spread':>22}")
    for b in range(N_BINS):
        if resv_n[b] == 0:
            continue
        log(f"{b:>7} {resv_n[b]:>10} {resv_sum[b]/resv_n[b]:>28.4f} {hs_sum[b]/resv_n[b]:>22.4f}")


if __name__ == '__main__':
    main()
