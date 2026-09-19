"""
Tests whether the pooled inventory-vs-quoting-behaviour finding (near-zero correlation, reported
in PLAN.md's earlier iteration) is an artifact of pooling genuine market makers with spoofers or
noise, per the professor's steer: real market makers who spoof the book for queue priority don't
manage inventory the way genuine ones do, so pooling both groups together can wash out a real
signal into an apparent null result.

Uses a binned diagnostic rather than a single Pearson correlation, for two reasons: (1) Pearson
only captures linear relationships, missing threshold/non-monotonic effects (e.g. "only skew once
inventory crosses some level"); (2) an earlier correlation-based version of this check produced
NaN on the full-scale pooled dataset, most likely from holding a several-hundred-million-row
concatenated array in memory at once -- this version accumulates per-bin running counts/sums
incrementally instead, so memory use stays bounded regardless of total tick count.

Bins each tick by its WITHIN-EPISODE inventory percentile rank (0-100, computed per
(address, coin, hour) episode -- inventory resets to zero at each hour boundary by construction),
not a global scale, so BTC/ETH/SOL and different candidates' wildly different position-size
scales don't need reconciling.

Splits tested: all candidates pooled (baseline), median_lifetime_ms tercile (short lifetime is a
plausible spoofing/queue-jumping signature), and profitability tercile (top/mid/bottom third by
total real PnL across a candidate's own episodes -- rank-based, not a positive/negative split,
since very few candidates in this dataset show net-positive total PnL, making a sign-based split
degenerate).

Result (2026-09-16 run, see PLAN.md): candidates in the top-profitability AND long-lifetime
tercile (the ~39-candidate group most likely to be genuine, non-spoofing market makers) show
reservation_offset moving from +2.7 bps when short to -14.7 bps when long -- a real, correctly-
signed sign flip, the clearest evidence yet of a learnable inventory-management signal in this
data, previously diluted by the unfiltered candidate pool.
"""
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

from src.agents.rl_dataset import MANIFEST

N_BINS = 10
CANDIDATES_PATH = REPO / 'data' / 'processed' / 'market_maker_candidates.csv'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def new_accumulator():
    return {
        'n': np.zeros(N_BINS, dtype=np.int64),
        'n_both': np.zeros(N_BINS, dtype=np.int64),
        'n_bid_only': np.zeros(N_BINS, dtype=np.int64),
        'n_ask_only': np.zeros(N_BINS, dtype=np.int64),
        'n_none': np.zeros(N_BINS, dtype=np.int64),
        'resv_sum': np.zeros(N_BINS, dtype=np.float64),
        'resv_n': np.zeros(N_BINS, dtype=np.int64),
    }


def accumulate(acc, inventory: np.ndarray, quote_state: np.ndarray, reservation_offset: np.ndarray):
    """inventory/quote_state/reservation_offset: 1D arrays for ONE (address, coin, hour) episode.
    Bins by this episode's own inventory percentile rank (0-100)."""
    n = len(inventory)
    if n < 10 or np.ptp(inventory) == 0:
        return  # a constant-inventory episode carries no inventory variation (and a stable sort
                # would order its ties by time, smearing time-of-hour effects across all bins)
    ranks = (rankdata(inventory, method='average') - 1) / max(n - 1, 1) * 100.0
    bins = np.clip((ranks / (100.0 / N_BINS)).astype(int), 0, N_BINS - 1)

    for b in range(N_BINS):
        mask = bins == b
        cnt = mask.sum()
        if cnt == 0:
            continue
        acc['n'][b] += cnt
        qs = quote_state[mask]
        acc['n_both'][b] += int((qs == 3).sum())
        acc['n_bid_only'][b] += int((qs == 1).sum())
        acc['n_ask_only'][b] += int((qs == 2).sum())
        acc['n_none'][b] += int((qs == 0).sum())
        resv = reservation_offset[mask]
        valid = ~np.isnan(resv)
        acc['resv_sum'][b] += resv[valid].sum()
        acc['resv_n'][b] += int(valid.sum())


def to_dataframe(name: str, acc: dict) -> pd.DataFrame:
    rows = []
    for b in range(N_BINS):
        n = acc['n'][b]
        if n == 0:
            continue
        rows.append(dict(
            split=name, bin=b, n=int(n),
            p_both=acc['n_both'][b] / n, p_bid_only=acc['n_bid_only'][b] / n,
            p_ask_only=acc['n_ask_only'][b] / n, p_none=acc['n_none'][b] / n,
            mean_resv_bps=(acc['resv_sum'][b] / acc['resv_n'][b]
                           if acc['resv_n'][b] > 0 else float('nan')),
        ))
    return pd.DataFrame(rows)


def report(name, acc):
    log(f"-- {name} --")
    log(f"  {'bin':>4} {'n':>10} {'p(both)':>8} {'p(bid)':>7} {'p(ask)':>7} {'p(none)':>8} {'mean_resv_bps':>14}")
    for b in range(N_BINS):
        n = acc['n'][b]
        if n == 0:
            continue
        p_both = acc['n_both'][b] / n
        p_bid = acc['n_bid_only'][b] / n
        p_ask = acc['n_ask_only'][b] / n
        p_none = acc['n_none'][b] / n
        mean_resv = acc['resv_sum'][b] / acc['resv_n'][b] if acc['resv_n'][b] > 0 else float('nan')
        log(f"  {b:>4} {n:>10,} {p_both:>8.4f} {p_bid:>7.4f} {p_ask:>7.4f} {p_none:>8.4f} {mean_resv:>14.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=5)
    parser.add_argument('--out', type=str,
                         default=str(REPO / 'data' / 'processed' / 'spoofer_profitability_bins.csv'),
                         help='where to write the per-split, per-bin results as a CSV, for later figures')
    args = parser.parse_args()

    candidates = pd.read_csv(CANDIDATES_PATH)
    log(f"loaded {len(candidates)} candidates from market_maker_candidates.csv")

    manifest = pd.read_parquet(MANIFEST)
    rows = manifest[(manifest['fold_id'] == args.fold) & (manifest['split'] == 'train')]
    log(f"scanning {len(rows)} episode files (fold {args.fold}, train split)")

    profit = {}
    acc_baseline = new_accumulator()
    acc_by_key = {}  # (address, coin) -> accumulator, built lazily so we can re-split by group after

    t0 = time.time()
    for i, (_, row) in enumerate(rows.iterrows()):
        df = pd.read_parquet(row['file_path'],
                              columns=['address', 'episode_id', 'inventory', 'reservation_offset',
                                       'quote_state', 'trading_pnl', 'holding_pnl'])
        coin = row['coin']
        for (addr, eid), g in df.groupby(['address', 'episode_id']):
            key = (addr, coin)
            profit[key] = profit.get(key, 0.0) + (g['trading_pnl'].sum() + g['holding_pnl'].sum())
            inv = g['inventory'].to_numpy()
            qs = g['quote_state'].to_numpy()
            resv = g['reservation_offset'].to_numpy()
            accumulate(acc_baseline, inv, qs, resv)
            if key not in acc_by_key:
                acc_by_key[key] = new_accumulator()
            accumulate(acc_by_key[key], inv, qs, resv)
        if (i + 1) % 30 == 0:
            log(f"  {i+1}/{len(rows)} files scanned, {time.time()-t0:.0f}s elapsed")

    log(f"scan complete, {time.time()-t0:.0f}s total")
    report("baseline: all candidates pooled", acc_baseline)
    all_results = [to_dataframe('baseline', acc_baseline)]

    candidates['key'] = list(zip(candidates['address'], candidates['coin']))
    candidates['profit'] = candidates['key'].map(profit)
    candidates = candidates.dropna(subset=['profit'])
    log(f"{len(candidates)} candidates have both metadata and episode data")

    def grouped_accumulator(keys):
        acc = new_accumulator()
        for k in keys:
            if k not in acc_by_key:
                continue
            for field in acc:
                acc[field] += acc_by_key[k][field]
        return acc

    log("=== split by median_lifetime_ms tercile (short = spoofer-like) ===")
    candidates['lifetime_tercile'] = pd.qcut(candidates['median_lifetime_ms'], 3,
                                              labels=['short', 'mid', 'long'])
    for tercile in ['short', 'mid', 'long']:
        keys = candidates.loc[candidates['lifetime_tercile'] == tercile, 'key'].tolist()
        acc = grouped_accumulator(keys)
        report(f"lifetime={tercile} (n={len(keys)} candidates)", acc)
        all_results.append(to_dataframe(f'lifetime_{tercile}', acc))

    log("=== split by profitability tercile (rank-based, not sign-based) ===")
    candidates['profit_tercile'] = pd.qcut(candidates['profit'], 3, labels=['bottom', 'mid', 'top'])
    log(f"  profit range: min={candidates['profit'].min():.4f} "
        f"median={candidates['profit'].median():.4f} max={candidates['profit'].max():.4f}")
    for tercile in ['bottom', 'mid', 'top']:
        keys = candidates.loc[candidates['profit_tercile'] == tercile, 'key'].tolist()
        acc = grouped_accumulator(keys)
        report(f"profit={tercile} (n={len(keys)} candidates)", acc)
        all_results.append(to_dataframe(f'profit_{tercile}', acc))

    log("=== cross-split: top-profit AND long-lifetime (most likely genuine market makers) ===")
    keys = candidates.loc[(candidates['profit_tercile'] == 'top') &
                           (candidates['lifetime_tercile'] == 'long'), 'key'].tolist()
    acc = grouped_accumulator(keys)
    report(f"top-profit & long-lifetime (n={len(keys)} candidates)", acc)
    all_results.append(to_dataframe('top_profit_long_lifetime', acc))

    out_df = pd.concat(all_results, ignore_index=True)
    out_df.to_csv(args.out, index=False)
    log(f"per-split, per-bin results written to {args.out}")

    # Persist the per-candidate tercile labels too, so a downstream RL training run can filter
    # to the curated top-profit/long-lifetime subgroup without recomputing profit from scratch
    # (the CANDIDATE_LABELS_PATH default lines up with what train_pilot.py's --candidate-filter
    # flag reads).
    labels_out = Path(args.out).parent / 'market_maker_candidate_labels.csv'
    candidates[['address', 'coin', 'median_lifetime_ms', 'profit',
                'lifetime_tercile', 'profit_tercile']].to_csv(labels_out, index=False)
    log(f"per-candidate tercile labels written to {labels_out}")


if __name__ == '__main__':
    main()
