"""
Empirical justification for the activity-floor thresholds (MIN_ORDERS, MIN_ACTIVE_DAYS) in
mm_scoring.py, by the same standard already applied to the composite weights: show the final
candidate set is stable across a reasonable range of floor values, rather than asserting a round
number is fine. If tightening or loosening the floor barely changes who ends up in the top-3%,
the exact choice is not load-bearing and 50/3 are defensible, conservative picks within a stable
region -- not arbitrary values that happen to produce the reported numbers.

Reruns the scoring pipeline's percentile-rank -> mm_score -> top-3% logic for each floor value,
reusing the already-computed feature table and daily book-presence data (no raw re-parsing).

Run from repo root.
"""

import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO / 'data' / 'processed'

import numpy as np
import pandas as pd

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

WEIGHTS = {
    'maker_ratio': 0.25, 'two_sided_coverage': 0.25, 'alo_frac': 0.15, 'quote_uptime': 0.15,
    'active_days': 0.10, 'inv_inventory': 0.07, 'inv_lifetime': 0.03,
}
CANDIDATE_PERCENTILE = 0.97

log("Loading feature table and daily book-presence data...")
f = pd.read_parquet(OUT_DIR / 'market_maker_features.parquet')
book = pd.read_parquet(OUT_DIR / 'mm_daily_book.parquet')
book_agg = book.groupby(['address', 'coin']).agg(both_ns=('both_ns', 'sum'), any_ns=('any_ns', 'sum'))
book_agg['two_sided_coverage'] = (book_agg['both_ns'] / book_agg['any_ns']).replace([np.inf, -np.inf], np.nan)
f = f.drop(columns=['two_sided_coverage']).set_index(['address', 'coin']) \
     .join(book_agg[['two_sided_coverage']], how='left').reset_index()


def build_candidate_set(min_orders, min_active_days):
    active = f[(f['order_count'] >= min_orders) & (f['active_days'] >= min_active_days)].copy()
    active = active[active['quote_uptime'].fillna(0) > 0]
    scored = active.dropna(subset=['maker_ratio']).copy()
    scored['two_sided_coverage'] = scored['two_sided_coverage'].fillna(0.0)

    def pct_rank(s):
        return s.rank(pct=True)

    scored['pr_maker_ratio']        = pct_rank(scored['maker_ratio'])
    scored['pr_two_sided_coverage'] = pct_rank(scored['two_sided_coverage'])
    scored['pr_alo_frac']           = pct_rank(scored['alo_frac'])
    scored['pr_quote_uptime']       = pct_rank(scored['quote_uptime'])
    scored['pr_active_days']        = pct_rank(scored['active_days'])
    scored['pr_inv_inventory']      = 1 - pct_rank(scored['inventory_turnover_ratio'])
    scored['pr_inv_lifetime']       = 1 - pct_rank(scored['median_lifetime_ms'])

    mm_score = (
        WEIGHTS['maker_ratio']        * scored['pr_maker_ratio'] +
        WEIGHTS['two_sided_coverage'] * scored['pr_two_sided_coverage'] +
        WEIGHTS['alo_frac']           * scored['pr_alo_frac'] +
        WEIGHTS['quote_uptime']       * scored['pr_quote_uptime'] +
        WEIGHTS['active_days']        * scored['pr_active_days'] +
        WEIGHTS['inv_inventory']      * scored['pr_inv_inventory'] +
        WEIGHTS['inv_lifetime']       * scored['pr_inv_lifetime']
    )
    thr = mm_score.quantile(CANDIDATE_PERCENTILE)
    cand_addrs = set(zip(scored.loc[mm_score >= thr, 'address'], scored.loc[mm_score >= thr, 'coin']))
    return cand_addrs, len(scored)


baseline_set, baseline_n = build_candidate_set(50, 3)
log(f"Baseline (order_count>=50, active_days>=3): scored universe={baseline_n:,}, candidates={len(baseline_set)}")
log("")

log("=" * 70)
log("MIN_ORDERS SENSITIVITY (active_days fixed at 3)")
log("=" * 70)
for mo in [20, 30, 50, 75, 100, 150]:
    cand_set, n = build_candidate_set(mo, 3)
    overlap = len(cand_set & baseline_set) / len(baseline_set)
    jaccard = len(cand_set & baseline_set) / len(cand_set | baseline_set)
    log(f"  min_orders={mo:>4}: scored universe={n:>7,}, candidates={len(cand_set):>4}, "
        f"overlap w/ baseline={overlap:.1%}, Jaccard={jaccard:.3f}")

log("")
log("=" * 70)
log("MIN_ACTIVE_DAYS SENSITIVITY (order_count fixed at 50)")
log("=" * 70)
for md in [1, 2, 3, 5, 7, 10]:
    cand_set, n = build_candidate_set(50, md)
    overlap = len(cand_set & baseline_set) / len(baseline_set)
    jaccard = len(cand_set & baseline_set) / len(cand_set | baseline_set)
    log(f"  min_active_days={md:>3}: scored universe={n:>7,}, candidates={len(cand_set):>4}, "
        f"overlap w/ baseline={overlap:.1%}, Jaccard={jaccard:.3f}")
