"""
Market maker composite scoring + clustering cross-check.
Consumes data/processed/market_maker_features.parquet (from market_makers_full.py),
applies the activity floor, computes a weighted composite "MM score" from percentile-ranked
heuristics, cross-checks against unsupervised clustering, and saves per-heuristic
distribution plots + a candidate table. Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent
OUT_DIR = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'notebooks' / 'figures' / 'market_makers'
FIG_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

plt.rcParams.update({
    'figure.facecolor':  'white',  'axes.facecolor':    'white',
    'axes.spines.top':   False,    'axes.spines.right': False,
    'axes.grid':         True,     'grid.color':        '#EBEBEB',
    'grid.linewidth':    0.5,      'font.family':       'sans-serif',
    'font.size':         10,       'axes.titlesize':    11,
    'axes.titleweight':  'bold',   'axes.labelsize':    10,
    'xtick.labelsize':   9,        'ytick.labelsize':   9,
    'legend.fontsize':   9,        'figure.dpi':        120,
    'savefig.dpi':       150,      'savefig.bbox':      'tight',
})

MIN_ORDERS      = 50
MIN_ACTIVE_DAYS = 3

# Composite score weights -- documented here so they can be cited directly in the report.
# maker_ratio and two_sided_coverage carry the most weight as the clearest, most literature-
# supported MM signatures; median_lifetime gets the least weight since the pilot showed its
# distribution isn't cleanly bimodal (least reliable heuristic on its own).
WEIGHTS = {
    'maker_ratio':          0.25,
    'two_sided_coverage':   0.25,
    'alo_frac':             0.15,
    'quote_uptime':         0.15,
    'active_days':          0.10,
    'inv_inventory':        0.07,   # 1 - percentile_rank(inventory_turnover_ratio)
    'inv_lifetime':         0.03,   # 1 - percentile_rank(median_lifetime_ms)
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log("Loading feature table...")
f = pd.read_parquet(OUT_DIR / 'market_maker_features.parquet')
log(f"  {len(f):,} address-coin rows")

# ── Activity floor + scoring universe ─────────────────────────────────
active = f[(f['order_count'] >= MIN_ORDERS) & (f['active_days'] >= MIN_ACTIVE_DAYS)].copy()
log(f"  {len(active):,} pass activity floor (order_count>={MIN_ORDERS}, active_days>={MIN_ACTIVE_DAYS})")

# Addresses with orders but zero fills all month can't have a maker_ratio -- excluded from the
# *scored* universe (kept in the raw feature table) since maker_ratio is a core heuristic and a
# month of zero fills means there's no trading behaviour to classify.
scored = active.dropna(subset=['maker_ratio']).copy()
log(f"  {len(scored):,} have trade data and enter the scored universe "
    f"({len(active) - len(scored):,} dropped: orders but zero fills all month)")

# Addresses that never rested a book order get 0 two-sided coverage / uptime, not NaN --
# NaN here means "never observed resting on the book", which is a true zero for these heuristics.
scored['two_sided_coverage'] = scored['two_sided_coverage'].fillna(0.0)
scored['quote_uptime']       = scored['quote_uptime'].fillna(0.0)


# ── Percentile-rank each heuristic within the scored universe ─────────
def pct_rank(s):
    return s.rank(pct=True)

scored['pr_maker_ratio']        = pct_rank(scored['maker_ratio'])
scored['pr_two_sided_coverage'] = pct_rank(scored['two_sided_coverage'])
scored['pr_alo_frac']           = pct_rank(scored['alo_frac'])
scored['pr_quote_uptime']       = pct_rank(scored['quote_uptime'])
scored['pr_active_days']        = pct_rank(scored['active_days'])
scored['pr_inv_inventory']      = 1 - pct_rank(scored['inventory_turnover_ratio'])
scored['pr_inv_lifetime']       = 1 - pct_rank(scored['median_lifetime_ms'])

scored['mm_score'] = (
    WEIGHTS['maker_ratio']        * scored['pr_maker_ratio'] +
    WEIGHTS['two_sided_coverage'] * scored['pr_two_sided_coverage'] +
    WEIGHTS['alo_frac']           * scored['pr_alo_frac'] +
    WEIGHTS['quote_uptime']       * scored['pr_quote_uptime'] +
    WEIGHTS['active_days']        * scored['pr_active_days'] +
    WEIGHTS['inv_inventory']      * scored['pr_inv_inventory'] +
    WEIGHTS['inv_lifetime']       * scored['pr_inv_lifetime']
)
log(f"  composite score computed; range [{scored['mm_score'].min():.3f}, {scored['mm_score'].max():.3f}]")

# Robustness check: equal-weight composite vs. the documented weights -- if a heuristic's weight
# were arbitrary/wrong, rank order should be sensitive to it. High agreement = weights aren't
# doing the heavy lifting; the heuristics themselves already separate the population.
equal_w = 1 / 7
equal_score = (
    equal_w * scored['pr_maker_ratio'] + equal_w * scored['pr_two_sided_coverage'] +
    equal_w * scored['pr_alo_frac']    + equal_w * scored['pr_quote_uptime'] +
    equal_w * scored['pr_active_days'] + equal_w * scored['pr_inv_inventory'] +
    equal_w * scored['pr_inv_lifetime']
)
rank_corr = scored['mm_score'].corr(equal_score, method='spearman')
log(f"  Spearman rank correlation, documented weights vs. equal weights: {rank_corr:.3f}")


# ── Clustering cross-check (on the same percentile-rank feature space) ─
feature_cols = ['pr_maker_ratio', 'pr_two_sided_coverage', 'pr_alo_frac',
                 'pr_quote_uptime', 'pr_active_days', 'pr_inv_inventory', 'pr_inv_lifetime']
X = scored[feature_cols].to_numpy()

log("Running KMeans for k=2..6, selecting by silhouette score...")
# Silhouette on the full ~20k+ row set is O(n^2) memory -- subsample for the score itself,
# fit KMeans on the full data regardless.
rng = np.random.RandomState(42)
sil_sample_idx = rng.choice(len(X), size=min(5000, len(X)), replace=False)

best_k, best_sil, best_model = None, -1, None
sil_by_k = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X[sil_sample_idx], km.labels_[sil_sample_idx])
    sil_by_k[k] = sil
    log(f"  k={k}: silhouette={sil:.3f}")
    if sil > best_sil:
        best_k, best_sil, best_model = k, sil, km

log(f"  selected k={best_k} (silhouette={best_sil:.3f})")
scored['cluster'] = best_model.labels_

cluster_summary = scored.groupby('cluster')[feature_cols + ['mm_score']].mean()
cluster_summary['n'] = scored.groupby('cluster').size()
log("Cluster profile (mean percentile-rank features + mm_score):")
log(cluster_summary.to_string())

mm_cluster = cluster_summary['mm_score'].idxmax()
scored['cluster_is_mm'] = scored['cluster'] == mm_cluster
log(f"  cluster {mm_cluster} identified as MM-like (highest mean mm_score)")

# Final candidate threshold: top 2% by composite score. Order/trade volume is heavily
# concentrated in a small number of dominant addresses, so tightening from top-10% to top-2%
# costs relatively little total volume (~84% of top-10%'s order events retained) while median
# maker_ratio jumps from 0.763 to 0.996 -- the right trade-off when downstream use is offline RL
# training data, which wants both volume and quality. See mm_score quantile sweep in commit log.
threshold = scored['mm_score'].quantile(0.98)
scored['score_is_mm'] = scored['mm_score'] >= threshold
# Containment, not raw agreement: score_is_mm (top 2%) is far stricter than cluster_is_mm
# (~49% of the population), so a plain == comparison is dominated by the "both false" majority
# and understates the real validation. What matters is whether the strict set nests inside the
# loose one -- i.e. clustering independently corroborates the composite score's top tier.
containment = scored.loc[scored['score_is_mm'], 'cluster_is_mm'].mean()
log(f"  containment: fraction of top-2%-by-score inside the MM-cluster: {containment:.1%}")


# ── Save scored table + candidates ────────────────────────────────────
scored_out = scored.sort_values('mm_score', ascending=False)
scored_out.to_parquet(OUT_DIR / 'market_maker_scored.parquet')
log(f"  saved -> {OUT_DIR / 'market_maker_scored.parquet'}")

candidates = scored_out[scored_out['score_is_mm']][
    ['address', 'coin', 'mm_score', 'maker_ratio', 'two_sided_coverage', 'alo_frac',
     'quote_uptime', 'active_days', 'inventory_turnover_ratio', 'median_lifetime_ms',
     'order_count', 'trade_count', 'cluster_is_mm']
]
candidates.to_csv(OUT_DIR / 'market_maker_candidates.csv', index=False)
log(f"  {len(candidates):,} candidates (top 2% by score) -> "
    f"{OUT_DIR / 'market_maker_candidates.csv'}")


# ── Per-heuristic distribution plots (justifies each heuristic's inclusion) ─
log("Plotting per-heuristic distributions...")
heuristics = [
    ('maker_ratio',              'Maker ratio',                          False),
    ('two_sided_coverage',       'Two-sided coverage (full month)',      False),
    ('alo_frac',                 'Post-only (ALO) fraction',             False),
    ('quote_uptime',             'Quote uptime (any side)',              False),
    ('active_days',              'Active days (out of 31)',              False),
    ('inventory_turnover_ratio', 'log10(inventory turnover ratio)',      True),
    ('median_lifetime_ms',       'log10(median order lifetime, ms)',     True),
]
fig, axes = plt.subplots(3, 3, figsize=(13, 11))
axes = axes.flatten()
for ax, (col, title, log_scale) in zip(axes, heuristics):
    vals = scored[col].dropna()
    if log_scale:
        vals = np.log10(vals[vals > 0])
        bins = 60
    elif col == 'active_days':
        # active_days is a small-cardinality integer (3-31) -- a fixed bins=60 doesn't divide
        # evenly into integer steps, causing bin-aliasing artefacts (some integers land 2 bins
        # apart, others 3, producing spurious-looking gaps at a ~7-value period). Integer-aligned
        # bin edges give each distinct value its own bin with no aliasing.
        lo, hi = int(vals.min()), int(vals.max())
        bins = np.arange(lo, hi + 2) - 0.5
    else:
        bins = 60
    ax.hist(vals, bins=bins, color='#2D6A9F', alpha=0.85)
    ax.set_title(title)
ax = axes[7]
ax.hist(scored['mm_score'], bins=60, color='#B33A3A', alpha=0.85)
ax.set_title('Composite MM score')
axes[8].axis('off')
fig.suptitle('Heuristic Distributions — Full Month, All Coins (scored universe)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / '01_heuristic_distributions_full.png')
plt.close()
log("  -> saved 01_heuristic_distributions_full.png")

# Clustering scatter on the two highest-weighted axes, in raw units (not percentile rank) --
# raw values make the y=0 mass self-explanatory ("never quoted both sides") instead of landing
# on an arbitrary tied percentile value.
fig, ax = plt.subplots(figsize=(7.5, 6))
for c in sorted(scored['cluster'].unique()):
    sub = scored[scored['cluster'] == c]
    ax.scatter(sub['maker_ratio'], sub['two_sided_coverage'], s=6, alpha=0.35,
               label=f'cluster {c}' + (' (MM-like)' if c == mm_cluster else ''))
ax.set_xlabel('maker ratio')
ax.set_ylabel('two-sided coverage')
ax.set_title(f'Cluster Cross-Check (k={best_k})\nclustered on percentile-rank features; axes shown in raw units for interpretability')
ax.legend(frameon=False, markerscale=3, loc='upper left')
plt.tight_layout()
plt.savefig(FIG_DIR / '02_cluster_scatter.png')
plt.close()
log("  -> saved 02_cluster_scatter.png")

log("")
log("SCORING COMPLETE")
log(f"  scored universe: {len(scored):,}, candidates (top 2%): {len(candidates):,}")
log(f"  weight-robustness (Spearman vs equal-weight): {rank_corr:.3f}")
log(f"  cluster containment of top-2% candidates: {containment:.1%}")
