"""
Market maker composite scoring, clustering cross-check, and threshold justification.

Consumes data/processed/market_maker_features.parquet and mm_daily_book.parquet (from
market_makers_full.py). Applies the activity floor (including a quoting-activity requirement
that excludes addresses that never once rested an order), computes two-sided coverage
conditional on quoting time, builds a weighted composite "MM score" from percentile-ranked
heuristics, and cross-checks against unsupervised clustering (PCA + KMeans). Run from repo root.
"""

import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'figures' / 'market_makers'
FIG_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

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
# Top 1% by mm_score: the loosest cutoff where an independent HDBSCAN cross-check resolves into
# a genuinely clean elite-cluster/noise split (Report 00 Section 6) rather than a transitional,
# contaminated one; quality also keeps improving meaningfully out to here (median maker ratio
# 0.9996), not just up to a mid-range plateau -- see the quantile sweep this script logs.
CANDIDATE_PERCENTILE = 0.99
# An address that never once rested a visible order on the book (quote_uptime == 0) cannot be
# a market maker under any definition, regardless of order/trade volume -- required in addition
# to the order/day floor above.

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


# ── Load + two-sided coverage conditional on quoting time ──────────────
# both_ns/window_ns (full calendar duration) conflates two different things: how *often* an
# address quotes at all (already captured by quote_uptime) and how *two-sided* it is when it
# does quote. Dividing by any_ns (time quoting at all, either side) isolates quoting style from
# quoting uptime, so the two heuristics carry genuinely distinct information.
log("Loading feature table and daily book-presence data...")
f = pd.read_parquet(OUT_DIR / 'market_maker_features.parquet')
book = pd.read_parquet(OUT_DIR / 'mm_daily_book.parquet')
book_agg = book.groupby(['address', 'coin']).agg(both_ns=('both_ns', 'sum'), any_ns=('any_ns', 'sum'))
book_agg['two_sided_coverage'] = (book_agg['both_ns'] / book_agg['any_ns']).replace([np.inf, -np.inf], np.nan)

f = f.drop(columns=['two_sided_coverage']).set_index(['address', 'coin']) \
     .join(book_agg[['two_sided_coverage']], how='left').reset_index()
log(f"  {len(f):,} address-coin rows (full, pre-filter)")


# ── Activity floor ──────────────────────────────────────────────────────
floor_orders = f[f['order_count'] >= MIN_ORDERS]
floor_days   = floor_orders[floor_orders['active_days'] >= MIN_ACTIVE_DAYS]
log(f"  {len(floor_orders):,} pass order_count>={MIN_ORDERS}; "
    f"{len(floor_days):,} of those also pass active_days>={MIN_ACTIVE_DAYS}")

active = floor_days[floor_days['quote_uptime'].fillna(0) > 0].copy()
log(f"  {len(active):,} also have quote_uptime>0 (rested a visible order at least once); "
    f"{len(floor_days) - len(active):,} excluded -- these place orders but never once quote "
    f"passively, so cannot be market makers under any definition regardless of volume")

# Addresses with orders but zero fills all month can't have a maker_ratio -- excluded from the
# *scored* universe (kept in the raw feature table) since maker_ratio is a core heuristic and a
# month of zero fills means there's no trading behaviour to classify.
scored = active.dropna(subset=['maker_ratio']).copy()
log(f"  {len(scored):,} have trade data and enter the scored universe "
    f"({len(active) - len(scored):,} dropped: orders but zero fills all month)")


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

# Weight sensitivity on candidate-SET membership (stronger check than rank correlation alone).
SCHEMES = {
    'equal weights':         {k: 1/7 for k in WEIGHTS},
    'maker-ratio dominant':  {'maker_ratio': 0.5, 'two_sided_coverage': 0.2, 'alo_frac': 0.1,
                               'quote_uptime': 0.1, 'active_days': 0.05, 'inv_inventory': 0.03, 'inv_lifetime': 0.02},
    'two-sided dominant':    {'maker_ratio': 0.2, 'two_sided_coverage': 0.5, 'alo_frac': 0.1,
                               'quote_uptime': 0.1, 'active_days': 0.05, 'inv_inventory': 0.03, 'inv_lifetime': 0.02},
    'no inventory/lifetime': {'maker_ratio': 0.30, 'two_sided_coverage': 0.30, 'alo_frac': 0.175,
                               'quote_uptime': 0.175, 'active_days': 0.05, 'inv_inventory': 0.0, 'inv_lifetime': 0.0},
}
def compute_score(w):
    return (
        w['maker_ratio']        * scored['pr_maker_ratio'] +
        w['two_sided_coverage'] * scored['pr_two_sided_coverage'] +
        w['alo_frac']           * scored['pr_alo_frac'] +
        w['quote_uptime']       * scored['pr_quote_uptime'] +
        w['active_days']        * scored['pr_active_days'] +
        w['inv_inventory']      * scored['pr_inv_inventory'] +
        w['inv_lifetime']       * scored['pr_inv_lifetime']
    )
baseline_set = set(scored[scored['mm_score'] >= scored['mm_score'].quantile(CANDIDATE_PERCENTILE)].index)
weight_sensitivity = {}
for name, w in SCHEMES.items():
    s = compute_score(w)
    cand_set = set(scored[s >= s.quantile(CANDIDATE_PERCENTILE)].index)
    jaccard = len(cand_set & baseline_set) / len(cand_set | baseline_set)
    overlap_pct = len(cand_set & baseline_set) / len(baseline_set)
    weight_sensitivity[name] = (overlap_pct, jaccard, s.corr(scored['mm_score'], method='spearman'))
    log(f"  weight sensitivity [{name}]: overlap={overlap_pct:.1%}, Jaccard={jaccard:.3f}, "
        f"rank corr={weight_sensitivity[name][2]:.3f}")


# ── Clustering cross-check (PCA + KMeans on the percentile-rank feature space) ─
feature_cols = ['pr_maker_ratio', 'pr_two_sided_coverage', 'pr_alo_frac',
                 'pr_quote_uptime', 'pr_active_days', 'pr_inv_inventory', 'pr_inv_lifetime']
X = scored[feature_cols].to_numpy()

log("Running KMeans for k=2..6, selecting by silhouette score...")
rng = np.random.RandomState(42)
sil_sample_idx = rng.choice(len(X), size=min(5000, len(X)), replace=False)

best_k, best_sil, best_model = None, -1, None
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X[sil_sample_idx], km.labels_[sil_sample_idx])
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

pca = PCA(n_components=len(feature_cols))
pca.fit(X)
pcs = pca.transform(X)
scored['pc1'], scored['pc2'] = pcs[:, 0], pcs[:, 1]
log(f"  PCA: PC1 {pca.explained_variance_ratio_[0]:.1%} of variance, "
    f"PC2 {pca.explained_variance_ratio_[1]:.1%}, cumulative {pca.explained_variance_ratio_[:2].sum():.1%}")
loadings = pd.DataFrame(pca.components_[:2].T, index=feature_cols, columns=['PC1', 'PC2'])
log(loadings.round(3).to_string())


# Final candidate threshold: see CANDIDATE_PERCENTILE definition above. Quality (median maker
# ratio) saturates around this point on the cleaned population while volume is still retained
# reasonably well -- see the quantile sweep this script logs.
threshold = scored['mm_score'].quantile(CANDIDATE_PERCENTILE)
scored['score_is_mm'] = scored['mm_score'] >= threshold
# Containment, not raw agreement: score_is_mm is far stricter than cluster_is_mm, so a plain ==
# comparison is dominated by the "both false" majority and understates the real validation.
# What matters is whether the strict set nests inside the loose one.
containment = scored.loc[scored['score_is_mm'], 'cluster_is_mm'].mean()
log(f"  containment: fraction of candidates-by-score inside the MM-cluster: {containment:.1%}")

# Quantile sweep for threshold justification
quantile_rows = []
for pct in [0.90, 0.95, 0.97, 0.98, 0.99]:
    thr = scored['mm_score'].quantile(pct)
    tier = scored[scored['mm_score'] >= thr]
    quantile_rows.append({
        'pct': pct, 'n': len(tier),
        'containment': tier['cluster_is_mm'].mean(),
        'med_maker_ratio': tier['maker_ratio'].median(),
        'med_two_sided': tier['two_sided_coverage'].median(),
        'total_orders': tier['order_count'].sum(),
        'total_trades': tier['trade_count'].sum(),
    })
quantile_df = pd.DataFrame(quantile_rows)
log("Quantile sweep:")
log(quantile_df.to_string(index=False))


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
log(f"  {len(candidates):,} candidates (top {(1-CANDIDATE_PERCENTILE)*100:.0f}% by score) -> "
    f"{OUT_DIR / 'market_maker_candidates.csv'}")

n_multi_coin = candidates['address'].value_counts()
n_multi_coin = (n_multi_coin > 1).sum()
log(f"  {candidates['address'].nunique():,} distinct addresses, {n_multi_coin} active in >1 coin")


# ── Cross-coin consistency ─────────────────────────────────────────────
multi = scored['address'].value_counts()
multi = multi[multi > 1].index
multi_df = scored[scored['address'].isin(multi)]
pivot = multi_df.pivot_table(index='address', columns='coin', values='mm_score')
cross_coin_corr = pivot.corr()
log("Cross-coin mm_score correlation:")
log(cross_coin_corr.round(3).to_string())

top_addrs = set(candidates['address'])
other_coin_rows = scored[scored['address'].isin(top_addrs) & ~scored['score_is_mm']]
log(f"  near-miss median score in other coin: {other_coin_rows['mm_score'].median():.3f} "
    f"(population median: {scored['mm_score'].median():.3f})")


# ── Figure 1: threshold justification (full population, pre-filter) ──
log("Plotting threshold-justification figure...")
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

ax = axes[0, 0]
vals = f['order_count'].dropna()
vals = np.log10(vals[vals > 0])
ax.hist(vals, bins=60, color='#2D6A9F', alpha=0.85)
ax.axvline(np.log10(MIN_ORDERS), color='#B33A3A', lw=1.5, ls='--', label=f'floor = {MIN_ORDERS}')
ax.set_title('log10(order count), full population')
ax.legend(frameon=False)

ax = axes[0, 1]
vals = f['active_days'].dropna()
lo, hi = int(vals.min()), int(vals.max())
ax.hist(vals, bins=np.arange(lo, hi + 2) - 0.5, color='#2D6A9F', alpha=0.85)
ax.axvline(MIN_ACTIVE_DAYS, color='#B33A3A', lw=1.5, ls='--', label=f'floor = {MIN_ACTIVE_DAYS}')
ax.set_title('Active days (full population)')
ax.legend(frameon=False)

ax = axes[1, 0]
vals = floor_days['quote_uptime'].fillna(0)
ax.hist(vals, bins=60, color='#2D6A9F', alpha=0.85)
ax.axvline(0, color='#B33A3A', lw=1.5, ls='--', label='floor: quote_uptime > 0')
ax.set_title('Quote uptime, after order/day floor\n(before the quoting-activity filter)')
ax.legend(frameon=False)

ax = axes[1, 1]
ax.hist(scored['mm_score'], bins=60, color='#2D6A9F', alpha=0.85)
ax.axvline(threshold, color='#B33A3A', lw=1.5, ls='--',
           label=f'top-{(1-CANDIDATE_PERCENTILE)*100:.0f}% cutoff = {threshold:.3f}')
ax.set_title('Composite MM score (scored universe)')
ax.legend(frameon=False)

fig.suptitle('Filtering Thresholds, Justified Against Their Underlying Distributions',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / '01_filtering_thresholds.png')
plt.close()
log("  -> saved 01_filtering_thresholds.png")


# ── Figure 2: per-heuristic distributions (scored universe) ───────────
log("Plotting per-heuristic distributions...")
heuristics = [
    ('maker_ratio',              'Maker ratio',                          False),
    ('two_sided_coverage',       'Two-sided coverage (conditional on quoting)', False),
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
plt.savefig(FIG_DIR / '02_heuristic_distributions.png')
plt.close()
log("  -> saved 02_heuristic_distributions.png")


# ── Figure 3: cluster cross-check, PC1 vs PC2 ──────────────────────────
fig, ax = plt.subplots(figsize=(7.5, 6))
for c in sorted(scored['cluster'].unique()):
    sub = scored[scored['cluster'] == c]
    label = f'cluster {c}' + (' (MM-like)' if c == mm_cluster else '')
    ax.scatter(sub['pc1'], sub['pc2'], s=6, alpha=0.35, label=label)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} of variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} of variance)')
ax.set_title(f'Cluster Cross-Check: PC1 vs PC2 (k={best_k})')
ax.legend(frameon=False, markerscale=3, loc='upper right')
plt.tight_layout()
plt.savefig(FIG_DIR / '03_cluster_scatter.png')
plt.close()
log("  -> saved 03_cluster_scatter.png")


# ── Figure 4: heuristic correlation matrix ─────────────────────────────
RAW = ['maker_ratio', 'two_sided_coverage', 'alo_frac', 'quote_uptime',
       'active_days', 'inventory_turnover_ratio', 'median_lifetime_ms']
corr = scored[RAW].corr(method='spearman')
fig, ax = plt.subplots(figsize=(7, 6))
ax.grid(False)
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(RAW))); ax.set_xticklabels(RAW, rotation=45, ha='right')
ax.set_yticks(range(len(RAW))); ax.set_yticklabels(RAW)
ax.set_xticks(np.arange(-0.5, len(RAW), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(RAW), 1), minor=True)
ax.grid(which='minor', color='white', linewidth=2)
ax.tick_params(which='minor', bottom=False, left=False)
for i in range(len(RAW)):
    for j in range(len(RAW)):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=8,
                 color='white' if abs(corr.iloc[i, j]) > 0.5 else 'black')
fig.colorbar(im, ax=ax, label='Spearman correlation')
ax.set_title('Heuristic Correlation Matrix')
plt.tight_layout()
plt.savefig(FIG_DIR / '04_heuristic_correlation_matrix.png')
plt.close()
log("  -> saved 04_heuristic_correlation_matrix.png")

log("")
log("SCORING COMPLETE")
log(f"  scored universe: {len(scored):,}, candidates (top {(1-CANDIDATE_PERCENTILE)*100:.0f}%): {len(candidates):,}")
log(f"  weight-robustness (Spearman vs equal-weight): {rank_corr:.3f}")
log(f"  cluster containment of candidates: {containment:.1%}")
