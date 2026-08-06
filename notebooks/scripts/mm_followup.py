"""
Follow-up analysis addressing Carlo Campajola's review of Report 1:
1. Conditional two-sided coverage (both_ns / any_ns instead of both_ns / window_ns) --
   does it change results significantly?
2. Spearman correlation matrix across the seven heuristics.
3. PCA on the percentile-rank feature space -- redundancy check.
4. Weight sensitivity: how much does the top-2% candidate SET change under alternative
   weight schemes (not just rank correlation, which was already reported)?
5. Replace the cluster scatter plot with a clearer visual: mm_score histogram by cluster.
All operate on already-saved data/processed/ tables -- no raw data re-parsing needed.
Run from repo root.
"""

import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent
OUT_DIR = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'notebooks' / 'figures' / 'market_makers'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

def log(msg):
    print(msg, flush=True)

scored = pd.read_parquet(OUT_DIR / 'market_maker_scored.parquet').set_index(['address', 'coin'])
FEATURES = ['pr_maker_ratio', 'pr_two_sided_coverage', 'pr_alo_frac',
            'pr_quote_uptime', 'pr_active_days', 'pr_inv_inventory', 'pr_inv_lifetime']
RAW = ['maker_ratio', 'two_sided_coverage', 'alo_frac', 'quote_uptime',
       'active_days', 'inventory_turnover_ratio', 'median_lifetime_ms']

log("=" * 70)
log("1. CONDITIONAL TWO-SIDED COVERAGE (both_ns / any_ns, quoting-time only)")
log("=" * 70)

book = pd.read_parquet(OUT_DIR / 'mm_daily_book.parquet')
book_agg = book.groupby(['address', 'coin']).agg(
    both_ns=('both_ns', 'sum'), any_ns=('any_ns', 'sum'), window_ns=('window_ns', 'sum'),
)
book_agg['two_sided_coverage_cond'] = book_agg['both_ns'] / book_agg['any_ns']
book_agg['two_sided_coverage_cond'] = book_agg['two_sided_coverage_cond'].replace([np.inf, -np.inf], np.nan)

scored = scored.join(book_agg[['two_sided_coverage_cond']], how='left')
# same fillna logic as the original: never observed resting on the book -> undefined ratio, not 0
# (unlike the unconditional version, 0/0 has no sensible zero fallback -- leave as NaN)

cmp = scored[['two_sided_coverage', 'two_sided_coverage_cond']].dropna()
log(f"  {len(cmp):,} address-coin rows with both versions available (had >=1 side quoted)")
log(f"  unconditional median: {cmp['two_sided_coverage'].median():.3f}, "
    f"conditional median: {cmp['two_sided_coverage_cond'].median():.3f}")
log(f"  Spearman correlation between versions: {cmp['two_sided_coverage'].corr(cmp['two_sided_coverage_cond'], method='spearman'):.3f}")

# Recompute mm_score with the conditional version substituted, same weights, and compare
# the resulting top-2% candidate set to the original.
scored['two_sided_coverage_cond_filled'] = scored['two_sided_coverage_cond'].fillna(0.0)
scored['pr_two_sided_coverage_cond'] = scored['two_sided_coverage_cond_filled'].rank(pct=True)

WEIGHTS = {
    'maker_ratio': 0.25, 'two_sided_coverage': 0.25, 'alo_frac': 0.15, 'quote_uptime': 0.15,
    'active_days': 0.10, 'inv_inventory': 0.07, 'inv_lifetime': 0.03,
}
scored['mm_score_cond'] = (
    WEIGHTS['maker_ratio']        * scored['pr_maker_ratio'] +
    WEIGHTS['two_sided_coverage'] * scored['pr_two_sided_coverage_cond'] +
    WEIGHTS['alo_frac']           * scored['pr_alo_frac'] +
    WEIGHTS['quote_uptime']       * scored['pr_quote_uptime'] +
    WEIGHTS['active_days']        * scored['pr_active_days'] +
    WEIGHTS['inv_inventory']      * scored['pr_inv_inventory'] +
    WEIGHTS['inv_lifetime']       * scored['pr_inv_lifetime']
)
thr_cond = scored['mm_score_cond'].quantile(0.98)
cond_candidates = set(scored[scored['mm_score_cond'] >= thr_cond].index)
orig_candidates = set(scored[scored['score_is_mm']].index)
overlap = len(cond_candidates & orig_candidates)
log(f"  top-2% candidate count: original={len(orig_candidates)}, conditional={len(cond_candidates)}")
log(f"  overlap: {overlap} ({overlap/len(orig_candidates):.1%} of original set retained)")
log(f"  rank correlation of mm_score vs mm_score_cond: "
    f"{scored['mm_score'].corr(scored['mm_score_cond'], method='spearman'):.3f}")

# Whole-universe histogram is dominated by low-activity addresses near zero either way -- the
# meaningful comparison is restricted to the actual top-2% candidates.
cand = scored.loc[list(orig_candidates)]
log(f"  candidates only: unconditional median={cand['two_sided_coverage'].median():.3f}, "
    f"conditional median={cand['two_sided_coverage_cond'].median():.3f}")

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(cand['two_sided_coverage'], bins=40, alpha=0.5, color='#2D6A9F', label='unconditional (/ window)')
ax.hist(cand['two_sided_coverage_cond'].dropna(), bins=40, alpha=0.5, color='#B33A3A', label='conditional (/ any-side time)')
ax.set_xlabel('two-sided coverage')
ax.set_ylabel('count')
ax.set_title('Two-Sided Coverage Among Top-2% Candidates: Unconditional vs. Conditional')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / '04_two_sided_coverage_conditional.png')
plt.close()
log("  -> saved 04_two_sided_coverage_conditional.png")

log("")
log("=" * 70)
log("2. SPEARMAN CORRELATION MATRIX (raw heuristics, scored universe)")
log("=" * 70)

corr = scored[RAW].corr(method='spearman')
log(corr.round(2).to_string())

fig, ax = plt.subplots(figsize=(7, 6))
ax.grid(False)  # the global rcParams grid (for line/bar/hist plots) bleeds through imshow cells
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(RAW))); ax.set_xticklabels(RAW, rotation=45, ha='right')
ax.set_yticks(range(len(RAW))); ax.set_yticklabels(RAW)
# clean cell-boundary gridlines instead, drawn on minor ticks so they sit between cells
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
plt.savefig(FIG_DIR / '05_heuristic_correlation_matrix.png')
plt.close()
log("  -> saved 05_heuristic_correlation_matrix.png")

log("")
log("=" * 70)
log("3. PCA ON PERCENTILE-RANK FEATURE SPACE")
log("=" * 70)

X = scored[FEATURES].to_numpy()
pca = PCA(n_components=len(FEATURES))
pca.fit(X)
log("  explained variance ratio: " + ", ".join(f"{v:.3f}" for v in pca.explained_variance_ratio_))
log(f"  cumulative (PC1+PC2): {pca.explained_variance_ratio_[:2].sum():.3f}")

loadings = pd.DataFrame(pca.components_[:3].T, index=FEATURES, columns=['PC1', 'PC2', 'PC3'])
log("  loadings (PC1-3):")
log(loadings.round(3).to_string())

pcs = pca.transform(X)
scored['pc1'], scored['pc2'] = pcs[:, 0], pcs[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(range(1, len(FEATURES) + 1), pca.explained_variance_ratio_, color='#2D6A9F', alpha=0.85)
axes[0].set_xlabel('principal component')
axes[0].set_ylabel('explained variance ratio')
axes[0].set_title('PCA Scree Plot')
axes[0].set_xticks(range(1, len(FEATURES) + 1))

for c in sorted(scored['cluster'].dropna().unique()):
    sub = scored[scored['cluster'] == c]
    axes[1].scatter(sub['pc1'], sub['pc2'], s=6, alpha=0.35, label=f'cluster {int(c)}')
axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2')
axes[1].set_title('PC1 vs PC2, coloured by KMeans cluster')
axes[1].legend(frameon=False, markerscale=3)
plt.tight_layout()
plt.savefig(FIG_DIR / '06_pca.png')
plt.close()
log("  -> saved 06_pca.png")

# Standalone, larger version of the PC1-vs-PC2 panel -- replaces the old 02_cluster_scatter.png,
# which plotted 2 of 7 raw heuristics and always looked like a fuzzy blob regardless of whether
# the actual 7D clustering was meaningful. PC1/PC2 is the best 2D summary of that same clustering
# and separates far more cleanly.
fig, ax = plt.subplots(figsize=(7.5, 6))
for c in sorted(scored['cluster'].dropna().unique()):
    sub = scored[scored['cluster'] == c]
    label = f'cluster {int(c)}' + (' (MM-like)' if c == scored.loc[list(orig_candidates), 'cluster'].mode()[0] else '')
    ax.scatter(sub['pc1'], sub['pc2'], s=6, alpha=0.35, label=label)
ax.set_xlabel('PC1 (45.0% of variance; loads on maker ratio, quote uptime, two-sided coverage)')
ax.set_ylabel('PC2 (17.4% of variance; loads on active days, inventory turnover)')
ax.set_title('Cluster Cross-Check: PC1 vs PC2')
ax.legend(frameon=False, markerscale=3, loc='upper right')
plt.tight_layout()
plt.savefig(FIG_DIR / '02_cluster_scatter.png')
plt.close()
log("  -> saved 02_cluster_scatter.png (replaced with PC1/PC2 view)")

log("")
log("=" * 70)
log("4. WEIGHT SENSITIVITY: TOP-2% CANDIDATE SET MEMBERSHIP")
log("=" * 70)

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

SCHEMES = {
    'documented (baseline)': WEIGHTS,
    'equal weights':         {k: 1/7 for k in WEIGHTS},
    'maker-ratio dominant':  {'maker_ratio': 0.5, 'two_sided_coverage': 0.2, 'alo_frac': 0.1,
                               'quote_uptime': 0.1, 'active_days': 0.05, 'inv_inventory': 0.03, 'inv_lifetime': 0.02},
    'two-sided dominant':    {'maker_ratio': 0.2, 'two_sided_coverage': 0.5, 'alo_frac': 0.1,
                               'quote_uptime': 0.1, 'active_days': 0.05, 'inv_inventory': 0.03, 'inv_lifetime': 0.02},
    'no inventory/lifetime': {'maker_ratio': 0.30, 'two_sided_coverage': 0.30, 'alo_frac': 0.175,
                               'quote_uptime': 0.175, 'active_days': 0.05, 'inv_inventory': 0.0, 'inv_lifetime': 0.0},
}

baseline_set = orig_candidates
log(f"  baseline (documented weights): {len(baseline_set)} candidates")
for name, w in SCHEMES.items():
    s = compute_score(w)
    thr = s.quantile(0.98)
    cand_set = set(scored[s >= thr].index)
    jaccard = len(cand_set & baseline_set) / len(cand_set | baseline_set)
    overlap_pct = len(cand_set & baseline_set) / len(baseline_set)
    rank_corr = s.corr(scored['mm_score'], method='spearman')
    log(f"  {name:<24s}: n={len(cand_set):>4}  overlap w/ baseline={overlap_pct:>5.1%}  "
        f"Jaccard={jaccard:.3f}  rank corr={rank_corr:.3f}")

log("")
log("FOLLOW-UP ANALYSIS COMPLETE")
