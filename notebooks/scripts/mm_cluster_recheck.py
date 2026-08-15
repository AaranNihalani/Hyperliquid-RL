"""
Report 00 revision: (1) highlight the actual top-3% candidates on the existing KMeans
PCA scatter, (2) cross-check against HDBSCAN (density-based, no forced cluster count)
on the same percentile-rank feature space used for KMeans/PCA in mm_scoring.py.

Reuses market_maker_scored.parquet's cached pc1/pc2/cluster/score_is_mm columns --
no re-derivation of the scoring pipeline needed. Run from repo root.
"""

import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent
PROC    = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'notebooks' / 'figures' / 'market_makers'

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#EBEBEB', 'grid.linewidth': 0.5,
    'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 120, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})

scored = pd.read_parquet(PROC / 'market_maker_scored.parquet')
feature_cols = ['pr_maker_ratio', 'pr_two_sided_coverage', 'pr_alo_frac',
                 'pr_quote_uptime', 'pr_active_days', 'pr_inv_inventory', 'pr_inv_lifetime']
X = scored[feature_cols].to_numpy()

# ---------------------------------------------------------------------------
# Item 1: KMeans PCA scatter with the final top-3% candidates highlighted
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
mm_cluster = scored.loc[scored['cluster_is_mm'], 'cluster'].iloc[0]
colors = {0: '#5DA5DA', 1: '#F0A868'}  # matches 03_cluster_scatter.png's existing color scheme
for c in sorted(scored['cluster'].unique()):
    sub = scored[scored['cluster'] == c]
    label = f'cluster {c}' + (' (MM-like)' if c == mm_cluster else '')
    ax.scatter(sub['pc1'], sub['pc2'], s=6, alpha=0.35, color=colors.get(c, 'gray'), label=label)

cand = scored[scored['score_is_mm']]
ax.scatter(cand['pc1'], cand['pc2'], s=14, facecolors='none', edgecolors='#C0392B',
           linewidths=0.6, label=f'final candidates (top 3%, n={len(cand)})')
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title('KMeans Clusters with Final Candidates Highlighted')
ax.legend(frameon=False, loc='best', markerscale=2)
plt.tight_layout()
plt.savefig(FIG_DIR / '08_candidates_on_clusters.png')
plt.close()
print("saved 08_candidates_on_clusters.png")

# ---------------------------------------------------------------------------
# Item 2: HDBSCAN cross-check on the same feature space
# ---------------------------------------------------------------------------
print("Running HDBSCAN...")
hdb = HDBSCAN(min_cluster_size=50, min_samples=10)
hdb_labels = hdb.fit_predict(X)
scored['hdbscan_label'] = hdb_labels

n_clusters = len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)
n_noise = (hdb_labels == -1).sum()
print(f"HDBSCAN found {n_clusters} clusters, {n_noise:,} noise points ({n_noise/len(scored):.1%})")

label_counts = pd.Series(hdb_labels).value_counts().sort_index()
print("Cluster sizes (label -1 = noise):")
print(label_counts.to_string())

# mm_score profile per HDBSCAN cluster, to see which (if any) cluster is MM-like
profile = scored.groupby('hdbscan_label')['mm_score'].agg(['mean', 'median', 'count'])
print("\nmm_score profile by HDBSCAN label:")
print(profile.to_string())

# containment: what fraction of the actual top-3% candidates fall in the best HDBSCAN cluster?
non_noise_means = profile.drop(index=-1, errors='ignore')['mean']
if len(non_noise_means):
    best_hdb_cluster = non_noise_means.idxmax()
    containment = scored.loc[scored['score_is_mm'], 'hdbscan_label'].eq(best_hdb_cluster).mean()
    print(f"\nBest HDBSCAN cluster: {best_hdb_cluster} (mean mm_score={non_noise_means.max():.3f})")
    print(f"Containment: {containment:.1%} of final candidates fall in this HDBSCAN cluster")

fig, ax = plt.subplots(figsize=(7, 6))
unique_labels = sorted(scored['hdbscan_label'].unique())
cmap = plt.get_cmap('tab10')
for i, lab in enumerate(unique_labels):
    sub = scored[scored['hdbscan_label'] == lab]
    if lab == -1:
        ax.scatter(sub['pc1'], sub['pc2'], s=6, alpha=0.15, color='lightgray', label='noise')
    else:
        ax.scatter(sub['pc1'], sub['pc2'], s=6, alpha=0.4, color=cmap(i % 10), label=f'cluster {lab}')
cand = scored[scored['score_is_mm']]
ax.scatter(cand['pc1'], cand['pc2'], s=14, facecolors='none', edgecolors='#C0392B',
           linewidths=0.6, label=f'final candidates (top 3%, n={len(cand)})')
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title(f'HDBSCAN Cross-Check ({n_clusters} clusters + noise)')
ax.legend(frameon=False, loc='best', markerscale=2, fontsize=7)
plt.tight_layout()
plt.savefig(FIG_DIR / '09_hdbscan_scatter.png')
plt.close()
print("saved 09_hdbscan_scatter.png")

scored.to_parquet(PROC / 'market_maker_scored.parquet')
print("updated market_maker_scored.parquet with hdbscan_label column")
