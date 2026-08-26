"""
Report 00 revision: does any HDBSCAN cluster become an overwhelming majority once the
composite mm_score ranking is restricted to a tight enough top quantile? The existing
Clustering Cross-Check section reports containment (do the final 507 candidates fall inside
dense HDBSCAN clusters) but not composition (of the candidates at a given quantile, what
fraction belongs to each cluster, and how does that change as the quantile tightens).

Ranks the full scored universe (market_maker_scored.parquet) by mm_score, sweeps a log-spaced
sequence of top-quantile thresholds from 100% down to 0.1%, and for each threshold computes
the HDBSCAN-cluster-label composition of that quantile's candidates. Plotted as a stacked area
chart (x = quantile threshold, log scale; y = fraction of that quantile's rows per cluster).

Run from repo root.
"""

import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent.parent
PROC    = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'figures' / 'market_makers'

import numpy as np
import pandas as pd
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
scored = scored.sort_values('mm_score', ascending=False).reset_index(drop=True)
n_total = len(scored)
print(f'scored universe: {n_total} rows')

# log-spaced quantile thresholds, 100% down to 0.1% (finer resolution at the tight end,
# matching where the supervisor's question actually bites)
thresholds_pct = np.logspace(np.log10(100), np.log10(0.1), 60)
labels_present = sorted(scored['hdbscan_label'].unique())  # includes -1 (noise)

rows = []
for q in thresholds_pct:
    n = max(1, round(q / 100 * n_total))
    top_n = scored.iloc[:n]
    counts = top_n['hdbscan_label'].value_counts(normalize=True)
    rows.append({lab: counts.get(lab, 0.0) for lab in labels_present})
comp = pd.DataFrame(rows, index=thresholds_pct)
comp.index.name = 'quantile_pct'

# ---------------------------------------------------------------------------
# find the divergence point: smallest quantile threshold at which the composition is no
# longer dominated by a single cluster >= 90%, scanning from the tightest (smallest n) end
# ---------------------------------------------------------------------------
max_frac = comp.drop(columns=-1, errors='ignore').max(axis=1) if -1 in comp.columns else comp.max(axis=1)
dominant_label = comp.drop(columns=[c for c in [-1] if c in comp.columns]).idxmax(axis=1)
print('\nComposition at marked thresholds:')
for q_mark in [3.0, 1.0, 0.5, 0.3, 0.1]:
    idx = (np.abs(thresholds_pct - q_mark)).argmin()
    q_actual = thresholds_pct[idx]
    n = max(1, round(q_actual / 100 * n_total))
    row = comp.iloc[idx]
    top_cluster = row.drop(-1, errors='ignore').idxmax()
    print(f'  top {q_mark}% (n={n}): cluster {top_cluster} = {row[top_cluster]:.1%}, '
          f'noise = {row.get(-1, 0):.1%}, all = {dict(row.round(3))}')

# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
cmap = plt.get_cmap('tab10')
non_noise = [lab for lab in labels_present if lab != -1]
plot_order = [-1] + non_noise if -1 in labels_present else non_noise
colors = {-1: 'lightgray'}
for i, lab in enumerate(non_noise):
    colors[lab] = cmap(i % 10)

ax.stackplot(thresholds_pct, [comp[lab] for lab in plot_order],
             labels=[('noise' if lab == -1 else f'cluster {lab}') for lab in plot_order],
             colors=[colors[lab] for lab in plot_order], alpha=0.85)
ax.set_xscale('log')
ax.invert_xaxis()
ax.set_xlabel('top-quantile threshold (%, log scale, tightest on the right)')
ax.set_ylabel('fraction of candidates in this quantile')
ax.set_ylim(0, 1.0)

# mark the natural thresholds: 1% is the loosest point where a genuinely clean elite/noise
# split emerges (adopted as the final candidate cutoff, Section 5); 0.3% is roughly where that
# plateau ends; 0.5% is a lighter intermediate reference point within it; 3% is shown as a
# looser reference point where the split is not yet clean, for direct visual contrast against
# the adopted cutoff. Labelled inside the axes (white-boxed text) rather than above it, so they
# never collide with the title regardless of layout engine.
threshold_marks = [(1.0, '1% (adopted)', '#C0392B', '-', 1.6),
                    (0.5, '0.5%', '#444444', '--', 0.8),
                    (0.3, '0.3% (plateau edge)', '#444444', '--', 1.2),
                    (3.0, '3% (looser reference)', '#888888', '--', 0.8)]
for q_mark, label, color, ls, lw in threshold_marks:
    ax.axvline(q_mark, color=color, linewidth=lw, linestyle=ls, alpha=0.8, zorder=5)
    ax.text(q_mark, 0.985, label, rotation=90, ha='center', va='top',
            fontsize=7.5, color=color, zorder=6,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1))

ax.set_title('HDBSCAN cluster composition by mm_score quantile threshold', pad=12)
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False)
fig.tight_layout()
out = FIG_DIR / '10_quantile_cluster_composition.png'
fig.savefig(out)
print(f'\nsaved {out}')
