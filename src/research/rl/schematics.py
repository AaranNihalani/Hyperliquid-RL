"""Schematic figures for Report 02: (00) pipeline overview, (08) the replay fill rule.  Run from repo root; writes figures/training_results/."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[3] / 'figures/training_results'


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec='#333', lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.5)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=12, color='#333', lw=1))


# ---- pipeline overview
fig, ax = plt.subplots(figsize=(11.5, 4.3)); ax.set_xlim(0, 11.5); ax.set_ylim(0, 4.3); ax.axis('off')
blue, green, orange, grey = '#DCE6F2', '#DDEEDD', '#FBE7C6', '#EEEEEE'
box(ax, .1, 3.0, 2.3, .9, 'Raw Hyperliquid data\ntrades, order statuses,\nbook diffs (Dec 2025)', grey)
box(ax, 2.9, 3.0, 2.3, .9, 'Report 00\n169 market-maker\naddress-coin rows', blue)
box(ax, 5.7, 3.0, 2.3, .9, 'Report 01\n06:00 UTC day, regimes,\npersistence horizon', blue)
box(ax, 8.5, 3.0, 2.8, .9, 'Book reconstruction\n(trade-anchored, uncross,\noutages masked)', green)
box(ax, .1, 1.6, 2.6, .9, 'One-second episode corpus\nexact own quotes, fills,\ninventory, PnL', green)
box(ax, 3.2, 1.6, 2.6, .9, 'State (32 dims): 27 order-flow\nand book features, inventory,\ntime, coin (+ 64-d embedding)', orange)
box(ax, 6.3, 1.6, 2.4, .9, 'Cal-QL + quantile critic\nGuo action and reward\n300 s segments, cap 10 lots', orange)
box(ax, 9.2, 1.6, 2.1, .9, 'Policy\n(A1, A2): shift,\nspread', orange)
box(ax, .1, .1, 3.4, .9, 'Rolling folds: 3 train days, 1 test day\nfolds 5-9 tune, folds 10-15 once', blue)
box(ax, 4.0, .1, 3.5, .9, 'Replay on real trades\nfees +1.5 / 0 / -0.3 bps\nbaselines, paired bootstrap', green)
box(ax, 8.0, .1, 3.3, .9, 'Checks: inventory skew,\ncounterfactual sweep,\ncritic sensitivity', green)
for a in ((2.4, 3.45, 2.9, 3.45), (5.2, 3.45, 5.7, 3.45), (8.0, 3.45, 8.5, 3.45), (9.9, 3.0, 1.4, 2.5), (2.7, 2.05, 3.2, 2.05), (5.8, 2.05, 6.3, 2.05),
          (8.7, 2.05, 9.2, 2.05), (10.2, 1.6, 6.0, 1.0), (1.8, 1.0, 1.8, 1.6), (7.5, .55, 8.0, .55), (3.5, .55, 4.0, .55)): arrow(ax, *a)
fig.tight_layout(); fig.savefig(OUT / '00_pipeline_overview.png', dpi=150); plt.close(fig)

# ---- replay fill rule
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axhline(100, color='#999', ls=':'); ax.text(-.02, 100.25, 'mid', fontsize=8, ha='right', va='bottom', color='#555')
ax.hlines(99.4, 0, 1, color='#3B6EA8', lw=3); ax.text(1.02, 99.4, 'our bid (posted at tick k)', fontsize=8, va='center', color='#3B6EA8')
ax.hlines(100.6, 0, 1, color='#C0392B', lw=3); ax.text(1.02, 100.6, 'our ask', fontsize=8, va='center', color='#C0392B')
for t, p, side in ((.15, 99.9, 'buy'), (.4, 100.2, 'buy'), (.62, 99.2, 'sell'), (.85, 99.7, 'sell')):
    ax.plot(t, p, 'o' if side == 'sell' else '^', color='k', ms=7)
ax.annotate('lowest SELL-aggressor print\n99.2 <= bid 99.4: bid fills (1 lot, at 99.4)', (.62, 99.2), (.3, 98.1), fontsize=8, arrowprops=dict(arrowstyle='->', color='#3B6EA8'))
ax.annotate('highest BUY-aggressor print 100.2 < ask 100.6:\nask does not fill', (.4, 100.2), (.02, 101.7), fontsize=8, arrowprops=dict(arrowstyle='->', color='#C0392B'))
ax.set_xlim(-.05, 1.35); ax.set_ylim(97.6, 102.4); ax.set_xlabel('the second after the decision (time)'); ax.set_yticks([]); ax.set_xticks([0, 1]); ax.set_xticklabels(['tick k', 'tick k+1'])
ax.set_title('Replay fill rule: a resting quote fills in full if an opposite-side trade prints through it (no queue position, no size check)', fontsize=9)
fig.tight_layout(); fig.savefig(OUT / '08_replay_fill_rule.png', dpi=150)
