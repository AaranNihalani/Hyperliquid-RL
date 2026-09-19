"""
Figure for Report 03 Section 3.1: encoder pretraining under the three input normalisations compared on the corrected order book (validation loss
and validation balanced accuracy per epoch).  Reads metrics.jsonl of the three 2025-09-19 pretraining runs.  Run from repo root.
Figure: figures/training_results/01_encoder_normalisation_comparison.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
RUNS = [('Guo: z-score prices, absolute-maximum volumes', '20260919_102012_lob_encoder_pretrain_paper_zscore_maxnorm', '#C0392B'),
        ('99.9th-percentile volume maximum (adopted)', '20260919_103324_lob_encoder_pretrain_paper_zscore_p999norm', '#2E8B57'),
        ('log-scaled, z-scored volumes', '20260919_103324_lob_encoder_pretrain', '#3B6EA8')]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
for lab, d, c in RUNS:
    m = [json.loads(l) for l in open(REPO / 'experiments' / d / 'metrics.jsonl')]
    e = [x['epoch'] for x in m]
    ax[0].plot(e, [x['val_loss'] for x in m], 'o-', ms=3, color=c, label=lab); ax[1].plot(e, [x['bal_acc'] for x in m], 'o-', ms=3, color=c, label=lab)
ax[0].axhline(1.0986, color='grey', ls='--', lw=.8); ax[0].text(0.2, 1.10, 'ln 3', fontsize=8, color='grey', va='bottom')
ax[1].axhline(1 / 3, color='grey', ls='--', lw=.8); ax[1].text(0.2, .34, 'chance', fontsize=8, color='grey', va='bottom')
ax[0].set_xlabel('epoch'); ax[0].set_ylabel('validation loss'); ax[1].set_xlabel('epoch'); ax[1].set_ylabel('validation balanced accuracy'); ax[1].legend(fontsize=7, loc='center right')
for a in ax: a.grid(alpha=.3)
fig.suptitle('Encoder pretraining on the corrected order book: three input normalisations', fontweight='bold', fontsize=10)
fig.tight_layout(); fig.savefig(REPO / 'figures/training_results/01_encoder_normalisation_comparison.png', dpi=150)
