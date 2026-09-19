"""
Summarises replay evaluations (evaluate.py JSONs) for the configuration choice: per coin and fee, the mean replay reward per five-minute episode
with its 95% bootstrap interval for each learned policy, behaviour cloning and the fixed baselines, fills per episode, and the paired gain of each learned
policy over the behaviour-cloning baseline and over the best fixed baseline; plus the skew diagnostics (within-chunk and pooled).
python -m src.research.logged_offline.score_validation eval/a.json eval/b.json ... > table.md
"""
import json, sys
from pathlib import Path
import numpy as np

COINS = ['BTC', 'ETH', 'SOL']


def fmt(x): return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'


def norm(d):
    """the hindsight-best constant baseline is named after its parameters, which differ by coin and fee"""
    return {('best_const_hindsight' if k.startswith('best_const') else k): v for k, v in d.items()}


def get(j, c, fee):
    b = dict(next(v for k, v in j['backtest'].items() if k.endswith('_' + c))[f'fee{fee}'])
    for key in ('R', 'fills'): b[key] = norm(b[key])
    return b


def main():
    for path in sys.argv[1:]:
        j = json.load(open(path)); runs = list(j['runs']); print(f'\n## {Path(path).stem}: runs {runs}\n')
        for n in runs:
            d = j['diag'][n]['ALL']
            print(f"- {n}: skew within-chunk pred {d.get('D_pred_within_bps')} vs real {d.get('D_real_within_bps')} bps; pooled pred {d['D_pred_bps']} vs real {d['D_real_bps']}; corr(A2) {d['corr_A2'][0]:.2f}; mean A2 {d['mean_pred_A2']:.2f} vs real {d['mean_real_A2']:.2f}")
        for fee in ('1.5', '0.0', '-0.3'):
            print(f'\n### fee {fee} bps: replay reward per episode (mean [95% CI]); fills per episode\n')
            print('| policy | ' + ' | '.join(COINS) + ' |'); print('|---|' + '---|' * len(COINS))
            names = None
            for c in COINS:
                b = get(j, c, fee)
                if names is None: names = list(b['R'])
            for nm in names:
                cells = []
                for c in COINS:
                    b = get(j, c, fee)
                    cells.append(f"{fmt(b['R'][nm])} ({b['fills'][nm]:.1f})")
                print(f'| {nm} | ' + ' | '.join(cells) + ' |')
            for n in runs:
                cells = []
                for c in COINS:
                    b = get(j, c, fee); p = b['paired_R'][n]
                    best = min(p, key=lambda k: p[k][0]); cells.append(f"vs strongest baseline ({best.split('=')[0][:12]}): {p[best][0]:+.2f} [{p[best][1]:+.2f}, {p[best][2]:+.2f}]")
                print(f'| paired difference, {n} minus its strongest fixed baseline | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
