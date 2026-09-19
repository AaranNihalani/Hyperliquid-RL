"""Aggregate per-task results into the paper-style Table 1, SNR table, gain curves and the
inventory-response check.  Works on partial results.  usage:
  python -m src.research.time_travel.aggregate --run experiments/time_travel/btc_l1.0 [--coin BTC]
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
from .env import ACTIONS
from .data_builder import TICK, LOT

REPO = Path(__file__).resolve().parents[3]
COMBOS = [('jump', 'jump'), ('seq', 'jump'), ('seq', 'seq'), ('jump', 'seq')]
ACT_NAMES = ['(1,1)', '(1,2)', '(2,1)', '(2,2)', 'liq']


def load(run):
    rows = []
    for f in sorted(glob.glob(str(Path(run) / 'tasks' / '*.json'))):
        rows.append(json.loads(Path(f).read_text()))
    return rows


def ms(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return 'n/a'
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan')
    return f'{x.mean():.2f} ({se:.2f})'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--coin', default='BTC')
    ap.add_argument('--fig', default=None)
    a = ap.parse_args()
    rows = load(a.run)
    if not rows:
        print('no results yet'); return
    cfg = json.loads((Path(a.run) / 'config.json').read_text())
    train_days = cfg['train_days'].split(',')
    usd = LOT[a.coin] * TICK[a.coin]          # USD per (lot*tick) reward unit
    # sample lists per combo and split
    S = {(c, k): [] for c in COMBOS for k in ('same', 'cross', 'oos')}
    SNR = {(c, k): [] for c in COMBOS for k in ('same', 'cross', 'oos')}
    curves = {(c, k): [] for c in COMBOS for k in ('same', 'cross')}
    for r in rows:
        for t in r['tests']:
            c = (r['train_mode'], t['test_mode'])
            k = 'oos' if t['test_day'] not in train_days else ('same' if t['test_day'] == r['train_day'] else 'cross')
            S[(c, k)].append(t['mean'])
            SNR[(c, k)].append(t['mean'] / np.sqrt(max(t['var'], 1e-12)))
            if k in ('same', 'cross'):
                curves[(c, k)].append(t['ckpt'])
    n_agents = len({(r['train_mode'], r['train_day'], r['agent']) for r in rows})
    out = [f'# Table 1 replication ({a.coin}, l={cfg["latency"]}s, train updates {cfg["train_updates"]}, '
           f'{len(rows)} trained agents finished of {cfg["n_agents"]}x{len(train_days)}x2 planned)', '',
           'Average gain per agent update in lot*ticks (1 unit = %.4g USD). Format: mean (standard error over agent x day samples).' % usd, '',
           '| | jump->jump | seq->jump | seq->seq | jump->seq |', '|---|---|---|---|---|']
    for k, name in (('same', 'test on train (d = d\')'), ('cross', 'cross-validated (d != d\')'), ('oos', 'out-of-sample day 2025-12-11')):
        out.append(f'| {name} | ' + ' | '.join(ms(S[(c, k)]) for c in COMBOS) + ' |')
    out += ['', 'Number of samples: ' + ', '.join(f'{k}={len(S[(COMBOS[0], k)])}' for k in ('same', 'cross', 'oos')), '',
            '## Signal-to-noise of the reward per update (mean/std within run, averaged over runs)', '',
            '| | jump->jump | seq->jump | seq->seq | jump->seq |', '|---|---|---|---|---|']
    for k in ('same', 'cross', 'oos'):
        out.append(f'| {k} | ' + ' | '.join(f'{np.mean(SNR[(c, k)]):.4f}' if SNR[(c, k)] else 'n/a' for c in COMBOS) + ' |')
    # ------- inventory response
    out += ['', '## Inventory response of the learned greedy policy', '',
            'For each training dynamics: over all agents, share of the 12 (imbalance x spread) states whose greedy action is, '
            'by inventory sign. reduce = skew that lowers |inventory| (long: buy at 2/sell at 1; short: buy at 1/sell at 2); '
            'add = the opposite skew; sym = symmetric quotes (1,1)/(2,2); liq = liquidate.', '',
            '| train | inventory | reduce | add | sym | liq | (share of greedy states) |', '|---|---|---|---|---|---|---|']
    emp = []
    for tm in ('jump', 'seq'):
        Qs = np.array([r['Q'] for r in rows if r['train_mode'] == tm])   # (n, 36, 5)
        if not len(Qs):
            continue
        g = Qs.argmax(-1).reshape(len(Qs), 3, 4, 3)                       # I, spread, Jsign
        for ji, jn in ((0, 'short (J<0)'), (1, 'flat (J=0)'), (2, 'long (J>0)')):
            acts = g[..., ji].ravel()
            f = lambda s: np.isin(acts, s).mean()
            red = [1] if ji == 0 else ([2] if ji == 2 else [])
            add = [2] if ji == 0 else ([1] if ji == 2 else [])
            out.append(f'| {tm} | {jn} | {f(red):.2f} | {f(add):.2f} | {f([0, 3]):.2f} | {f([4]):.2f} | n={len(acts)} |'
                       if ji != 1 else f'| {tm} | {jn} | - | - | {f([0, 3]):.2f} | {f([4]):.2f} | skew(1,2)={f([1]):.2f} skew(2,1)={f([2]):.2f} |')
        # empirical action frequencies during testing
        cnt = np.zeros((3, 5))
        for r in rows:
            if r['train_mode'] == tm:
                for t in r['tests']:
                    cnt += np.array(t['act_counts'])
        emp.append((tm, cnt))
    out += ['', 'Empirical action frequencies while testing (rows: inventory sign, includes exploration and forced liquidations at |J|>=10):', '',
            '| train | inventory | ' + ' | '.join(ACT_NAMES) + ' |', '|---|---|' + '---|' * 5]
    for tm, cnt in emp:
        for ji, jn in enumerate(['short', 'flat', 'long']):
            p = cnt[ji] / max(cnt[ji].sum(), 1)
            out.append(f'| {tm} | {jn} | ' + ' | '.join(f'{x:.3f}' for x in p) + ' |')
    # extra diagnostics
    nj = sum(t['n_jumps'] for r in rows for t in r['tests'] if t['test_mode'] == 'jump')
    nn = sum(t['n_nojump'] for r in rows for t in r['tests'] if t['test_mode'] == 'jump')
    out += ['', f'Jump dynamics: {nj:,} time jumps, {nn:,} updates without a consistent jump time (fallback t -> t+|A|), '
                f'fallback rate {nn/max(nj+nn,1):.4%}.']
    txt = '\n'.join(out)
    (Path(a.run) / 'table1.md').write_text(txt)
    print(txt)
    # ------- figure
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, k, ttl in zip(axs, ('same', 'cross'), ("test day = train day", "test day != train day")):
            for c in COMBOS:
                cs = curves[(c, k)]
                if not cs:
                    continue
                m = min(len(x) for x in cs)
                arr = np.array([x[:m] for x in cs])
                ax.plot(np.arange(1, m + 1) * 500, arr.mean(0), label=f'{c[0]} -> {c[1]}')
            ax.set_title(ttl); ax.set_xlabel('agent update'); ax.grid(alpha=.3)
        axs[0].set_ylabel('cumulative mean gain / update (lot*ticks)'); axs[0].legend()
        fig.tight_layout()
        figp = Path(a.fig) if a.fig else REPO / 'figures' / f'tt_gain_curves_{Path(a.run).name}.png'
        figp.parent.mkdir(exist_ok=True); fig.savefig(figp, dpi=130)
        print('figure ->', figp)
    except Exception as e:
        print('figure skipped:', e)


if __name__ == '__main__':
    main()
