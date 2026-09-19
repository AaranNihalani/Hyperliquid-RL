"""
Robustness analyses for Report 03 Section 6.2 (fold 5 validation day, fee 0), on the same 270 episodes per coin as evaluate.py:
 (1) baselines evaluated in the SAME action box as each learned policy (the fixed baselines of evaluate.py use a wide 20/40 bps map),
 (2) the reward re-scored without dampening (eta = 0; the policies' quotes are unchanged, so this is a re-scoring, not a retraining),
 (3) results on the flat-start episodes only,
 (4) paired bootstrap differences between the learned policies and behaviour cloning, and between TIGHT25 and TIGHT10.
Writes experiments/logged_offline/eval/validation_extras.json.   python -m src.research.logged_offline.validation_extras
"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
import d3rlpy
from src.research.logged_offline.market import MarketDay
from src.research.logged_offline.replay import ReplayCfg, rollout
from src.research.logged_offline.scales import load_scales
from src.research.logged_offline.bc import BCPolicy
from src.research.logged_offline import policies as P
from src.research.logged_offline.evaluate import boot, paired
RUNS = REPO / 'experiments/logged_offline/runs'; COINS = ['BTC', 'ETH', 'SOL']; DAY = '2025-12-11'
LEARN = {'tight25': 'tight25_p95', 'tight25_rebate': 'tight25_p95', 'tight10': 'tight10_p95', 'bc_tight25': 'tight25_p95', 'bc_tight10': 'tight10_p95'}


def load(n):
    meta = json.load(open(RUNS / n / 'meta.json'))['args']
    a = BCPolicy(str(RUNS / n / 'bc.pt')) if (RUNS / n / 'bc.pt').exists() else d3rlpy.load_learnable(str(RUNS / n / 'policy_final.d3'), device='cuda:0')
    return lambda obs, ctx, a=a: np.clip(a.predict(obs), 0, 1), load_scales(meta['scales'])


def main():
    algos = {n: load(n) for n in LEARN}; rng = np.random.default_rng(123); out = {}
    grid_c = [(d, sp) for d in (0.0, 2.0) for sp in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)]
    grid_s = [(a2, c) for a2 in (0.1, 0.3, 0.5, 0.8) for c in (0.5, 1.0)]
    for ci, coin in enumerate(COINS):
        md = MarketDay(coin, DAY); st = md.episode_starts_nonoverlap(270, rng)
        ir = np.random.default_rng(123 + 7 + ci); inv0 = np.where(ir.random(len(st)) < 0.6, ir.integers(-5, 6, len(st)), 0).astype(float); flat = inv0 == 0
        R = {}; USD = {}
        def run(name, f, sc, eta):
            o = rollout(md, st, f, ReplayCfg(max_bps=sc, fee_bps=0.0, eta=eta), keep=False, inv0=inv0); R[(name, eta)] = o['rew'].sum(1); USD[name] = o['pnl_usd'].sum(1)
        wide = {c: (20.0, 40.0) for c in COINS}
        for eta in (0.5, 0.0):
            for n, (f, sc) in algos.items(): run(n, f, sc, eta)
            run('AS(g=2,k=1) wide', P.as_policy(2, 1), wide, eta); run('AS(g=.5,k=.5) wide', P.as_policy(.5, .5), wide, eta); run('random wide', P.random_policy(np.random.default_rng(1)), wide, eta)
        for tag in ('tight25_p95', 'tight10_p95'):
            sc = load_scales(tag); cand = {}
            for eta in (0.5, 0.0):
                run(f'AS(g=2,k=1) box {tag[:7]}', P.as_policy(2, 1), sc, eta); run(f'AS(g=.5,k=.5) box {tag[:7]}', P.as_policy(.5, .5), sc, eta)
            for d, sp in grid_c: run(f'const({d},{sp}) box {tag[:7]}', P.const_bps(d, sp), sc, 0.5)
            for a2, c in grid_s: run(f'skew({a2},{c}) box {tag[:7]}', P.skew_policy(a2, c), sc, 0.5)
            keys = [k for k in R if k[1] == 0.5 and k[0].endswith(f'box {tag[:7]}') and (k[0].startswith('const') or k[0].startswith('skew'))]
            best = max(keys, key=lambda k: R[k].mean()); R[(f'best fixed in box {tag[:7]} ({best[0].split(" ")[0]})', 0.5)] = R[best]
            for eta in (0.0,):
                bn = best[0]; f = P.const_bps(*eval(bn[bn.index('(') + 1: bn.index(')')].join(['(', ')']))) if bn.startswith('const') else P.skew_policy(*eval('(' + bn[bn.index('(') + 1: bn.index(')')] + ')'))
                run(f'best fixed in box {tag[:7]} ({bn.split(" ")[0]})', f, sc, 0.0)
        res = {}
        for (n, eta), r in R.items():
            if n.startswith(('const(', 'skew(')): continue
            res[f'{n} | eta={eta}'] = dict(all=[float(x) for x in boot(r)], flat=[float(x) for x in boot(r[flat])], n_flat=int(flat.sum()))
        res['_usd'] = {n: float(v.mean()) for n, v in USD.items() if not n.startswith(('const(', 'skew('))}
        pair = {}
        for a_, b_ in (('tight25', 'bc_tight25'), ('tight10', 'bc_tight10'), ('tight25', 'tight10'), ('tight25_rebate', 'tight25')):
            pair[f'{a_} minus {b_}'] = [float(x) for x in paired(R[(a_, 0.5)], R[(b_, 0.5)])]
        res['_paired'] = pair; out[coin] = res; print(coin, flush=True)
    json.dump(out, open(REPO / 'experiments/logged_offline/eval/validation_extras.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
