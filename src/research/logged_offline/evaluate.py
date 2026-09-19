"""Evaluate logged-data policy (and optionally sim-data policies) on 2025-12-11 with the sim_offline machinery.
Episode starts consume the RNG exactly as sim_offline.evaluate (default_rng(123), coins in order) => identical starts."""
import argparse, json
import numpy as np, d3rlpy
from scipy.stats import spearmanr
from src.agents.cql_trainer import assert_scaled_inputs_sane
from src.research.sim_offline.market import MarketDay, COINS
from src.research.sim_offline.sim import rollout, MAX_BPS
from src.research.sim_offline import policies as P
from src.research.sim_offline.evaluate import learned, summarize, inventory_sweep, q_sensitivity


def offline_diag(algo, D, name):
    """Real held-out logged states: learned vs real MM actions."""
    real = D['real'] > 0; out = {}
    for ci, coin in list(enumerate(COINS)) + [(None, 'ALL')]:
        m = real & ((D['coin_id'] == ci) if ci is not None else True)
        obs = D['obs'][m]; inv = D['inv_lots'][m]
        if len(obs) > 400000: sel = np.random.default_rng(0).choice(len(obs), 400000, replace=False); obs, inv, m_idx = obs[sel], inv[sel], np.flatnonzero(m)[sel]
        else: m_idx = np.flatnonzero(m)
        assert_scaled_inputs_sane(algo, obs[:20000])
        A = np.clip(algo.predict(obs), 0, 1); R = D['act'][m_idx]; nf = np.abs(inv) >= 0.5
        def cc(x, y): return (float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None, float(spearmanr(x, y)[0]) if len(x) > 2 else None)
        r = dict(n=int(len(obs)), A2_pearson_spearman=cc(A[:, 1], R[:, 1]), A1_nonflat_pearson_spearman=cc(A[nf, 0], R[nf, 0]),
                 pred_A1_mean=float(A[:, 0].mean()), real_A1_mean=float(R[:, 0].mean()), pred_A2_mean=float(A[:, 1].mean()), real_A2_mean=float(R[:, 1].mean()),
                 pred_A1_nonflat_mean=float(A[nf, 0].mean()) if nf.any() else None, real_A1_nonflat_mean=float(R[nf, 0].mean()) if nf.any() else None)
        edges = [-np.inf, -20, -5, -2, -0.5, 0.5, 2, 5, 20, np.inf]
        b = np.digitize(inv, edges) - 1; bins = {}
        for i in range(len(edges) - 1):
            s = b == i
            if s.sum() > 50:
                bins[f'({edges[i]},{edges[i+1]}]'] = dict(n=int(s.sum()), pred_A1=float(A[s, 0].mean()), real_A1=float(R[s, 0].mean()),
                                                          pred_A2=float(A[s, 1].mean()), real_A2=float(R[s, 1].mean()),
                                                          corr_A1=cc(A[s, 0], R[s, 0])[0], corr_A2=cc(A[s, 1], R[s, 1])[0])
        r['binned_by_real_inv_lots'] = bins; out[coin] = r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', required=True, help='name=path.d3 ...'); p.add_argument('--out', required=True)
    p.add_argument('--day', default='2025-12-11'); p.add_argument('--episodes', type=int, default=1000)
    p.add_argument('--test-data', default='experiments/logged_offline/data/curated_test.npz'); p.add_argument('--no-baselines', action='store_true')
    a = p.parse_args()
    algos = {kv.split('=')[0]: d3rlpy.load_learnable(kv.split('=')[1], device='cuda:0') for kv in a.models}
    Z = np.load(a.test_data); D = {k: Z[k] for k in Z.files}
    rng = np.random.default_rng(123); res = {}
    for coin in COINS:
        md = MarketDay(coin, a.day); st = md.episode_starts(a.episodes, rng); r = {}
        pols = {} if a.no_baselines else {'random': P.random_policy(np.random.default_rng(1)), 'AS(g=.5,k=.5)': P.as_policy(.5, .5), 'AS(g=2,k=1)': P.as_policy(2, 1)}
        for n, al in algos.items(): pols['learned:' + n] = learned(al)
        grid = {(a1, a2): P.const_policy(a1, a2) for a1 in (0, .5) for a2 in (0, .05, .1, .2, .4, .7, 1)}
        for k, pol in pols.items(): r[k] = summarize(rollout(md, st, pol, keep=False))
        gr = {f'const(A1={k[0]},A2={k[1]})': summarize(rollout(md, st, v, keep=False)) for k, v in grid.items()}
        best = max(gr, key=lambda n: gr[n]['R'][0]); r['best_const=' + best] = gr[best]; r['sym_const(A1=0,A2=0.1)'] = gr['const(A1=0,A2=0.1)']
        for n, al in algos.items():
            r['inventory_sweep:' + n] = inventory_sweep(al, md, st); r['q_sensitivity:' + n] = q_sensitivity(al, md, st)
            o = rollout(md, st, learned(al), keep=False)
            ip = np.concatenate([np.zeros((len(st), 1)), o['inv_end'][:, :-1]], 1).ravel(); bins = np.clip(np.round(ip), -6, 6)
            r['binned_by_sim_inv:' + n] = {int(b): dict(A1=float(o['a1'].ravel()[bins == b].mean()), A2=float(o['a2'].ravel()[bins == b].mean()), n=int((bins == b).sum())) for b in np.unique(bins)}
        res[f'{a.day}_{coin}'] = r
        print(coin, {k: round(v['R'][0], 2) for k, v in r.items() if isinstance(v, dict) and 'R' in v}, flush=True)
    res['offline_diag'] = {n: offline_diag(al, D, n) for n, al in algos.items()}
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
