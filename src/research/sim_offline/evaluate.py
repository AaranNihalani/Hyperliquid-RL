"""Offline evaluation of a trained policy in the simulator (test day and train days)."""
import argparse, json
from pathlib import Path
import numpy as np, d3rlpy
from src.agents.cql_trainer import assert_scaled_inputs_sane
from src.research.sim_offline.market import MarketDay, COINS, T_EP
from src.research.sim_offline.sim import SimCfg, rollout, build_obs, MAX_BPS
from src.research.sim_offline import policies as P


def learned(algo):
    def f(obs, ctx): return np.clip(algo.predict(obs), 0, 1)
    return f


def boot(x, n=2000, seed=0):
    r = np.random.default_rng(seed); m = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(x, y, n=4000, seed=0):
    """Bootstrap CI of mean(x - y) over the SAME (non-overlapping) episodes."""
    d = np.asarray(x) - np.asarray(y); r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(o):
    R = o['rew'].sum(1); pnl = o['pnl_usd'].sum(1); tp = o['tp'].sum(1)
    dpnl = o['dp'].sum(1)
    return dict(_R=R.tolist(), R=boot(R), pnl_usd=boot(pnl), tp=boot(tp), sharpe_R=float(R.mean() / (R.std() + 1e-12)),
                fills=float(o['nfill'].sum(1).mean()), inv_std=float(o['inv_end'].std()), mean_abs_inv=float(np.abs(o['inv_end']).mean()),
                mean_spread_bps=float(o['spread_bps_q'].mean()))


def inventory_sweep(algo, md, starts, n=3000, seed=0):
    """Fix real obs; vary ONLY the inventory input (signed-log lots) over -10..10."""
    rng = np.random.default_rng(seed); k = rng.choice(starts, n); mb, ms = MAX_BPS[md.coin]
    curve = []
    for q in range(-10, 11):
        obs = build_obs(md.F[k], np.full(n, float(q)), 150, md.coin)
        assert_scaled_inputs_sane(algo, obs)
        A = np.clip(algo.predict(obs), 0, 1)
        curve.append(dict(inv=q, A1=float(A[:, 0].mean()), A2=float(A[:, 1].mean()), delta_bps=float(A[:, 0].mean() * mb), spread_bps=float(A[:, 1].mean() * ms)))
    return curve


def q_sensitivity(algo, md, starts, n=2000, seed=0, g=11):
    rng = np.random.default_rng(seed); k = rng.choice(starts, n)
    obs = build_obs(md.F[k], rng.integers(-5, 6, n).astype(float), 150, md.coin)
    grid = np.linspace(0, 1, g); Q = np.zeros((n, g, g))
    for i, a1 in enumerate(grid):
        for j, a2 in enumerate(grid):
            Q[:, i, j] = algo.predict_value(obs, np.tile([a1, a2], (n, 1)).astype(np.float32))
    rng_a1 = (Q.max(1) - Q.min(1)).mean(); rng_a2 = (Q.max(2) - Q.min(2)).mean()
    return dict(Q_mean=float(Q.mean()), Q_std_over_states=float(Q.mean((1, 2)).std()), mean_range_over_A1=float(rng_a1), mean_range_over_A2=float(rng_a2),
                argmax_A1_mean=float(grid[Q.max(2).argmax(1)].mean()), argmax_A2_mean=float(grid[Q.max(1).argmax(1)].mean()),
                mean_Q_by_A2=Q.mean((0, 1)).tolist(), mean_Q_by_A1=Q.mean((0, 2)).tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--out', required=True)
    p.add_argument('--days', nargs='+', default=['2025-12-11', '2025-12-10']); p.add_argument('--episodes', type=int, default=270, help='max non-overlapping episodes per coin-day (~275 fit in a day)')
    a = p.parse_args()
    algo = d3rlpy.load_learnable(a.model, device='cuda:0')
    rng = np.random.default_rng(123); res = {}
    for day in a.days:
        for coin in COINS:
            md = MarketDay(coin, day); st = md.episode_starts_nonoverlap(a.episodes, rng); r = {}
            pols = {'learned': learned(algo), 'random': P.random_policy(np.random.default_rng(1)), 'AS(g=.5,k=.5)': P.as_policy(.5, .5),
                    'AS(g=2,k=1)': P.as_policy(2, 1)}
            grid = {}
            for a1 in (0, .5):
                for a2 in (0, .05, .1, .2, .4, .7, 1):
                    grid[(a1, a2)] = P.const_policy(a1, a2)
            for kk, pol in pols.items(): r[kk] = summarize(rollout(md, st, pol, keep=False))
            gr = {f'const(A1={k[0]},A2={k[1]})': summarize(rollout(md, st, v, keep=False)) for k, v in grid.items()}
            best = max(gr, key=lambda n: gr[n]['R'][0]); r['best_const=' + best] = gr[best]
            r['sym_const(A1=0,A2=0.1)'] = gr['const(A1=0,A2=0.1)']
            r['const_grid_all'] = {k: v['R'][0] for k, v in gr.items()}
            r['inventory_sweep'] = inventory_sweep(algo, md, st); r['q_sensitivity'] = q_sensitivity(algo, md, st)
            # inventory-binned learned actions from rollouts
            o = rollout(md, st, learned(algo), keep=False)
            inv_prev = np.concatenate([np.zeros((len(st), 1)), o['inv_end'][:, :-1]], 1).ravel()
            bins = np.clip(np.round(inv_prev), -6, 6)
            r['binned_by_sim_inv'] = {int(b): dict(A1=float(o['a1'].ravel()[bins == b].mean()), A2=float(o['a2'].ravel()[bins == b].mean()), n=int((bins == b).sum())) for b in np.unique(bins)}
            learned_R = np.array(r['learned']['_R'])
            r['paired_diff_learned_minus'] = {k: paired(learned_R, np.array(v['_R'])) for k, v in r.items() if isinstance(v, dict) and '_R' in v and k != 'learned'}
            for v in r.values():
                if isinstance(v, dict): v.pop('_R', None)
            res[f'{day}_{coin}'] = r
            print(day, coin, {k: (v['R'][0] if isinstance(v, dict) and 'R' in v else None) for k, v in r.items() if isinstance(v, dict) and 'R' in v}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
