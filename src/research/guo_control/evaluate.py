"""
Offline evaluation of a Guo-design Cal-QL policy on real market-maker states (fold-5 test day
2025-12-11 by default; --split train for the same statistics on training states).

Reports (JSON in <run>/eval_<tag>.json, PNG in figures/guo_control/):
 (a) INVERSE-INVENTORY DIAGNOSTIC. In Guo's parameterisation the bias direction is forced to oppose
     inventory, so the informative quantity is the MAGNITUDE response: predicted A1 (and
     delta = A1*max_bias in bps) and A2 (spread = A2*max_spread) binned by inventory (per-coin
     deciles of signed inventory in lots, and by |inventory| deciles), next to the same statistic of the
     REAL market makers' mapped actions, plus Spearman correlation with |inventory|.
 (b) CRITIC SENSITIVITY: Q(s,a) over A1 and A2 sweeps (other coordinate at the policy's action) at
     real states, mean Q relative to Q at the policy action, dQ/dA1 by |inventory| tercile, and Q scale
     over states (quantiles) against the 1/(1-gamma) bound.
 The fitted-range guard (src/agents/cql_trainer.assert_scaled_inputs_sane) is run on the states.
"""
import argparse, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import numpy as np
import d3rlpy
from scipy.stats import spearmanr
from src.agents.cql_trainer import assert_scaled_inputs_sane
from src.research.guo_control import guo_dataset as g
from src.research.guo_control.features import COINS


def binned(x, y_list, edges):
    out = []
    b = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)
    for i in range(len(edges) - 1):
        m = b == i
        if m.sum() == 0:
            continue
        out.append(dict(bin=i, n=int(m.sum()), inv_mean=float(x[m].mean()), **{k: float(v[m].mean()) for k, v in y_list.items()}))
    return out


def evaluate(algo, rows, maxima, n_max=60000, seed=0, gamma=0.99):
    rng = np.random.default_rng(seed)
    real = rows['is_real'] > 0
    idx = np.nonzero(real)[0]
    if len(idx) > n_max:
        idx = rng.choice(idx, n_max, replace=False)
    obs = rows['obs'][idx]; inv = rows['inv_lots'][idx]; coin = rows['coin'][idx].astype(int)
    assert_scaled_inputs_sane(algo, obs)
    A = np.clip(algo.predict(obs), 0, 1)
    mb = np.array([maxima[c][0] for c in COINS])[coin]; ms = np.array([maxima[c][1] for c in COINS])[coin]
    realA = rows['act'][idx]
    res = dict(n_states=int(len(idx)))
    for ci, c in enumerate(COINS):
        m = coin == ci
        if m.sum() < 100:
            continue
        r = {}
        ab = np.abs(inv[m])
        r['n'] = int(m.sum())
        r['spearman_A1_absinv_policy'] = float(spearmanr(A[m, 0], ab)[0]); r['spearman_A1_absinv_real'] = float(spearmanr(realA[m, 0], ab)[0])
        r['spearman_A2_absinv_policy'] = float(spearmanr(A[m, 1], ab)[0]); r['spearman_A2_absinv_real'] = float(spearmanr(realA[m, 1], ab)[0])
        r['A1_policy_mean_std'] = [float(A[m, 0].mean()), float(A[m, 0].std())]; r['A2_policy_mean_std'] = [float(A[m, 1].mean()), float(A[m, 1].std())]
        r['A1_real_mean_std'] = [float(realA[m, 0].mean()), float(realA[m, 0].std())]; r['A2_real_mean_std'] = [float(realA[m, 1].mean()), float(realA[m, 1].std())]
        ys = dict(A1_pol=A[m, 0], A2_pol=A[m, 1], delta_bps_pol=A[m, 0] * maxima[c][0], spread_bps_pol=A[m, 1] * maxima[c][1],
                  A1_real=realA[m, 0], A2_real=realA[m, 1], delta_bps_real=realA[m, 0] * maxima[c][0], spread_bps_real=realA[m, 1] * maxima[c][1])
        r['by_signed_inv_decile'] = binned(inv[m], ys, np.unique(np.quantile(inv[m], np.linspace(0, 1, 11))))
        r['by_abs_inv_decile'] = binned(ab, ys, np.unique(np.quantile(ab, np.linspace(0, 1, 11))))
        res[c] = r
    # critic sensitivity
    grid = np.linspace(0, 1, 11)
    sub = rng.choice(len(idx), min(4000, len(idx)), replace=False)
    o, a = obs[sub], A[sub].astype(np.float32)
    q0 = algo.predict_value(o, a)
    sens = dict(Q_at_policy_quantiles={k: float(np.quantile(q0, v)) for k, v in dict(min=0, p1=.01, p50=.5, p99=.99, max=1).items()},
                Q_bound_scaled_reward=float(1 / (1 - gamma)))
    for j, name in enumerate(['A1', 'A2']):
        dq = []
        for gv in grid:
            a2 = a.copy(); a2[:, j] = gv
            dq.append(algo.predict_value(o, a2) - q0)
        dq = np.stack(dq, 1)  # (n, grid)
        sens[f'dQ_sweep_{name}_mean'] = dq.mean(0).tolist()
        sens[f'frac_argmax_at_endpoint_{name}'] = float(np.isin(dq.argmax(1), [0, len(grid) - 1]).mean())
        ab = np.abs(inv[idx[sub] * 0 + np.arange(len(idx))[sub]]) if False else np.abs(inv[sub])
        terc = np.quantile(ab, [1 / 3, 2 / 3])
        sens[f'dQ_range_{name}_by_absinv_tercile'] = [float((dq[m].max(1) - dq[m].min(1)).mean()) for m in (ab <= terc[0], (ab > terc[0]) & (ab <= terc[1]), ab > terc[1])]
        if name == 'A1':
            slope = dq[:, -1] - dq[:, 0]
            sens['mean_Q(A1=1)-Q(A1=0)_by_absinv_tercile'] = [float(slope[m].mean()) for m in (ab <= terc[0], (ab > terc[0]) & (ab <= terc[1]), ab > terc[1])]
    sens['grid'] = grid.tolist()
    res['critic_sensitivity'] = sens
    res['_arrays'] = dict(A=A, inv=inv, coin=coin, realA=realA)
    return res


def plot(res, maxima, path, title):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for ci, c in enumerate(COINS):
        if c not in res: continue
        for row, (k, lab) in enumerate([('A1', 'A1 (bias)'), ('A2', 'A2 (spread)')]):
            b = res[c]['by_abs_inv_decile']
            x = [d['inv_mean'] for d in b]
            ax[row, ci].plot(x, [d[f'{k}_pol'] for d in b], 'o-', label='policy')
            ax[row, ci].plot(x, [d[f'{k}_real'] for d in b], 's--', label='real MMs (mapped)')
            ax[row, ci].set_title(f'{c}: {lab} vs |inventory| (lots), decile means'); ax[row, ci].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True); p.add_argument('--model', default='policy_final.d3')
    p.add_argument('--split', default='test'); p.add_argument('--fold', type=int, default=5)
    p.add_argument('--max-files', type=int, default=None); p.add_argument('--n-max', type=int, default=60000)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--tag', default=None)
    a = p.parse_args()
    run = Path(a.run); meta = json.load(open(run / 'meta.json'))
    maxima = {k: tuple(v) for k, v in meta['maxima_bps'].items()}
    ma = meta['args']
    raws = g.load_raw(a.fold, a.split, mode=ma['mode'], max_files=a.max_files, max_cand_per_file=ma['max_cand_per_file'], seed=ma['seed'])
    rows = g.build_rows(raws, maxima, chunk_end=ma['chunk_end'])
    print(f"{a.split}: {len(rows['obs']):,} rows, build stats {rows['stats']}", flush=True)
    m = Path(a.model); m = m if m.is_absolute() or m.exists() else run / m
    algo = d3rlpy.load_learnable(str(m), device=a.device)
    res = evaluate(algo, rows, maxima, n_max=a.n_max, gamma=ma['gamma'])
    res.pop('_arrays')
    tag = a.tag or f"{a.split}_{m.stem}"
    json.dump(res, open(run / f'eval_{tag}.json', 'w'), indent=1)
    fig_dir = REPO / 'figures/guo_control'; fig_dir.mkdir(parents=True, exist_ok=True)
    plot(res, maxima, fig_dir / f'{run.name}_{tag}.png', f'{run.name} {m.stem} on fold-{a.fold} {a.split} states')
    for c in COINS:
        if c in res:
            r = res[c]
            print(f"{c}: n={r['n']} spearman(A1,|inv|) policy={r['spearman_A1_absinv_policy']:.3f} real={r['spearman_A1_absinv_real']:.3f} | "
                  f"spearman(A2,|inv|) policy={r['spearman_A2_absinv_policy']:.3f} real={r['spearman_A2_absinv_real']:.3f} | "
                  f"A1 pol {r['A1_policy_mean_std'][0]:.3f}+-{r['A1_policy_mean_std'][1]:.3f} real {r['A1_real_mean_std'][0]:.3f}; "
                  f"A2 pol {r['A2_policy_mean_std'][0]:.3f}+-{r['A2_policy_mean_std'][1]:.3f} real {r['A2_real_mean_std'][0]:.3f}")
    s = res['critic_sensitivity']
    print('Q at policy quantiles', s['Q_at_policy_quantiles'], 'bound', s['Q_bound_scaled_reward'])
    print('dQ sweep A1', np.round(s['dQ_sweep_A1_mean'], 4).tolist()); print('dQ sweep A2', np.round(s['dQ_sweep_A2_mean'], 4).tolist())
    print('Q(A1=1)-Q(A1=0) by |inv| tercile', s['mean_Q(A1=1)-Q(A1=0)_by_absinv_tercile'])


if __name__ == '__main__':
    main()
