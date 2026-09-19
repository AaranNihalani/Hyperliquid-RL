"""Evaluate finished runs: (1) held-out REAL-state diagnostics, (2) counterfactual inventory sweep, (3) critic action-sensitivity,
(4) replay backtest with a fee sweep and paired bootstrap vs baselines.  Only run AFTER a run has finished.
python -m src.research.logged_offline.evaluate --runs hand_p95 emb_p95 --out experiments/logged_offline/eval/<tag>.json"""
import argparse, json
from pathlib import Path
import numpy as np, d3rlpy
from scipy.stats import rankdata, spearmanr
from src.agents.cql_trainer import assert_scaled_inputs_sane
from src.research.logged_offline.market import MarketDay, COINS, N_STATIC, slog
from src.research.logged_offline.replay import ReplayCfg, rollout
from src.research.logged_offline.scales import load_scales, to_actions
from src.research.logged_offline import policies as P, data as Dd
from src.research.logged_offline.bc import BCPolicy

REPO = Path(__file__).resolve().parents[3]; RUNS = REPO / 'experiments/logged_offline/runs'
FEES = (1.5, 0.0, -0.3)
INV_COL = N_STATIC          # slog(inventory lots) column of the observation


def boot(x, n=2000, seed=0):
    x = np.asarray(x); r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(x, y, n=4000, seed=0):
    d = np.asarray(x) - np.asarray(y); r = np.random.default_rng(seed); m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def skew_D_within(inv, offset, chunk_id):
    """Report 03 Section 4.1 definition: inventory ranks WITHIN each chunk (average ranks), mean offset in rank deciles 0-1 minus 8-9,
    pooled over chunks; chunks shorter than 10 rows or with constant inventory skipped."""
    lo = hi = nlo = nhi = 0.0
    order = np.argsort(chunk_id, kind='stable'); c = chunk_id[order]; cuts = np.flatnonzero(np.diff(c)) + 1
    for idx in np.split(order, cuts):
        x, o = inv[idx], offset[idx]
        if len(x) < 10 or np.ptp(x) == 0: continue
        b = np.clip(((rankdata(x) - 1) / (len(x) - 1) * 10).astype(int), 0, 9)
        lo += o[b <= 1].sum(); nlo += (b <= 1).sum(); hi += o[b >= 8].sum(); nhi += (b >= 8).sum()
    return float(lo / nlo - hi / nhi) if nlo and nhi else None


def skew_D(inv, offset, chunk_id):
    """POOLED definition (ranks across all rows, addresses and coins; confounded by between-address differences, kept for comparison).
    Mean offset in the lowest minus highest inventory decile (average-rank deciles, flat chunks skipped)."""
    mx = np.zeros(chunk_id.max() + 1); np.maximum.at(mx, chunk_id, np.abs(inv))
    keep = mx[chunk_id] >= 0.5
    if keep.sum() < 100: return None
    rk = (rankdata(inv[keep], method='average') - 0.5) / keep.sum(); o = offset[keep]
    return float(o[rk <= 0.1].mean() - o[rk > 0.9].mean())


def diagnostics(algo, D, scales, emb, seed=0, n_max=400000):
    real = np.flatnonzero(D['real'] > 0); rng = np.random.default_rng(seed)
    if len(real) > n_max: real = np.sort(rng.choice(real, n_max, replace=False))
    obs = D['obs'][real]
    if hasattr(algo, 'predict_value'): assert_scaled_inputs_sane(algo, obs[:20000])
    A = np.clip(algo.predict(obs), 0, 1); cid = D['coin_id'][real]; inv = D['inv_lots'][real]
    mb = np.array([scales[c][0] for c in COINS])[cid]; ms = np.array([scales[c][1] for c in COINS])[cid]
    pred_off = -np.sign(inv) * A[:, 0] * mb                      # replay parameterisation: flat -> 0
    real_off = D['resv_bps'][real]; Ar = D['act'][real]; nf = np.abs(inv) >= 0.5
    def cc(x, y): return (float(np.corrcoef(x, y)[0, 1]), float(spearmanr(x, y)[0])) if x.std() > 0 and y.std() > 0 else (None, None)
    out = {}
    for ci, name in list(enumerate(COINS)) + [(None, 'ALL')]:
        m = (cid == ci) if ci is not None else np.ones(len(cid), bool)
        r = dict(n=int(m.sum()), corr_A2=cc(A[m, 1], Ar[m, 1]), corr_A1_nonflat=cc(A[m & nf, 0], Ar[m & nf, 0]),
                 mean_pred_A2=float(A[m, 1].mean()), mean_real_A2=float(Ar[m, 1].mean()),
                 mean_pred_A1_nonflat=float(A[m & nf, 0].mean()), mean_real_A1_nonflat=float(Ar[m & nf, 0].mean()),
                 D_pred_bps=skew_D(inv[m], pred_off[m], D['chunk_id'][real][m]), D_real_bps=skew_D(inv[m], real_off[m], D['chunk_id'][real][m]),
                 D_pred_within_bps=skew_D_within(inv[m], pred_off[m], D['chunk_id'][real][m]), D_real_within_bps=skew_D_within(inv[m], real_off[m], D['chunk_id'][real][m]))
        out[name] = r
    edges = [-np.inf, -5, -2, -0.5, 0.5, 2, 5, np.inf]; b = np.digitize(inv, edges) - 1
    out['binned_by_real_inv'] = {f'({edges[i]},{edges[i+1]}]': dict(n=int((b == i).sum()), pred_A1=float(A[b == i, 0].mean()), real_A1=float(Ar[b == i, 0].mean()),
                                 pred_A2=float(A[b == i, 1].mean()), real_A2=float(Ar[b == i, 1].mean())) for i in range(len(edges) - 1) if (b == i).sum() > 50}
    # counterfactual inventory sweep (obs fixed, only the inventory input changes), per coin
    sel = rng.choice(real, 3000, replace=False); sweep = {}
    for ci, c in enumerate(COINS):
        s = sel[D['coin_id'][sel] == ci]; o0 = D['obs'][s]; mbc, msc = scales[c]; rows = []
        for q in range(-10, 11):
            o = o0.copy(); o[:, INV_COL] = slog(float(q))
            if hasattr(algo, 'predict_value'): assert_scaled_inputs_sane(algo, o[:2000])
            a = np.clip(algo.predict(o), 0, 1); rows.append((q, float(a[:, 0].mean()), float(a[:, 1].mean())))
        q_, a1, a2 = map(np.array, zip(*rows)); off = -np.sign(q_) * a1 * mbc
        sweep[c] = dict(A1=a1.round(3).tolist(), A2=a2.round(3).tolist(), offset_bps_at_minus10_minus_plus10=float(off[0] - off[-1]),
                        A1_spearman_vs_abs_inv=float(spearmanr(np.abs(q_), a1)[0]), A1_nondecreasing_in_abs_inv=bool(all(np.diff(a1[10:]) >= -1e-3) and all(np.diff(a1[:11][::-1]) >= -1e-3)))
    out['inventory_sweep'] = sweep
    if not hasattr(algo, 'predict_value'): return out
    # critic action sensitivity on 2000 real states
    s = rng.choice(real, 2000, replace=False); o = D['obs'][s]; g = np.linspace(0, 1, 11); Q = np.zeros((len(s), 11, 11))
    for i, a1 in enumerate(g):
        for j, a2 in enumerate(g): Q[:, i, j] = algo.predict_value(o, np.tile([a1, a2], (len(s), 1)).astype(np.float32))
    sd = Q.mean((1, 2)).std() + 1e-9
    out['q_sensitivity'] = dict(Q_mean=float(Q.mean()), Q_max=float(Q.max()), Q_min=float(Q.min()), Q_std_over_states=float(sd),
                                range_A1_over_std=float((Q.max(1) - Q.min(1)).mean() / sd), range_A2_over_std=float((Q.max(2) - Q.min(2)).mean() / sd),
                                mean_Q_by_A1=Q.mean((0, 2)).round(3).tolist(), mean_Q_by_A2=Q.mean((0, 1)).round(3).tolist())
    return out


def real_mm_metrics(D, T=300):
    """Replay-equivalent metrics of the REAL market makers on the validation day: per FULL 300-decision chunk, USD PnL
    (trading+holding raw, marked to mid; NOT liquidated at the end, real inventory is not flat at the start), fills (ticks with a fill),
    inventory std (lots), under the three fee scenarios (fee on filled notional)."""
    r = D['real'] > 0; cid = D['chunk_id']; out = {}
    n = cid.max() + 1; ln = np.bincount(cid[r], minlength=n); full = ln == T
    for ci, c in list(enumerate(COINS)) + [(None, 'ALL')]:
        cm = np.zeros(n, bool); cm[np.unique(cid[r & ((D['coin_id'] == ci) if ci is not None else True)])] = True; cm &= full
        m = r & cm[cid]; o = {}
        for fee in FEES:
            pnl = np.bincount(cid[m], (D['tr_usd'] + D['ho_usd'] - fee / 1e4 * D['notional_usd'])[m], minlength=n)[cm]
            o[f'pnl_usd_fee{fee}'] = boot(pnl)
        o['fills_per_chunk'] = float(np.bincount(cid[m], D['fill'][m], minlength=n)[cm].mean()); o['inv_std_lots'] = float(D['inv1_lots'][m].std()); o['n_chunks'] = int(cm.sum())
        o['mean_spread_bps'] = float(D['spread_bps'][m].mean()); out[c] = o
    return out


def learned(algo, emb=None):
    return lambda obs, ctx: np.clip(algo.predict(obs), 0, 1)


def backtest(algos, meta, day, episodes, seed=123):
    """algos: name -> (algo, scales, emb).  Baselines use each model's own scale map for A<->bps, evaluated per scale set."""
    rng = np.random.default_rng(seed); res = {}
    for coin in COINS:
        md = MarketDay(coin, day); st = md.episode_starts_nonoverlap(episodes, rng)
        if any(v[2] for v in algos.values()): md.load_emb()
        r = {}
        ir = np.random.default_rng(seed + 7 + COINS.index(coin)); inv0 = np.where(ir.random(len(st)) < 0.6, ir.integers(-5, 6, len(st)), 0).astype(float)   # 60% start with U{-5..5} lots
        grid = [(d, s) for d in (0.0, 2.0) for s in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)]
        for fee in FEES:
            per = {}
            for n, (al, sc, emb) in algos.items():
                cfg = ReplayCfg(max_bps=sc, fee_bps=fee)
                o = rollout(md, st, learned(al), cfg, keep=False, emb=emb, inv0=inv0)
                per[n] = o
            cfg0 = ReplayCfg(max_bps={c: (20.0, 40.0) for c in COINS}, fee_bps=fee)     # baselines are defined in bps; fixed wide map so they do not depend on the model's scales
            base = {'random': rollout(md, st, P.random_policy(np.random.default_rng(1)), cfg0, keep=False, inv0=inv0),
                    'AS(g=.5,k=.5)': rollout(md, st, P.as_policy(.5, .5), cfg0, keep=False, inv0=inv0), 'AS(g=2,k=1)': rollout(md, st, P.as_policy(2, 1), cfg0, keep=False, inv0=inv0)}
            gr = {f'const(delta={d},spread={s}bps)': rollout(md, st, P.const_bps(d, s), cfg0, keep=False, inv0=inv0) for d, s in grid}
            bestk = max(gr, key=lambda k: gr[k]['rew'].sum(1).mean()); base['best_const_hindsight=' + bestk] = gr[bestk]
            allo = {**per, **base}; Rs = {k: v['rew'].sum(1) for k, v in allo.items()}
            r[f'fee{fee}'] = dict(R={k: boot(v) for k, v in Rs.items()}, pnl_usd={k: boot(v['pnl_usd'].sum(1)) for k, v in allo.items()},
                                  fills={k: float(v['nfill'].sum(1).mean()) for k, v in allo.items()}, mean_abs_inv={k: float(np.abs(v['inv_end']).mean()) for k, v in allo.items()}, inv_std={k: float(v['inv_end'].std()) for k, v in allo.items()},
                                  mean_spread_bps={k: float(v['spread_bps_q'].mean()) for k, v in allo.items()},
                                  paired_R={n: {k: paired(Rs[n], Rs[k]) for k in base} for n in per})
            r[f'fee{fee}']['Rs'] = {n: Rs[n].tolist() for n in per} if fee == 0.0 else None
        res[f'{day}_{coin}'] = r
        print(coin, {k: round(v[0], 3) for k, v in r['fee0.0']['R'].items()}, flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True); p.add_argument('--out', required=True)
    p.add_argument('--day', default='2025-12-11'); p.add_argument('--episodes', type=int, default=270)
    p.add_argument('--test-data', default=None, help='default: the run\'s own train file with train->test')
    a = p.parse_args()
    algos = {}; res = {'runs': {}}
    for n in a.runs:
        meta = json.load(open(RUNS / n / 'meta.json'))['args']; sc = load_scales(meta['scales']); emb = bool(meta.get('emb'))
        pol = BCPolicy(str(RUNS / n / 'bc.pt')) if (RUNS / n / 'bc.pt').exists() else d3rlpy.load_learnable(str(RUNS / n / 'policy_final.d3'), device='cuda:0')
        algos[n] = (pol, sc, emb); res['runs'][n] = meta
    for n, (al, sc, emb) in algos.items():
        td = a.test_data or res['runs'][n]['data'].replace('_train_', '_test_')
        D = Dd.load(td, sc, emb=emb, fee_bps=0.0)
        res.setdefault('diag', {})[n] = diagnostics(al, D, sc, emb)
        d = res['diag'][n]['ALL']; print(n, 'diag ALL', {k: d[k] for k in ('corr_A2', 'corr_A1_nonflat', 'D_pred_bps', 'D_real_bps')}, flush=True)
    res['real_mm'] = real_mm_metrics(Dd.load(a.test_data or res['runs'][a.runs[0]]['data'].replace('_train_', '_test_'), algos[a.runs[0]][1]))
    res['backtest'] = backtest(algos, None, a.day, a.episodes)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
