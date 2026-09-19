"""
Validation-day analysis of the tight-quoter runs (Report 03, results): (1) decomposition of the replay reward into its terms, (2) the real makers' own PnL
on the validation days of folds 5-9, (3) figures: replay reward against fee, inventory sweep, reward decomposition.
python -m src.research.logged_offline.validation_analysis {decompose|real|figures}      Run from repo root (decompose needs the GPU for the policies).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
EV = REPO / 'experiments/logged_offline/eval'; RUNS = REPO / 'experiments/logged_offline/runs'; FIG = REPO / 'figures/training_results'
COINS = ['BTC', 'ETH', 'SOL']; COL = {'BTC': '#F7931A', 'ETH': '#627EEA', 'SOL': '#14A56A'}
DAYS = {5: '2025-12-11', 6: '2025-12-12', 7: '2025-12-15', 8: '2025-12-16', 9: '2025-12-17'}


def decompose():
    import d3rlpy
    from src.research.logged_offline.market import MarketDay, LOT
    from src.research.logged_offline.replay import ReplayCfg, rollout
    from src.research.logged_offline.scales import load_scales
    from src.research.logged_offline.bc import BCPolicy
    from src.research.logged_offline import policies as P
    pol = {}
    for n in ('tight25', 'tight25_rebate', 'tight10', 'bc_tight25', 'bc_tight10'):
        meta = json.load(open(RUNS / n / 'meta.json'))['args']; sc = load_scales(meta['scales'])
        a = BCPolicy(str(RUNS / n / 'bc.pt')) if (RUNS / n / 'bc.pt').exists() else d3rlpy.load_learnable(str(RUNS / n / 'policy_final.d3'), device='cuda:0')
        pol[n] = (lambda obs, ctx, a=a: np.clip(a.predict(obs), 0, 1), ReplayCfg(max_bps=sc, fee_bps=0.0))
    cfg0 = ReplayCfg(max_bps={c: (20.0, 40.0) for c in COINS}, fee_bps=0.0)
    pol['AS(g=2,k=1)'] = (P.as_policy(2, 1), cfg0); pol['AS(g=.5,k=.5)'] = (P.as_policy(.5, .5), cfg0); pol['random'] = (P.random_policy(np.random.default_rng(1)), cfg0)
    rng = np.random.default_rng(123); rows = []
    for ci, coin in enumerate(COINS):
        md = MarketDay(coin, DAYS[5]); st = md.episode_starts_nonoverlap(270, rng)
        ir = np.random.default_rng(123 + 7 + ci); inv0 = np.where(ir.random(len(st)) < 0.6, ir.integers(-5, 6, len(st)), 0).astype(float)
        pol['random'] = (P.random_policy(np.random.default_rng(1)), cfg0)   # fresh draw per coin, as in evaluate.py
        for n, (f, cfg) in pol.items():
            o = rollout(md, st, f, cfg, keep=False, inv0=inv0)
            rows.append(dict(coin=coin, policy=n, reward=o['rew'].sum(1).mean(), dampened_pnl=o['dp'].sum(1).mean(), trading_pnl=o['tp'].sum(1).mean(),
                             inventory_penalty=o['ip'].sum(1).mean(), usd_pnl=o['pnl_usd'].sum(1).mean(), fills=o['nfill'].sum(1).mean(),
                             mean_abs_inv_lots=np.abs(o['inv_end']).mean(), inv_end_abs_lots=np.abs(o['inv_end'][:, -1]).mean(), quoted_spread_bps=o['spread_bps_q'].mean()))
        print(coin, flush=True)
    df = pd.DataFrame(rows); df.to_csv(EV / 'decomposition_fee0.csv', index=False); print(df.round(2).to_string())


def real():
    rows = []
    for f, day in DAYS.items():
        for v in ('tight25', 'tight10'):
            p = EV / (f'bc_{v}.json' if f == 5 else f'bc_{v}_f{f}.json')
            if not p.exists(): continue
            r = json.load(open(p))['real_mm']
            for c in COINS:
                o = r[c]
                for fee in ('1.5', '0.0', '-0.3'):
                    m, lo, hi = o[f'pnl_usd_fee{fee}']
                    rows.append(dict(fold=f, day=day, selection=v, coin=c, fee=fee, pnl_usd_per_chunk=m, ci_lo=lo, ci_hi=hi, chunks=o['n_chunks'], fills_per_chunk=o['fills_per_chunk']))
    df = pd.DataFrame(rows); df.to_csv(EV / 'real_mm_pnl_folds5_9.csv', index=False)
    t = df[df.fee == '0.0'].pivot_table(index=['selection', 'coin'], columns='fold', values='pnl_usd_per_chunk').round(2); print('zero fee, USD per 300 s chunk'); print(t.to_string())
    t = df[df.fee == '-0.3'].pivot_table(index=['selection', 'coin'], columns='fold', values='pnl_usd_per_chunk').round(2); print('rebate'); print(t.to_string())
    print('share of (selection, coin, fold) cells with 95% CI excluding zero, zero fee:', ((df[df.fee == '0.0'].ci_lo > 0) | (df[df.fee == '0.0'].ci_hi < 0)).mean().round(2))
    print('pooled mean over cells (chunk-weighted) by fee:'); print(df.assign(w=df.chunks * df.pnl_usd_per_chunk).groupby('fee').apply(lambda g: g.w.sum() / g.chunks.sum()).round(3))


def figures():
    J = {r: json.load(open(EV / f'{r}.json')) for r in ('tight25', 'tight10', 'tight25_rebate')}
    # (1) reward vs fee
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=False); fees = ['1.5', '0.0', '-0.3']
    styles = {'tight25': ('#C0392B', 'o-'), 'tight25_rebate': ('#8E44AD', 'D-'), 'tight10': ('#E39A2D', 's-'), 'bc_tight25': ('#C0392B', 'o--'), 'bc_tight10': ('#E39A2D', 's--'), 'AS(g=2,k=1)': ('#2E8B57', '^-'), 'random': ('#777', 'v:')}
    for a, c in zip(ax, COINS):
        for nm, (col, st) in styles.items():
            src = J['tight25'] if nm in ('tight25', 'bc_tight25', 'AS(g=2,k=1)', 'random') else (J['tight25_rebate'] if nm == 'tight25_rebate' else J['tight10'])
            k = [x for x in src['backtest'] if x.endswith('_' + c)][0]; v = [src['backtest'][k][f'fee{f}']['R'][nm] for f in fees]
            a.errorbar(range(3), [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], fmt=st, color=col, ms=4, capsize=2, label=nm)
        a.set_xticks(range(3)); a.set_xticklabels(['+1.5', '0', '-0.3']); a.set_xlabel('maker fee (bps)'); a.set_title(c, fontsize=10); a.grid(alpha=.25)
    ax[0].set_ylabel('replay reward per 5-minute episode'); ax[0].legend(fontsize=7)
    fig.suptitle('Validation day 2025-12-11: replay reward by fee (95% intervals)', fontweight='bold', fontsize=10); fig.tight_layout(); fig.savefig(FIG / '09_replay_reward_by_fee.png', dpi=150); plt.close(fig)
    # (2) inventory sweep
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.2)); q = np.arange(-10, 11)
    for j, c in enumerate(COINS):
        for nm, (src, key, col, ls) in {'tight25': (J['tight25'], 'tight25', '#C0392B', '-'), 'tight10': (J['tight10'], 'tight10', '#E39A2D', '-'), 'BC tight25': (J['tight25'], 'bc_tight25', '#C0392B', '--'), 'BC tight10': (J['tight10'], 'bc_tight10', '#E39A2D', '--')}.items():
            s = src['diag'][key]['inventory_sweep'][c]; ax[0, j].plot(q, s['A1'], ls, color=col, label=nm); ax[1, j].plot(q, s['A2'], ls, color=col, label=nm)
        ax[0, j].set_title(c, fontsize=10); ax[1, j].set_xlabel('inventory (lots), all else fixed')
        for i in (0, 1): ax[i, j].axvline(0, color='grey', lw=.6); ax[i, j].grid(alpha=.25)
    ax[0, 0].set_ylabel('reservation-shift action A1'); ax[1, 0].set_ylabel('spread action A2'); ax[0, 0].legend(fontsize=7)
    fig.suptitle('Counterfactual inventory sweep: only the inventory input changes', fontweight='bold', fontsize=10); fig.tight_layout(); fig.savefig(FIG / '10_inventory_sweep.png', dpi=150); plt.close(fig)
    # (3) decomposition
    p = EV / 'decomposition_fee0.csv'
    if p.exists():
        d = pd.read_csv(p); pols = ['tight25', 'tight25_rebate', 'tight10', 'bc_tight25', 'bc_tight10', 'AS(g=2,k=1)', 'random']
        fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
        for a, c in zip(ax, COINS):
            g = d[d.coin == c].set_index('policy').loc[pols]; x = np.arange(len(pols)); w = .27
            a.bar(x - w, g.dampened_pnl, w, color='#3B6EA8', label='dampened PnL'); a.bar(x, g.trading_pnl, w, color='#2E8B57', label='trading PnL')
            a.bar(x + w, -g.inventory_penalty, w, color='#C0392B', label='inventory penalty (negative)')
            a.set_xticks(x); a.set_xticklabels([n.replace('AS(g=2,k=1)', 'AS-like').replace('tight25_rebate', 't25 rebate') for n in pols], rotation=35, ha='right', fontsize=8); a.set_title(c, fontsize=10); a.axhline(0, color='k', lw=.6); a.grid(alpha=.25)
        ax[0].set_ylabel('reward term per episode'); ax[0].legend(fontsize=7)
        fig.suptitle('Where the replay reward is lost (zero fee)', fontweight='bold', fontsize=10); fig.tight_layout(); fig.savefig(FIG / '11_reward_decomposition.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    {'decompose': decompose, 'real': real, 'figures': figures}[sys.argv[1]]()
