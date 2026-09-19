"""LaTeX tables for Report 03 Section 6.2, generated from the evaluation JSONs and CSVs (no hand transcription).
python -m src.research.logged_offline.report_tables > reports/tex/03_tables_tight.tex   (fragments separated by %%% markers)"""
import json
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[3]; EV = R / 'experiments/logged_offline/eval'; COINS = ['BTC', 'ETH', 'SOL']
J = {n: json.load(open(EV / f'{n}.json')) for n in ('tight25', 'tight10', 'tight25_rebate')}
NAMES = [('tight25', 'Cal-QL, TIGHT25', 'tight25'), ('tight25_rebate', 'Cal-QL, TIGHT25, rebate in training', 'tight25_rebate'), ('tight10', 'Cal-QL, TIGHT10', 'tight10'), ('bc_tight25', 'Behaviour cloning, TIGHT25', 'tight25'),
         ('bc_tight10', 'Behaviour cloning, TIGHT10', 'tight10'), ('AS(g=2,k=1)', 'Avellaneda-Stoikov-like ($\\gamma=2$, $k=1$)', 'tight25'),
         ('AS(g=.5,k=.5)', 'Avellaneda-Stoikov-like ($\\gamma=0.5$, $k=0.5$)', 'tight25'), ('random', 'Random quotes', 'tight25'), ('best_const', 'Best constant quote, chosen in hindsight', 'tight25')]


def bt(src, c, fee):
    b = dict(next(v for k, v in J[src]['backtest'].items() if k.endswith('_' + c))[f'fee{fee}'])
    for key in ('R', 'fills'): b[key] = {('best_const' if k.startswith('best_const') else k): v for k, v in b[key].items()}
    return b


def f(x): return f'{x:.1f}'.replace('-', '$-$')


print('%%% replay')
print('\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & \\textbf{BTC} & \\textbf{ETH} & \\textbf{SOL} \\\\\n\\midrule')
for key, lab, src in NAMES:
    cells = []
    for c in COINS:
        m, lo, hi = bt(src, c, '0.0')['R'][key]; cells.append(f'{f(m)} [{f(lo)}, {f(hi)}]')
    print(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
print('\\bottomrule\n\\end{tabular}')
print('%%% fees')
print('\\begin{tabular}{@{}l' + 'rrr' * 3 + '@{}}\n\\toprule\n & \\multicolumn{3}{c}{\\textbf{BTC}} & \\multicolumn{3}{c}{\\textbf{ETH}} & \\multicolumn{3}{c}{\\textbf{SOL}} \\\\\n'
      '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nFee (bps) & $+1.5$ & 0 & $-0.3$ & $+1.5$ & 0 & $-0.3$ & $+1.5$ & 0 & $-0.3$ \\\\\n\\midrule')
for key, lab, src in NAMES[:6]:
    print(f'{lab} & ' + ' & '.join(f(bt(src, c, fee)['R'][key][0]) for c in COINS for fee in ('1.5', '0.0', '-0.3')) + ' \\\\')
print('\\bottomrule\n\\end{tabular}')
d = pd.read_csv(EV / 'decomposition_fee0.csv')
print('%%% decomposition')
print('\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\nCoin & Policy & Dampened PnL & Trading PnL & Inventory penalty & PnL (USD) & Mean $|q|$ (lots) & Fills \\\\\n\\midrule')
lab = {'tight25': 'TIGHT25', 'tight25_rebate': 'TIGHT25 rebate', 'tight10': 'TIGHT10', 'bc_tight25': 'BC TIGHT25', 'bc_tight10': 'BC TIGHT10', 'AS(g=2,k=1)': 'AS-like', 'random': 'Random'}
for c in COINS:
    for p in ('tight25', 'tight25_rebate', 'tight10', 'bc_tight25', 'bc_tight10', 'AS(g=2,k=1)', 'random'):
        r = d[(d.coin == c) & (d.policy == p)].iloc[0]
        print(f'{c if p == "tight25" else ""} & {lab[p]} & {f(r.dampened_pnl)} & {f(r.trading_pnl)} & {f(-r.inventory_penalty)} & {r.usd_pnl:.2f} & {r.mean_abs_inv_lots:.2f} & {r.fills:.1f} \\\\'.replace('-', '$-$') if False else
              f'{c if p == "tight25" else ""} & {lab[p]} & {f(r.dampened_pnl)} & {f(r.trading_pnl)} & {f(-r.inventory_penalty)} & {str(round(r.usd_pnl, 2)).replace("-", "$-$")} & {r.mean_abs_inv_lots:.2f} & {r.fills:.1f} \\\\')
    if c != 'SOL': print('\\addlinespace')
print('\\bottomrule\n\\end{tabular}')
rm = pd.read_csv(EV / 'real_mm_pnl_folds5_9.csv'); rm['fee'] = rm.fee.astype(str); z = rm[rm.fee == '0.0']
print('%%% realpnl')
print('\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\nSelection & Coin & Fold 5 & Fold 6 & Fold 7 & Fold 8 & Fold 9 \\\\\n & & 12-11 & 12-12 & 12-15 & 12-16 & 12-17 \\\\\n\\midrule')
for s in ('tight25', 'tight10'):
    for c in COINS:
        g = z[(z.selection == s) & (z.coin == c)].set_index('fold')
        print(f'{s.upper() if c == "BTC" else ""} & {c} & ' + ' & '.join(('$-$' if g.loc[k].pnl_usd_per_chunk < 0 else '') + f'{abs(g.loc[k].pnl_usd_per_chunk):.2f}' + ('$^{*}$' if (g.loc[k].ci_lo > 0 or g.loc[k].ci_hi < 0) else '') for k in (5, 6, 7, 8, 9)) + ' \\\\')
    if s == 'tight25': print('\\addlinespace')
print('\\bottomrule\n\\end{tabular}')
pooled = rm.assign(w=rm.chunks * rm.pnl_usd_per_chunk).groupby('fee').apply(lambda g: g.w.sum() / g.chunks.sum())
print('%%% pooled', {k: round(v, 3) for k, v in pooled.items()}, 'cells', len(z), 'sig', int(((z.ci_lo > 0) | (z.ci_hi < 0)).sum()))
print('%%% sig cells'); print(z[(z.ci_lo > 0) | (z.ci_hi < 0)][['fold', 'selection', 'coin', 'pnl_usd_per_chunk', 'ci_lo', 'ci_hi']].round(2).to_string())
print('%%% diag')
print('\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\textbf{TIGHT25} & \\textbf{BC TIGHT25} & \\textbf{TIGHT10} & \\textbf{BC TIGHT10} \\\\\n\\midrule')
def dd(n, key, c='ALL'): return J['tight25' if '25' in n else 'tight10']['diag'][n][c][key]
rows = [('Within-chunk skew, policy (bps)', lambda n: f"{dd(n, 'D_pred_within_bps'):.2f}"), ('Within-chunk skew, real makers (bps)', lambda n: f"{dd(n, 'D_real_within_bps'):.2f}"),
        ('Mean spread action, policy / real', lambda n: f"{dd(n, 'mean_pred_A2'):.2f} / {dd(n, 'mean_real_A2'):.2f}"), ('Correlation of spread action with real', lambda n: f"{dd(n, 'corr_A2')[0]:.2f}"),
        ('Counterfactual skew at $\\pm10$ lots, BTC / ETH / SOL (bps)', lambda n: ' / '.join(f"{J['tight25' if '25' in n else 'tight10']['diag'][n]['inventory_sweep'][c]['offset_bps_at_minus10_minus_plus10']:.1f}" for c in COINS))]
for lab_, fn in rows: print(f'{lab_} & ' + ' & '.join(fn(n) for n in ('tight25', 'bc_tight25', 'tight10', 'bc_tight10')) + ' \\\\')
q = lambda n, k: J[n]['diag'][n]['q_sensitivity'][k]
print(f"Critic range over actions / s.d. over states ($A_1$; $A_2$) & {q('tight25','range_A1_over_std'):.3f}; {q('tight25','range_A2_over_std'):.3f} & -- & {q('tight10','range_A1_over_std'):.3f}; {q('tight10','range_A2_over_std'):.3f} & -- \\\\")
print('\\bottomrule\n\\end{tabular}')
