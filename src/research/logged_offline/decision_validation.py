"""
Empirical support for four design decisions of the logged-data pipeline (Report 03, Sections 4.5 and 6).

 (a) REPLAY FILL RULE vs REAL FILLS.  On the tight-quoter selection, the replay's Guo fill rule (bid fills when the lowest SELL-aggressor
     print of the second is <= the quote, ask when the highest BUY-aggressor print is >= the quote) is applied to the REAL logged quotes
     and compared with the fills the addresses actually received.  Both second alignments are scored; the better one is the convention.
 (b) INVENTORY CAP.  Share of the selected addresses' quoting rows within |inventory| <= cap lots, for caps 5..200.
 (c) ACTION SCALES.  Distribution of the real quotes' offset and spread (pool, training days) with the percentile clip points.
 (d) SEGMENT LENGTH / RESOLUTION.  Distribution of contiguous two-sided quoting runs of the selection (how many the 300 s chunking
     truncates) and how often the own quote changes from one second to the next (whether 1 s resolution loses quote dynamics).
Run from repo root.  Figure: figures/training_results/07_decision_validation.png; numbers: data/processed/decision_validation.json.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.research.logged_offline.market import MarketDay, LOT, COINS

SEL = pd.read_csv(REPO / 'experiments/logged_offline/selection/tight25.csv')
KEYS = set(zip(SEL.address, SEL.coin))
DAYS_REPLAY = ['2025-12-10', '2025-12-11']
DAYS_TRAIN = ['2025-12-08', '2025-12-09', '2025-12-10']
CAPS = [5, 10, 20, 50, 100, 200]
COLS = ['tick_time', 'address', 'episode_id', 'inventory', 'own_bid_px', 'own_ask_px', 'quote_state', 'one_sided', 'reservation_offset_bps',
        'half_spread_bps', 'fill_buy_sz', 'fill_sell_sz']


def rows(day, coin, keys):
    out = []
    for f in sorted(glob.glob(str(REPO / f'data/processed/episodes_v2/{day}_{coin}_h*_1s.parquet'))):
        e = pd.read_parquet(f, columns=COLS)
        out.append(e[[(a, coin) in keys for a in e.address]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLS)


def replay_calibration():
    res = {}
    for coin in COINS:
        tp = {0: np.zeros(4), 1: np.zeros(4)}   # per alignment: [pred&real, pred, real, n]
        for day in DAYS_REPLAY:
            e = rows(day, coin, KEYS)
            e = e[(e.quote_state == 3).to_numpy() & e.half_spread_bps.notna().to_numpy()]
            if e.empty: continue
            md = MarketDay(coin, day)
            k = ((e.tick_time.to_numpy().astype('datetime64[ns]').astype('int64') - md.tick_ns0) // 10 ** 9).astype(int)
            ok = (k >= 1) & (k < md.T - 1); e, k = e[ok], k[ok]
            bid, ask = e.own_bid_px.to_numpy(), e.own_ask_px.to_numpy()
            rb, ra = (e.fill_buy_sz.to_numpy() > 0), (e.fill_sell_sz.to_numpy() > 0)
            for al, kk in ((0, k), (1, k - 1)):
                pb, pa = md.tmin[kk] <= bid, md.tmax[kk] >= ask
                for p, r in ((pb, rb), (pa, ra)):
                    tp[al] += np.array([(p & r).sum(), p.sum(), r.sum(), len(r)])
        res[coin] = {('same_bin' if a == 0 else 'previous_bin'): dict(precision=v[0] / max(v[1], 1), recall=v[0] / max(v[2], 1),
                     pred_rate=v[1] / v[3], real_rate=v[2] / v[3], n_sides=int(v[3])) for a, v in tp.items()}
        print(coin, json.dumps(res[coin]), flush=True)
    return res


def cap_and_runs():
    caps = {c: [] for c in COINS}; runs = []; chg = {}
    for coin in COINS:
        inv_all, chg_n, chg_d = [], 0, 0
        for day in DAYS_TRAIN:
            e = rows(day, coin, KEYS)
            if e.empty: continue
            two = ((e.quote_state == 3) & e.half_spread_bps.notna()).to_numpy()
            inv_all.append(np.abs(e.inventory.to_numpy()[two]) / LOT[coin])
            for _, g in e.groupby('episode_id'):
                t = two[g.index.to_numpy()]
                idx = np.flatnonzero(np.diff(np.r_[0, t.astype(int), 0]))
                runs += list(idx[1::2] - idx[0::2])
                b, a = g.own_bid_px.to_numpy(), g.own_ask_px.to_numpy()
                both = t[1:] & t[:-1]
                chg_d += both.sum(); chg_n += (both & ((b[1:] != b[:-1]) | (a[1:] != a[:-1]))).sum()
        inv = np.concatenate(inv_all); caps[coin] = [float((inv <= c).mean()) for c in CAPS]; chg[coin] = chg_n / max(chg_d, 1)
        print(coin, 'cap shares', dict(zip(CAPS, np.round(caps[coin], 3))), 'quote-change rate', round(chg[coin], 3), flush=True)
    return caps, np.array(runs), chg


def scales():
    pool = pd.read_csv(REPO / 'data/processed/market_maker_candidates.csv'); keys = set(zip(pool.address, pool.coin)); out = {}
    for coin in COINS:
        d = [rows(day, coin, keys) for day in DAYS_TRAIN]; e = pd.concat(d)
        e = e[(e.quote_state == 3) & e.half_spread_bps.notna()]
        off, sp = e.reservation_offset_bps.abs().to_numpy(), (2 * e.half_spread_bps).to_numpy()
        out[coin] = (off[::20], sp[::20])
    return out


def main():
    rc = replay_calibration(); caps, runs, chg = cap_and_runs(); sc = scales()
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.2)); col = {'BTC': '#F7931A', 'ETH': '#627EEA', 'SOL': '#14A56A'}
    a = ax[0, 0]
    for i, c in enumerate(COINS):
        for j, al in enumerate(('same_bin', 'previous_bin')):
            r = rc[c][al]; a.bar(i + (j - .5) * .35, r['pred_rate'] * 100, .3, color=col[c], alpha=1 if j == 0 else .45)
        a.plot([i - .35, i + .35], [rc[c]['same_bin']['real_rate'] * 100] * 2, 'k-', lw=2)
    a.set_xticks(range(3)); a.set_xticklabels(COINS); a.set_ylabel('% of quoting seconds per side with a fill')
    a.set_title('(a) Replay fill rule on real quotes\nbars: predicted (dark = same second, light = previous second); black: real', fontsize=9)
    b = ax[0, 1]
    for c in COINS: b.plot(CAPS, np.array(caps[c]) * 100, 'o-', color=col[c], label=c)
    b.axvline(10, color='grey', ls=':'); b.set_xscale('log'); b.set_xlabel('inventory cap (lots; 1 lot = 0.01 BTC / 0.1 ETH / 2 SOL)')
    b.set_ylabel('% of quoting rows kept'); b.legend(); b.set_title('(b) Rows kept by the inventory cap (selection)', fontsize=10)
    c_ = ax[1, 0]
    for c in COINS:
        o, s = sc[c]
        for v, ls in ((o, '-'), (s, '--')):
            x = np.sort(v[np.isfinite(v)]); c_.plot(x, np.arange(1, len(x) + 1) / len(x), ls, color=col[c])
        for v in (np.nanpercentile(o, 95), np.nanpercentile(s, 95)): c_.axvline(v, color=col[c], ls=':', lw=.8)
    c_.set_xscale('log'); c_.set_xlim(.05, 3000); c_.set_xlabel('bps'); c_.set_ylabel('cumulative share')
    c_.set_title('(c) Real |offset| (solid) and spread (dashed), pool\ndotted: 95th percentile', fontsize=9)
    d = ax[1, 1]; d.hist(np.clip(runs, 0, 3000), bins=60, color='#3B6EA8'); d.axvline(300, color='#C0392B', ls='--')
    d.set_yscale('log'); d.set_xlabel('length of contiguous two-sided quoting run (s, clipped at 3000)'); d.set_ylabel('runs')
    d.set_title('(d) Quoting runs vs the 300 s chunk (red)\nshare of seconds with a quote change: ' + ' / '.join(f'{c} {chg[c]:.2f}' for c in COINS), fontsize=9)
    for x in ax.ravel(): x.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REPO / 'figures/training_results/07_decision_validation.png', dpi=150)
    json.dump(dict(replay=rc, cap_shares=dict(zip(COINS, [dict(zip(CAPS, v)) for v in caps.values()])), quote_change_rate=chg,
                   run_len=dict(n=int(len(runs)), median=float(np.median(runs)), share_gt300=float((runs > 300).mean()),
                                share_time_in_runs_gt300=float(runs[runs > 300].sum() / runs.sum()))),
              open(REPO / 'data/processed/decision_validation.json', 'w'), indent=1)
    print('saved')


if __name__ == '__main__':
    main()
