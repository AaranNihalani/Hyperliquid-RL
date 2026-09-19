import pandas as pd
import numpy as np
from types import SimpleNamespace
from src.research.logged_offline import replay
from src.research.logged_offline.replay import ReplayCfg, rollout, step_fills, quotes
from src.research.logged_offline.market import N_STATIC, LOT

SC = {'BTC': (10.0, 20.0), 'ETH': (15.0, 30.0), 'SOL': (20.0, 40.0)}

def SimCfg(**k): return ReplayCfg(max_bps=SC, **k)

def fake_md(mid, bid=None, ask=None, tmin=None, tmax=None, coin='BTC'):
    T = len(mid); mid = np.asarray(mid, float)
    bid = mid - 0.5 if bid is None else np.asarray(bid, float); ask = mid + 0.5 if ask is None else np.asarray(ask, float)
    return SimpleNamespace(coin=coin, T=T, mid=(bid + ask) / 2, bid=bid, ask=ask, F=np.zeros((T, N_STATIC), np.float32),
                           tmin=np.full(T, np.inf) if tmin is None else np.asarray(tmin, float),
                           tmax=np.full(T, -np.inf) if tmax is None else np.asarray(tmax, float))

def const(a1, a2):
    return lambda obs, ctx: np.tile([a1, a2], (len(obs), 1))

def test_fill_rule_hand_cases():
    inv = np.zeros(4)
    bq = np.array([99., 99., 99., 101.]); aq = np.array([101., 101., 101., 103.])
    tmin = np.array([98.9, 99.0, 99.1, 100.]); tmax = np.array([100., 100., 101.0, 105.])
    fb, fa, bpx, apx = step_fills(bq, aq, inv, tmin, tmax, np.full(4, 99.5), np.full(4, 100.5), 10)
    assert fb.tolist() == [True, True, False, True]        # last: bid 101 >= ask 100.5 -> marketable at touch
    assert bpx[3] == 100.5 and bpx[0] == 99.
    assert fa.tolist() == [False, False, True, True] and apx[2] == 101.

def test_cap_blocks():
    fb, fa, *_ = step_fills(np.array([99.]), np.array([101.]), np.array([10.]), np.array([90.]), np.array([110.]), np.array([99.5]), np.array([100.5]), 10)
    assert (not fb[0]) and fa[0]
    fb, fa, *_ = step_fills(np.array([99.]), np.array([101.]), np.array([-10.]), np.array([90.]), np.array([110.]), np.array([99.5]), np.array([100.5]), 10)
    assert fb[0] and not fa[0]

def test_quote_skew_direction():
    b0, a0 = quotes(np.array([100.]), np.array([5.]), 0.5, 0.5, 10, 20)   # long -> reservation below mid
    assert (b0 + a0) / 2 < 100 and np.isclose(a0 - b0, 100 * 10 / 1e4 * 1) 
    b1, a1_ = quotes(np.array([100.]), np.array([0.]), 1.0, 0.5, 10, 20)
    assert np.isclose((b1 + a1_) / 2, 100)                                  # flat: no skew

def rand_md(T=400, seed=0):
    r = np.random.default_rng(seed)
    mid = 100 + np.cumsum(r.normal(0, .05, T)); mid = np.round(mid, 2)
    hs = 0.05
    tmin = mid - np.abs(r.normal(0, .2, T)); tmax = mid + np.abs(r.normal(0, .2, T))
    none = r.random(T) < .3; tmin[none] = np.inf; tmax[none] = -np.inf
    return fake_md(mid, bid=mid - hs, ask=mid + hs, tmin=tmin, tmax=tmax)

def test_pnl_identity_and_cap_and_determinism():
    md = rand_md(); cfg = SimCfg(T=300, omega=3, eta=0.0, zeta=0.0)
    starts = np.array([0, 10, 20, 30, 40]); rng = np.random.default_rng(1)
    pol = lambda obs, ctx: np.random.default_rng(ctx['j']).random((len(obs), 2)) * [1, .05]
    o1 = rollout(md, starts, pol, cfg); o2 = rollout(md, starts, pol, cfg)
    for k in o1: assert np.array_equal(o1[k], o2[k])                       # deterministic
    assert np.abs(o1['inv_end']).max() <= 3                                 # cap
    assert o1['nfill'].sum() > 0
    # identity: sum of pnl == cash + liquidated inventory value; re-derive independently
    lot = LOT['BTC']
    for b, s in enumerate(starts):
        inv = 0; val = 0.0
        # replay using stored actions
        for j in range(300):
            k = s + j; a1, a2 = o1['a1'][b, j], o1['a2'][b, j]
            bq, aq = quotes(np.array([md.mid[k]]), np.array([float(inv)]), a1, a2, *SC['BTC'][:2])
            fb, fa, bp, ap = step_fills(bq, aq, np.array([float(inv)]), md.tmin[k], md.tmax[k], md.bid[k], md.ask[k], 3)
            val += (-bp[0] * fb[0] + ap[0] * fa[0]) * lot; inv += int(fb[0]) - int(fa[0])
        m1 = md.mid[s + 300]; final_liq = (inv * md.bid[s + 300] if inv > 0 else inv * md.ask[s + 300]) * lot
        assert np.isclose(val + final_liq, o1['pnl_usd'][b].sum(), atol=1e-6), (b, val + final_liq, o1['pnl_usd'][b].sum())

def test_no_lookahead():
    """Changing data strictly after the decision's bin (mid[k+1:], trades >= k+1) must not change actions up to k."""
    md = rand_md(); md2 = rand_md()
    cut = 120
    md2.mid = md.mid.copy(); md2.mid[cut + 1:] += 5
    md2.bid = md.bid.copy(); md2.bid[cut + 1:] += 5; md2.ask = md.ask.copy(); md2.ask[cut + 1:] += 5
    # policy uses only obs/ctx; record ctx['mid'] and inv per tick
    def rec(store):
        def p(obs, ctx):
            store.append((ctx['mid'].copy(), ctx['inv'].copy())); return np.full((len(obs), 2), .3)
        return p
    s1, s2 = [], []
    starts = np.array([0]); cfg = SimCfg(T=300)
    rollout(md, starts, rec(s1), cfg); rollout(md2, starts, rec(s2), cfg)
    for j in range(cut + 1):   # decisions at ticks <= cut identical (they see data <= tick, fills in bin <= cut use mid[cut+1] only for pnl)
        assert np.array_equal(s1[j][0], s2[j][0])
        if j <= cut: assert np.array_equal(s1[j][1], s2[j][1])

def test_rewards_formula():
    md = fake_md([100, 100, 100.0, 100.0]); cfg = SimCfg(T=2, omega=10)
    md.tmin[0] = 99.0                                   # bid fills at bid quote
    md.mid[1] = 101.0; md.bid[1] = 100.9; md.ask[1] = 101.1; md.mid[2] = 101.0; md.bid[2] = 100.9; md.ask[2] = 101.1
    o = rollout(md, np.array([0]), const(0.0, 0.0), cfg)
    # tick0: flat, spread 0 -> bid=ask=mid=100; bid fill at 100 (tmin 99<=100); ask needs tmax>=100 : none
    lot = LOT['BTC']; sc = 1e4 / (lot * 100.0)
    tp0 = (101 - 100) * lot * sc
    assert np.isclose(o['tp'][0, 0], tp0, rtol=1e-5) and np.isclose(o['dp'][0, 0], tp0 - 0.5 * tp0, rtol=1e-5)
    assert np.isclose(o['ip'][0, 0], 0.01 * 1)


def test_side_aware_market_arrays():
    """tmin only from sell-aggressor prints, tmax only from buy-aggressor prints (real day, checked against raw cache)."""
    from src.research.logged_offline.market import MarketDay, CACHE
    md = MarketDay('BTC', '2025-12-10'); z = np.load(CACHE / '2025-12-10_BTC.npz')
    ptr, px, sd = z['tr_ptr'], z['tr_px'], z['tr_side']
    for k in np.nonzero(np.diff(ptr) > 0)[0][:2000:37]:
        p, s = px[ptr[k]:ptr[k + 1]], sd[ptr[k]:ptr[k + 1]]
        assert md.tmin[k] == (p[s < 0].min() if (s < 0).any() else np.inf)
        assert md.tmax[k] == (p[s > 0].max() if (s > 0).any() else -np.inf)

def test_random_initial_inventory():
    md = rand_md(); cfg = SimCfg(T=300, omega=10, eta=0.0, zeta=0.0)
    inv0 = np.array([7., -10., 0.])
    seen = []
    def pol(obs, ctx):
        seen.append(ctx['inv'].copy()); return np.full((len(obs), 2), [0., .5])
    o = rollout(md, np.array([0, 5, 10]), pol, cfg, inv0=inv0)
    assert np.array_equal(seen[0], inv0) and np.array_equal(o['inv0'], inv0)
    assert np.abs(o['inv_end']).max() <= 10                    # cap holds from a start at the cap
    # value identity with initial inventory: pnl = inv0*(m_end - m_0) + cash flows - liquidation
    assert (o['inv_end'][1] >= -10).all()

def test_pnl_identity_with_initial_inventory():
    md = rand_md(); cfg = SimCfg(T=300, omega=10, eta=0.0, zeta=0.0); lot = LOT['BTC']
    starts = np.array([0, 50]); inv0 = np.array([6., -4.])
    pol = lambda obs, ctx: np.tile([.3, .02], (len(obs), 1))
    o = rollout(md, starts, pol, cfg, inv0=inv0)
    for b, s in enumerate(starts):
        inv = inv0[b]; val = 0.0
        for j in range(300):
            k = s + j
            bq, aq = quotes(np.array([md.mid[k]]), np.array([inv]), o['a1'][b, j], o['a2'][b, j], *SC['BTC'])
            fb, fa, bp, ap = step_fills(bq, aq, np.array([inv]), md.tmin[k], md.tmax[k], md.bid[k], md.ask[k], 10)
            val += (-bp[0] * fb[0] + ap[0] * fa[0]) * lot; inv += int(fb[0]) - int(fa[0])
        end = s + 300
        liq = (inv * md.bid[end] if inv > 0 else inv * md.ask[end]) * lot
        total = val + liq - inv0[b] * md.mid[s] * lot + (inv0[b] - inv0[b]) * 0
        # value change = final wealth - initial wealth(inv0*mid0*lot)
        assert np.isclose(total, o['pnl_usd'][b].sum(), atol=1e-6), (total, o['pnl_usd'][b].sum())


def test_embedding_causality_and_alignment():
    """Perturb snapshots strictly after tick K: embeddings at ticks <= K must be unchanged; embedding index = window's last tick."""
    import torch
    from src.agents import encoder_bridge as eb
    from src.research.logged_offline.market import ENC_CKPT
    enc = eb.load_encoder(ENC_CKPT, 'cpu'); m, sd, smax = eb.get_size_scaler('BTC')
    df = eb.load_day_coin('2025-12-10', 'BTC').iloc[:400].copy()
    df2 = df.copy(); K = 250
    num = [c for c in df2.columns if c.endswith(tuple('0123456789')) and c != 'date']
    df2.iloc[K + 1:, [df2.columns.get_loc(c) for c in num]] *= 1.37
    orig = eb.load_day_coin
    try:
        eb.load_day_coin = lambda d, c: df; e1 = eb.per_second_embeddings(enc, '2025-12-10', 'BTC', m, sd, size_max=smax)
        eb.load_day_coin = lambda d, c: df2; e2 = eb.per_second_embeddings(enc, '2025-12-10', 'BTC', m, sd, size_max=smax)
    finally:
        eb.load_day_coin = orig
    a1 = np.stack(e1.to_numpy()); a2 = np.stack(e2.to_numpy())
    idx = e1.index; t_K = pd.Timestamp(df.tick_time.iloc[K]); ok = idx <= t_K
    assert ok.sum() > 100 and np.array_equal(a1[ok], a2[ok])          # unchanged at ticks <= K
    assert not np.array_equal(a1[~ok], a2[~ok])                        # sanity: future ticks did change
    assert idx[0] == pd.Timestamp(df.tick_time.iloc[eb.WINDOW - 1])   # indexed by window's LAST tick
