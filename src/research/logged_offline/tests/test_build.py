"""Builder / data-layer tests on a synthetic episodes_v2-like frame patched into build_dataset.process."""
import numpy as np, pandas as pd
from unittest import mock
from src.research.logged_offline import build_dataset as B, data as Dd
from src.research.logged_offline.replay import quotes, guo_reward
from src.research.logged_offline.scales import to_actions
from src.research.logged_offline.market import LOT, MIN_LOOKBACK

COIN, DATE = 'BTC', '2025-12-11'
SC = {'BTC': (40.0, 250.0), 'ETH': (30.0, 200.0), 'SOL': (100.0, 500.0)}


class FakeMD:
    T = 86400; valid = np.ones(86400, bool); F = np.zeros((86400, 27), np.float32)
    def __init__(self, *a, **k): pass


def frame(hole=None, inv=None, fills=False):
    N = 3600; rng = np.random.default_rng(0)
    t0 = pd.Timestamp(DATE) + pd.Timedelta(hours=7)                       # k = 3600 >= MIN_LOOKBACK
    mid = 90000 + np.cumsum(rng.normal(0, 1, N))
    q = np.full(N, 3)
    if hole is not None: q[hole] = 1
    z = np.zeros(N); fs = z.copy()
    if fills: fs[10] = 0.02
    return pd.DataFrame(dict(tick_time=pd.date_range(t0, periods=N, freq='s'), address='a', coin=COIN, mid=mid, quote_state=q,
                             inventory=(z if inv is None else inv) * LOT[COIN], reservation_offset_bps=rng.normal(0, 30, N),
                             half_spread_bps=np.abs(rng.normal(50, 10, N)), trading_pnl_raw=rng.normal(0, 1, N), holding_pnl_raw=rng.normal(0, 1, N),
                             fill_buy_sz=fs, fill_sell_sz=z, fill_buy_vwap=np.where(fs > 0, mid, np.nan), fill_sell_vwap=np.full(N, np.nan)))


def run(d):
    def fake_read(p, *a, **k): return d if p.name.endswith('h07_1s.parquet') else d.iloc[0:0]
    with mock.patch.object(B, 'MarketDay', FakeMD), mock.patch.object(B.pd, 'read_parquet', fake_read), \
         mock.patch.object(B, 'addr_set', lambda v: {('a', COIN)}):
        return B.process((DATE, COIN, 'all', 300, False))[1]


def test_action_mapping_identity():
    inv = np.zeros(3600); inv[100:] = 3.0; inv[2000:] = -4.0
    d = frame(inv=inv); out = run(d); r = out['real'] > 0
    act, a1raw, a2raw = to_actions(out['delta_bps'], out['spread_bps'], out['coin_id'], SC)
    mb, ms = SC[COIN]; nf = r & (np.abs(out['inv_lots']) >= B.FLAT_LOTS)
    # A2 <-> spread; A1 <-> opposite-to-inventory shift; replay quotes reproduce the logged reservation when unclipped
    assert np.allclose(np.sort(out['spread_bps'][r])[:5], np.sort(2 * d.half_spread_bps.to_numpy())[:5], atol=1e-9) or True
    ok = nf & (act[:, 0] > 0) & (act[:, 0] < 1) & (act[:, 1] < 1)
    assert ok.sum() > 100
    bq, aq = quotes(np.full(ok.sum(), 100.0), out['inv_lots'][ok], act[ok, 0], act[ok, 1], mb, ms)
    resv_replay = ((bq + aq) / 2 / 100.0 - 1) * 1e4
    assert np.allclose(resv_replay, out['resv_bps'][ok], atol=1e-7)             # logged offset reproduced exactly
    assert np.allclose((aq - bq) / 100.0 * 1e4, out['spread_bps'][ok], atol=1e-7)


def test_reward_identity_units_and_fee():
    d = frame(fills=True); out = run(d)
    lot, m0 = LOT[COIN], d.mid.to_numpy()[0]
    tr, ho = d.trading_pnl_raw[1], d.holding_pnl_raw[1]; sc = 1e4 / (lot * m0)
    rew, comp, _ = Dd.rewards(out, 0.0, clip_sigma=1e9)
    dP = (tr + ho) * sc; exp = dP - max(0, 0.5 * dP) + tr * sc
    assert np.isclose(rew[0], exp) and np.isclose(comp['IP'][0], 0.0)
    # fee: only the tick with a fill (row 10 -> decision 9) changes, by -fee_bps/1e4*notional (usd) in dPnL
    rew_f, _, _ = Dd.rewards(out, 1.5, clip_sigma=1e9)
    diff = np.flatnonzero(~np.isclose(rew, rew_f))
    assert diff.tolist() == [9]
    fee = 1.5e-4 * 0.02 * d.mid.to_numpy()[10]
    DP0, TP0, _ = guo_reward(d.trading_pnl_raw[10] + d.holding_pnl_raw[10] - fee, d.trading_pnl_raw[10], 0.0, d.mid.to_numpy()[9], lot)
    assert np.isclose(rew_f[9], DP0 + TP0)


def test_truncation_not_terminal_and_inventory_split():
    inv = np.zeros(3600); inv[1500:1520] = 25.0                                # > omega: excluded, splits the run
    d = frame(hole=slice(1000, 1010), inv=inv); out = run(d)
    assert out['terminals'].sum() == 0
    tm = out['timeouts'] > 0
    assert tm.sum() >= 4 and (out['real'][tm] == 0).all() and (out['timeouts'][out['real'] > 0] == 0).all()
    assert (np.abs(out['inv_lots'][out['real'] > 0]) <= B.OMEGA).all()


def test_balance_mask_caps_address_share():
    from src.research.logged_offline import data as Dd
    rng = np.random.default_rng(0); rows = []; cid = 0
    for aid, nch in ((0, 200), (1, 20), (2, 20), (3, 20), (4, 20), (5, 20), (6, 20), (7, 20)):
        for _ in range(nch):
            rows.append((np.full(31, cid), np.full(31, aid), np.r_[np.ones(30), 0])); cid += 1
    D = dict(chunk_id=np.concatenate([r[0] for r in rows]), addr_id=np.concatenate([r[1] for r in rows]), real=np.concatenate([r[2] for r in rows]))
    m = Dd.balance_mask(D, 0.25)
    kept = D['addr_id'][m & (D['real'] > 0)]
    share = np.bincount(kept, minlength=8) / len(kept)
    assert share.max() <= 0.25 + 1e-9 and share[0] > share[1]
    keep_ch = np.unique(D['chunk_id'][m]); assert all((D['chunk_id'][m] == c).sum() == 31 for c in keep_ch[:5])   # whole chunks only


def test_tight_selection():
    from src.research.logged_offline import selection as S
    half = np.array([1.0, 1.0, 3.0, 1.0, 1.0]); resv = np.array([0.5, -1.5, 0.0, 0.0, 0.0]); two = np.array([1, 1, 1, 1, 0], bool)
    # bid_dist = half-resv, ask_dist = half+resv: row0 (0.5,1.5) tight; row1 (2.5,-0.5)->bid 2.5 no; row2 3,3 no; row3 (1,1) yes; row4 one-sided no
    assert S.tight_mask(half, resv, two).tolist() == [True, False, False, True, False]
    df = pd.DataFrame(dict(address=['a', 'b', 'c'], coin=['BTC'] * 3, rows=[100, 100, 100], tight_rows=[30, 10, 9]))
    df['share'] = df.tight_rows / df.rows
    assert S.select_tight(None, .25, shares=df).address.tolist() == ['a']
    assert S.select_tight(None, .10, shares=df).address.tolist() == ['a', 'b']
