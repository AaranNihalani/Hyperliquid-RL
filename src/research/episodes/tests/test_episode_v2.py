"""Tests for src/research/episodes/episode_construction_v2.py. Run: pytest src/research/episodes/tests -q"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from src.research.episodes import episode_construction_v2 as E

NS = 1_000_000_000


# ------------------------------------------------------------------ no lookahead (brute force)
def _brute_vol(t_ns, trades, w_min):
    """Independent pure-python re-implementation using only trades with time <= t."""
    def last(x):
        c = [p for (tt, p) in trades if tt <= x]
        return c[-1] if c else np.nan
    n = int(np.ceil(w_min))
    s = 0.0
    for j in range(n):
        a, b = last(t_ns - 60 * NS * j), last(t_ns - 60 * NS * (j + 1))
        s += (np.log(a) - np.log(b)) ** 2
    return np.sqrt(s)


def test_recent_vol_brute_force_and_truncation():
    rng = np.random.default_rng(0)
    n = 4000
    t = np.sort(rng.integers(0, 3 * 3600 * NS, n)).astype(np.int64)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    ticks = np.sort(rng.integers(1500 * NS, 3 * 3600 * NS, 40)).astype(np.int64)
    full = E.trailing_vol(ticks, t, px, 10.4)
    for i, tk in enumerate(ticks):
        # (a) brute force from raw data <= t
        assert full[i] == pytest.approx(_brute_vol(tk, list(zip(t, px)), 10.4), rel=1e-12, nan_ok=True)
        # (b) truncating ALL data after t must not change the value (no future information used)
        m = t <= tk
        trunc = E.trailing_vol(np.array([tk]), t[m], px[m], 10.4)[0]
        assert trunc == pytest.approx(full[i], rel=1e-12, nan_ok=True)
        # (c) corrupting data after t must not change the value
        px2 = px.copy(); px2[~m] *= 7.0
        assert E.trailing_vol(np.array([tk]), t, px2, 10.4)[0] == pytest.approx(full[i], rel=1e-12, nan_ok=True)


def test_last_trade_px_is_causal_within_second():
    t = np.array([1.5 * NS, 2.2 * NS], dtype=np.int64)
    px = np.array([10.0, 11.0])
    # a trade at 1.5 s must NOT be visible at tick 1 s (old resample-label bug), only from 2 s on
    got = E.last_trade_px_at(np.array([1 * NS, 2 * NS, 3 * NS], dtype=np.int64), t, px)
    assert np.isnan(got[0]) and got[1] == 10.0 and got[2] == 11.0


def test_recent_intensity_brute_force_and_truncation():
    rng = np.random.default_rng(1)
    base = 1_000_000
    ev_ns = np.sort(rng.integers(base * NS, (base + 5000) * NS, 20000)).astype(np.int64)
    bins = -((-ev_ns) // NS) - base
    counts = np.bincount(bins, minlength=5001)
    W = 624
    for tk in rng.integers(base + 700, base + 4999, 30):
        cum = np.cumsum(counts)
        got = E.trailing_intensity(np.array([tk]), cum, base, W)[0]
        brute = ((ev_ns > (tk - W) * NS) & (ev_ns <= tk * NS)).sum()
        assert got == brute
        # events after t do not matter
        keep = ev_ns <= tk * NS
        c2 = np.bincount(-((-ev_ns[keep]) // NS) - base, minlength=5001)
        assert E.trailing_intensity(np.array([tk]), np.cumsum(c2), base, W)[0] == brute


# ------------------------------------------------------------------ quote reconstruction
def _rq(rows, ticks):
    a = pd.DataFrame(rows, columns=['ts', 'st', 'ask', 'px', 'sz', 'oid', 'trig', 'tif'])
    return E.reconstruct_quotes(a.ts.values * NS, a.st.values, a.ask.values.astype(bool), a.px.values.astype(float),
                                a.sz.values.astype(float), a.oid.values, a.trig.values.astype(bool),
                                np.array(ticks, dtype=np.int64) * NS, a.tif.values)


def test_quote_reconstruction_hand_checked():
    rows = [  # ts, status, isAsk, px, sz, oid, trigger, tif
        (1, 1, 0, 100.0, 5.0, 1, 0, 0),    # bid 100 x5
        (1, 1, 1, 102.0, 4.0, 2, 0, 0),    # ask 102 x4
        (2, 1, 0, 101.0, 3.0, 3, 0, 0),    # better bid 101 x3
        (3, 5, 0, 101.0, 1.0, 3, 0, 0),    # partial fill: 1 remaining
        (4, 5, 0, 101.0, 0.0, 3, 0, 0),    # full fill -> gone, best bid back to 100
        (5, 1, 1, 101.5, 2.0, 4, 0, 0),    # ask 101.5
        (5, 1, 1, 101.5, 1.0, 5, 0, 0),    # same level, size aggregates to 3
        (6, 2, 1, 101.5, 1.0, 5, 0, 0),    # cancel one -> size 2
        (7, 1, 0, 100.5, 9.0, 6, 0, 2),    # IOC never rests
        (8, 1, 0, 99.0, 9.0, 7, 1, 0),     # trigger order never rests
        (9, 2, 0, 100.0, 5.0, 1, 0, 0),    # cancel bid 100 -> no bids
        (10, 2, 1, 999.0, 1.0, 99, 0, 0),  # cancel of unknown oid ignored
    ]
    r = _rq(rows, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    bp, bs, ap, asz = r
    assert np.isnan(bp[0]) and np.isnan(ap[0])
    assert (bp[1], bs[1], ap[1], asz[1]) == (100.0, 5.0, 102.0, 4.0)
    assert (bp[2], bs[2]) == (101.0, 3.0)
    assert (bp[3], bs[3]) == (101.0, 1.0)
    assert (bp[4], bs[4]) == (100.0, 5.0)
    assert (ap[5], asz[5]) == (101.5, 3.0)
    assert (ap[6], asz[6]) == (101.5, 2.0)
    assert (bp[7], bp[8]) == (100.0, 100.0)             # IOC / trigger never shown
    assert np.isnan(bp[9]) and ap[9] == 101.5           # bid cancelled, ask side intact
    assert np.isnan(bp[10]) and ap[10] == 101.5


def test_quote_state_asof_semantics():
    # event at exactly t is visible at t; event after t is not
    r = _rq([(5, 1, 0, 50.0, 1.0, 1, 0, 0)], [4, 5, 6])
    assert np.isnan(r[0][0]) and r[0][1] == 50.0 and r[0][2] == 50.0


def test_ioc_partial_fill_remainder_not_live_real_data():
    """Real case (SOL 2025-12-11, address 0xecb63c..): IOC order 265484550741 opened 0.27, filled 0.11,
    remainder silently cancelled (no status event). It must not appear as a stale resting ask."""
    fp = E.ORDERS / '20251211' / 'sol_02.data.gz'
    if not fp.exists():
        pytest.skip('raw data not available')
    umap = pd.read_csv(E.MAPDIR / 'users.csv', header=None, names=['a', 'id'])
    uid = umap.loc[umap.a == '0xecb63caa47c7c4e77f60f1ce858cf28dc2b82b00', 'id'].iloc[0]
    _, ev = E.read_status_hour('2025-12-11', 'SOL', 2, np.array([uid]))
    m = ev['oid'] == 265484550741
    assert m.sum() == 2 and ev['tif'][m][0] == 2
    tick = np.array([int(ev['ts'][m][0]) + 10 * NS])
    only = {k: v[m] for k, v in ev.items()}
    ap = E.reconstruct_quotes(only['ts'], only['st'], only['ask'], only['px'], only['sz'], only['oid'],
                              only['trig'], tick, only['tif'])[2]
    assert np.isnan(ap[0])


# ------------------------------------------------------------------ inventory / PnL identities
def _synthetic_day(seed=0):
    rng = np.random.default_rng(seed)
    n = E.DAY_S
    mid = 100 + np.cumsum(rng.normal(0, 0.01, n))
    t0 = 0
    m = 3000
    k_t = np.sort(rng.integers(1, n * NS, m)).astype(np.int64)      # fill times
    px = mid[np.minimum(k_t // NS, n - 1)] + rng.normal(0, 0.02, m)
    sz = rng.uniform(0.1, 2, m)
    is_buy = rng.random(m) < 0.5
    return mid, k_t, px, sz, is_buy


def test_inventory_identity_and_reset():
    mid, k_t, px, sz, is_buy = _synthetic_day()
    buy_sz, sell_sz, buy_nt, sell_nt = E.fill_arrays(0, k_t, px, sz, is_buy)
    inv, trading, holding, fee = E.account(mid, buy_sz, sell_sz, buy_nt, sell_nt)
    for h in range(24):
        sl = slice(h * 3600, (h + 1) * 3600)
        assert inv[sl][-1] == pytest.approx(buy_sz[sl].sum() - sell_sz[sl].sum(), abs=1e-9)
        assert buy_sz[h * 3600] == 0 and sell_sz[h * 3600] == 0      # row 0 of an hour has no fills
        assert holding[h * 3600] == 0
    # cumulative units, not notional/mid: inventory is independent of the price path
    inv2, *_ = E.account(mid * 3, buy_sz, sell_sz, buy_nt, sell_nt)
    assert np.allclose(inv, inv2)


def test_pnl_identity_marked_value():
    mid, k_t, px, sz, is_buy = _synthetic_day(1)
    buy_sz, sell_sz, buy_nt, sell_nt = E.fill_arrays(0, k_t, px, sz, is_buy)
    inv, trading, holding, fee = E.account(mid, buy_sz, sell_sz, buy_nt, sell_nt)
    cash = np.cumsum((sell_nt - buy_nt).reshape(-1, 3600), axis=1)
    inv_h = inv.reshape(-1, 3600)
    value = inv_h * mid.reshape(-1, 3600) + cash
    dvalue = np.diff(value, axis=1)
    pnl = (trading + holding).reshape(-1, 3600)[:, 1:]
    assert np.allclose(dvalue, pnl, atol=1e-8)
    assert np.allclose(fee, E.FEE_BPS / 1e4 * (buy_nt + sell_nt))


def test_fill_bucket_is_right_closed():
    # fill at tick 5 s -> row 5; 5.000000001 s -> row 6; (3598,3599] -> row 3599; (3599,3600] dropped
    t = np.array([5 * NS, 5 * NS + 1, 3599 * NS - 5, 3600 * NS - 5], dtype=np.int64)
    b, s, bn, sn = E.fill_arrays(0, t, np.ones(4), np.ones(4), np.ones(4, bool))
    assert b[5] == 1 and b[6] == 1 and b[3600] == 0 and b[3599] == 1 and b.sum() == 3


# ------------------------------------------------------------------ real output sanity (if built)
def test_real_output_identities_if_built():
    files = sorted(E.OUT_DIR.glob('2025-12-11_SOL_h12_1s.parquet'))
    if not files:
        pytest.skip('episodes_v2 not built')
    df = pd.read_parquet(files[0])
    for ep, g in df.groupby('episode_id'):
        assert g['time_in_episode_s'].iloc[0] == 0 and len(g) == 3600
        assert g['inventory'].iloc[0] == 0
        assert g['inventory'].iloc[-1] == pytest.approx(g['fill_buy_sz'].sum() - g['fill_sell_sz'].sum(), abs=1e-6)
        cash = np.cumsum(g['fill_sell_sz'].fillna(0).values * g['fill_sell_vwap'].fillna(0).values
                         - g['fill_buy_sz'].values * g['fill_buy_vwap'].fillna(0).values)
        value = g['inventory'].values * g['mid'].values + cash
        pnl = (g['trading_pnl_raw'] + g['holding_pnl_raw']).values[1:]
        assert np.allclose(np.diff(value), pnl, atol=1e-6)
    two = df['quote_state'] == 3
    assert df.loc[~two, ['reservation_offset_bps', 'half_spread_bps']].isna().all().all()
    assert (df.loc[two, 'half_spread_bps'] >= 0).all()
