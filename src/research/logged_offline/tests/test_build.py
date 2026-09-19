"""Builder tests on a synthetic episodes_v2-like frame patched into build_dataset.process."""
import numpy as np, pandas as pd
from unittest import mock
from src.research.logged_offline import build_dataset as B
from src.research.sim_offline.sim import MAX_BPS, quotes, SimCfg
from src.research.sim_offline.market import LOT, MIN_LOOKBACK

COIN, DATE = 'BTC', '2025-12-11'


class FakeMD:
    T = 86400; valid = np.ones(86400, bool); F = np.zeros((86400, 27), np.float32)
    def __init__(self, *a, **k): pass


def frame(n=400, hole=None, inv=None):
    t0 = pd.Timestamp(DATE) + pd.Timedelta(hours=6) + pd.Timedelta(seconds=MIN_LOOKBACK + 10)  # hour 06:30+ -> file h07
    t0 = pd.Timestamp(DATE) + pd.Timedelta(hours=7)
    # 1 hour of ticks starting at 07:00 => k = 3600 >= MIN_LOOKBACK
    N = 3600; rng = np.random.default_rng(0)
    mid = 90000 + np.cumsum(rng.normal(0, 1, N)); mb, ms = MAX_BPS[COIN]
    resv = rng.normal(0, 0.3, N); half = np.full(N, 0.4)
    q = np.full(N, 3)
    if hole is not None: q[hole] = 1
    d = pd.DataFrame(dict(tick_time=pd.date_range(t0, periods=N, freq='s'), address='a', coin=COIN, mid=mid, quote_state=q,
                          inventory=(np.zeros(N) if inv is None else inv) * LOT[COIN], reservation_offset_bps=resv, half_spread_bps=half,
                          trading_pnl_raw=rng.normal(0, 1, N), holding_pnl_raw=rng.normal(0, 1, N),
                          fill_buy_sz=np.zeros(N), fill_sell_sz=np.zeros(N)))
    return d


def run(d):
    def fake_read(p, *a, **k): return d if p.name.endswith('h07_1s.parquet') else d.iloc[0:0]
    with mock.patch.object(B, 'MarketDay', FakeMD), mock.patch.object(B.pd, 'read_parquet', fake_read), \
         mock.patch.object(B, 'addr_set', lambda v: {('a', COIN)}):
        return B.process((DATE, COIN, 'all'))[1]


def test_action_mapping_identity():
    inv = np.zeros(3600); inv[100:] = 3.0; inv[2000:] = -4.0
    d = frame(inv=inv); out = run(d); mb, ms = MAX_BPS[COIN]
    assert out is not None
    # recover rows: decision i has real obs; check via sim.quotes: resulting quote centre offset equals the logged reservation when clipped range allows
    r = out['real'] > 0; i = np.flatnonzero(r)
    inv_l = out['inv_lots'][r]; a1 = out['act'][r, 0]; a2 = out['act'][r, 1]
    nf = np.abs(inv_l) >= B.FLAT_LOTS
    assert np.allclose(a2, np.clip(2 * 0.4 / ms, 0, 1))
    mid = 100.0; bq, aq = quotes(np.full(nf.sum(), mid), inv_l[nf], a1[nf], a2[nf], mb, ms)
    resv_sim = ((bq + aq) / 2 / mid - 1) * 1e4
    assert (np.sign(resv_sim) * -np.sign(inv_l[nf]) >= 0).all()          # sim skew opposes inventory
    assert np.allclose(np.abs(resv_sim), a1[nf] * mb, atol=1e-9)


def test_reward_identity_units():
    d = frame(); out = run(d); r = out['real'] > 0
    mid, lot = d.mid.to_numpy(), LOT[COIN]
    # first decision = first row with k>=MIN_LOOKBACK -> row 0 of the hour
    dP = (d.trading_pnl_raw[1] + d.holding_pnl_raw[1]) * 1e4 / (lot * mid[0]); TP = d.trading_pnl_raw[1] * 1e4 / (lot * mid[0])
    exp = dP - max(0, SimCfg.eta * dP) + TP
    assert np.isclose(out['rew'][0], exp) and np.isclose(out['ip'][0], 0.0)


def test_truncation_not_terminal_and_gap_split():
    d = frame(hole=slice(1000, 1010)); out = run(d)
    assert out['terminals'].sum() == 0
    tm = out['timeouts'] > 0
    assert tm.sum() >= 3 and (out['real'][tm] == 0).all()                 # every chunk ends with an extra obs-only row
    assert (out['timeouts'][out['real'] > 0] == 0).all()
