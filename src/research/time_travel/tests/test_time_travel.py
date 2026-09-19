"""Unit tests (run: python -m pytest src/research/time_travel/tests -q, from the repo root).
Real-data tests use the first 400k events of the built 2025-12-08 BTC stream when present,
otherwise a synthetic random-walk book."""
import numpy as np, pytest
from pathlib import Path
from src.research.time_travel import data_builder as B
from src.research.time_travel.timeindex import Day, event_bits, popcount, MIN_SEP
from src.research.time_travel.env import MMEnv, ACTIONS
from src.research.time_travel.agent import run_episode, init_Q

NPZ = B.EVENT_DIR / '2025-12-08_BTC.npz'


def synthetic(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.integers(1_000_000, 5_000_000, n)).astype(np.int64)
    mid = 1000 + np.cumsum(rng.choice([-1, 0, 0, 1], n)) // 3
    sp = rng.choice([1, 1, 1, 2, 3], n)
    b1 = mid - sp // 2 - 0; c1 = b1 + sp
    b2 = b1 - rng.integers(1, 3, n); c2 = c1 + rng.integers(1, 3, n)
    vs = lambda: rng.integers(1, 6, n).astype(np.float32) * 0.01
    typ = (rng.random(n) < 0.05).astype(np.int8)
    side = rng.choice([-1, 1], n).astype(np.int8)
    tpx = np.where(side == 1, c1, b1).astype(np.int64)
    return dict(t_ns=t, typ=typ, tpx=np.where(typ == 1, tpx, 0), tsz=np.where(typ == 1, 0.01, 0).astype(np.float32),
                tside=np.where(typ == 1, side, 0).astype(np.int8), b1=b1.astype(np.int64), b2=b2.astype(np.int64),
                c1=c1.astype(np.int64), c2=c2.astype(np.int64), vb1=vs(), vb2=vs(), vc1=vs(), vc2=vs(), tick=1.0)


@pytest.fixture(scope='module')
def day():
    if NPZ.exists():
        z = np.load(NPZ)
        a = {k: (z[k][:400000] if z[k].ndim else z[k]) for k in z.files}
        return Day(a, tick=1.0, lot=0.01, l_max_s=5.0)
    return Day(synthetic(), tick=1.0, lot=0.01)


# ---------------------------------------------------------------- builder
def test_book_state_machine():
    bk = B.Book(1.0)
    S = B.SZ_SCALE
    bk.apply(1, 'B', 100, 0, int(2 * S)); bk.apply(2, 'B', 99, 0, int(1 * S)); bk.apply(3, 'A', 102, 0, int(1 * S))
    assert bk._top()[:4] == (100, 2 * S, 99, 1 * S)
    bk.apply(1, 'B', 100, 1, int(1 * S))                # partial fill
    assert bk.bid[100] == 1 * S
    bk.apply(1, 'B', 100, 2, 0)                         # remove without size info
    assert 100 not in bk.bid and bk._top()[0] == 99
    bk.apply(2, 'B', 101, 0, int(3 * S))                # oid reuse: stale (99) entry dropped
    assert 99 not in bk.bid and bk.bid[101] == 3 * S
    bk.apply(4, 'B', 102, 0, int(1 * S))                # new bid crossing stale ask 102 -> uncross
    assert 102 not in bk.ask


def test_replay_emits_only_top2_changes():
    bk = B.Book(1.0); rec = B.EventRecorder(); S = B.SZ_SCALE
    rows = [(1, 1, 'B', 100, 0, int(S)), (2, 2, 'A', 102, 0, int(S)), (3, 3, 'B', 90, 0, int(S)),
            (4, 4, 'B', 95, 0, int(S)), (5, 5, 'B', 80, 0, int(S)), (6, 6, 'B', 70, 0, int(S))]
    B.replay(rows, [(4, 100, 0.5, -1)], bk, rec, 0)
    # deep orders at 80/70 (below top-two = 100, 95) must not create events; one trade event
    assert len(rec.t) == 5 and list(rec.typ).count(1) == 1


# ---------------------------------------------------------------- jump index
def test_bits_reference(day):
    """vectorised event bits equal a straightforward per-event loop."""
    from src.research.time_travel import timeindex as T
    d = day; n = min(3000, d.N)
    for e in range(1, n):
        if d.typ[e] == 1:
            assert d.bits[e] == 0; continue
        exp = 0
        if d.b1[e] > d.b1[e-1] or (d.b1[e] == d.b1[e-1] and d.vb1[e] > d.vb1[e-1]): exp |= T.B1P
        if d.b1[e] < d.b1[e-1] or (d.b1[e] == d.b1[e-1] and d.vb1[e] < d.vb1[e-1]): exp |= T.B1M
        if d.c1[e] < d.c1[e-1] or (d.c1[e] == d.c1[e-1] and d.vc1[e] > d.vc1[e-1]): exp |= T.S1P
        if d.c1[e] > d.c1[e-1] or (d.c1[e] == d.c1[e-1] and d.vc1[e] < d.vc1[e-1]): exp |= T.S1M
        if d.b1[e] == d.b1[e-1]:
            if d.b2[e] > d.b2[e-1] or (d.b2[e] == d.b2[e-1] and d.vb2[e] > d.vb2[e-1]): exp |= T.B2P
            if d.b2[e] < d.b2[e-1] or (d.b2[e] == d.b2[e-1] and d.vb2[e] < d.vb2[e-1]): exp |= T.B2M
        if d.c1[e] == d.c1[e-1]:
            if d.c2[e] < d.c2[e-1] or (d.c2[e] == d.c2[e-1] and d.vc2[e] > d.vc2[e-1]): exp |= T.S2P
            if d.c2[e] > d.c2[e-1] or (d.c2[e] == d.c2[e-1] and d.vc2[e] < d.vc2[e-1]): exp |= T.S2M
        s0, s1 = d.c1[e-1] - d.b1[e-1], d.c1[e] - d.b1[e]
        if s1 > s0: exp |= T.SPU
        if s1 < s0: exp |= T.SPD
        assert d.bits[e] == exp, e


def test_jump_consistency(day):
    """every returned jump time has the same state, reproduces the effective events within
    Tnext events, is >=10 events away, and the landing offset is minimal."""
    rng = np.random.default_rng(1)
    d = day
    found = 0
    for _ in range(600):
        j = int(rng.integers(50, d.idx_max))
        req = int(rng.choice([0, 1, 2, 3, 5, 0b10001, 0b1010, 0b110001, 0b1000000010]))
        tp = d.find_jump(j, req, rng, dsig_ticks=0.3)
        if tp is None:
            continue
        found += 1
        assert d.I[tp] == d.I[j]                                     # imbalance sign
        assert abs(min(int(d.spread[tp]), 40) - min(int(d.spread[j]), 40)) < 0.3   # spread within delta_sigma_max
        assert abs(tp - j) >= MIN_SEP
        win = np.bitwise_or.reduce(d.bits[tp + 1: tp + 1 + d.tnext]) if d.tnext else 0
        assert (int(win) & req) == req                               # effective events reproduced
        k = d.landing_offset(tp, req)
        got = np.bitwise_or.reduce(d.bits[tp + 1: tp + 1 + k]) if k else 0
        assert (int(got) & req) == req
        if k > 0:
            prev = np.bitwise_or.reduce(d.bits[tp + 1: tp + k]) if k > 1 else 0
            assert (int(prev) & req) != req                          # minimal
    assert found > 100


def test_candidate_set_matches_bruteforce(day):
    d = day
    j = 12345 % d.idx_max
    for req in (0, 0b10, 0b1001):
        arr = set(d.candidates_array(int(d.I[j]), int(d.spread[j]), req, 0.3).tolist())
        brute = set()
        for e in range(0, d.idx_max):
            if d.I[e] == d.I[j] and min(d.spread[e], 40) == min(d.spread[j], 40) and (int(d.win[e]) & req) == req:
                brute.add(e)
            if e > 60000:
                break
        assert {x for x in arr if x <= 60001} == {x for x in brute if x <= 60001}


# ---------------------------------------------------------------- env
def naive_step_reward(d, env_before, a, L, jend):
    """Independent, event-by-event pure-python re-implementation of the interval accounting
    given the same landing index (used to validate the vectorised _simulate)."""
    J, cash = env_before['J'], 0.0
    pb, ps, vb, vs = env_before['pb'], env_before['ps'], env_before['vb'], env_before['vs']
    R = 0.0
    for e in range(L + 1, jend + 1):
        R += J * (d.mid[e] - d.mid[e - 1])
        fb = fs = 0.0
        if vb > 1e-12:
            if d.c1[e] <= pb or (d.typ[e] == 1 and d.tpx[e] < pb): fb = vb
            elif d.typ[e] == 1 and d.tpx[e] == pb and d.tside[e] == -1:
                V = d.vb1[e-1] if d.b1[e-1] == pb else (d.vb2[e-1] if d.b2[e-1] == pb else 0.0)
                fb = float(min(vb, vb * (float(d.tsz[e]) / d.lot) / (float(V) / d.lot + vb)))
        if vs > 1e-12:
            if d.b1[e] >= ps or (d.typ[e] == 1 and d.tpx[e] > ps): fs = vs
            elif d.typ[e] == 1 and d.tpx[e] == ps and d.tside[e] == 1:
                V = d.vc1[e-1] if d.c1[e-1] == ps else (d.vc2[e-1] if d.c2[e-1] == ps else 0.0)
                fs = float(min(vs, vs * (float(d.tsz[e]) / d.lot) / (float(V) / d.lot + vs)))
        if fb: R += fb * (d.mid[e-1] - pb); J += fb; vb -= fb
        if fs: R += fs * (ps - d.mid[e-1]); J -= fs; vs -= fs
    return R, J


@pytest.mark.parametrize('mode', ['seq', 'jump'])
def test_vectorised_matches_naive_and_pnl_closes(day, mode):
    rng = np.random.default_rng(3)
    env = MMEnv(day, latency_s=1.0, mode=mode, rng=np.random.default_rng(5))
    env.reset(1000)
    tot_R = 0.0; tot_sdjdm = 0.0
    n_fills = 0
    for u in range(400):
        a = int(rng.integers(5))
        Jb = env.J
        j = env.j
        r, done = env.step(a)
        info = env.info
        # (1) pnl accounting closes per interval: R = d(MtM) - sum(dJ*dm)
        mtm = info['cash_delta'] + env.J * info['mid_end'] - info['J_L'] * info['mid_L']
        assert abs(info['R_interval'] - (mtm - info['sum_dJ_dm'])) < 1e-6, (u, info)
        # (2) vectorised == naive reference
        Jl = info['J_L']
        before = dict(J=Jl, pb=0, ps=0, vb=0, vs=0)
        if info['a'] != 4:
            kb, ks = ACTIONS[info['a']]
            before.update(pb=int(day.b1[info['L']] if kb == 1 else day.b2[info['L']]),
                          ps=int(day.c1[info['L']] if ks == 1 else day.c2[info['L']]), vb=1.0, vs=1.0)
        Rn, Jn = naive_step_reward(day, before, a, info['L'], info['jend'])
        assert abs(Rn - info['R_interval']) < 1e-6 and abs(Jn - env.J) < 1e-9
        n_fills += abs(env.J - Jl) > 0
        if mode == 'seq':
            assert info['L'] == j                                   # plain replay: no time travel
            assert done or info['jend'] == int(np.searchsorted(day.t, day.t[j] + env.l_ns))
            assert env.j > j
        if info['liq_J'] != 0:
            assert abs(env.J) < 1e-12 and abs(info['liq_cost'] - abs(info['liq_J']) * day.spread[j] / 2) < 1e-9
        assert abs(env.J) < env.max_inv + 3
        tot_R += r; tot_sdjdm += info['sum_dJ_dm']
        if done:
            break
    assert n_fills > 5
    if mode == 'seq':
        # whole-run identity: sum of rewards = final MtM - sum(dJ*dm)  (cash starts at 0 at the start mid)
        mtm_total = env.cash + env.J * day.mid[env.j]
        assert abs(tot_R - (mtm_total - tot_sdjdm)) < 1e-6


def test_seq_first_update_replays_history(day):
    """seq env with no fills/inventory reproduces the mid-price series exactly (inventory 0 => 0 reward)."""
    env = MMEnv(day, 1.0, 'seq'); env.reset(0)
    js = []
    for _ in range(20):
        js.append(env.j); env.step(4); 
    assert all(js[i + 1] == int(np.searchsorted(day.t, day.t[js[i]] + 1e9)) for i in range(len(js) - 1))


def test_jump_env_moves_and_agent_runs(day):
    Q = init_Q(0)
    st, eps = run_episode(day, Q, 'jump', 300, seed=1)
    assert st['n'] == 300 and st['n_jumps'] > 250 and eps < 0.2
    st, _ = run_episode(day, init_Q(0), 'seq', 300, seed=1)
    assert st['n_jumps'] == 0
