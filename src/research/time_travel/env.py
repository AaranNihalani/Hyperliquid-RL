"""Market-making environment on a Day event stream with sequential or time-jump dynamics.

Units: prices in ticks, inventory in lots, rewards in lot*ticks (=1 for one lot moving one tick).
Actions: 0:(1,1) 1:(1,2) 2:(2,1) 3:(2,2) [buy level, sell level], 4: liquidate.
"""
import numpy as np
from .timeindex import (popcount, B1P, B1M, B2P, B2M, S1P, S1M, S2P, S2M)

ACTIONS = [(1, 1), (1, 2), (2, 1), (2, 2), None]
N_ACT = 5
J_EPS = 0.1     # |J| below this many lots counts as zero inventory sign
_BP = {1: B1P, 2: B2P}; _BM = {1: B1M, 2: B2M}
_SP = {1: S1P, 2: S2P}; _SM = {1: S1M, 2: S2M}


class MMEnv:
    def __init__(self, day, latency_s=1.0, mode='seq', max_inv=10.0, dsig_ticks=0.3, rng=None,
                 spread_buckets=4):
        assert mode in ('seq', 'jump')
        self.d, self.l_ns, self.mode = day, int(latency_s * 1e9), mode
        self.max_inv, self.dsig, self.rng = max_inv, dsig_ticks, rng or np.random.default_rng(0)
        self.sb = spread_buckets
        self.n_jumps = 0; self.n_nojump = 0
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, start=0):
        self.j = start
        self.J = 0.0                 # inventory, lots
        self.cash = 0.0              # lot*ticks
        self.pb = self.ps = 0; self.vb = self.vs = 0.0   # agent orders (ticks, lots)
        self.done = False
        self.info = {}

    def state(self):
        d, j = self.d, self.j
        js = 0 if abs(self.J) < J_EPS else (1 if self.J > 0 else -1)
        return (int(d.I[j]) + 1) * (self.sb * 3) + (min(int(d.spread[j]), self.sb) - 1) * 3 + (js + 1)

    n_states = 3 * 4 * 3

    def jsign(self):
        return 0 if abs(self.J) < J_EPS else (1 if self.J > 0 else -1)

    # ------------------------------------------------------------------
    def _queue(self, price, side, j):
        d = self.d
        if side == 'B':
            return 1 if price == d.b1[j] else (2 if price == d.b2[j] else 0)
        return 1 if price == d.c1[j] else (2 if price == d.c2[j] else 0)

    def effective_bits(self, a, j):
        """Effective events (system point of view) the agent must cause at index j."""
        d = self.d
        req = 0
        if a == 4:
            targets = (None, None)
        else:
            targets = ACTIONS[a]
        for side, tgt, price, vol, lot in (('B', targets[0], self.pb, self.vb, 1.0),
                                           ('S', targets[1], self.ps, self.vs, 1.0)):
            plus, minus = (_BP, _BM) if side == 'B' else (_SP, _SM)
            has = vol > 1e-12
            if tgt is None:
                if has:
                    q = self._queue(price, side, j)
                    if q:
                        req |= minus[q]
                continue
            newp = (d.b1[j] if tgt == 1 else d.b2[j]) if side == 'B' else (d.c1[j] if tgt == 1 else d.c2[j])
            if has and price == newp:
                if vol < lot - 1e-12:
                    req |= plus[tgt]           # top-up of a partially filled order
            else:
                if has:
                    q = self._queue(price, side, j)
                    if q:
                        req |= minus[q]        # cancel the stale order
                req |= plus[tgt]               # (re)place at the desired queue
        return req

    def _land(self, j, req):
        d = self.d
        if self.mode == 'seq':
            return j
        tp = d.find_jump(j, req, self.rng, self.dsig)
        if tp is not None:
            self.n_jumps += 1
            return min(tp + d.landing_offset(tp, req), d.N - 2)
        self.n_nojump += 1
        return min(j + popcount(req), d.N - 2)

    # ------------------------------------------------------------------
    def step(self, a):
        d = self.d
        j = self.j
        liq_cost = 0.0
        if abs(self.J) >= self.max_inv:
            a = 4
        if a == 4 and abs(self.J) > 0:
            hs = d.spread[j] / 2.0
            liq_cost = abs(self.J) * hs
            self.cash += self.J * d.mid[j] - liq_cost   # sell J at mid-hs (or buy at mid+hs)
            self.info_liq = (self.J, d.mid[j], hs)
            liq_J = self.J
            self.J = 0.0
        else:
            liq_J = 0.0
        req = self.effective_bits(a, j)
        L = self._land(j, req)
        # (re)place orders anchored at the landing book
        if a == 4:
            self.vb = self.vs = 0.0; self.pb = self.ps = 0
        else:
            kb, ks = ACTIONS[a]
            self.pb = int(d.b1[L] if kb == 1 else d.b2[L]); self.vb = 1.0
            self.ps = int(d.c1[L] if ks == 1 else d.c2[L]); self.vs = 1.0
        jend = int(np.searchsorted(d.t, d.t[L] + self.l_ns))
        if jend >= d.N - 1:
            jend = d.N - 1; self.done = True
        J0, cash0 = self.J, self.cash
        R, sdjdm = self._simulate(L, jend)
        self.info = dict(L=L, jend=jend, req=req, J_L=J0, mid_L=float(d.mid[L]), mid_end=float(d.mid[jend]),
                         cash_delta=self.cash - cash0, sum_dJ_dm=sdjdm, liq_cost=liq_cost,
                         liq_J=liq_J, R_interval=R, a=a)
        self.j = jend
        return R - liq_cost, self.done

    def _fill(self, e, side):
        """Executed volume (lots) of the agent's order on `side` at event e, per the paper's 3 rules."""
        d = self.d
        if side == 'B':
            p, v = self.pb, self.vb
            if v <= 1e-12:
                return 0.0
            if d.c1[e] <= p or (d.typ[e] == 1 and d.tpx[e] < p):
                return v
            if d.typ[e] == 1 and d.tpx[e] == p and d.tside[e] == -1:
                pre = e - 1
                V = d.vb1[pre] if d.b1[pre] == p else (d.vb2[pre] if d.b2[pre] == p else 0.0)
                V = float(V) / d.lot                # historical volume, lots
                return float(min(v, v * (float(d.tsz[e]) / d.lot) / (float(V) + v)))
            return 0.0
        p, v = self.ps, self.vs
        if v <= 1e-12:
            return 0.0
        if d.b1[e] >= p or (d.typ[e] == 1 and d.tpx[e] > p):
            return v
        if d.typ[e] == 1 and d.tpx[e] == p and d.tside[e] == 1:
            pre = e - 1
            V = d.vc1[pre] if d.c1[pre] == p else (d.vc2[pre] if d.c2[pre] == p else 0.0)
            V = float(V) / d.lot
            return float(min(v, v * (float(d.tsz[e]) / d.lot) / (float(V) + v)))
        return 0.0

    def _simulate(self, L, jend):
        """Accumulate rewards over events L+1..jend (fills at event e use mid[e-1])."""
        d = self.d
        R = 0.0; sdjdm = 0.0
        a0 = L
        e_lo = L + 1
        while e_lo <= jend:
            sl = slice(e_lo, jend + 1)
            m = None
            if self.vb > 1e-12:
                p = self.pb
                m = (d.c1[sl] <= p) | ((d.typ[sl] == 1) & ((d.tpx[sl] < p) | ((d.tpx[sl] == p) & (d.tside[sl] == -1))))
            if self.vs > 1e-12:
                p = self.ps
                m2 = (d.b1[sl] >= p) | ((d.typ[sl] == 1) & ((d.tpx[sl] > p) | ((d.tpx[sl] == p) & (d.tside[sl] == 1))))
                m = m2 if m is None else (m | m2)
            if m is None or not m.any():
                break
            e = e_lo + int(np.argmax(m))
            R += self.J * (d.mid[e] - d.mid[a0])
            fb = self._fill(e, 'B'); fs = self._fill(e, 'S')
            mprev = d.mid[e - 1]
            if fb > 0:
                R += fb * (mprev - self.pb)
                self.cash -= fb * self.pb
                self.J += fb; self.vb -= fb
                sdjdm += fb * (d.mid[e] - d.mid[e - 1])
            if fs > 0:
                R += fs * (self.ps - mprev)
                self.cash += fs * self.ps
                self.J -= fs; self.vs -= fs
                sdjdm -= fs * (d.mid[e] - d.mid[e - 1])
            a0 = e
            e_lo = e + 1
        R += self.J * (d.mid[jend] - d.mid[a0])
        return R, sdjdm
