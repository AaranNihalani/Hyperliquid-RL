"""Day container + consistent-time-travel jump index (Ragel & Challet, Sec. 3.2-3.3).

Effective-event alphabet (signs only, as in the paper), one bit each:
  0:+1B 1:-1B 2:+2B 3:-2B 4:+1S 5:-1S 6:+2S 7:-2S 8:spread widens 9:spread narrows
where '+/-kX' is the sign of the volume change at the k-th best price queue of side X
(a new best price counts as +1, removal of the best queue as -1; k=2 only if the best price
is unchanged).  Trade prints carry no bits (their book effect is a separate book event).
"""
import numpy as np

B1P, B1M, B2P, B2M, S1P, S1M, S2P, S2M, SPU, SPD = [1 << i for i in range(10)]
TNEXT = 20
MIN_SEP = 10          # exclude candidates closer than 10 events to the current index
SP_CAP = 40           # spreads >= 40 ticks share one bucket (pathological, rare)


def popcount(x):
    return bin(int(x)).count('1')


def event_bits(b1, vb1, b2, vb2, c1, vc1, c2, vc2):
    """Vectorised effective-event bits of each event vs the previous one (bits[0]=0)."""
    n = len(b1)
    bits = np.zeros(n, np.uint16)
    if n < 2:
        return bits
    p = slice(0, n - 1); c = slice(1, n)
    db1 = b1[c] - b1[p]; dv1 = vb1[c] - vb1[p]
    db2 = b2[c] - b2[p]; dv2 = vb2[c] - vb2[p]
    dc1 = c1[c] - c1[p]; dw1 = vc1[c] - vc1[p]
    dc2 = c2[c] - c2[p]; dw2 = vc2[c] - vc2[p]
    x = np.zeros(n - 1, np.uint16)
    x |= np.where((db1 > 0) | ((db1 == 0) & (dv1 > 0)), B1P, 0).astype(np.uint16)
    x |= np.where((db1 < 0) | ((db1 == 0) & (dv1 < 0)), B1M, 0).astype(np.uint16)
    x |= np.where((db1 == 0) & ((db2 > 0) | ((db2 == 0) & (dv2 > 0))), B2P, 0).astype(np.uint16)
    x |= np.where((db1 == 0) & ((db2 < 0) | ((db2 == 0) & (dv2 < 0))), B2M, 0).astype(np.uint16)
    x |= np.where((dc1 < 0) | ((dc1 == 0) & (dw1 > 0)), S1P, 0).astype(np.uint16)
    x |= np.where((dc1 > 0) | ((dc1 == 0) & (dw1 < 0)), S1M, 0).astype(np.uint16)
    x |= np.where((dc1 == 0) & ((dc2 < 0) | ((dc2 == 0) & (dw2 > 0))), S2P, 0).astype(np.uint16)
    x |= np.where((dc1 == 0) & ((dc2 > 0) | ((dc2 == 0) & (dw2 < 0))), S2M, 0).astype(np.uint16)
    ds = (c1[c] - b1[c]) - (c1[p] - b1[p])
    x |= np.where(ds > 0, SPU, 0).astype(np.uint16)
    x |= np.where(ds < 0, SPD, 0).astype(np.uint16)
    bits[1:] = x
    return bits


class Day:
    """Event stream of one day plus precomputed time-travel dictionaries."""

    def __init__(self, a, tick=1.0, lot=0.01, tnext=TNEXT, l_max_s=5.0):
        typ = a['typ']
        ok = (a['b1'] > 0) & (a['c1'] > 0) & (a['c1'] > a['b1'])
        self.n_dropped = int((~ok).sum())
        g = lambda k: np.ascontiguousarray(a[k][ok])
        self.t = g('t_ns'); self.typ = g('typ'); self.tpx = g('tpx'); self.tsz = g('tsz'); self.tside = g('tside')
        self.b1, self.b2, self.c1, self.c2 = g('b1'), g('b2'), g('c1'), g('c2')
        self.vb1, self.vb2, self.vc1, self.vc2 = g('vb1'), g('vb2'), g('vc1'), g('vc2')
        self.tick, self.lot = float(tick), float(lot)
        self.N = len(self.t)
        self.mid = (self.b1 + self.c1).astype(np.float64) / 2.0
        self.spread = (self.c1 - self.b1).astype(np.int64)
        d = self.vb1 - self.vc1
        self.I = np.sign(d).astype(np.int8)
        bits = event_bits(self.b1, self.vb1, self.b2, self.vb2, self.c1, self.vc1, self.c2, self.vc2)
        bits[self.typ == 1] = 0
        self.bits = bits
        win = np.zeros(self.N, np.uint16)
        for k in range(1, tnext + 1):
            win[:self.N - k] |= bits[k:]
        self.win = win
        self.tnext = tnext
        # candidate landing must leave room for the latency interval after the jump
        self.idx_max = int(np.searchsorted(self.t, self.t[-1] - int(l_max_s * 1e9)) - tnext - 2)
        self.groups = {}
        idx = np.arange(0, self.idx_max, dtype=np.int32)
        key_s = np.clip(self.spread[:self.idx_max], 0, SP_CAP)
        for i_ in (-1, 0, 1):
            for s_ in np.unique(key_s):
                m = (self.I[:self.idx_max] == i_) & (key_s == s_)
                if m.any():
                    self.groups[(i_, int(s_))] = idx[m]
        self._cache = {}

    @classmethod
    def load(cls, path, **kw):
        z = np.load(path)
        return cls({k: z[k] for k in z.files}, tick=float(z['tick']), **kw)

    # ---- jump index ---------------------------------------------------
    def _spreads_allowed(self, s, dsig_ticks):
        lo = int(np.floor(s - dsig_ticks + 1e-9)) if dsig_ticks > 0 else s
        out = []
        for s2 in range(max(1, s - int(np.ceil(dsig_ticks)) - 1), s + int(np.ceil(dsig_ticks)) + 2):
            if abs(s2 - s) < dsig_ticks or s2 == s:
                out.append(s2)
        return sorted(set(out))

    def candidates_array(self, I, s, req, dsig_ticks):
        """All admissible jump times for (imbalance sign, spread, required effective events)."""
        key = (I, s, req, dsig_ticks)
        arr = self._cache.get(key)
        if arr is None:
            parts = []
            for s2 in self._spreads_allowed(min(s, SP_CAP), dsig_ticks):
                g = self.groups.get((I, s2))
                if g is None:
                    continue
                parts.append(g if req == 0 else g[(self.win[g] & req) == req])
            arr = np.concatenate(parts) if parts else np.empty(0, np.int32)
            self._cache[key] = arr
        return arr

    def find_jump(self, j, req, rng, dsig_ticks=0.3, tries=24):
        """Return t' (int) or None.  Uniform among candidates with same (I, spread within
        dsig), whose next-Tnext events contain all `req` effective events, and |t'-j|>=MIN_SEP.
        Rejection-samples the base (I,spread) dictionary; falls back to the materialised
        intersection (cached) when the acceptance rate is small."""
        I = int(self.I[j]); s = int(self.spread[j])
        sp = self._spreads_allowed(min(s, SP_CAP), dsig_ticks)
        if len(sp) == 1:
            base = self.groups.get((I, sp[0]))
            if base is None or len(base) == 0:
                return None
            for _ in range(tries):
                c = int(base[rng.integers(len(base))])
                if abs(c - j) >= MIN_SEP and (req == 0 or (int(self.win[c]) & req) == req):
                    return c
        arr = self.candidates_array(I, s, req, dsig_ticks)
        if len(arr) == 0:
            return None
        for _ in range(8):
            c = int(arr[rng.integers(len(arr))])
            if abs(c - j) >= MIN_SEP:
                return c
        arr2 = arr[np.abs(arr.astype(np.int64) - j) >= MIN_SEP]
        if len(arr2) == 0:
            return None
        return int(arr2[rng.integers(len(arr2))])

    def landing_offset(self, tp, req):
        """Smallest k such that events tp+1..tp+k contain all effective events in req."""
        if req == 0:
            return 0
        seg = np.bitwise_or.accumulate(self.bits[tp + 1: tp + 1 + self.tnext])
        hit = np.flatnonzero((seg & req) == req)
        return int(hit[0]) + 1 if len(hit) else self.tnext
