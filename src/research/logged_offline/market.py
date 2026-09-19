"""Per-(coin, day) market arrays on the 1-second grid, all causal.

Tick k <-> time tick_ns[k] (LOB v2 file grid, 06:00 UTC day windows).  Decision at tick k sees:
  * book at tick k (v2 snapshot),
  * OSI features from the guo_control cache, which uses bins strictly BEFORE tick k (re-verified:
    features._win_sum gives sum x[k-w:k]),
  * RV / RSI recomputed here from the CORRECTED v2 mid using ticks <= k (the cache's copy was built from the
    corrupt snapshots).
Fills happen against real trades printed in bin k = [tick k, tick k+1) (cache tr_ptr CSR): tmin[k] = lowest SELL-aggressor px (hits bids), tmax[k] = highest BUY-aggressor px (hits asks).
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
V2 = REPO / 'data/processed/lob_snapshots_highfreq_v2'
CACHE = REPO / 'experiments/guo_control/cache'
COINS = ['BTC', 'ETH', 'SOL']
LOT = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}
MIN_LOOKBACK = 1800
T_EP = 300
STATIC_NAMES = ([f'osi_{c}_{m}_{w}s' for c in ('trade', 'limit', 'cancel') for m in ('vol', 'cnt') for w in (10, 60, 300)]
                + ['rv_5m', 'rv_10m', 'rv_30m', 'rsi_5m', 'rsi_10m', 'rsi_30m', 'spread_bps', 'imb_top', 'imb_depth5'])
N_STATIC = len(STATIC_NAMES)  # 27
IDX_RV5 = STATIC_NAMES.index('rv_5m')


ENC_CKPT = REPO / 'experiments/20260919_103324_lob_encoder_pretrain_paper_zscore_p999norm/encoder_best.pt'
EMB_CACHE = REPO / 'experiments/logged_offline/cache'


def compute_embeddings(coin, date, tick_ns0, T, device='cpu', encoder=None):
    """(T,64) float32; row k = embedding of the window whose LAST tick is k (snapshots <= k only).
    Ticks without a window (first WINDOW-1 s) take the first embedding (bounded warm-up; episodes start >= 1800)."""
    from src.agents.encoder_bridge import load_encoder, per_second_embeddings, get_size_scaler
    enc = encoder or load_encoder(ENC_CKPT, device)
    m, sd, smax = get_size_scaler(coin)
    es = per_second_embeddings(enc, date, coin, m, sd, size_max=smax, device=device)
    pos = ((es.index.to_numpy().astype('datetime64[ns]').astype('int64') - tick_ns0) // 10 ** 9).astype(int)
    emb = np.full((T, 64), np.nan, np.float32)
    emb[pos] = np.stack(es.to_numpy())
    first = pos.min()
    emb[:first] = emb[first]
    # snapshot gaps (if any) are forward-filled, i.e. use the latest window <= k
    import pandas as _pd
    return _pd.DataFrame(emb).ffill().to_numpy().astype(np.float32)


class MarketDay:
    def __init__(self, coin, date, wait=False, poll=60):
        self.coin, self.date = coin, date
        p = V2 / f'{date}_{coin}_1000ms.parquet'
        while wait and not p.exists():
            print(f'waiting for {p.name}', flush=True); time.sleep(poll)
        df = pd.read_parquet(p)
        z = np.load(CACHE / f'{date}_{coin}.npz')
        assert len(df) == len(z['tick_ns']) and int(np.datetime64(df.tick_time.iloc[0], 'ns').astype('int64')) == int(z['tick_ns'][0])
        self.T = T = len(df)
        self.bid = df.bid_px_0.to_numpy(np.float64); self.ask = df.ask_px_0.to_numpy(np.float64)
        ok = (self.ask > self.bid) & np.isfinite(self.bid) & np.isfinite(self.ask)
        self.valid = ok
        self.mid = (self.bid + self.ask) / 2
        mid = pd.Series(np.where(ok, self.mid, np.nan)).ffill().bfill().to_numpy()
        self.mid_f = mid
        # trades per second bin
        ptr, px = z['tr_ptr'], z['tr_px']
        side = z['tr_side']
        kbin = np.repeat(np.arange(T), np.diff(ptr))
        # side-aware: a resting BID is hit only by SELL-aggressor prints, a resting ASK only by BUY-aggressor prints
        self.tmin = np.full(T, np.inf); self.tmax = np.full(T, -np.inf)
        sell = side < 0; buy = side > 0
        np.minimum.at(self.tmin, kbin[sell], px[sell]); np.maximum.at(self.tmax, kbin[buy], px[buy])
        # static causal features
        osi = z['dyn'][:, :18].astype(np.float64)
        ret = np.zeros(T); ret[1:] = np.diff(np.log(mid))
        d = np.zeros(T); d[1:] = np.diff(mid)
        idx = np.arange(T) + 1
        rv, rsi = [], []
        c2 = np.concatenate([[0.0], np.cumsum(ret ** 2)])
        cu = np.concatenate([[0.0], np.cumsum(np.maximum(d, 0))]); cd = np.concatenate([[0.0], np.cumsum(np.maximum(-d, 0))])
        for w in (300, 600, 1800):
            j = np.maximum(idx - w, 0)
            rv.append(np.sqrt(np.maximum(c2[idx] - c2[j], 0)) * 1e4)
            u = cu[idx] - cu[j]; dd = cd[idx] - cd[j]
            rsi.append(np.where(u + dd > 0, u / np.where(u + dd > 0, u + dd, 1), 0.5) - 0.5)
        spread_bps = np.where(ok, (self.ask - self.bid) / np.where(ok, self.mid, 1) * 1e4, np.nan)
        b0, a0 = df.bid_sz_0.to_numpy(np.float64), df.ask_sz_0.to_numpy(np.float64)
        bs = sum(df[f'bid_sz_{i}'].to_numpy(np.float64) for i in range(5)); as_ = sum(df[f'ask_sz_{i}'].to_numpy(np.float64) for i in range(5))
        imb0 = (b0 - a0) / np.where(b0 + a0 > 0, b0 + a0, 1); imb5 = (bs - as_) / np.where(bs + as_ > 0, bs + as_, 1)
        F = np.column_stack([osi] + rv + rsi + [spread_bps, imb0, imb5])
        F = pd.DataFrame(F).ffill().fillna(0).to_numpy()
        self.F = F.astype(np.float32)
        assert self.F.shape[1] == N_STATIC
        self.tick_ns0 = int(z['tick_ns'][0]); self.emb = None

    def load_emb(self, device='cpu'):
        EMB_CACHE.mkdir(parents=True, exist_ok=True)
        p = EMB_CACHE / f'{self.date}_{self.coin}_emb.npy'
        if not p.exists():
            np.save(p, compute_embeddings(self.coin, self.date, self.tick_ns0, self.T, device))
        self.emb = np.load(p); assert self.emb.shape == (self.T, 64) and np.isfinite(self.emb).all()
        return self

    def episode_starts_nonoverlap(self, n, rng):
        """Up to n non-overlapping (gap-free) episode windows, random phase, for evaluation."""
        step = T_EP + 2
        ph = int(rng.integers(0, step))
        cand = np.arange(MIN_LOOKBACK + ph, self.T - T_EP - 1, step)
        bad = np.cumsum(~self.valid)
        cand = cand[(bad[cand + T_EP + 1] - bad[cand]) == 0]
        return rng.permutation(cand)[:n]

    def episode_starts(self, n, rng):
        """Random starts with a full lookback and all book ticks of the episode (+1) valid."""
        bad = np.cumsum(~self.valid)
        cand = np.arange(MIN_LOOKBACK, self.T - T_EP - 1)
        good = cand[(bad[cand + T_EP + 1] - bad[cand]) == 0]
        return rng.choice(good, n, replace=True)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_obs(F, inv, j, coin, T=T_EP, extra=None):
    """[27 static | slog(inv_lots) | t/T | coin onehot(3)] (+ optional (B,d) embedding block `extra`)."""
    B = len(inv)
    oh = np.zeros((B, 3), np.float32); oh[:, COINS.index(coin)] = 1
    cols = [F, slog(inv).astype(np.float32)[:, None], np.full((B, 1), j / T, np.float32), oh]
    if extra is not None:
        cols.append(extra.astype(np.float32))
    return np.concatenate(cols, 1)
