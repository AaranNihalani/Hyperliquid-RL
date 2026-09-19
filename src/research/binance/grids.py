"""Build price grids (UTC days) for Binance aggTrades and Hyperliquid trades / 1s book mid.
Grid time t_k = day_start + k*dt. Value at t_k uses only trades with time <= t_k:
  last  = last trade price with time <= t_k (forward filled)
  vwap  = volume-weighted price over trades in (t_k-dt, t_k], forward filled
  fresh = 1 if >=1 trade in (t_k-dt, t_k]
Also a 10 ms trade-price cross-correlation of returns (clock-offset estimate).
Outputs: data/binance/grids/{venue}_{COIN}_{day}_{dt}.parquet ; data/binance/ccf10/*.npy
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, "src/data")
GR = Path("data/binance/grids"); GR.mkdir(parents=True, exist_ok=True)
CC = Path("data/binance/ccf10"); CC.mkdir(parents=True, exist_ok=True)
DAYS = ["2025-12-15","2025-12-16","2025-12-17","2025-12-18","2025-12-19"]
COINS = ["BTC","ETH","SOL"]

def grid_from_ticks(t_ms, px, sz, day, dt_ms):
    """t_ms int64 epoch ms (sorted), returns DataFrame on the UTC-day grid."""
    d0 = int(pd.Timestamp(day).value // 10**6); n = 86400_000 // dt_ms
    # bin k (1..n) holds trades in (d0+(k-1)dt, d0+k*dt]; grid time = d0+k*dt ; k=0 is the day start
    k = np.ceil((t_ms - d0) / dt_ms).astype(np.int64)
    m = (k >= 0) & (k <= n); k, px, sz = k[m], px[m], sz[m]
    cnt = np.bincount(k, minlength=n+1); v = np.bincount(k, weights=sz, minlength=n+1)
    pv = np.bincount(k, weights=px*sz, minlength=n+1)
    last = np.full(n+1, np.nan)
    last[k] = px            # later trades in same bin overwrite (input sorted by time)
    vwap = np.where(v > 0, pv/np.where(v > 0, v, 1), np.nan)
    idx = pd.to_datetime(d0 + np.arange(n+1)*dt_ms, unit="ms")
    df = pd.DataFrame({"last": last, "vwap": vwap, "vol": v, "fresh": (cnt > 0)}, index=idx)
    df["last"] = df["last"].ffill(); df["vwap"] = df["vwap"].ffill()
    return df

def load_binance(sym, day):
    return pd.read_parquet(f"data/binance/parquet/{sym}USDT_{day}.parquet")

def hl_trades(day):
    from read_data import read_trades
    return read_trades("data/trades", day, coins=COINS)

def hl_mid_day(coin, day):
    """1s book-mid on the UTC day: tail of previous trading-day file + head of this one (grid 00:00..24:00 incl)."""
    p = pd.Timestamp(day); fs = []
    for dd in [p - pd.Timedelta(days=1), p, p + pd.Timedelta(days=1)]:
        f = Path(f"data/processed/lob_snapshots_highfreq_v2/{dd.strftime('%Y-%m-%d')}_{coin}_1000ms.parquet")
        if f.exists(): fs.append(pd.read_parquet(f))
    d = pd.concat(fs).drop_duplicates("tick_time").set_index("tick_time").sort_index()
    lo, hi = p, p + pd.Timedelta(days=1)
    d = d.loc[lo:hi]
    return d

def ccf(a, b, L):
    """corr(a[t], b[t-k]) for k in -L..L (positive k: b leads a). a,b demeaned returns."""
    a = a - a.mean(); b = b - b.mean(); sa = a.std(); sb = b.std(); n = len(a)
    out = []
    for k in range(-L, L+1):
        if k >= 0: x, y = a[k:], b[:n-k]
        else: x, y = a[:n+k], b[-k:]
        out.append(np.dot(x, y)/len(x)/(sa*sb))
    return np.array(out)

def do_day(day):
    ht = hl_trades(day)
    for coin in COINS:
        b = load_binance(coin, day)
        bt = b.transact_time.values; bp = b.price.values; bq = b.quantity.values
        o = np.argsort(bt, kind="stable"); bt, bp, bq = bt[o], bp[o], bq[o]
        h = ht[ht.coin == coin].sort_values("time", kind="stable")
        hms = (h.time.values.astype("datetime64[ns]").astype("int64") // 10**6)  # ms floor
        hp = h.px.values; hq = h.sz.values
        for dt in (100, 1000, 10):
            gb = grid_from_ticks(bt, bp, bq, day, dt); gh = grid_from_ticks(hms, hp, hq, day, dt)
            if dt == 10:
                rb = np.diff(np.log(gb["last"].values)); rh = np.diff(np.log(gh["last"].values))
                ok = ~(np.isnan(rb) | np.isnan(rh)); rb, rh = np.nan_to_num(rb), np.nan_to_num(rh)
                np.save(CC/f"{coin}_{day}.npy", ccf(rh, rb, 300)); continue
            gb.to_parquet(GR/f"bn_{coin}_{day}_{dt}.parquet"); gh.to_parquet(GR/f"hl_{coin}_{day}_{dt}.parquet")
        m = hl_mid_day(coin, day)
        mid = pd.DataFrame({"mid": (m.bid_px_0 + m.ask_px_0)/2, "spr": m.ask_px_0 - m.bid_px_0,
             "imb": (m.bid_sz_0 - m.ask_sz_0)/(m.bid_sz_0 + m.ask_sz_0),
             "imb5": (m[[f"bid_sz_{i}" for i in range(5)]].sum(1) - m[[f"ask_sz_{i}" for i in range(5)]].sum(1)) /
                     (m[[f"bid_sz_{i}" for i in range(5)]].sum(1) + m[[f"ask_sz_{i}" for i in range(5)]].sum(1))})
        mid.to_parquet(GR/f"hlmid_{coin}_{day}_1000.parquet")
        print("done", coin, day, len(mid), flush=True)

if __name__ == "__main__":
    with Pool(5) as p: p.map(do_day, DAYS)
