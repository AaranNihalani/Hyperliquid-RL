"""Tasks 3-4: lead-lag cross-correlations, regressions (both directions), basis. UTC days.
ccf sign convention: c(k)=corr(r_HL[t], r_BN[t-k]); k>0 => Binance leads."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src/research/binance")
from common import *

def ccf(a, b, L):
    n = len(a); a = a - a.mean(); b = b - b.mean(); s = a.std()*b.std(); out = []
    for k in range(-L, L+1):
        x, y = (a[k:], b[:n-k]) if k >= 0 else (a[:n+k], b[-k:])
        out.append(np.dot(x, y)/len(x)/s)
    return np.array(out)

def rets(p): return np.diff(np.log(p))*1e4   # bps, on grid

def daily_series(coin, day, dt):
    b, h = load(coin, day, dt)
    return b, h

res_cc, res_fresh, res_off = [], [], []
CCF = {}   # (coin,kind) -> list of arrays
for coin in COINS:
    for kind, dt, L in [("trade100", 100, 30), ("trade1s", 1000, 3), ("mid1s", 1000, 3)]:
        for day in DAYS:
            b, h = daily_series(coin, day, dt)
            if kind == "mid1s":
                hp = load_mid(coin, day)["mid"].values
            else: hp = h["last"].values
            bp = b["last"].values
            hp = np.where(mask_for(h.index, coin, day), np.nan, hp)
            ok = ~(np.isnan(hp) | np.isnan(bp)); i0 = np.argmax(ok)
            rh, rb = rets(hp[i0:]), rets(bp[i0:]); bad = np.isnan(rh); rh[bad] = 0; rb[bad] = 0
            c = ccf(rh, rb, L*(10 if dt == 100 else 1))
            CCF.setdefault((coin, kind), []).append(c)
            ks = np.arange(-L*(10 if dt == 100 else 1), L*(10 if dt == 100 else 1)+1)
            res_cc.append(dict(coin=coin, kind=kind, day=day, peak_lag_bins=int(ks[np.argmax(c)]),
                peak_lag_ms=int(ks[np.argmax(c)])*dt, peak_corr=c.max(), corr_lag0=c[len(c)//2],
                corr_pos1=c[len(c)//2+1], corr_neg1=c[len(c)//2-1]))
            if kind == "trade100":
                res_fresh.append(dict(coin=coin, day=day, dt=100, fresh_bn=b.fresh.mean(), fresh_hl=h.fresh.mean(),
                                      fresh_both=(b.fresh & h.fresh).mean()))
            if kind == "trade1s":
                res_fresh.append(dict(coin=coin, day=day, dt=1000, fresh_bn=b.fresh.mean(), fresh_hl=h.fresh.mean(),
                                      fresh_both=(b.fresh & h.fresh).mean()))
    # diagnostic: HL 1s mid vs HL 1s trade last alignment
    for day in DAYS:
        b, h = load(coin, day, 1000); m = load_mid(coin, day)["mid"]
        rr = rets(m.values[10:]); rt = rets(h["last"].values[10:]); bad = np.isnan(rr); rr[bad] = 0; rt[bad] = 0; c = ccf(rr, rt, 3)   # k>0: HL trade leads HL mid
        res_off.append(dict(coin=coin, day=day, kind="HLmid_vs_HLtrade", peak_lag_s=int(np.arange(-3, 4)[np.argmax(c)]), c0=c[3]))
    # 10ms ccf
    cs = np.array([np.load(f"data/binance/ccf10/{coin}_{day}.npy") for day in DAYS])
    ks = np.arange(-300, 301)*10
    for day, c in zip(DAYS, cs):
        res_off.append(dict(coin=coin, day=day, kind="trade10ms", peak_lag_s=ks[np.argmax(c)]/1000, c0=c[300]))
    CCF[(coin, "trade10")] = cs
cc = pd.DataFrame(res_cc); fr = pd.DataFrame(res_fresh); off = pd.DataFrame(res_off)
cc.to_csv("experiments/binance/ccf_peaks_by_day.csv", index=False); fr.to_csv("experiments/binance/fresh_fraction.csv", index=False)
off.to_csv("experiments/binance/clock_offset_10ms_and_alignment.csv", index=False)
pd.to_pickle(CCF, "experiments/binance/ccf_arrays.pkl")
print(cc.groupby(["coin","kind"]).agg(peak_ms=("peak_lag_ms", lambda x: list(x)), pk=("peak_corr","mean"), c0=("corr_lag0","mean"), cp1=("corr_pos1","mean"), cn1=("corr_neg1","mean")).to_string())
print(fr.groupby(["coin","dt"])[["fresh_bn","fresh_hl","fresh_both"]].mean().to_string())
print(off.to_string())
# pooled peaks
for k, v in CCF.items():
    m = np.mean(v, 0); L = (len(m)-1)//2; ks = np.arange(-L, L+1)
    print(k, "pooled peak lag idx", ks[np.argmax(m)], "corr", m.max().round(4), "at0", m[L].round(4))

# ---------- regressions ----------
def reg_dir(y_r, x_r, K, L):
    """y on own lags 1..K (+const) vs y on own+other lags. returns dict"""
    Y = y_r[K:]; Xo = lagmat(y_r, K); Xx = lagmat(x_r, K)
    b0, c0, e0, r2o = ols_hac(Y, Xo, L)
    b1, c1, e1, r2f = ols_hac(Y, np.column_stack([Xo, Xx]), L)
    idx = list(range(1+K, 1+2*K)); w, p = wald(b1, c1, idx)
    s = b1[idx].sum(); g = np.zeros(len(b1)); g[idx] = 1; se = np.sqrt(g @ c1 @ g)
    _, _, _, r2x = ols_hac(Y, Xx, L)
    return dict(R2_own=r2o, R2_other_only=r2x, R2_full=r2f, incr_R2=r2f-r2o, sum_coef=s, t_sum=s/se, wald_p=p, n=len(Y))
rows = []
for coin in COINS:
    for kind, dt, K in [("trade100", 100, 30), ("trade1s", 1000, 10), ("mid1s", 1000, 10)]:
        rh_l, rb_l = [], []
        for day in DAYS:
            b, h = load(coin, day, dt)
            hp = load_mid(coin, day)["mid"].values if kind == "mid1s" else h["last"].values
            bp = b["last"].values; hp = np.where(mask_for(h.index, coin, day), np.nan, hp); ok = ~(np.isnan(hp)|np.isnan(bp)); i0 = np.argmax(ok)
            rh_, rb_ = rets(hp[i0:]), rets(bp[i0:]); bad = np.isnan(rh_); rh_[bad] = 0; rb_[bad] = 0   # masked LOB windows: both set to 0
            rh_l.append(rh_); rb_l.append(rb_)
        # pooled; day seams ignored except lag windows crossing seams (<=K bins per day, negligible) 
        rh, rb = np.concatenate(rh_l), np.concatenate(rb_l)
        for direction, y, x in [("BN->HL", rh, rb), ("HL->BN", rb, rh)]:
            d = reg_dir(y, x, K, K); d.update(coin=coin, kind=kind, direction=direction, K=K); rows.append(d)
            print(coin, kind, direction, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
pd.DataFrame(rows).to_csv("experiments/binance/regressions.csv", index=False)
