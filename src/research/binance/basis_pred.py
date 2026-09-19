"""Task 4 (basis) and Task 6 (predictive value at 1s). UTC days; grid time t uses data <= t."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src/research/binance")
from common import *
OFF = {"BTC": 7, "ETH": 8, "SOL": 7}   # offset-aligned basis uses BN price 0.7-0.8 s earlier (100ms bins)
def daydata(coin, day):
    b1, h1 = load(coin, day, 1000); b0, h0 = load(coin, day, 100)
    m = load_mid(coin, day)
    df = pd.DataFrame({"bn": b1["last"], "bnv": b1["vwap"], "hlt": h1["last"], "mid": m["mid"], "spr": m["spr"], "imb": m["imb"], "imb5": m["imb5"]})
    b100 = b0["last"].values
    bl = b100[::10]                                         # BN last at t
    k = OFF[coin]; shifted = pd.Series(b100).shift(k).values[::10]
    df["bn_al"] = shifted
    # sub-second BN log prices at t-0.1,-0.3,-0.5,-1.0 (100ms grid)
    for s in (1, 3, 5, 10): df[f"bn_m{s}"] = pd.Series(b100).shift(s).values[::10]
    mk = mask_for(df.index, coin, day); df.loc[mk, ["hlt", "mid", "spr", "imb", "imb5"]] = np.nan
    return df.copy()
D = {(c, d): daydata(c, d) for c in COINS for d in DAYS}

# ---------------- Task 4: basis ----------------
rows, rows2 = [], []
for coin in COINS:
    for tag, col in [("BN_last - HL_mid", "bn"), ("BN(t-0.7s) - HL_mid (offset-aligned)", "bn_al"), ("BN_last - HL_lasttrade", "hlt")]:
        allb = []; phis = []
        for day in DAYS:
            df = D[(coin, day)]
            bas = ((df["bn"] - df["hlt"]) if col == "hlt" else (df[col] - df["mid"])) / df["mid"] * 1e4
            bas = bas.dropna(); allb.append(bas)
            x = bas.values - bas.values.mean(); phi = (x[1:] @ x[:-1]) / (x[:-1] @ x[:-1]); phis.append(phi)
        a = pd.concat(allb); phi = np.mean(phis)
        rows.append(dict(coin=coin, basis=tag, mean_bps=a.mean(), std_bps=a.std(), q01=a.quantile(.01), q05=a.quantile(.05), q50=a.median(), q95=a.quantile(.95), q99=a.quantile(.99),
                         ar1_1s=phi, half_life_s=np.log(.5)/np.log(phi) if 0 < phi < 1 else np.nan, daily_means=[round(x.mean(), 2) for x in allb]))
pd.DataFrame(rows).to_csv("experiments/binance/basis_stats.csv", index=False); print(pd.DataFrame(rows).to_string())

# basis predicting next HL return / next BN return (1s); basis demeaned by causal trailing 1h mean
def prep_basis_reg(coin):
    X, Y1, Y2 = [], [], []
    for day in DAYS:
        df = D[(coin, day)]; bas = (df["bn"] - df["mid"]) / df["mid"] * 1e4
        bd = bas - bas.rolling(3600, min_periods=600).mean().shift(0)   # window includes t: uses data <= t only
        rh = np.log(df["mid"]).diff() * 1e4; rb = np.log(df["bn"]).diff() * 1e4
        f = pd.DataFrame({"bd": bd, "rh0": rh, "rh1": rh.shift(1), "rh2": rh.shift(2), "rb0": rb, "rb1": rb.shift(1), "rb2": rb.shift(2),
                          "yh": rh.shift(-1), "yb": rb.shift(-1)}).dropna()
        X.append(f)
    return pd.concat(X)
rows3 = []
for coin in COINS:
    f = prep_basis_reg(coin)
    for tgt, own, oth in [("yh", ["rh0", "rh1", "rh2"], ["rb0", "rb1", "rb2"]), ("yb", ["rb0", "rb1", "rb2"], ["rh0", "rh1", "rh2"])]:
        y = f[tgt].values
        _, _, _, r2own = ols_hac(y, f[own].values, 5)
        b1, c1, _, r2b = ols_hac(y, f[own + ["bd"]].values, 5)
        b2, c2, _, r2all = ols_hac(y, f[own + oth + ["bd"]].values, 5)
        rows3.append(dict(coin=coin, target="next-1s HL mid ret" if tgt == "yh" else "next-1s BN ret", R2_own3lags=r2own, R2_own_plus_basis=r2b, incr_basis=r2b - r2own,
                          beta_basis=b1[-1], t_basis=b1[-1]/np.sqrt(c1[-1, -1]), R2_own_other_basis=r2all, beta_basis_full=b2[-1], t_basis_full=b2[-1]/np.sqrt(c2[-1, -1])))
pd.DataFrame(rows3).to_csv("experiments/binance/basis_predictive.csv", index=False); print(pd.DataFrame(rows3).to_string())

# ---------------- Task 6: OOS prediction ----------------
def build(coin, day):
    df = D[(coin, day)]; lm = np.log(df["mid"]) * 1e4; lb = np.log(df["bn"]) * 1e4
    rh = lm.diff(); rb = lb.diff(); F = {}
    for k in range(0, 5): F[f"hl_r{k}"] = rh.shift(k)
    F["spr_bps"] = df["spr"] / df["mid"] * 1e4; F["imb"] = df["imb"]; F["imb5"] = df["imb5"]
    hl = pd.DataFrame(F)
    bn = pd.DataFrame({f"bn_r{k}": rb.shift(k) for k in range(0, 5)})
    bas = (df["bn"] - df["mid"]) / df["mid"] * 1e4; bn["basis"] = bas - bas.rolling(3600, min_periods=600).mean()
    fine = pd.DataFrame({"bn_f0_0.1": lb - np.log(df["bn_m1"]) * 1e4, "bn_f1_0.3": (np.log(df["bn_m1"]) - np.log(df["bn_m3"])) * 1e4,
                         "bn_f2_0.5": (np.log(df["bn_m3"]) - np.log(df["bn_m5"])) * 1e4, "bn_f3_1.0": (np.log(df["bn_m5"]) - np.log(df["bn_m10"])) * 1e4})
    y1 = lm.shift(-1) - lm; y5 = lm.shift(-5) - lm
    out = pd.concat([hl, bn, fine], axis=1); out["y1"] = y1; out["y5"] = y5; out["day"] = day
    return out.dropna()
def ridge_fit(Xtr, ytr, a):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12; Z = (Xtr - mu)/sd; ym = ytr.mean()
    w = np.linalg.solve(Z.T @ Z + a*len(Z)*np.eye(Z.shape[1]), Z.T @ (ytr - ym)); return lambda X: ((X - mu)/sd) @ w + ym, ym
rows4 = []
for coin in COINS:
    F = pd.concat([build(coin, d) for d in DAYS]); tr = F[F.day.isin(DAYS[:3])]; te = F[F.day.isin(DAYS[3:])]
    hlc = [c for c in F.columns if c.startswith("hl_") or c in ("spr_bps", "imb", "imb5")]
    bnc = [c for c in F.columns if c.startswith("bn_r") or c == "basis"]; fin = [c for c in F.columns if c.startswith("bn_f")]
    sets = {"A: HL only": hlc, "B: A + BN lags(0-4)+basis": hlc + bnc, "C: B + sub-second BN (100ms)": hlc + bnc + fin, "D: BN-only": bnc}
    for tgt in ("y1", "y5"):
        res = {}
        for name, cols in sets.items():
            # ridge alpha picked on day 3 of training (fit on days 1-2), then refit on 3 days
            t1 = tr[tr.day.isin(DAYS[:2])]; v = tr[tr.day == DAYS[2]]; best = None
            for a in (1e-4, 1e-2, 1, 100):
                f, _ = ridge_fit(t1[cols].values, t1[tgt].values, a); mse = ((v[tgt].values - f(v[cols].values))**2).mean()
                if best is None or mse < best[0]: best = (mse, a)
            f, ym = ridge_fit(tr[cols].values, tr[tgt].values, best[1]); p = f(te[cols].values); y = te[tgt].values
            r2 = 1 - ((y - p)**2).sum()/((y - tr[tgt].mean())**2).sum(); nz = y != 0
            acc = (np.sign(p[nz]) == np.sign(y[nz])).mean(); res[name] = (r2, acc, best[1], nz.mean())
        base = res["A: HL only"]
        for name, (r2, acc, a, nzf) in res.items():
            rows4.append(dict(coin=coin, target=tgt, model=name, oos_R2=r2, incr_vs_A=r2 - base[0], dir_acc_nonzero=acc, frac_nonzero_y=nzf, ridge_alpha=a, n_test=len(te)))
r4 = pd.DataFrame(rows4); r4.to_csv("experiments/binance/predictive_oos.csv", index=False); print(r4.to_string())
