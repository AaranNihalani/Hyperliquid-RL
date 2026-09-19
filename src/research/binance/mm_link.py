"""Task 5: market-maker own-quote midpoint vs Binance moves. Uses tick_time (UTC; verified equal to LOB v2 tick_time) -- NOT the h-index in file names
(h-index == UTC hour of tick_time; file 'date' is the trading day, so date D holds D 06:00..D+1 06:00 UTC only in the sense of episodes present)."""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src/research/binance")
from common import *
T0 = pd.Timestamp("2025-12-15"); T1 = pd.Timestamp("2025-12-20")
lab = pd.read_csv("data/processed/market_maker_candidate_labels.csv")
GRP = {(r.address, r.coin): {"short": "fast", "mid": "mid", "long": "slow"}[r.lifetime_tercile] for r in lab.itertuples()}
rng = np.random.default_rng(0)
cols = ["tick_time", "address", "own_bid_px", "own_ask_px", "reservation_offset_bps"]
TAUS = np.arange(-5, 6)
ev_rows, reg_rows = [], []
for coin in COINS:
    fs = sorted(sum([glob.glob(f"data/processed/episodes_v2/2025-12-{d}_{coin}_h*_1s.parquet") for d in ["14","15","16","17","18","19"]], []))
    E = pd.concat([pd.read_parquet(f, columns=cols) for f in fs]); E = E[(E.tick_time >= T0) & (E.tick_time < T1)]
    E = E.dropna(subset=["own_bid_px", "own_ask_px"]); E["om"] = (E.own_bid_px + E.own_ask_px)/2
    E["sec"] = ((E.tick_time - T0).dt.total_seconds()).astype(np.int64)
    E["grp"] = [GRP.get((a, coin), "unl") for a in E.address]; E = E[E.grp != "unl"]
    # per-second HL mid and BN price on the 5-day second axis
    hm = pd.concat([load_mid(coin, d)["mid"].iloc[:86400] for d in DAYS]).values
    bn = pd.concat([load("BTC" if False else coin, d, 1000)[0]["last"].iloc[:86400] for d in DAYS]).values
    NS = len(hm); E = E[E.sec < NS]
    codes = {a: i for i, a in enumerate(E.address.unique())}; E["ac"] = E.address.map(codes).astype(np.int64)
    E = E.sort_values(["ac", "sec"]); key = E.ac.values * 10**6 + E.sec.values
    om = E.om.values; res = E.reservation_offset_bps.values; grp = E.grp.values; sec = E.sec.values
    print(coin, "quote rows", len(E), "addresses", len(codes), {g: int((grp == g).sum()) for g in ["fast", "mid", "slow"]}, flush=True)
    rb = np.r_[np.nan, np.diff(np.log(bn))]*1e4
    rh = np.r_[np.nan, np.diff(np.log(hm))]*1e4
    def lookup(k):
        i = np.searchsorted(key, k); i[i >= len(key)] = len(key)-1; ok = key[i] == k; return i, ok
    def events(mask_thr):
        cand = np.where(np.abs(rb) > 2)[0]; cand = cand[(cand >= 6) & (cand < NS-6)]
        iso = np.array([not (np.abs(rb[t-5:t]) > 2).any() for t in cand]); return cand[iso]
    def study(evt, signs):
        out = {g: [] for g in ["fast", "mid", "slow", "all"]}
        for t0, s in zip(evt, signs):
            if np.isnan(hm[t0-1]) or np.isnan(hm[t0-5:t0+6]).any(): continue
            rows = np.where(sec == t0-1)[0]
            if len(rows) == 0: continue
            base = key[rows]; ok = np.ones(len(rows), bool); idx = {}
            for tau in TAUS:
                i, o = lookup(base + (t0 + tau - (t0-1))); idx[tau] = i; ok &= o
            if ok.sum() == 0: continue
            r = rows[ok]; g = grp[r]
            dH = np.array([s*(hm[t0+tau]-hm[t0-1])/hm[t0-1]*1e4 for tau in TAUS])
            dB = np.array([s*(bn[t0+tau]-bn[t0-1])/bn[t0-1]*1e4 for tau in TAUS])
            dO = np.array([s*(om[idx[tau][ok]] - om[r])/hm[t0-1]*1e4 for tau in TAUS])   # taus x mm
            for gg in ["fast", "mid", "slow", "all"]:
                m = np.ones(len(r), bool) if gg == "all" else g == gg
                if m.sum(): out[gg].append(np.r_[dB, dH, dO[:, m].mean(1), m.sum()])
        return out
    evt = events(2); sg = np.sign(rb[evt]); print(coin, "isolated events >2bp:", len(evt), flush=True)
    plc = np.sort(rng.choice(np.arange(6, NS-6), size=len(evt), replace=False)); plc = plc[~np.isnan(hm[plc])]; psg = rng.choice([-1, 1], size=len(plc))
    for name, (ee, ss) in {"event": (evt, sg), "placebo": (plc, psg)}.items():
        o = study(ee, ss)
        for gg, lst in o.items():
            if not lst: continue
            A = np.array(lst); n = len(A); L = len(TAUS); mn = A.mean(0); se = A.std(0)/np.sqrt(n)
            for j, tau in enumerate(TAUS):
                ev_rows.append(dict(coin=coin, kind=name, group=gg, tau=tau, n_events=n, mean_mm=A[:, -1].mean(), BN=mn[j], HLmid=mn[L+j], OWNmid=mn[2*L+j], OWN_minus_HL=mn[2*L+j]-mn[L+j],
                                    se_diff=(A[:, 2*L+j]-A[:, L+j]).std()/np.sqrt(n)))
    # ---- regression of change in reservation offset on lagged basis ----
    d = pd.DataFrame({"ac": E.ac.values, "sec": sec, "res": res, "grp": grp}); d["dres"] = d.groupby("ac").res.diff(); d["gap"] = d.groupby("ac").sec.diff()
    d = d[(d.gap == 1) & d.dres.notna()]
    bas = pd.Series((bn - hm)/hm*1e4); bd = (bas - bas.rolling(3600, min_periods=600).mean()).values
    for gg in ["fast", "mid", "slow", "all"]:
        dd = d if gg == "all" else d[d.grp == gg]
        s = dd.groupby("sec").dres.mean(); n_mm = dd.groupby("sec").size()
        f = pd.DataFrame({"dres": s}).reindex(np.arange(NS))
        f["b1"] = pd.Series(bd).shift(1).values; f["b2"] = pd.Series(bd).shift(2).values; f["b3"] = pd.Series(bd).shift(3).values
        f["h0"] = rh; f["h1"] = pd.Series(rh).shift(1).values; f["h2"] = pd.Series(rh).shift(2).values; f["dres1"] = f.dres.shift(1)
        f = f.dropna(); y = f.dres.values
        ctrl = ["h0", "h1", "h2", "dres1"]
        _, _, _, r2c = ols_hac(y, f[ctrl].values, 10)
        b, c, _, r2f = ols_hac(y, f[ctrl + ["b1", "b2", "b3"]].values, 10)
        idx = [5, 6, 7]; w, p = wald(b, c, idx); sm = b[idx].sum(); gv = np.zeros(len(b)); gv[idx] = 1
        bb1, cc1, _, r2b = ols_hac(y, f[ctrl + ["b1"]].values, 10)
        reg_rows.append(dict(coin=coin, group=gg, n_sec=len(f), R2_controls=r2c, R2_with_basis=r2f, incr_R2=r2f-r2c, sum_basis_coef=sm, t_sum=sm/np.sqrt(gv @ c @ gv),
                             wald_p=p, beta_b1_only=bb1[-1], t_b1_only=bb1[-1]/np.sqrt(cc1[-1, -1]), sd_dres=y.std()))
        print(reg_rows[-1], flush=True)
ev = pd.DataFrame(ev_rows); ev.to_csv("experiments/binance/mm_event_study.csv", index=False)
pd.DataFrame(reg_rows).to_csv("experiments/binance/mm_reservation_regression.csv", index=False)
p = ev[(ev.kind == "event") & ev.group.isin(["all", "fast", "slow"])].pivot_table(index=["coin", "group"], columns="tau", values="OWN_minus_HL"); print(p.round(3).to_string())
