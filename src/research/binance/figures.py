import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = pd.read_pickle("experiments/binance/ccf_arrays.pkl"); ev = pd.read_csv("experiments/binance/mm_event_study.csv")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for coin, col in zip(["BTC", "ETH", "SOL"], ["C0", "C1", "C2"]):
    m = np.mean(C[(coin, "trade100")], 0); ks = np.arange(-300, 301)*0.1; s = (ks >= -3) & (ks <= 3)
    ax[0].plot(ks[s], m[s], col, label=coin)
    m1 = np.mean(C[(coin, "mid1s")], 0); ax[1].plot(np.arange(-3, 4), m1, col+"o-", label=coin)
ax[0].set_title("100 ms trade-price return ccf\ncorr(r_HL[t], r_BN[t-k]); k>0: Binance leads"); ax[0].set_xlabel("lag k (s)")
ax[1].set_title("1 s return ccf, HL book mid vs Binance last"); ax[1].set_xlabel("lag k (s)")
for a in ax[:2]: a.axvline(0, c="grey", lw=.5); a.legend()
e = ev[(ev.kind == "event") & (ev.coin == "BTC") & ev.group.isin(["fast", "slow"])]
for g, col in [("fast", "C3"), ("slow", "C4")]:
    d = e[e.group == g]; ax[2].plot(d.tau, d.OWNmid, col, label=f"own mid ({g})")
d = e[e.group == "fast"]; ax[2].plot(d.tau, d.HLmid, "k--", label="HL book mid"); ax[2].plot(d.tau, d.BN, "C0:", label="Binance")
ax[2].axvline(0, c="grey", lw=.5); ax[2].set_title("BTC event study, |BN 1s move|>2bp (sign-normalised)\ncumulative move vs t0-1 (bps)"); ax[2].set_xlabel("tau (s)"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("experiments/binance/fig_leadlag_eventstudy.png", dpi=130)
