"""
Calendar-input counterfactual on a PRE-correction checkpoint (Report 03, Section 4.3).  The checkpoint predates the removal of the day-of-week
one-hot: its 38-dimensional observation is [recent_vol, recent_intensity, recent_return, inventory, time_in_episode_s, hour one-hot (24),
day-of-week one-hot (7), recent_vol, vol_regime] with min/max observation scaling.  For in-range training states of fold 5 (Monday to Wednesday,
original 70 ms corpus) it compares Q(s, pi(s)) and the actor action with (a) the states as they are and (b) only the weekday one-hot set to the
unseen Thursday, (c) only the hour one-hot set to an hour absent from training.
Usage: python -m src.research.rl.calendar_counterfactual <policy.d3> [out.png]      Run from repo root.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, d3rlpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
MANIFEST = REPO / 'data/processed/rolling_fold_manifest.parquet'


def obs_old(df):
    n = len(df); oh = np.zeros((n, 24), np.float32); oh[np.arange(n), df.hour.to_numpy()] = 1
    dw = np.zeros((n, 7), np.float32); dw[np.arange(n), df.dow.to_numpy()] = 1
    return np.concatenate([df[['recent_vol', 'recent_intensity', 'recent_return']].to_numpy(np.float32),
                           df[['inventory', 'time_in_episode_s']].to_numpy(np.float32), oh, dw,
                           df[['recent_vol', 'vol_regime']].to_numpy(np.float32)], 1)


def load_states(n_files=12, per_file=2000):
    m = pd.read_parquet(MANIFEST); rows = m[(m.fold_id == 5) & (m.split == 'train')].sample(n=n_files, random_state=1)
    rng = np.random.default_rng(0); out = []
    for _, r in rows.iterrows():
        df = pd.read_parquet(r.file_path).dropna(subset=['reservation_offset', 'half_spread', 'recent_vol']).reset_index(drop=True)
        if df.empty: continue
        o = obs_old(df); out.append(o[rng.choice(len(o), size=min(per_file, len(o)), replace=False)])
    return np.concatenate(out)


def main():
    ck = sys.argv[1]; out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    algo = d3rlpy.load_learnable(ck); assert algo.observation_shape[0] == 38
    o = load_states(); sc = algo.observation_scaler; lo, hi = np.asarray(sc.minimum).ravel(), np.asarray(sc.maximum).ravel()
    inr = ~((o < lo) | (o > hi)).any(1); o = o[inr]; print('in-range states', len(o), flush=True)
    hours_train = np.flatnonzero(o[:, 5:29].sum(0) > 0)
    def run(x):
        a = algo.predict(x); return algo.predict_value(x, a), a
    q0, a0 = run(o)
    ow = o.copy(); ow[:, 29:36] = 0; ow[:, 29 + 3] = 1               # weekday -> Thursday (index 3)
    q1, a1 = run(ow)
    unseen = [h for h in range(24) if h not in hours_train]; res = {}
    if unseen:
        oh = o.copy(); oh[:, 5:29] = 0; oh[:, 5 + unseen[0]] = 1; q2, a2 = run(oh); res['hour'] = (q2, a2, unseen[0])
    print('baseline median Q %.4g, weekday->Thu median Q %.4g, action mean %s -> %s' % (np.median(q0), np.median(q1), a0.mean(0).round(1), a1.mean(0).round(1)), flush=True)
    for k, (q, a, h) in res.items(): print('hour->', h, 'median Q %.4g action mean %s' % (np.median(q), a.mean(0).round(1)))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    lg = lambda q: np.log10(np.abs(q) + 1)
    bins = np.linspace(0, max(lg(q1).max(), 11), 50)
    ax[0].hist(lg(q0), bins, alpha=.7, label='as recorded (in range)', color='#3B6EA8'); ax[0].hist(lg(q1), bins, alpha=.7, label='weekday set to unseen Thursday', color='#C0392B')
    if res: ax[0].hist(lg(res['hour'][0]), bins, alpha=.5, label=f'hour set to unseen {res["hour"][2]:02d}:00', color='#E39A2D')
    ax[0].set_yscale('log'); ax[0].set_xlabel('log10 |Q(s, actor action)|'); ax[0].set_ylabel('states'); ax[0].legend(fontsize=8)
    ax[0].set_title('(a) Critic value', fontsize=10)
    ax[1].hist(a0[:, 1], 40, alpha=.7, color='#3B6EA8', label='as recorded'); ax[1].hist(a1[:, 1], 40, alpha=.7, color='#C0392B', label='weekday -> Thursday')
    ax[1].set_yscale('log'); ax[1].set_xlabel('actor spread action (bps)'); ax[1].legend(fontsize=8); ax[1].set_title('(b) Actor action', fontsize=10)
    for a_ in ax: a_.grid(alpha=.25)
    fig.suptitle('Out-of-range calendar input: pre-correction checkpoint, %d in-range training states' % len(o), fontweight='bold', fontsize=10)
    fig.tight_layout()
    if out: fig.savefig(out, dpi=150)


if __name__ == '__main__':
    main()
