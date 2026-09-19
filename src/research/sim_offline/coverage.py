import sys, glob, numpy as np
from src.research.sim_offline.market import COINS
fs = sorted(glob.glob(sys.argv[1] + '/*_*.npz')); tot = 0
for f in fs:
    z = np.load(f); n = len(z['rew']); fam = z['fam_names'][z['fam']]
    fill = z['nfill'] > 0; a2 = z['a2']; inv = np.concatenate([[0], z['inv_end'][:-1]]) # prior-step inventory approx (episode starts use inv0)
    inv[::300] = z['inv0'][::300]
    print(f.split('/')[-1], f'n={n:,} fill_rate={fill.mean():.3f}')
    print('  A2 bins [0,.01,.03,.1,.3,.6,1]: share', np.round(np.histogram(a2, [0, .01, .03, .1, .3, .6, 1.0001])[0] / n, 3), ' fill rate', np.round([fill[(a2 >= lo) & (a2 < hi)].mean() for lo, hi in zip([0, .01, .03, .1, .3, .6], [.01, .03, .1, .3, .6, 1.0001])], 3))
    ai = np.abs(inv); print('  |inv| share: 0:%.3f 1-2:%.3f 3-5:%.3f 6-9:%.3f 10:%.3f' % ((ai == 0).mean(), ((ai >= 1) & (ai <= 2)).mean(), ((ai >= 3) & (ai <= 5)).mean(), ((ai >= 6) & (ai <= 9)).mean(), (ai >= 10).mean()))
    print('  per family (A2 median, fill rate):', {k: (round(float(np.median(a2[fam == k])), 3), round(float(fill[fam == k].mean()), 3)) for k in np.unique(fam)})
