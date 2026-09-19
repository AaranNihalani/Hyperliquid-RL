"""Derive per-coin action scales (bps) from TRAIN days so the fill-rate-vs-A2 curve spans [0,1].
Definition: for each second with >=1 sell (buy) print, depth = (mid - min sell px)/mid*1e4 (resp. (max buy px - mid)/mid*1e4)
[0 if it is negative]; H = q90 of the pooled positive-side depths over 2025-12-08/09/10.
  max_spread = 2*H  (half-spread up to H: a quote at the far end still fills in ~10% of active seconds)
  max_bias   = H    (reservation shift up to the same distance)
"""
import json, numpy as np
from src.research.sim_offline.market import MarketDay, COINS
out = {'definition': __doc__, 'days': ['2025-12-08', '2025-12-09', '2025-12-10'], 'units': 'bps of mid', 'max_bps': {}}
for c in COINS:
    d = []
    for day in out['days']:
        md = MarketDay(c, day); ok = md.valid
        b = (md.mid - md.tmin) / md.mid * 1e4; a = (md.tmax - md.mid) / md.mid * 1e4
        d += [np.maximum(b[ok & np.isfinite(b)], 0), np.maximum(a[ok & np.isfinite(a)], 0)]
    d = np.concatenate(d); H = float(np.percentile(d, 90))
    out['max_bps'][c] = {'max_bias': round(H, 3), 'max_spread': round(2 * H, 3), 'depth_quantiles_50_90_99': np.percentile(d, [50, 90, 99]).tolist()}
json.dump(out, open('experiments/sim_offline/MAX_BPS_v2.json', 'w'), indent=1); print(json.dumps(out['max_bps'], indent=1))
