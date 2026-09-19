"""python -m src.research.logged_offline.make_scales <train.npz> <name_prefix> <pct> ... : writes scales/<prefix>_p<pct>.json and prints clip fractions."""
import sys, json, numpy as np
from src.research.logged_offline import data as Dd
from src.research.logged_offline.scales import load_scales
Z = np.load(sys.argv[1]); D = {k: Z[k] for k in ('real', 'coin_id', 'resv_bps', 'spread_bps', 'delta_bps', 'inv_lots')}
for p in map(float, sys.argv[3:]):
    name = f'{sys.argv[2]}_p{int(p)}'; s = Dd.derive_scales(D, p, name)
    print(name, json.dumps(s)); print(json.dumps(Dd.clip_fractions(D, load_scales(name)), indent=None))
