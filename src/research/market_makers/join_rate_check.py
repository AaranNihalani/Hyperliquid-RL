"""
Re-computes the maker/taker join statistics quoted in Report 00 Section 2.2 for the pilot day (BTC, 2025-12-15): the share of trades whose two order ids
are both found in the accepted order-status records, and the relation between an unresolved leg and a TWAP id.  Run from repo root.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from src.data.read_data import read_orders, read_trades

DATE = '2025-12-15'
t = read_trades(str(REPO / 'data/trades'), date=DATE, coins=['BTC'], flatten_side_info=True)
print('trades', len(t), flush=True)
oids = []
for h in range(24):
    d = read_orders(str(REPO / 'data/order_statuses'), str(REPO / 'data/mapdir'), date=DATE, hour=h, coin='btc', columns=['oid'], apply_labels=False)
    oids.append(np.unique(d['oid'].to_numpy())); print('hour', h, len(d), flush=True)
oids = np.unique(np.concatenate(oids))
o0 = t.side0_oid.to_numpy(); o1 = t.side1_oid.to_numpy()
f0 = np.isin(o0, oids); f1 = np.isin(o1, oids)
tw0 = t.side0_twap_id.notna().to_numpy(); tw1 = t.side1_twap_id.notna().to_numpy()
both = f0 & f1
print('trades with both oids found: %.4f' % both.mean())
for n, f, tw in (('leg0', f0, tw0), ('leg1', f1, tw1)):
    print(n, 'twap present & oid absent', int((tw & ~f).sum()), '| twap present & oid found', int((tw & f).sum()), '| twap absent & oid absent', int((~tw & ~f).sum()), '| twap absent & oid found', int((~tw & f).sum()))
unres = ~both
print('unresolved trades %.4f; share of them with a twap id on an unresolved leg: %.4f' % (unres.mean(), ((tw0 & ~f0) | (tw1 & ~f1))[unres].mean()))
