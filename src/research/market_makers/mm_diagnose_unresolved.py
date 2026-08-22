"""
Diagnose the ~6.8% of BTC 2025-12-15 trades whose maker/taker side couldn't be resolved
in the market_makers.py pilot (oid not found in that day's order_statuses).
Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO      = Path(__file__).resolve().parent.parent.parent.parent
ORDERS    = REPO / 'data' / 'order_statuses'
TRADES    = REPO / 'data' / 'trades'
MAPDIR    = REPO / 'data' / 'mapdir'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from src.data.read_data import read_orders, read_trades

DATE, COIN = '2025-12-15', 'BTC'

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

log("Loading order statuses (oid, isAsk only)...")
orders = read_orders(ORDERS, MAPDIR, date=DATE, coin=COIN.lower(),
                      columns=['ts', 'oid', 'isAsk'], apply_labels=False)
orders = orders.sort_values('ts', kind='mergesort')
oid_isask = orders.drop_duplicates(subset='oid', keep='first').set_index('oid')['isAsk']
known_oids = set(oid_isask.index)
log(f"  {len(known_oids):,} distinct oids known for {DATE}")

log("Loading trades...")
trades = read_trades(TRADES, date=DATE, coins=[COIN], flatten_side_info=True)
log(f"  {len(trades):,} trades")

trades['side0_known'] = trades['side0_oid'].isin(known_oids)
trades['side1_known'] = trades['side1_oid'].isin(known_oids)
unresolved = trades[~(trades['side0_known'] & trades['side1_known'])]
log(f"  unresolved trades: {len(unresolved):,} ({len(unresolved)/len(trades):.1%})")

for label, mask in [
    ('side0 oid missing', ~unresolved['side0_known']),
    ('side1 oid missing', ~unresolved['side1_known']),
]:
    sub = unresolved[mask]
    twap_rate = (sub['side0_twap_id'].notna() | sub['side1_twap_id'].notna()).mean() if len(sub) else float('nan')
    log(f"  {label}: {len(sub):,} rows, twap_id present on either leg: {twap_rate:.1%}")

log("")
log("twap_id presence, unresolved vs resolved trades:")
resolved = trades[trades['side0_known'] & trades['side1_known']]
for name, df in [('unresolved', unresolved), ('resolved', resolved)]:
    rate = (df['side0_twap_id'].notna() | df['side1_twap_id'].notna()).mean() if len(df) else float('nan')
    log(f"  {name:<10s}: twap_id rate = {rate:.1%}  (n={len(df):,})")

log("")
log("Sample of 10 unresolved trades:")
cols = ['time', 'coin', 'side', 'px', 'sz', 'side0_oid', 'side0_twap_id', 'side0_cloid',
        'side1_oid', 'side1_twap_id', 'side1_cloid']
print(unresolved[cols].head(10).to_string())
