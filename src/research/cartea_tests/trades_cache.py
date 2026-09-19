"""Parse BTC/ETH/SOL trades for given days into pickled DataFrames (fast, per-hour multiprocessing)."""
import gzip, json, sys, os
import numpy as np, pandas as pd
from multiprocessing import Pool
TR='data/trades'; OUT='experiments/cartea_tests/cache'
COINS=('BTC','ETH','SOL')
def hour(args):
    d,h=args
    rows=[]
    with gzip.open(f'{TR}/{d}/{h}.gz','rb') as f:
        for line in f:
            if line[9:12] not in (b'BTC',b'ETH',b'SOL'): continue
            t=json.loads(line)
            if t['coin'] not in COINS: continue
            a,b=t['side_info']
            rows.append((t['coin'],t['side'],t['time'],float(t['px']),float(t['sz']),t['hash'][2:6]=='0000',
                         a['user'],a['oid'],float(a['start_pos']),b['user'],b['oid'],float(b['start_pos'])))
    return rows
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    days=sys.argv[1:]
    with Pool(24) as p:
        for d in days:
            r=sum(p.map(hour,[(d,h) for h in range(24)]),[])
            df=pd.DataFrame(r,columns=['coin','aggr','time','px','sz','samblk','u0','oid0','pos0','u1','oid1','pos1'])
            df['time']=pd.to_datetime(df['time']); df.to_pickle(f'{OUT}/trades_{d}.pkl'); print(d,len(df),flush=True)
