"""Cache open events (status open, limit/other, all tif) from accepted files: ts,userId,isAsk,px,origSz,oid,tif,orderType."""
import sys, os, numpy as np
sys.path.insert(0,'src/research/cartea_tests')
from neutrinos_hour import load
from multiprocessing import Pool
OUT='experiments/cartea_tests/cache'
PW=np.array([1,1e1,1e2,1e3,1e4,1e5,1e6,1e7])
def dec(e): return (e&0x1FFFFFFF)/PW[e>>29]
def work(a):
    d,c,h=a
    x=load(f'data/order_statuses/{d}/{c}_{h:02d}.data.gz'); x=x[x['statusId']==1]
    return (x['ts'].astype(np.int64),x['userId'],x['isAsk'],dec(x['limitPx']),dec(x['origSz']),x['oid'],x['tifId'],x['orderTypeId'])
if __name__=='__main__':
    days=sys.argv[2:]
    for c in sys.argv[1].split(','):
      for d in days:
        with Pool(int(os.environ.get('NP',12))) as p: r=p.map(work,[(d,c,h) for h in range(24)])
        np.savez(f'{OUT}/opens_{d}_{c}.npz',**{n:np.concatenate([q[i] for q in r]) for i,n in enumerate(['ts','uid','ask','px','sz','oid','tif','ot'])})
        print(d,c,flush=True)
