"""Per-hour aggregation of accepted + rejected order-status files (Neutrinos signatures).
Usage: python neutrinos_hour.py DATE ... ; writes experiments/cartea_tests/cache/neu_<date>_<coin>_<hh>.pkl"""
import gzip, sys, os, pickle
import numpy as np
from multiprocessing import Pool
D='data/order_statuses'; OUT='experiments/cartea_tests/cache'
DT=np.dtype([('ts','<u8'),('userId','<u4'),('isBuilder','?'),('statusId','<u1'),('isAsk','?'),('limitPx','<u4'),('sz','<u4'),
 ('oid','<u8'),('timestampDiff','<u4'),('triggerCondition','<i4'),('triggered','?'),('isTrigger','?'),('hasChildren','?'),
 ('isPositionTpsl','?'),('reduceOnly','?'),('orderTypeId','<u1'),('tifId','<u1'),('triggerPx','<u4'),('origSz','<u4')])
def load(p):
    with gzip.open(p,'rb') as f: raw=f.read()
    return np.frombuffer(raw,dtype=DT,count=len(raw)//54)
def work(a):
    d,c,h=a
    o=f'{OUT}/neu_{d}_{c}_{h:02d}.pkl'
    if os.path.exists(o): return
    r=load(f'{D}/{d}/{c}_{h:02d}_rejected.data.gz'); ac=load(f'{D}/{d}/{c}_{h:02d}.data.gz')
    res={}
    # status x tif counts (accepted file) and rejected file
    res['acc_cnt']=np.bincount(ac['statusId'].astype(int)*8+ac['tifId'],minlength=18*8)
    res['rej_cnt']=np.bincount(r['statusId'].astype(int)*8+r['tifId'],minlength=18*8)
    b=r[r['statusId']==0]
    res['n_rej']=len(b)
    u=b['userId'].astype(np.int64); ask=b['isAsk']
    key=u*2+ask
    k,cn=np.unique(key,return_counts=True); res['user_side']=(k,cn)
    # user-second polarization (only reject records)
    sec=(b['ts']//np.uint64(1_000_000_000)).astype(np.int64)
    us=np.stack([u,sec,ask.astype(np.int64)],1)
    kk=(u<<40)|(sec-sec.min()) ; res['sec0']=int(sec.min())
    k2,inv=np.unique(kk,return_inverse=True)
    nsell=np.bincount(inv,weights=ask.astype(float)); ntot=np.bincount(inv).astype(float)
    res['us']=(k2>>40).astype(np.int32),ntot.astype(np.int32),nsell.astype(np.int32)
    # per block
    t,inv=np.unique(b['ts'],return_inverse=True)
    res['blk']=(t.astype(np.int64),np.bincount(inv,weights=(~ask).astype(float)).astype(np.int32),np.bincount(inv,weights=ask.astype(float)).astype(np.int32))
    # top users per block handled later from user set: store per (block,user) buys/sells minimal
    kb=inv.astype(np.int64)*(1<<24)+u   # user ids < 2^24? checked below
    assert u.max()<(1<<24)
    k3,inv3=np.unique(kb,return_inverse=True)
    res['blkuser']=(t[(k3>>24)].astype(np.int64),(k3&((1<<24)-1)).astype(np.int32),
        np.bincount(inv3,weights=(~ask).astype(float)).astype(np.int32),np.bincount(inv3,weights=ask.astype(float)).astype(np.int32))
    pickle.dump(res,open(o,'wb'))
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    coins=sys.argv[1].split(','); days=sys.argv[2:]
    jobs=[(d,c,h) for c in coins for d in days for h in range(24)]
    with Pool(int(os.environ.get('NP',16))) as p: p.map(work,jobs,chunksize=1)
    print('done')
