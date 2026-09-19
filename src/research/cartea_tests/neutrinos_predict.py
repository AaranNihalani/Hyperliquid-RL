import numpy as np, pandas as pd, pickle, glob
C='experiments/cartea_tests/cache'; DAYS=['20251215','20251216']
users=pd.read_csv('data/mapdir/users.csv',header=None,names=['addr','uid'])
res=[]
for c in ['btc','eth','sol']:
    rs=[pickle.load(open(f,'rb')) for d in DAYS for f in sorted(glob.glob(f'{C}/neu_{d}_{c}_*.pkl'))]
    bts=np.concatenate([r['blk'][0] for r in rs]); nb=np.concatenate([r['blk'][1] for r in rs]); ns=np.concatenate([r['blk'][2] for r in rs])
    o=np.argsort(bts,kind='stable'); bts,nb,ns=bts[o],nb[o],ns[o]
    T=pd.concat([pd.read_pickle(f'{C}/trades_{d}.pkl').query('coin==@c.upper()') for d in DAYS]).sort_values('time',kind='stable')
    tt=T.time.values.astype('datetime64[ns]').astype(np.int64); px=T.px.values
    G=np.union1d(bts,tt); n=len(G)
    net=np.zeros(n); net[np.searchsorted(G,bts)]=nb-ns
    # last trade price per block
    gi=np.searchsorted(G,tt); last=np.full(n,np.nan); last[gi]=px   # later assignment wins: last trade in file order
    has=~np.isnan(last)
    # previous known price
    idx=np.where(has,np.arange(n),-1); idx=np.maximum.accumulate(idx)
    prev_idx=np.concatenate([[-1],idx[:-1]]); prev_px=np.where(prev_idx>=0,last[np.clip(prev_idx,0,None)],np.nan)
    dp=last-prev_px; ev=has&(dp!=0)&~np.isnan(dp)
    # gap in ns from previous trade block (to allow filtering)
    prev_t=np.where(prev_idx>=0,G[np.clip(prev_idx,0,None)],0); gap=G-prev_t
    evj=np.where(ev)[0]; evj=evj[(evj>6)&(evj<n-3)]; y=np.sign(dp[evj])
    for gapmax,lab in ((None,'all'),(200e6,'prev trade<=200ms')):
        m=np.ones(len(evj),bool) if gapmax is None else gap[evj]<=gapmax
        for k in [-3,-2,-1,0,1,2]:   # offset relative to event block j: block j+k
            x=np.sign(net[evj+k]); mm=m&(x!=0)
            res.append(dict(coin=c,subset=lab,offset=k,n_events=int(m.sum()),cov=mm.sum()/m.sum(),acc=(x[mm]==y[mm]).mean(),
              acc_buyevents=(x[mm&(y>0)]==1).mean(),acc_sellevents=(x[mm&(y<0)]==-1).mean()))
    # imbalance-weighted: |net|>=5
    x=np.sign(net[evj-1]); mm=(np.abs(net[evj-1])>=5); res.append(dict(coin=c,subset='all,|net|>=5',offset=-1,n_events=len(evj),cov=mm.mean(),acc=(x[mm]==y[mm]).mean()))
    # control: random circular shift of net by 10k blocks
    x=np.sign(np.roll(net,12345)[evj-1]); mm=x!=0; res.append(dict(coin=c,subset='placebo(shifted 12345 blocks)',offset=-1,n_events=len(evj),cov=mm.mean(),acc=(x[mm]==y[mm]).mean()))
    # placebo 2: previous-trade-sign momentum baseline (aggressor of last trade before j)
    # 1-second mid check
    sn=[]
    for d in ['2025-12-15','2025-12-16']:
        s=pd.read_parquet(f'data/processed/lob_snapshots_highfreq_v2/{d}_{c.upper()}_1000ms.parquet',columns=['tick_time','bid_px_0','ask_px_0']); sn.append(s)
    s=pd.concat(sn); mid=pd.Series(((s.bid_px_0+s.ask_px_0)/2).values,index=s.tick_time.values.astype('datetime64[s]').astype(np.int64))
    mid=mid[~mid.index.duplicated()]
    sec=(G//1_000_000_000); ds=pd.DataFrame({'s':sec,'net':net,'nb':0,'ns':0}); 
    imb=ds.groupby('s').net.sum()
    j=pd.DataFrame({'mid':mid}).join(imb.rename('net')).fillna({'net':0})
    j=j[(j.index>=mid.index.min())]
    dm=j.mid.shift(-1)-j.mid; dm0=j.mid-j.mid.shift(1)
    for lab,d_,x_ in (('next-second mid change vs imbalance in this second',dm,j.net),('same-second mid change (ending at s) vs imbalance in s-1',dm0,j.net.shift(1)),('same-second (contemporaneous)',dm0,j.net)):
        mk=(d_.fillna(0)!=0)&(x_.fillna(0)!=0)
        res.append(dict(coin=c,subset='1s: '+lab,offset=0,n_events=int((d_.fillna(0)!=0).sum()),cov=mk.sum()/max((d_.fillna(0)!=0).sum(),1),acc=(np.sign(d_[mk])==np.sign(x_[mk])).mean()))
R=pd.DataFrame(res); R.to_csv('experiments/cartea_tests/neutrinos_predict.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_colwidth',80)
print(R.round(4).to_string())
