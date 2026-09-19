"""(ii) new limit orders improving the 1s-snapshot touch; sniped = filled (as maker) within k blocks of placement."""
import numpy as np, pandas as pd
C='experiments/cartea_tests'; DAYS=['20251215','20251216']
users=pd.read_csv('data/mapdir/users.csv',header=None,names=['addr','uid']); a2u=dict(zip(users.addr,users.uid))
cand=pd.read_csv('data/processed/market_maker_candidates.csv'); pd.set_option('display.width',250)
out=[]
for coin in ['BTC','ETH','SOL']:
    mmu=np.array([a2u[a] for a in cand[cand.coin==coin].address if a in a2u])
    sn=pd.concat([pd.read_parquet(f'data/processed/lob_snapshots_highfreq_v2/{d[:4]}-{d[4:6]}-{d[6:]}_{coin}_1000ms.parquet',columns=['tick_time','bid_px_0','ask_px_0','bid_px_1']) for d in DAYS]).drop_duplicates('tick_time')
    S=sn.tick_time.values.astype('datetime64[s]').astype(np.int64); bid=sn.bid_px_0.values; ask=sn.ask_px_0.values
    tick=np.nanmedian((sn.bid_px_0-sn.bid_px_1).values[(sn.bid_px_0-sn.bid_px_1).values>0]); tick=round(tick,6)
    O=[np.load(f'{C}/cache/opens_{d}_{coin.lower()}.npz') for d in DAYS]
    o={k:np.concatenate([x[k] for x in O]) for k in O[0].files}
    m=(o['ot']==0)&(o['tif']<=1)
    ts,uid,isask,px,oid,tif=[o[k][m] for k in ('ts','uid','ask','px','oid','tif')]
    sec=ts//1_000_000_000
    ok=(sec>=S[0]+1)&(sec<=S[-1]); ts,uid,isask,px,oid,tif,sec=[a[ok] for a in (ts,uid,isask,px,oid,tif,sec)]
    i=np.searchsorted(S,sec)   # snapshot at s
    i=np.clip(i,1,len(S)-1); good=(S[i]==sec)&(S[i-1]==sec-1)
    b0,a0,b1,a1=bid[i],ask[i],bid[i-1],ask[i-1]
    eps=tick/4
    # improving relative to BOTH snapshots (s-1 and s): strictly inside spread
    impb=(~isask)&(px>np.maximum(b0,b1)+eps)&(px<np.minimum(a0,a1)-eps)&good
    impa=(isask)&(px<np.minimum(a0,a1)-eps)&(px>np.maximum(b0,b1)+eps)&good
    imp=impb|impa
    impsz=np.where(isask,np.minimum(a0,a1)-px,px-np.maximum(b0,b1))/tick
    # first fill of each oid as maker; taker type
    fills=[]
    for d in DAYS:
        t=pd.read_pickle(f'{C}/cache/trades_{d}.pkl'); t=t[t.coin==coin]; B=(t.aggr=='B').values
        fills.append(pd.DataFrame(dict(oid=np.where(B,t.oid1,t.oid0),t=t.time.values.astype('datetime64[ns]').astype(np.int64),tk=np.where(B,t.u0,t.u1))))
    f=pd.concat(fills).sort_values('t').drop_duplicates('oid')
    so=np.argsort(oid); j=np.clip(np.searchsorted(f.oid.values,oid[so]),0,len(f)-1)  # f not sorted by oid
    fo=f.sort_values('oid'); j=np.clip(np.searchsorted(fo.oid.values,oid),0,len(fo)-1); hit=fo.oid.values[j]==oid
    ft=np.where(hit,fo.t.values[j],-1); age_ms=np.where(hit,(ft-ts)/1e6,np.inf)
    grid=np.unique(ts); 
    # blocks between open and first fill
    blk=np.where(hit,np.searchsorted(grid,np.where(hit,ft,0))-np.searchsorted(grid,ts),99)
    ismm=np.isin(uid,mmu)
    allo=np.ones(len(ts),bool)
    for who,mk0 in (('MM',ismm),('other',~ismm)):
        for lab,mk in (('all new limit orders',mk0),('touch-improving',mk0&imp),('improving 1 tick',mk0&imp&(impsz<1.5)),('improving 2+ ticks',mk0&imp&(impsz>=1.5)),
                       ('improving & Alo',mk0&imp&(tif==0)),('improving & Gtc',mk0&imp&(tif==1))):
            n=mk.sum()
            out.append(dict(coin=coin,placer=who,set=lab,n=int(n),share_of_new=n/len(ts),sniped_0blk=(blk[mk]==0).mean() if n else np.nan,sniped_le1blk=(blk[mk]<=1).mean() if n else np.nan,
                sniped_le2blk=(blk[mk]<=2).mean() if n else np.nan,filled_le1s=(age_ms[mk]<=1000).mean() if n else np.nan))
    out.append(dict(coin=coin,placer='',set=f'tick={tick}; frac snapshots spread>=2 ticks',n=int(len(ts)),share_of_new=((ask-bid)>1.5*tick).mean()))
R=pd.DataFrame(out); R.to_csv(f'{C}/partC_ii_touch_improving.csv',index=False); print(R.round(4).to_string())
