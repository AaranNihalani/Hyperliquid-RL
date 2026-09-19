import numpy as np, pandas as pd
C='experiments/cartea_tests/cache'; DAYS=['20251202','20251204','20251209','20251211','20251215','20251216','20251218','20251223']
users=pd.read_csv('data/mapdir/users.csv',header=None,names=['addr','uid']); a2u=dict(zip(users.addr,users.uid))
cand=pd.read_csv('data/processed/market_maker_candidates.csv')
pd.set_option('display.width',250)
fr=[]; ii=[]
for coin in ['BTC','ETH','SOL']:
    mmaddr=set(cand[cand.coin==coin].address); mmu=np.array([a2u[a] for a in mmaddr if a in a2u])
    for d in DAYS:
        o=np.load(f'{C}/opens_{d}_{coin.lower()}.npz')
        t=pd.read_pickle(f'{C}/trades_{d}.pkl'); t=t[t.coin==coin].reset_index(drop=True)
        tt=t.time.values.astype('datetime64[ns]').astype(np.int64)
        B=(t.aggr=='B').values
        makeroid=np.where(B,t.oid1,t.oid0); makeru=np.where(B,t.u1,t.u0); takeru=np.where(B,t.u0,t.u1)
        mk_mm=np.isin(makeru,list(mmaddr)); tk_mm=np.isin(takeru,list(mmaddr)); ntl=(t.px*t.sz).values
        # open ts lookup
        order=np.argsort(o['oid']); soid=o['oid'][order]; sts=o['ts'][order]; stif=o['tif'][order]
        i=np.clip(np.searchsorted(soid,makeroid),0,len(soid)-1); found=soid[i]==makeroid
        age=np.where(found,tt-sts[i],-1)
        grid=np.union1d(np.unique(o['ts']),np.unique(tt))
        blk=np.where(found,np.searchsorted(grid,tt)-np.searchsorted(grid,np.where(found,sts[i],0)),-1)
        fr.append(pd.DataFrame(dict(coin=coin,day=d,mk_mm=mk_mm,tk_mm=tk_mm,ntl=ntl,found=found,age_ms=age/1e6,blk=blk,tif=np.where(found,stif[i],9))))
F=pd.concat(fr); F.to_pickle('experiments/cartea_tests/cache/fills_age.pkl')
F['b0']=F.blk==0; F['b1']=(F.blk>=0)&(F.blk<=1); F['b2']=(F.blk>=0)&(F.blk<=2)
print('found frac',F.found.mean(), 'age0 frac',(F.age_ms==0).mean())
print('\n(i) share of fills with maker age <=k blocks, by maker type (count-weighted | notional-weighted), pooled over 8 days')
def tab(g):
    r={}
    for k in ('b0','b1','b2'):
        r[k+'_cnt']=g[k].mean(); r[k+'_ntl']=(g[k]*g.ntl).sum()/g.ntl.sum()
    r['n']=len(g); r['median_age_ms_found']=g[g.found].age_ms.median(); return pd.Series(r)
T=F.groupby(['coin','mk_mm']).apply(tab); print(T.round(4).to_string()); T.to_csv('experiments/cartea_tests/partC_i_by_makertype.csv')
T2=F.groupby(['coin','mk_mm','tk_mm']).apply(tab); print(T2.round(4).to_string()); T2.to_csv('experiments/cartea_tests/partC_i_by_maker_taker.csv')
print('\nby day (b1 count share, maker MM vs other)'); print(F.groupby(['coin','day','mk_mm']).b1.mean().unstack().round(3).to_string())
print('\nTaker x maker matrix, notional shares, all fills vs fresh (<=1 block) fills, obs/expected under independence')
rows=[]
for coin,g in F.groupby('coin'):
    for lab,gg in (('all',g),('fresh<=1blk',g[g.b1]),('age0',g[g.b0])):
        w=gg.ntl; tot=w.sum()
        pt=(w*gg.tk_mm).sum()/tot; pm=(w*gg.mk_mm).sum()/tot
        r=dict(coin=coin,set=lab,n=len(gg),pTakerMM=pt,pMakerMM=pm)
        r['MMtaker_on_MMmaker']=(w*(gg.tk_mm&gg.mk_mm)).sum()/(w*gg.tk_mm).sum()
        r['MMtaker_on_otherMaker']=1-r['MMtaker_on_MMmaker']
        r['nonMMtaker_on_MMmaker']=(w*(~gg.tk_mm&gg.mk_mm)).sum()/(w*~gg.tk_mm).sum()
        r['MMtaker_ntl_share']=pt
        rows.append(r)
X=pd.DataFrame(rows); print(X.round(4).to_string()); X.to_csv('experiments/cartea_tests/partC_i_taker_maker.csv',index=False)
