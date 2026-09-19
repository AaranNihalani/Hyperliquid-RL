import numpy as np, pandas as pd
from scipy.stats import chisquare
C='experiments/cartea_tests/cache'; DAYS=['20251202','20251204','20251209','20251211','20251215','20251216','20251218','20251223']
SZD={'BTC':5,'ETH':4,'SOL':2}
users=pd.read_csv('data/mapdir/users.csv',header=None,names=['addr','uid']); a2u=dict(zip(users.addr,users.uid))
cand=pd.read_csv('data/processed/market_maker_candidates.csv')
rows=[];dig=[];pct=[]
digc={}
for coin in ['BTC','ETH','SOL']:
    mmu=np.array([a2u[a] for a in cand[cand.coin==coin].address if a in a2u])
    for d in DAYS:
        o=np.load(f'{C}/opens_{d}_{coin.lower()}.npz')
        m=(o['ot']==0)&(o['tif']<=1)           # plain limit orders, ALO or GTC (excludes IOC/market/trigger)
        uid,px,sz=o['uid'][m],o['px'][m],o['sz'][m]; ntl=px*sz; ismm=np.isin(uid,mmu)
        t=pd.read_pickle(f'{C}/trades_{d}.pkl'); t=t[t.coin==coin]; mt=np.median(t.px*t.sz)
        # trade notional median by fills; also a per-taker-order "trade" is not available
        for lab,mk in (('MM',ismm),('other',~ismm)):
            q=np.percentile(ntl[mk],[5,25,50,75,95,99]); pct.append(dict(coin=coin,day=d,who=lab,n=int(mk.sum()),p5=q[0],p25=q[1],p50=q[2],p75=q[3],p95=q[4],p99=q[5],mean=ntl[mk].mean(),med_trade=mt))
        lots=np.rint(sz*10**SZD[coin]).astype(np.int64)
        for lab,mk in (('MM',ismm),('other',~ismm)):
            l=lots[mk]; l=l[l%10!=0]; c=np.bincount(l%10,minlength=10)[1:]
            digc[(coin,lab)]=digc.get((coin,lab),0)+c
P=pd.DataFrame(pct); P.to_csv('experiments/cartea_tests/partB_size_percentiles.csv',index=False)
pd.set_option('display.width',250)
g=P.groupby(['coin','who'])[['p5','p25','p50','p75','p95','p99','mean','med_trade']].mean().round(1)
print(P.groupby(['coin','who']).n.sum()); print(g)
for coin in ['BTC','ETH','SOL']:
    a=P[(P.coin==coin)&(P.who=='MM')].set_index('day'); b=P[(P.coin==coin)&(P.who=='other')].set_index('day')
    r=(a.p50/b.p50); print(coin,'MM/other median ratio by day',r.round(2).tolist(),'| MM median / median trade',(a.p50/a.med_trade).round(2).mean(),'other/median trade',(b.p50/b.med_trade).round(2).mean(),'| mean ratio',(a['mean']/b['mean']).round(2).mean())
print('\nTrailing digit (lot units, excluding multiples of 10), share of digits 1..9; chi2 vs uniform')
D=[]
for (coin,lab),c in digc.items():
    ch=chisquare(c); sh=c/c.sum(); V=np.sqrt(ch.statistic/(c.sum()*8))
    D.append(dict(coin=coin,who=lab,n=int(c.sum()),chi2=ch.statistic,p=ch.pvalue,cramerV=V,maxdev=np.abs(sh-1/9).max(),**{f'd{i+1}':sh[i] for i in range(9)}))
D=pd.DataFrame(D); D.to_csv('experiments/cartea_tests/partB_digits.csv',index=False); print(D.round(4).to_string())
