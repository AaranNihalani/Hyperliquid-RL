import numpy as np, pandas as pd
C='experiments/cartea_tests/cache'; DAYS=['20251202','20251204','20251209','20251211','20251215','20251216','20251218','20251223']
cand=pd.read_csv('data/processed/market_maker_candidates.csv')
rows=[]
for d in DAYS:
    T=pd.read_pickle(f'{C}/trades_{d}.pkl'); T['nt']=T.px*T.sz
    for coin in ['BTC','ETH','SOL']:
        t=T[T.coin==coin]
        mm=set(cand[cand.coin==coin].address)
        vol=pd.concat([t.groupby('u0').nt.sum(),t.groupby('u1').nt.sum()],axis=1).fillna(0).sum(axis=1).sort_values(ascending=False)
        sets={'candidates':mm,'top10_cand':set(vol[vol.index.isin(mm)].index[:10]),'top10_all':set(vol.index[:10])}
        # taker = buyer(u0) if aggr B else seller(u1)
        B=(t.aggr=='B').values
        taker=np.where(B,t.u0,t.u1); maker=np.where(B,t.u1,t.u0)
        for name,S in sets.items():
            bm=t.u0.isin(S).values; sm=t.u1.isin(S).values; w=t.nt.values
            tm=np.isin(taker,list(S)); mk=np.isin(maker,list(S))
            r=dict(day=d,coin=coin,mmdef=name,n=len(t),self_trade=float((t.u0==t.u1).mean()))
            for lab,ww in (('cnt',np.ones(len(t))),('ntl',w)):
                tot=ww.sum(); pb=(ww*bm).sum()/tot; ps=(ww*sm).sum()/tot
                both=(ww*(bm&sm)).sum()/tot; neither=(ww*(~bm&~sm)).sum()/tot
                r[f'{lab}_both']=both; r[f'{lab}_neither']=neither; r[f'{lab}_pB']=pb; r[f'{lab}_pS']=ps
                r[f'{lab}_exp_both']=pb*ps; r[f'{lab}_ratio']=both/(pb*ps) if pb*ps>0 else np.nan
                r[f'{lab}_exp_neither']=(1-pb)*(1-ps)
                # aggressor-role: taker MM / maker MM
                pt=(ww*tm).sum()/tot; pm=(ww*mk).sum()/tot
                r[f'{lab}_pTakerMM']=pt; r[f'{lab}_pMakerMM']=pm
                r[f'{lab}_MMtakes_from_MM']=(ww*(tm&mk)).sum()/tot
                r[f'{lab}_ratio_role']=(ww*(tm&mk)).sum()/tot/(pt*pm) if pt*pm>0 else np.nan
                # MM taker share hitting MM makers relative to MM taker's trades
                r[f'{lab}_MMtaker_share_vs_MMmaker']=(ww*(tm&mk)).sum()/max((ww*tm).sum(),1e-12)
                r[f'{lab}_nonMMtaker_share_vs_MMmaker']=(ww*(~tm&mk)).sum()/max((ww*~tm).sum(),1e-12)
                # aggressor side split
                for sd in 'AB':
                    m=(t.aggr==sd).values; tt=ww[m].sum()
                    a=(ww[m]*bm[m]).sum()/tt; b=(ww[m]*sm[m]).sum()/tt
                    r[f'{lab}_{sd}_both']=(ww[m]*(bm[m]&sm[m])).sum()/tt; r[f'{lab}_{sd}_ratio']=r[f'{lab}_{sd}_both']/(a*b) if a*b>0 else np.nan
            rows.append(r)
R=pd.DataFrame(rows); R.to_csv('experiments/cartea_tests/partA_by_day.csv',index=False)
pd.set_option('display.width',250)
print(R[R.mmdef=='candidates'][['day','coin','n','self_trade','cnt_both','cnt_neither','cnt_pB','cnt_pS','cnt_ratio','ntl_both','ntl_ratio','ntl_ratio_role','cnt_ratio_role']].round(4).to_string())
g=R.groupby(['mmdef','coin'])[['cnt_both','cnt_neither','cnt_ratio','ntl_both','ntl_neither','ntl_ratio','ntl_ratio_role','cnt_A_ratio','cnt_B_ratio','ntl_pB','ntl_pS','ntl_MMtaker_share_vs_MMmaker','ntl_nonMMtaker_share_vs_MMmaker']]
print(g.mean().round(4).to_string()); print(g.min().round(3)[['cnt_ratio','ntl_ratio']].to_string()); print(g.max().round(3)[['cnt_ratio','ntl_ratio']].to_string())
