import numpy as np, pandas as pd, pickle, glob, sys
C='experiments/cartea_tests/cache'
users=pd.read_csv('data/mapdir/users.csv',header=None,names=['addr','uid']); u2a=dict(zip(users.uid,users.addr))
cand=pd.read_csv('data/processed/market_maker_candidates.csv')
out=[]
def L(d,c): return [pickle.load(open(f,'rb')) for f in sorted(glob.glob(f'{C}/neu_{d}_{c}_*.pkl'))]
ST={0:'badAlo',1:'open'}
for c in ['btc','eth','sol']:
  mm=set(cand[cand.coin==c.upper()].address)
  for d in ['20251215','20251216','both']:
    ds=['20251215','20251216'] if d=='both' else [d]
    rs=sum([L(x,c) for x in ds],[])
    acc=sum(r['acc_cnt'] for r in rs).reshape(18,8); rej=sum(r['rej_cnt'] for r in rs).reshape(18,8)
    n_acc=acc.sum(); n_rej=rej.sum(); n_bad=rej[0].sum()
    alo_open=acc[1,0]; alo_marg=acc[3,0]+acc[6,0]+acc[8,0]+acc[15,0]+acc[17,0]
    alo_sub_strict=n_bad+alo_open           # bad-Alo rejections + accepted Alo opens
    alo_sub_all=n_bad+alo_open+alo_marg      # plus other Alo rejects logged in accepted files
    # per-user
    us={}
    for r in rs:
        k,cn=r['user_side']
        for kk,cc in zip(k,cn): us[kk]=us.get(kk,0)+cc
    s=pd.Series(us); uid=(s.index//2); df=s.groupby([uid,s.index%2]).sum().unstack(fill_value=0); df.columns=['buy','sell']
    df['tot']=df.buy+df.sell; df=df.sort_values('tot',ascending=False); tot=df.tot.sum()
    top=[df.tot.iloc[:k].sum()/tot for k in (1,3,8)]
    top8=df.index[:8]; inmm=[u2a.get(u) in mm for u in top8]
    # users needed for 95%
    n95=int((df.tot.cumsum()/tot<0.95).sum()+1)
    # polarization: user-second, n>=2
    U=[];N=[];S=[]
    for r in rs: U.append(r['us'][0]);N.append(r['us'][1]);S.append(r['us'][2])
    N=np.concatenate(N);S=np.concatenate(S)
    m=N>=2; pure=((S==0)|(S==N))[m].mean(); maxsh=(np.maximum(S,N-S)[m]/N[m]); wshare=(np.maximum(S,N-S)[m].sum()/N[m].sum())
    gb=df.buy.sum()/tot
    out.append(dict(coin=c,day=d,acc_records=int(n_acc),rej_records=int(n_rej),badAlo=int(n_bad),share_all_msgs=n_bad/(n_acc+n_rej),
      share_rej_file_of_all=n_rej/(n_acc+n_rej),
      alo_open=int(alo_open),alo_rejected_share_strict=n_bad/alo_sub_strict,alo_rejected_share_all=n_bad/alo_sub_all,
      top1=top[0],top3=top[1],top8=top[2],n_users_95=n95,n_users=len(df),top8_in_mm=sum(inmm),buy_share=gb,
      us_pure_frac_n2=pure,us_maxside_share_wtd=wshare,frac_userseconds_n2=m.mean(),
      top8_addrs=';'.join(f'{u2a.get(u,"?")[:8]}({int(t)})' for u,t in zip(top8,df.tot.iloc[:8]))))
R=pd.DataFrame(out); pd.set_option('display.width',250); pd.set_option('display.max_colwidth',400)
R.to_csv('experiments/cartea_tests/neutrinos_summary.csv',index=False); print(R.drop(columns='top8_addrs').round(4).T.to_string())
