import sys, json, numpy as np, pandas as pd
from scipy import stats
import os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','src'))
from event_study import compute_event_car
import adjdata
S=adjdata.S
ev=pd.read_csv(f'{adjdata.D}/multi_etf_events.csv',dtype={'event_id':str,'etf_code':str})
for c in ['announcement_date','effective_date']: ev[c]=pd.to_datetime(ev[c])
ps=lambda s: [] if pd.isna(s) or str(s).strip()=='' else [x.strip() for x in str(s).split('|') if x.strip()]
ev['added_stocks']=ev['added_stocks'].apply(ps)
eh=ev[ev.has_additions==True]
fac=adjdata.factors()
def cars(pw,mr,anchor,W):
    rows=[]
    for _,e in eh.iterrows():
        for sid in e.added_stocks:
            if sid not in pw.columns: continue
            r={'event_id':e.event_id,'etf':e.etf_code,'year':e.announcement_date.year,'sid':sid}
            for w in W:
                try:
                    c=compute_event_car(stock_id=sid,event_announcement_date=e[anchor],prices_wide=pw,market_returns=mr,event_window=w)
                    r[str(w)]=float(c['CAR'].iloc[-1]) if not c.empty else np.nan
                except (ValueError,KeyError): r[str(w)]=np.nan
            rows.append(r)
    return pd.DataFrame(rows)
def summ(df,W):
    out={}
    groups=[('all',df)]+[(x,df[df.etf==x]) for x in ['0056','00713','00919']]
    groups+= [('2017-2021',df[df.year<=2021]),('2022-2023',df[(df.year>=2022)&(df.year<=2023)]),('2024-2025',df[df.year>=2024])]
    for lab,sub in groups:
        out[lab]={}
        for w in W:
            k=str(w); x=sub[k].dropna(); evm=sub.dropna(subset=[k]).groupby('event_id')[k].mean()
            st=stats.ttest_1samp(x,0); se=stats.ttest_1samp(evm,0) if len(evm)>1 else None
            out[lab][k]=dict(N_stock=len(x),mean_stock=x.mean(),t_stock=st.statistic,N_event=len(evm),mean_event=evm.mean(),
                             t_event=se.statistic if se else np.nan,p_event=se.pvalue if se else np.nan,neg=int((evm<0).sum()))
    return out
res={}
for adj in [False,True]:
    pw,mr=adjdata.load(adj); tag='adj' if adj else 'raw'
    WA=[(-30,0),(-5,0),(0,5),(1,11),(1,31)]; WE=[(-10,0),(1,20),(1,30)]
    da=cars(pw,mr,'announcement_date',WA); de=cars(pw,mr,'effective_date',WE)
    da.to_csv(f'{S}/ann_car_{tag}.csv',index=False); de.to_csv(f'{S}/eff_car_{tag}.csv',index=False)
    res[tag]=dict(ann=summ(da,WA),eff=summ(de,WE))
    # beta-adjusted 20d post-effective
    rt=pw.pct_change(fill_method=None); m_=mr; td=pw.index; rows=[]
    for _,e in eh.iterrows():
        t0=td.get_indexer([e.effective_date],method='bfill')[0]
        for sid in e.added_stocks:
            if sid not in pw.columns: continue
            y=rt[sid].iloc[t0-260:t0-40]; x=m_.iloc[t0-260:t0-40]; m=y.notna()&x.notna()
            if m.sum()<120 or t0+21>len(td): continue
            b,a=np.polyfit(x[m],y[m],1); ys=rt[sid].iloc[t0+1:t0+21]; xs=m_.iloc[t0+1:t0+21]
            if ys.isna().any(): continue
            rows.append(dict(event_id=e.event_id,etf=e.etf_code,beta=b,car_mkt=float((ys-xs).sum()),car_beta=float((ys-b*xs).sum()),mkt=float(xs.sum())))
    db=pd.DataFrame(rows); evm=db.groupby('event_id')[['car_mkt','car_beta','mkt']].mean(); bt={}
    for lab,sub in [('all',db)]+[(x,db[db.etf==x]) for x in ['0056','00713','00919']]:
        em=sub.groupby('event_id').car_beta.mean(); e_=stats.ttest_1samp(em,0); s_=stats.ttest_1samp(sub.car_beta,0)
        bt[lab]=dict(N_stock=len(sub),mean_stock=sub.car_beta.mean(),t_stock=s_.statistic,N_event=len(em),mean_event=em.mean(),t_event=e_.statistic,p_event=e_.pvalue,neg=int((em<0).sum()),beta_med=sub.beta.median())
    bt['mkt_event_avg']=evm.mkt.mean()
    res[tag]['beta']=bt
# ex-div incidence inside E+1..E+20
pw,_=adjdata.load(False); td=pw.index
f=fac.copy(); i=np.searchsorted(td.values,f.date.values); f=f[i<len(td)].assign(k=i[i<len(td)])
cnt=0; tot=0; drop=[]
for _,e in eh.iterrows():
    t0=td.get_indexer([e.effective_date],method='bfill')[0]
    for sid in e.added_stocks:
        if sid not in pw.columns: continue
        tot+=1; g=f[(f.stock_id==sid)&(f.k>t0)&(f.k<=t0+20)]
        if len(g): cnt+=1; drop.append(float(np.log(g.f).sum()))
res['exdiv_in_E1_20']=dict(n=cnt,total=tot,mean_logdrop=float(np.mean(drop)) if drop else 0)
json.dump(res,open(f'{S}/adj_results.json','w'),default=float,indent=1,ensure_ascii=False)
def p(tag,part,lab,k):
    v=res[tag][part][lab][k]; return f"{v['mean_stock']*100:+.2f}%(t{v['t_stock']:.2f},N{v['N_stock']}) | ev {v['mean_event']*100:+.2f}%(t{v['t_event']:.2f},p{v['p_event']:.3f},neg{v['neg']}/{v['N_event']})"
for part,W in [('ann',['(-30, 0)','(-5, 0)','(0, 5)','(1, 11)','(1, 31)']),('eff',['(-10, 0)','(1, 20)','(1, 30)'])]:
    for lab in ['all','0056','00713','00919','2017-2021','2022-2023','2024-2025']:
        for k in W: print(part,lab,k,'RAW',p('raw',part,lab,k),'  ADJ',p('adj',part,lab,k))
for tag in ['raw','adj']:
    for lab in ['all','0056','00713','00919']:
        v=res[tag]['beta'][lab]; print('beta',tag,lab,f"{v['mean_stock']*100:+.2f}%(t{v['t_stock']:.2f},N{v['N_stock']}) ev {v['mean_event']*100:+.2f}% t{v['t_event']:.2f} p{v['p_event']:.4f} neg{v['neg']}/{v['N_event']} medβ{v['beta_med']:.2f}")
    print('mkt',tag,res[tag]['beta']['mkt_event_avg'])
print(res['exdiv_in_E1_20'])
