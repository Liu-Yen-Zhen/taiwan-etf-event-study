import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','src'))
from event_study import compute_event_car
import adjdata
OUT=adjdata.S
fm.fontManager.addfont('/System/Library/Fonts/STHeiti Light.ttc')
plt.rcParams['font.family']=[fm.FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc').get_name()]
plt.rcParams['axes.unicode_minus']=False
pw,mr=adjdata.load(True)
ev=pd.read_csv(f'{adjdata.D}/multi_etf_events.csv',dtype={'event_id':str,'etf_code':str})
ev['effective_date']=pd.to_datetime(ev['effective_date'])
ps=lambda s: [] if pd.isna(s) or str(s).strip()=='' else [x.strip() for x in str(s).split('|') if x.strip()]
ev['added_stocks']=ev['added_stocks'].apply(ps)
recs=[]
for _,e in ev.iterrows():
    for sid in e.added_stocks:
        try: c=compute_event_car(stock_id=sid,event_announcement_date=e.effective_date,prices_wide=pw,market_returns=mr,event_window=(-30,30))
        except (ValueError,KeyError): continue
        if c.empty or c['CAR'].isna().any() or len(c)<61: continue
        c=c[['relative_day','CAR']].copy(); c['event_id']=e.event_id; c['etf']=e.etf_code; c['sid']=sid; recs.append(c)
df=pd.concat(recs)
evd=df.groupby(['etf','event_id','relative_day']).CAR.mean().reset_index()
def reb(s): return (s-s.loc[0])*100
path={etf:reb(evd[evd.etf==etf].groupby('relative_day').CAR.mean()) for etf in ['00919','00713','0056']}
nev={etf:evd[evd.etf==etf].event_id.nunique() for etf in path}
path_all=reb(evd.groupby('relative_day').CAR.mean())
print('events',nev,'all',evd.event_id.nunique(),'stock-events',df.groupby(['event_id','sid']).ngroups)
tab=pd.DataFrame({**path,'all':path_all}); tab.to_csv(f'{OUT}/eff_path_adj.csv'); print(tab.loc[[-30,-10,0,10,20,30]].round(2))
col={'00919':'#257de0','00713':'#f47230','0056':'#00b894'}
fig,ax=plt.subplots(figsize=(8.6,4.6),dpi=220)
ax.axhline(0,color='#bdbdbd',lw=1); ax.axvline(0,color='#666666',lw=1,ls=(0,(4,3)))
for etf in ['00919','00713','0056']:
    s=path[etf]; ax.plot(s.index,s.values,color=col[etf],lw=2,solid_capstyle='round',solid_joinstyle='round',label=f'{etf}（{nev[etf]} 次調整）')
ax.plot(path_all.index,path_all.values,color='#191919',lw=2.6,label=f'三檔合計（{evd.event_id.nunique()} 次調整）')
ymin,ymax=ax.get_ylim()
ax.text(0.6,ymax-0.2,'生效日：新成分股名單正式生效',fontsize=8.5,color='#444444',va='top')
ends={etf:path[etf].iloc[-1] for etf in path}; ends['all']=path_all.iloc[-1]
names={'00919':'00919','00713':'00713','0056':'0056','all':'合計'}
order=sorted(ends.items(),key=lambda kv:kv[1]); pos=[]; last=-1e9
for k,v in order:
    y=max(v,last+0.75); pos.append((k,v,y)); last=y
for k,v,y in pos:
    ax.annotate(f'{names[k]} {v:+.1f}%',xy=(30,v),xytext=(31.5,y),fontsize=8.5,color='#191919',va='center',
                arrowprops=dict(arrowstyle='-',color='#9e9e9e',lw=0.6) if abs(y-v)>0.2 else None)
ax.set_xlim(-30,38); ax.set_xticks(range(-30,31,10))
ax.set_xlabel('相對生效日的交易日（0 = 生效日）',fontsize=9,color='#444444')
ax.set_ylabel('累積超額報酬（%，生效日 = 0）',fontsize=9,color='#444444')
ax.grid(axis='y',color='#ececec',lw=0.8); ax.set_axisbelow(True)
for s in ['top','right']: ax.spines[s].set_visible(False)
for s in ['left','bottom']: ax.spines[s].set_color('#bdbdbd')
ax.tick_params(colors='#666666',labelsize=8.5)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.0),fontsize=8.5,frameon=False,ncol=4,handlelength=1.8,columnspacing=1.4)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_eff_car_adj.png'); print('saved')
