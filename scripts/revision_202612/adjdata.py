"""還原除權息後的日報酬：TWSE 用官方 TWT49U（除權息前收盤 / 參考價），上櫃用 FinMind 除權息結果表；大盤用加權報酬指數。"""
import numpy as np, pandas as pd, os
from pathlib import Path
S=os.path.dirname(os.path.abspath(__file__))
ROOT=Path(S).parents[1]
# data/ 不進版控；路徑可用環境變數覆寫
D=os.environ.get('ETF_PROCESSED_DIR',str(ROOT/'data'/'processed'))   # fetch_universe_data.py 產生
EXT=os.environ.get('ETF_EXTERNAL_DIR',str(ROOT/'data'/'external'))   # 除權息與含息大盤（見 README）
TPEX=['3211','3264','5347','5483','5508','5536','5904','8299']
def factors():
    e=pd.read_csv(f'{EXT}/twse_twt49u_ex_dividend.csv',dtype={'stock_id':str})  # 證交所除權息計算結果表 TWT49U
    tw=pd.DataFrame({'date':pd.to_datetime(e.ex_date),'stock_id':e.stock_id,'f':pd.to_numeric(e.close_before.astype(str).str.replace(',',''),errors='coerce')/pd.to_numeric(e.ref_price.astype(str).str.replace(',',''),errors='coerce'),'src':'twt49u'})
    parts=[tw]
    for sid in TPEX:
        q=pd.read_parquet(f'{EXT}/finmind_dividend/{sid}.parquet')  # FinMind TaiwanStockDividendResult
        parts.append(pd.DataFrame({'date':pd.to_datetime(q.date),'stock_id':sid,'f':q.before_price/q.after_price,'src':'finmind'}))
    c=pd.read_csv(f'{S}/tpex_div/tpex_div_2021_2026.csv',dtype={'stock_id':str})
    parts.append(pd.DataFrame({'date':pd.to_datetime(c.date),'stock_id':c.stock_id,'f':c.before_price/c.after_price,'src':'finmind'}))
    f=pd.concat(parts,ignore_index=True)
    f=f[np.isfinite(f.f)&(f.f>0.5)&(f.f<5)].drop_duplicates(['stock_id','date'])
    return f
def load(adjust=True):
    pl=pd.read_parquet(f'{D}/multi_etf_stock_prices.parquet')
    pw=pl.pivot(index='date',columns='stock_id',values='close').sort_index()
    pw=pw.where(pw>0); td=pw.index
    if not adjust:
        return pw, pw['TAIEX'].pct_change(fill_method=None)
    f=factors(); f=f[f.stock_id.isin(pw.columns)]
    i=np.searchsorted(td.values,f.date.values,side='left'); ok=i<len(td)
    f=f[ok].assign(d=td[i[ok]])
    fac=f.groupby(['d','stock_id']).f.prod().unstack().reindex(index=td,columns=pw.columns).fillna(1.0)
    r=pw.pct_change(fill_method=None)
    radj=(1+r)*fac-1
    padj=(1+radj.fillna(0)).cumprod().where(pw.notna())
    tr=pd.read_parquet(f'{EXT}/taiex_total_return.parquet')['ret']  # 發行量加權股價報酬指數日報酬
    mr=tr.reindex(td)
    padj['TAIEX']=(1+mr.fillna(0)).cumprod()
    return padj, mr
