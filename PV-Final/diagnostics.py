"""Additional diagnostics. All target-day observations enter after forecasting."""
from pathlib import Path
import numpy as np
import pandas as pd
from figures import OUT, ROOT, finish, line, plt, legend, NAVY, ORANGE, TEAL


def timing(frame):
    base = frame[frame.model.isin(['SeasonalNaive', 'AutoRidge'])].copy()
    assert base.groupby(['model','lead']).size().eq(32).all()
    g = base.groupby(['lead','model']).absolute_error.mean().unstack()
    h = base.groupby([(base.lead-1)//16, 'model']).absolute_error.mean().unstack()
    for m in ['SeasonalNaive','AutoRidge']:
        h[m+'_share'] = h[m] / h[m].sum()*100
        print(m,'peak',g[m].idxmax(),g[m].max(),'share 33-64',h[m+'_share'].iloc[2:4].sum())
    h['gain']=h.SeasonalNaive-h.AutoRidge
    print(h.round(5).to_string())
    print('fraction of total improvement', h.gain.iloc[2:4].sum()/h.gain.sum())
    g.to_csv(OUT/'lead_mae.csv')
    h.to_csv(OUT/'lead_blocks.csv')
    fig,ax=plt.subplots(figsize=(9,3.7))
    for k,(name,label) in enumerate([('SeasonalNaive','季节朴素法'),('AutoRidge','自动岭回归')]):
        line(ax,g.index,g[name],k,label)
    for x in (32.5,64.5):
        ax.axvline(x,lw=.9,ls=':',color='black')
    ax.set(xlim=(1,96),ylim=(0,None),xticks=[1,16,32,48,64,80,96],
           xlabel='预测步数（每步 15 分钟）',ylabel='32 个窗口的平均绝对误差')
    legend(ax,2)
    finish(fig,'q1_time')


def signed(frame):
    from pvod import CSV, load_station
    station=load_station(CSV).set_index('ds')
    df=frame[frame.model=='WeatherForest'].set_index('ds').join(
        station[['lmd_totalirrad','nwp_globalirrad']])
    assert len(df)==3072 and df.index.is_unique
    df['dI']=df.nwp_globalirrad-df.lmd_totalirrad
    df['dP']=df.y_pred-df.y
    df['e0']=frame[frame.model=='SeasonalNaive'].set_index('ds').absolute_error
    # The filter on forecast irradiance is available before prediction.
    df=df[df.nwp_globalirrad>0].copy()
    cuts=[-np.inf,-200,-50,50,200,np.inf]
    df['band']=pd.cut(df.dI,cuts)
    df.to_csv(OUT/'irradiance_errors.csv')
    table=df.groupby('band',observed=True).agg(n=('dI','size'),bias=('dP','mean'),
            forest=('absolute_error','mean'),naive=('e0','mean'))
    print(table.round(5).to_string())
    table.to_csv(OUT/'error_bins.csv')
    print('n',len(df),'corr',df.dI.corr(df.dP),'sign',((df.dI*df.dP)>0).mean())
    fig,ax=plt.subplots(figsize=(9,4.25))
    ax.scatter(df.dI,df.dP,s=12,color=NAVY,alpha=.4,lw=0,rasterized=False)
    ax.axhline(0,lw=.7,c='black')
    ax.axvline(0,lw=.7,c='black')
    for t,col,delta in [('02:45',TEAL,(14,-7)),('07:45',ORANGE,(10,15))]:
        row=df.loc['2019-06-07 '+t]
        ax.scatter(row.dI,row.dP,s=62,c=col,edgecolors='white',lw=.7)
        ax.annotate(t,(row.dI,row.dP),xytext=delta,textcoords='offset points',
                    bbox=dict(fc='white',ec='none',pad=.7),fontsize=11)
    ax.set(xlabel='辐照度误差（预报值减实测值）',ylabel='功率误差（预测值减实测值）')
    finish(fig,'q2_bias')


def sensitivity():
    local=pd.read_csv(ROOT/'q3/scores.csv').query('days==333')
    rows=[]
    for col in ['date','site']:
        for key in sorted(local[col].unique()):
            sample=local[local[col]!=key]
            r=sample.ridge.mean()
            f=sample.full.mean()
            rows.append([key,len(sample),r,f,r-f])
    table=pd.DataFrame(rows,columns=['omitted','n','ridge','full','gain'])
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT/'sensitivity.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,3.5))
    x=np.arange(7)
    for j,v in enumerate(table.gain):
        color=TEAL if v>0 else ORANGE
        ax.plot([j,j],[0,v],color=color,lw=2.8)
        ax.scatter(j,v,c=color,s=60,zorder=3)
        ax.text(j,v+(.022 if v>=0 else -.022),f'{v:+.3f}',ha='center',
                va='bottom' if v>=0 else 'top',fontsize=10.5)
    ax.axhline(0,lw=.8,c='black')
    ax.axvline(3.5,lw=.85,ls=':',c='black')
    ax.set(xticks=x,xticklabels=['12 月 7 日','12 月 15 日','12 月 23 日','12 月 31 日','A 站','B 站','C 站'],
       ylim=(-.41,.36),xlim=(-.55,6.55),ylabel='误差降幅（百分点）',xlabel='每次暂时剔除的日期或场站')
    finish(fig,'q3_sensitivity')


if __name__=='__main__':
    frame=pd.concat([pd.read_csv(ROOT/f'q{i}/test_comparison_forecasts.csv',parse_dates=['ds'])
                     for i in (1,2)],ignore_index=True)
    timing(frame)
    signed(frame)
    sensitivity()
