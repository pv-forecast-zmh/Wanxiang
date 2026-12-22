"""Recreate the color report figures using the saved per-point experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import solution

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
FONT = next((f for f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'PingFang SC')
             if f in font_manager.get_font_names()), 'DejaVu Sans')
plt.rcParams.update({'font.family': FONT, 'axes.unicode_minus': False, 'font.size': 12,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .75,
    'legend.frameon': False, 'legend.handlelength': 2.7, 'legend.columnspacing': 1.7,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'pdf.fonttype': 42,
    'lines.markersize': 5, 'lines.linewidth': 1.6, 'savefig.facecolor': 'white'})
# Color is reserved for the plotted data. Type and axes stay black.
NAVY, ORANGE, TEAL, ROSE = '#112F59', '#C06B13', '#008271', '#B93E56'
COLORS = (NAVY, ORANGE, TEAL, ROSE)
STYLES = ('-', (0,(6,2.4)), (0,(1,1.5)), (0,(6,2,1,2)))
MARK = ('o','s','^','D')

def finish(fig, name):
    fig.tight_layout(pad=.48)
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', pad_inches=.055)
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight', pad_inches=.055, dpi=210)
    plt.close(fig)

def line(ax,x,y,k,label,step=None):
    ax.plot(x,y,color=COLORS[k],ls=STYLES[k],lw=2.1 if not k else 1.95,
            marker=MARK[k] if step else None, markevery=step, mec=COLORS[k],
            mfc='white' if k else COLORS[k],label=label)

def legend(ax,n):
    ax.legend(ncol=n,loc='lower center',bbox_to_anchor=(.5,1.005),borderaxespad=0)

def series(ax,f,items,unit,ticks):
    for j,(var,name) in enumerate(items):
        line(ax,np.arange(len(f)),f[var],j,name,6 if j==2 else None)
    ax.set_ylabel(unit)
    ax.set_xticks(ticks, f.index[ticks].strftime('%H:%M'))
    ax.set_xlim(0,len(f)-1)
    ax.set_ylim(bottom=-.01*max(f[x].max() for x,_ in items))
    legend(ax,len(items))

def pvod():
    case=pd.read_csv(OUT/'worst.csv',index_col='ds',parse_dates=True)
    times=np.arange(0,96,12)
    fig,ax=plt.subplots(figsize=(9,3.45))
    series(ax,case,[('y','实测功率'),('SeasonalNaive','季节朴素法'),
          ('AutoRidge','自动岭回归')],'功率（原始单位）',times)
    finish(fig,'q1_window')

    w=pd.read_csv(OUT/'window_mae.csv')
    diff=w.SeasonalNaive-w.AutoRidge
    fig,ax=plt.subplots(figsize=(9,2.6))
    x=np.arange(1,len(w)+1)
    ax.bar(x,diff,color=[TEAL if v>0 else ORANGE for v in diff],edgecolor='none')
    ax.axhline(0,lw=.8,color='k')
    ax.set(xticks=[1,4,8,12,16,20,24,28,32],xlim=(.2,32.8),ylim=(-.36,.43),
           ylabel='MAE 差值',xlabel='测试窗口序号（按起报时间排列）')
    for i in [diff.idxmin(),diff.idxmax()]:
        ax.text(i+1,diff[i]+(.025 if diff[i]>0 else -.025),f'{diff[i]:+.3f}',
                ha='center',va='bottom' if diff[i]>0 else 'top',fontsize=10)
    finish(fig,'q1_delta')

    if not (OUT/'weather_windows.csv').exists():
        raise FileNotFoundError('Run compare.py first to calculate weather_windows.csv')
    windows=pd.read_csv(OUT/'weather_windows.csv')
    assert windows.origin.tolist()==w.origin.tolist()
    gain=w.SeasonalNaive-w.WeatherForest
    fig,ax=plt.subplots(figsize=(9,3.45))
    for i,(label,mask) in enumerate([('小变化',windows.group=='stable'),
                                   ('大变化',windows.group=='changed')]):
        count=int((gain[mask]>0).sum())
        ax.scatter(windows.change[mask],gain[mask],marker=['o','^'][i],s=47,
               facecolors=['white',TEAL][i],edgecolors=[ORANGE,TEAL][i],linewidths=1.4,
               label=f'{label}组（随机森林胜出 {count}/{mask.sum()}）')
    ax.axvline(40.354166666666664,c='black',ls='--',lw=.9)
    ax.axhline(0,c='black',lw=.75)
    ax.set(xlabel='相邻两天的平均辐照度绝对差 D',ylabel='MAE 差值',ylim=(-.44,.85))
    ax.text(44,.67,'分界值 40.35',fontsize=10.5)
    legend(ax,2)
    finish(fig,'q2_scatter')

    fig,axes=plt.subplots(2,1,figsize=(9,5.45))
    series(axes[0],case,[('y','实测功率'),('WeatherForest','气象随机森林'),
            ('DirectRidge','直接岭回归')],'功率（原始单位）',times)
    series(axes[1],case,[('lmd_totalirrad','实测总辐照度'),('nwp_globalirrad','预报总辐照度')],
            '辐照度（原始单位）',times)
    for ax in axes:
        for t in [36,56]:
            ax.axvline(t,ls=':',color='k',lw=1)
        ax.set_xticks([0,12,24,36,46,56,68,80,92],case.index[[0,12,24,36,46,56,68,80,92]].strftime('%H:%M'))
    finish(fig,'q2_case')

def study():
    data=pd.read_csv(ROOT/'train.csv',parse_dates=['time'])
    train=data[data.time<'2025-11-30']
    auto=[]
    fig,ax=plt.subplots(figsize=(9,3.1))
    for j,(site,d) in enumerate(train.groupby('site')):
        ratio=solution._level(solution._days(d,'lmd_ghi'),solution._profile(solution._days(d,'nwp_ghi')))
        cor=[np.corrcoef(ratio[:-i],ratio[i:])[0,1] for i in range(1,8)]
        auto.append([site]+cor)
        line(ax,np.arange(1,8),cor,j,site+' 站',1)
    pd.DataFrame(auto,columns=['site']+list(range(1,8))).to_csv(OUT/'correlation.csv',index=False)
    ax.set(xlabel='滞后天数',ylabel='日强度自相关系数',ylim=(-.025,.7),xlim=(.8,7.2))
    legend(ax,3)
    finish(fig,'q3_correlation')

    # Reconstruct one validation example with the same frozen training library.
    X,y,_=solution.fit(train)
    station=data[data.site=='B'].set_index('time')
    day=station.loc['2025-12-07'].copy()
    hist=station.loc['2025-11-30':'2025-12-06']
    g=solution._days(day,'nwp_ghi')
    ref=solution._profile(g)
    obs=solution._days(hist,'lmd_ghi')
    old=solution._level(obs,solution._profile(solution._days(hist,'nwp_ghi')))
    q=solution._features(g,ref,old[None,:],obs[-1:])
    dist=np.square((X[:,:3]-q[:,:3])/[.085,.026,.23]).sum(1)
    cum=np.exp(-.5*(dist-dist.min())).cumsum()
    m=y[np.searchsorted(cum,cum[-1]/2)]
    day['adjusted']=(m*(.15*ref+.85*g/max(.01,q[0,0]))).ravel()
    day[['nwp_ghi','adjusted','lmd_ghi']].to_csv(OUT/'calibration.csv')
    print('B 12/07: X, M, observed L',q[0,0],m,solution._level(solution._days(day,'lmd_ghi'),ref)[0])
    fig,ax=plt.subplots(figsize=(9,3.0))
    series(ax,day.iloc[20:77],[('lmd_ghi','实测辐照度'),('nwp_ghi','原始预报'),('adjusted','校准后')],
           '辐照度（W/m²）',np.arange(0,57,8))
    finish(fig,'q3_calibration')

    grid=pd.read_csv(ROOT/'q3/search.csv')
    grid=grid[grid.bandwidth_id==1]
    fig,ax=plt.subplots(figsize=(9,3.15))
    for j,(weight,df) in enumerate(grid.groupby('mean_weight')):
        line(ax,df.forecast_weight,df.dev_nmae,j,['加权中位数','中位数与均值混合','加权均值'][j],1)
    ax.set(xlabel='归一化预报曲线的权重',ylabel='开发期 nMAE（%）',
           xticks=[0,.3,.6,.85,1],ylim=(2.72,3.05))
    ax.annotate('2.7839%',(.85,2.783863),xytext=(.57,2.745),fontsize=10.5,
                arrowprops=dict(arrowstyle='-',lw=.8))
    legend(ax,3)
    finish(fig,'q3_search')

    scores=pd.read_csv(ROOT/'q3/scores.csv')
    scores.groupby('days').mean(numeric_only=True).to_csv(OUT/'folds.csv')
    dec=scores[scores.days==333].copy()
    dec['gain']=dec.ridge-dec.full
    fig,ax=plt.subplots(figsize=(9,3.12))
    for j,(site,f) in enumerate(dec.groupby('site')):
        x=np.arange(4)+(j-1)*.235
        ax.bar(x,f.gain,width=.21,edgecolor=COLORS[j],color=COLORS[j] if j!=1 else 'white',
               label=site+' 站',hatch=[None,'////',None][j])
    ax.axhline(0,color='black',lw=.85)
    ax.set(xticks=np.arange(4),xticklabels=['12 月 7 日','12 月 15 日','12 月 23 日','12 月 31 日'],
           ylabel='误差降幅（百分点）',ylim=(-2,2.5))
    legend(ax,3)
    finish(fig,'q3_gain')

    pred=pd.read_csv(ROOT/'q3/predictions.csv',parse_dates=['time']).set_index('time')
    fig,axes=plt.subplots(1,2,figsize=(10,3.45))
    for ax,(site,date) in zip(axes,[('B','2025-12-31'),('C','2025-12-15')]):
        d=pred[pred.site==site].loc[date].iloc[20:77]
        series(ax,d,[('actual','实测'),('ridge','原岭回归'),('full','相似日法')],'功率（MW）',np.arange(0,57,12))
        ax.set_xlabel(site+' 站   '+date)
    finish(fig,'q3_cases')

if __name__=='__main__':
    pvod()
    study()
