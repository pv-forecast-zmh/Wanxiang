"""Diagnostic weather groups use held-out observations only AFTER forecasting."""
from pathlib import Path
import numpy as np
import pandas as pd
from pvod import CSV, load_station

def compare():
    frame = load_station(CSV).set_index('ds')
    frame['shift'] = frame.lmd_totalirrad.diff(96).abs()
    train = frame.iloc[:int(.6*len(frame))]
    # Align training bins to the test clock. Use complete training bins only.
    df = pd.concat([pd.read_csv(f'q{i}/test_comparison_forecasts.csv',
        parse_dates=['ds','origin']) for i in (1,2)])
    names = ['SeasonalNaive','AutoRidge','DirectRidge','WeatherForest']
    df = df[df.model.isin(names)].copy()
    assert df.groupby(['origin','ds']).model.nunique().eq(4).all()
    assert df.groupby(['origin','ds']).y.nunique().eq(1).all()
    assert len(df)==32*96*4
    start = df.ds.min()
    bins = train['shift'].groupby((train.index-start)//pd.Timedelta(days=1)).agg(['mean','count'])
    threshold = bins.loc[bins['count']==96,'mean'].median()
    df = df.join(frame[['lmd_totalirrad','nwp_globalirrad','shift']],on='ds')
    df['change'] = df.groupby('origin')['shift'].transform('mean')
    df['group'] = np.where(df.change<=threshold,'stable','changed')
    df[['origin','change','group']].drop_duplicates().sort_values('origin').to_csv('results/weather_windows.csv',index=False)
    print('Threshold', threshold,'training windows',(bins['count']==96).sum())
    g = df.groupby(['group','model']).agg(n=('origin','nunique'),mae=('absolute_error','mean'),
                                                     mse=('squared_error','mean'))
    g['rmse']=np.sqrt(g.pop('mse'))
    print(g)
    g.to_csv('results/weather.csv')
    losses=df.groupby(['origin','model']).absolute_error.mean().unstack()
    losses.to_csv('results/window_mae.csv')
    key=losses.mean(axis=1).idxmax()
    case=df[df.origin==key].pivot(index='ds',columns='model',values='y_pred').join(
        frame[['y','lmd_totalirrad','nwp_globalirrad']])
    case.to_csv('results/worst.csv')
    print(key,losses.loc[key],df[df.origin==key].change.iloc[0])
    print(case.loc[(case.y-case.SeasonalNaive).abs().idxmax()])
    print(case.loc[(case.y-case.WeatherForest).abs().idxmax()])
    print(case.iloc[::8].round(2).to_string())
    print('nwp and obs totals',case[['nwp_globalirrad','lmd_totalirrad']].sum())
    print('wins',losses.idxmin(axis=1).value_counts())

if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    compare()

