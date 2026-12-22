"""Expanding-window development folds and the untouched teacher evaluation interface."""
from pathlib import Path
import pandas as pd
import numpy as np
import baseline, solution

def evaluate():
    data = pd.read_csv('train.csv', parse_dates=['time'])
    rows, curves = [], []
    assert not data.isna().any().any() and not data.duplicated(['time','site']).any()
    assert data.groupby('site').time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    for days, blocks in [(93,6),(141,6),(189,6),(237,6),(285,6),(333,4)]:
        cutoff = data.time.min()+pd.Timedelta(days=days)
        train = data[data.time<cutoff]
        model = solution.fit(train)
        base = baseline.fit(train)
        for site, d in data[data.time>=cutoff].groupby('site'):
            for i in range(blocks):
                sample = d.iloc[i*768:(i+1)*768]
                h, f = sample.iloc[:672], sample.iloc[672:,:5]
                truth = sample.power_mw.to_numpy()[-96:]
                preds = dict(naive=h.power_mw.to_numpy()[-96:],ridge=baseline.predict(base,h,f))
                for mode in ['no_roughness','no_history','add_variation','week','full']:
                    preds[mode] = solution.estimate(model,h,f,mode)
                assert np.allclose(preds['full'],solution.predict(model,h,f))
                assert all(p.shape==(96,) and np.isfinite(p).all() for p in preds.values())
                losses = {k:np.mean(abs(p-truth))*100/f.capacity_mw.iloc[0] for k,p in preds.items()}
                rows.append(dict(days=days,site=site,date=f.time.iloc[0].date(),**losses))
                curves.append(pd.DataFrame(dict(site=site,time=f.time,actual=truth,**preds)))
    out = Path('q3')
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'scores.csv',index=False)
    pd.concat(curves).to_csv(out/'predictions.csv',index=False)
    print(df.groupby('days').mean(numeric_only=True).round(5).to_string())
    print(df.groupby(df.days==333).mean(numeric_only=True).round(5).to_string())
    print(df[df.days==333].round(4).to_string(index=False))

if __name__=='__main__':
    evaluate()

