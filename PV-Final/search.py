"""Development-only search. The last 32 days never enter this grid."""
from pathlib import Path

import numpy as np
import pandas as pd
import solution as s

# Columns: forecast level, forecast roughness, last observed level,
# last observed roughness, seven-day mean level. Infinity disables a term.
BANDWIDTHS = [
    (.085, .026, .23, .12, np.inf),
    (.085, .026, .23, np.inf, np.inf),
    (.100, .030, .20, np.inf, np.inf),
    (.100, .030, .20, .20, .40),
    (.120, .025, .15, np.inf, np.inf),
    (.100, .020, .15, .11, .32),
    (.100, .020, np.inf, np.inf, np.inf),
    (.070, .030, .18, np.inf, np.inf),
    (.100, .022, .15, .15, np.inf),
]


def search_case(model, history, forecast, target):
    X, y, conversion = model
    g = s._days(forecast, 'nwp_ghi')
    ref = s._profile(g)
    obs = s._days(history, 'lmd_ghi')
    old = s._level(obs, s._profile(s._days(history, 'nwp_ghi')))
    query = s._features(g, ref, old[None, :], obs[-1:])
    a, b, c = conversion[forecast.site.iloc[0]]
    t = forecast.nwp_temp.to_numpy()
    row = {}
    for i, widths in enumerate(BANDWIDTHS):
        dist = np.square((X - query) / widths).sum(1)
        w = np.exp(-.5 * (dist - dist.min()))
        cum = w.cumsum()
        median = y[np.searchsorted(cum, cum[-1] * .5)]
        for alpha in [0, .4, 1]:
            level = (1 - alpha) * median + alpha * (w @ y) / cum[-1]
            for beta in [0, .3, .6, .85, 1]:
                shape = (1 - beta) * ref + beta * g / max(.01, query[0, 0])
                z = level * shape.ravel() / 1000
                pred = np.clip(z * (a + b * (t - 20) / 10 + c * z), 0, 1)
                row[(i, alpha, beta)] = np.mean(np.abs(pred - target)) * 100
    return row


def main():
    data = pd.read_csv('train.csv', parse_dates=['time'])
    rows = []
    for k in (93, 141, 189, 237, 285):
        cutoff = data.time.min() + pd.Timedelta(days=k)
        model = s.fit(data[data.time < cutoff])
        for _, df in data.groupby('site'):
            for j in range(k + 7, k + 48):
                history = df.iloc[(j - 7) * 96:j * 96]
                day = df.iloc[j * 96:(j + 1) * 96]
                target = day.power_mw.to_numpy() / day.capacity_mw.iloc[0]
                rows.append(search_case(model, history, day.iloc[:, :5], target))
    scores = pd.DataFrame(rows)
    assert scores.shape == (615, 135)
    scores.columns = pd.MultiIndex.from_tuples(
        scores.columns, names=['bandwidth_id', 'mean_weight', 'forecast_weight'])
    Path('q3').mkdir(exist_ok=True)
    scores.mean().rename('dev_nmae').to_csv('q3/search.csv')


if __name__ == '__main__':
    main()
