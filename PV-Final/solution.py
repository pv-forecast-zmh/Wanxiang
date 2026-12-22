"""Day-ahead PV prediction by conditional median of normalized analogue days.
Only numpy and pandas (DataFrame inputs) are required. All calibration is local.
"""
import numpy as np

def _days(df, key):
    return df[key].to_numpy(dtype=float).reshape(-1, 96)

def _profile(g):
    # A seasonal reference curve. The index of each positive slot encodes solar phase.
    on = g > 0
    n = np.maximum(on.sum(axis=1, keepdims=True), 1)
    phase = (on.cumsum(axis=1) - 0.5) / n
    peak = np.clip(630 + 18 * (n - 40), 400, 1100)
    return peak * np.maximum(0, np.sin(np.pi * phase))**1.35 * on

def _level(g, ref):
    return g.sum(1) / np.maximum(1, ref.sum(1))

def _features(g, ref, past, prev_l):
    x = _level(g, ref)
    rough = np.abs(np.diff(g, n=2, axis=1)).sum(1) / np.maximum(1, g.sum(1))
    variation = np.abs(np.diff(prev_l,n=2,axis=1)).sum(1)/np.maximum(1,prev_l.sum(1))
    return np.column_stack([x, rough, past[:, -1], variation, past.mean(1)])

def fit(train):
    # Build a shared library from contiguous training days, separately per station.
    library, targets, conversion = [], [], {}
    for site, d in train.groupby('site'):
        d = d.sort_values('time')
        g, l, t = [_days(d, k) for k in ('nwp_ghi', 'lmd_ghi', 'nwp_temp')]
        p = _days(d,'power_mw') / _days(d,'capacity_mw')
        ref = _profile(g)
        level = _level(l, ref)
        past = np.lib.stride_tricks.sliding_window_view(level, 7)[:-1]
        library.append(_features(g[7:], ref[7:], past, l[6:-1]))
        targets.append(level[7:])
        # Station-specific normalized power versus actual irradiance and forecast temperature.
        z = l.ravel()/1000
        A = np.column_stack([z, z*(t.ravel()-20)/10, z*z])
        conversion[site] = np.linalg.lstsq(A,p.ravel(),rcond=None)[0]
    y = np.concatenate(targets)
    order = np.argsort(y)
    return np.vstack(library)[order], y[order], conversion

def estimate(models, history, forecast, mode='full'):
    X, y, conversion = models
    g = _days(forecast, 'nwp_ghi')
    ref = _profile(g)
    old = _level(_days(history,'lmd_ghi'), _profile(_days(history,'nwp_ghi')))
    query = _features(g,ref,old[None,:], _days(history,'lmd_ghi')[-1:])
    widths = np.array([.085, .026, .23, np.inf, np.inf])
    if mode == 'no_history':
        widths[2:] = np.inf
    if mode == 'add_variation':
        widths[3] = .12
    if mode == 'week':
        widths[4] = .25
    if mode == 'no_roughness':
        widths[1] = np.inf
    dist = np.square((X-query)/widths).sum(1)
    weight = np.exp(-.5*(dist-dist.min()))
    cum = weight.cumsum()
    level = y[np.searchsorted(cum, cum[-1]*.5)]
    # Keep some of the local forecast shape. No observations from the target day.
    scale = max(.01, query[0,0])
    z = level*(.15*ref + .85*g/scale).ravel()/1000
    a,b,c = conversion[forecast.site.iloc[0]]
    t = forecast.nwp_temp.to_numpy()
    return np.clip(z*(a+b*(t-20)/10+c*z),0,1)*forecast.capacity_mw.to_numpy()

def predict(models, history, forecast):
    return estimate(models,history,forecast)

