"""Run the official two-model example and compare two weather-aware methods."""
import os
from pathlib import Path
import subprocess
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['MPLBACKEND'] = 'Agg'
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
EXPERT = next((x / 'packages/energy-expert' for x in (ROOT.parent, ROOT.parent/'Wanxiang-main',
               ROOT.parent/'Wanxiang') if (x / 'packages/energy-expert').is_dir()), None)
if EXPERT is None:
    raise FileNotFoundError("Place PV-Final at the root of the Wanxiang repository.")
sys.path[:0] = [str(EXPERT), str(EXPERT/'examples')]
from pvod_split_pipeline import load_station
from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.window_models import DirectRidgeWindowModel, ModelCapabilities
from eneygyexpert.rolling_models.report import save_pipeline_result

CSV = EXPERT/'dataset/PVOD/station00.csv'
F = ('nwp_globalirrad', 'nwp_directirrad','nwp_temperature','nwp_humidity')

class WeatherForest:
    alias = 'WeatherForest'
    capabilities = ModelCapabilities(uses_future_covariates=True,
        requires_future_covariates_in_history=True, required_future_covariate_cols=F)

    def get_params(self):
        return dict(n_estimators=120, min_samples_leaf=12, random_state=42, n_jobs=2)

    @staticmethod
    def features(df):
        angle = (df.ds.dt.hour + df.ds.dt.minute/60) * np.pi/12
        return np.column_stack([df[list(F)], np.cos(angle), np.sin(angle)])

    def fit_frozen(self, window, freq):
        fitted = WeatherForest()
        fitted.model = RandomForestRegressor(**self.get_params()).fit(
            self.features(window.history), window.history.y)
        return fitted

    def forecast(self, window, freq):
        f = window.future_covariates
        return f[['unique_id','ds']].assign(WeatherForest=self.model.predict(self.features(f)))

def official():
    env = dict(os.environ, PYTHONPATH=str(EXPERT))
    subprocess.run([sys.executable, 'examples/pvod_models_pipeline.py', str(CSV),
                    '--models','SeasonalNaive','AutoRidge','--h','96','--step','96',
                    '--season-length','96','--num-samples','3','--top-k','2','--plot',
                    '--output', str(ROOT/'q1')], cwd=EXPERT, env=env, check=True)

def extension():
    frame = load_station(CSV).assign(unique_id='PVOD')
    hist = tuple(c for c in frame if c.startswith(('nwp_', 'lmd_')))
    future = tuple(c for c in frame if c.startswith('nwp_'))
    data = ForecastData(frame, '15min', hist, future, frame[['unique_id','ds',*future]])
    direct = DirectRidgeWindowModel(historical_covariate_cols=('lmd_totalirrad',),
              future_covariate_cols=F, lags=4, alpha=1., lower_bound=0)
    r = train_validation_test(data,[direct, WeatherForest()], h=96, step_size=96,
                              seasonality=96, top_k=2)
    save_pipeline_result(r,ROOT/'q2')
    print(r.leaderboard)
    print(pd.concat([t.summary for t in r.test_results.values()]))

if __name__ == '__main__':
    if '--extension-only' not in sys.argv:
        official()
    extension()
