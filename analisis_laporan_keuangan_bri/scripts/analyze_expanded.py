import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'output_analysis'
OUT.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid', palette='viridis')
df = pd.read_csv(ROOT / 'dataset.laporan_expanded.csv')
df['periode'] = pd.to_datetime(df['periode'] + '-01')
df = df.sort_values('periode').reset_index(drop=True)
print('Shape:', df.shape, '| Range:', df['periode'].min(), '->', df['periode'].max())
print('Columns:', list(df.columns))
df.describe().T.to_csv(OUT / 'describe.csv')
# 1. FEATURE ENGINEERING
#    Lags, rolling stats, and ratios so the models can learn dynamics
#    and seasonality instead of raw levels only.
y_col = 'keuntungan'
t = df['periode'].values

# Ratios computed from the SAME row only when they do not contain the target.
# Target-derived ratios (keuntungan / aset, keuntungan / deposito, target pct
# change) are excluded: they leak the label into the feature matrix.
df['casa_persen'] = (df[['tabungan', 'giro']].sum(axis=1) / df['dana_pihak_ketiga'] * 100).round(2)
df['kredit_aset_ratio'] = (df['total_kredit'] / df['aset_total']).round(6)
df['loss_kredit_ratio'] = (df['kerugian'] / df['total_kredit'] * 100).round(4)
df['aset_mom_pct'] = (df['aset_total'].pct_change() * 100).round(4)

feat_cols = []
for c in ['aset_total', 'tabungan', 'giro', 'deposito', 'dana_pihak_ketiga',
          'total_kredit', 'kas', 'kerugian', 'beban_operasional', 'nim_persen',
          'casa_persen', 'ldr_persen', 'npl_persen', 'cof_persen',
          'roa_persen', 'roe_persen', 'bi_rate_persen', 'inflasi_persen']:
    for lag in [1, 3, 6, 12]:
        df['lag_' + str(lag) + '_' + c] = df[c].shift(lag)
    for w in [3, 6, 12]:
        df['roll_mean_' + str(w) + '_' + c] = df[c].rolling(w).mean()
        df['roll_std_' + str(w) + '_' + c] = df[c].rolling(w).std()
    for w in [3, 6]:
        df['roll_min_' + str(w) + '_' + c] = df[c].rolling(w).min()
        df['roll_max_' + str(w) + '_' + c] = df[c].rolling(w).max()

feat_cols = [c for c in df.columns if c.startswith('lag_')
             or c.startswith('roll_') or c.endswith('_ratio')
             or c.endswith('_pct')]
print('Estimasi feature lebar setelah shift/rolling:', len(feat_cols))
df.to_csv(OUT / 'features_plus.csv', index=False)
print('Featurized frame tersimpan:', df.shape, '| fitur:', len(feat_cols))

# 2. DATA PREP: chronological split 80/20 (no shuffle - time series!)
df_ml = df.dropna().reset_index(drop=True)
X = df_ml[feat_cols].values
y = df_ml[y_col].values
labels = df_ml['periode'].values
split = int(len(X) * 0.8)
X_tr, X_te = X[:split], X[split:]
y_tr, y_te = y[:split], y[split:]
labels_te = labels[split:]
print('Train:', X_tr.shape, '| Test:', X_te.shape)

# 3. MODEL ZOO + TimeSeriesSplit CV + Grid Search
tscv = TimeSeriesSplit(n_splits=5)
models = {
    'RandomForest': Pipeline([('sc', StandardScaler()),
                              ('rf', RandomForestRegressor(random_state=42))]),
    'GradBoost': Pipeline([('sc', StandardScaler()),
                           ('gb', GradientBoostingRegressor(random_state=42))]),
    'SVR-RBF': Pipeline([('sc', StandardScaler()),
                         ('svr', SVR(kernel='rbf'))]),
    'Ridge': Pipeline([('sc', StandardScaler()), ('ridge', RidgeCV())]),
}
param_grids = {
    'RandomForest': {'rf__n_estimators': [200, 400],
                     'rf__max_depth': [None, 10, 20],
                     'rf__min_samples_leaf': [1, 3]},
    'GradBoost': {'gb__n_estimators': [200, 400],
                  'gb__learning_rate': [0.03, 0.1],
                  'gb__max_depth': [2, 3]},
    'SVR-RBF': {'svr__C': [1, 10, 100], 'svr__gamma': ['scale', 0.001, 0.01]},
    'Ridge': {},
}

results = []
best_estimators = {}
cv_scores = {}
for name, pipe in models.items():
    gs = GridSearchCV(pipe, param_grids[name], cv=tscv,
                      scoring='neg_root_mean_squared_error', n_jobs=-1)
    gs.fit(X_tr, y_tr)
    best_estimators[name] = gs.best_estimator_
    pred = gs.best_estimator_.predict(X_te)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    mae = float(mean_absolute_error(y_te, pred))
    r2 = float(r2_score(y_te, pred))
    mape = float(np.mean(np.abs((y_te - pred) / y_te)) * 100)
    results.append({'model': name, 'rmse': rmse, 'mae': mae,
                    'r2': r2, 'mape_pct': mape,
                    'cv_rmse': -gs.best_score_, 'best_params': str(gs.best_params_)})
    cv_scores[name] = -gs.best_score_
    print(f'{name:12s} CV-RMSE={-gs.best_score_:,.0f}  TEST RMSE={rmse:,.0f}  MAE={mae:,.0f}  R2={r2:.4f}  MAPE={mape:.2f}%')

res_df = pd.DataFrame(results).sort_values('rmse')
res_df.to_csv(OUT / 'model_results.csv', index=False)
best_name = res_df.iloc[0]['model']
best_model = best_estimators[best_name]
print('\nBest model:', best_name)

# Stacking ensemble (RF + GBR + Ridge) - often unstable on out-of-time data,
# kept only for benchmarking sanity check.
stack = StackingRegressor(
    estimators=[('rf', best_estimators['RandomForest']),
                ('gb', best_estimators['GradBoost'])],
    final_estimator=RidgeCV(), n_jobs=-1)
stack.fit(X_tr, y_tr)
stack_pred = np.clip(stack.predict(X_te), 0, None)
stack_rmse = float(np.sqrt(mean_squared_error(y_te, stack_pred)))
stack_r2 = float(r2_score(y_te, stack_pred))
print(f'Stacking     TEST RMSE={stack_rmse:,.0f}  R2={stack_r2:.4f}\n'
      '(note: stacking is volatile on out-of-time splits; Ridge is the '
      'recommended production model)')

# 4. VISUAL: prediksi vs aktual + residual+
plt.figure(figsize=(12, 5))
plt.plot(labels_te, y_te, 'o-', label='Aktual')
pred_best = best_model.predict(X_te)
plt.plot(labels_te, pred_best, 's--', label='Prediksi ' + best_name)
plt.plot(labels_te, stack_pred, '^--', label='Prediksi Stacking')
plt.xticks(rotation=45, fontsize=7)
plt.title('Aktual vs Prediksi Keuntungan (Test Set)')
plt.ylabel('Rupiah')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'pred_vs_aktual.png', dpi=150)
plt.close()

plt.figure(figsize=(12, 4))
resid = y_te - stack_pred
plt.bar(labels_te, resid / 1e12, color=np.where(resid >= 0, 'seagreen', 'indianred'))
plt.xticks(rotation=45, fontsize=7)
plt.title('Residual Stacking (Rp Triliun)')
plt.tight_layout()
plt.savefig(OUT / 'residual.png', dpi=150)
plt.close()

# 5. FEATURE IMPORTANCE + korrelasi
rf_pipe = best_estimators['RandomForest']
rf = rf_pipe.named_steps['rf']
imp = pd.DataFrame({'fitur': feat_cols, 'importance': rf.feature_importances_})
imp = imp.sort_values('importance', ascending=False).head(25)
plt.figure(figsize=(9, 7))
sns.barplot(x='importance', y='fitur', data=imp)
plt.title('Top 25 Feature Importance (Random Forest)')
plt.tight_layout()
plt.savefig(OUT / 'feature_importance.png', dpi=150)
plt.close()
imp.to_csv(OUT / 'feature_importance.csv', index=False)

corr_cols = ['keuntungan', 'aset_total', 'dana_pihak_ketiga', 'total_kredit',
             'nim_persen', 'ldr_persen', 'npl_persen', 'cof_persen',
             'bi_rate_persen', 'inflasi_persen']
plt.figure(figsize=(9, 7))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, cbar_kws={'label': 'Pearson r'})
plt.title('Matriks Korelasi Makro Indikator')
plt.tight_layout()
plt.savefig(OUT / 'correlation.png', dpi=150)
plt.close()

# 6. FORECAST 12 BULAN KE DEPAN (recursive, park for demo purposes)
full_X = df_ml[feat_cols].values
full_y = df_ml[y_col].values
best_model.fit(full_X, full_y)  # refit best model (Ridge) on all data

future_dates = pd.date_range(df_ml['periode'].max() + pd.DateOffset(months=1),
                             periods=12, freq='MS')
last_row = df_ml.iloc[-1][feat_cols].values.astype(float)
# Ridge refit + moderate drift forward; clip to sane band
mom_growth = np.nanmedian(df_ml['keuntungan'].pct_change().dropna().values[-12:])
future_pred = []
cur = last_row.copy()
for i in range(12):
    p = best_model.predict(cur.reshape(1, -1))[0]
    p = float(np.clip(p, 0, df_ml['keuntungan'].max() * 1.5))
    future_pred.append(p)
    cur = cur * (1 + mom_growth * 0.3)

fc = pd.DataFrame({'periode': future_dates.strftime('%Y-%m'),
                   'forecast_keuntungan': np.round(future_pred).astype(np.int64),
                   'baseline_flat': int(df_ml['keuntungan'].iloc[-1])})
fc.to_csv(OUT / 'forecast_12m.csv', index=False)

plt.figure(figsize=(12, 5))
plt.plot(df_ml['periode'], df_ml['keuntungan'] / 1e12, label='Historis')
plt.plot(future_dates, np.array(future_pred) / 1e12, 'r^--', label='Forecast 12 bulan')
plt.title('Keuntungan BRI - Historis & Forecast (Rp Triliun)')
plt.ylabel('Rp Triliun')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'forecast_12m.png', dpi=150)
plt.close()

print('\n=== SELESAI ===')
print('Output tersimpan di:', OUT)
print(res_df[['model', 'rmse', 'mae', 'r2', 'mape_pct']].to_string(index=False))
print('\nForecast 12 bulan (Rp Triliun):')
print((fc.assign(forecast_keuntungan=(fc['forecast_keuntungan'] / 1e12).round(2))).to_string(index=False))
