import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, ElasticNet
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --- Integrasi data real BRI (jika tersedia) ---
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'output_analysis'
OUT.mkdir(exist_ok=True)

REAL_DATA_PATH = ROOT / 'dataset.laporan.csv'
real_df_long = None
try:
    real_df_raw = pd.read_csv(REAL_DATA_PATH, header=0)
    real_df_raw.columns = ['metrik', 'des_2024', 'mar_2025']
    real_df_raw['des_2024'] = pd.to_numeric(real_df_raw['des_2024'], errors='coerce')
    real_df_raw['mar_2025'] = pd.to_numeric(real_df_raw['mar_2025'], errors='coerce')
    real_df_long = real_df_raw.melt(id_vars='metrik', var_name='periode_str', value_name='nilai')
    bulan_map = {'des_2024': 12, 'mar_2025': 3}
    real_df_long['bulan_bersih'] = real_df_long['periode_str'].map(bulan_map)
    real_df_long = real_df_long.dropna(subset=['bulan_bersih'])
    real_df_long['tahun'] = real_df_long['periode_str'].apply(lambda x: int(x.split('_')[1]))
    real_df_long['month_idx'] = (real_df_long['tahun'] - 2010) * 12 + (real_df_long['bulan_bersih'] - 1)
    print('Data REAL terintegrasi:', real_df_long.shape[0], 'baris')
    print(real_df_long[['metrik', 'month_idx', 'nilai']].to_string())
except Exception as e:
    print('Data real tidak tersedia, lanjut sintetik:', e)

df = pd.read_csv(ROOT / 'dataset.laporan_expanded.csv')
df['periode'] = pd.to_datetime(df['periode'] + '-01')
df = df.sort_values('periode').reset_index(drop=True)

# --- 1. FEATURE ENGINEERING ---
y_col = 'keuntungan'

# Rasio non-target saja (target leakage dihindari)
df['casa_persen'] = (df[['tabungan', 'giro']].sum(axis=1) / df['dana_pihak_ketiga'] * 100).round(2)
df['kredit_aset_ratio'] = (df['total_kredit'] / df['aset_total']).round(6)
df['loss_kredit_ratio'] = (df['kerugian'] / df['total_kredit'] * 100).round(4)
df['aset_mom_pct'] = (df['aset_total'].pct_change() * 100).round(4)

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
print('Fitur:', len(feat_cols))
df.to_csv(OUT / 'features_plus.csv', index=False)

# --- 2. DATA PREP ---
df_ml = df.dropna().reset_index(drop=True)
X = df_ml[feat_cols].values
y = df_ml[y_col].values
labels = df_ml['periode'].values

# --- 3. MODEL ZOO ---
models = {
    'Ridge': Pipeline([('sc', StandardScaler()), ('ridge', RidgeCV())]),
    'ElasticNet': Pipeline([('sc', StandardScaler()), ('en', ElasticNet(random_state=42))]),
    'GradBoost': Pipeline([('sc', StandardScaler()), ('gb', GradientBoostingRegressor(random_state=42))]),
    'HistGBM': Pipeline([('sc', StandardScaler()), ('hgb', HistGradientBoostingRegressor(random_state=42))]),
    'RandomForest': Pipeline([('sc', StandardScaler()), ('rf', RandomForestRegressor(random_state=42))]),
    'SVR-RBF': Pipeline([('sc', StandardScaler()), ('svr', SVR(kernel='rbf'))]),
}

# --- 4. WALK-FORWARD: expanding window (12 bulan test per fold) ---
n_folds = 6
test_size = 12
results = []
fold_metrics = {name: [] for name in models}

for fold in range(n_folds):
    train_end = len(X) - (n_folds - fold) * test_size
    test_start = train_end
    test_end = min(test_start + test_size, len(X))
    if train_end < 60 or test_start >= len(X):
        continue
    X_train, X_test = X[:train_end], X[test_start:test_end]
    y_train, y_test = y[:train_end], y[test_start:test_end]
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        mape = float(np.mean(np.abs((y_test - pred) / y_test)) * 100)
        fold_metrics[name].append({'fold': fold, 'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape})
    print(f'Fold {fold}: train={train_end} test={len(y_test)}')

# Rata-rata metrik walk-forward
print('\n=== Walk-Forward Rata-rata ===')
for name in models:
    if fold_metrics[name]:
        avg_rmse = np.mean([m['rmse'] for m in fold_metrics[name]])
        avg_mae = np.mean([m['mae'] for m in fold_metrics[name]])
        avg_r2 = np.mean([m['r2'] for m in fold_metrics[name]])
        avg_mape = np.mean([m['mape'] for m in fold_metrics[name]])
        results.append({'model': name, 'wf_rmse': avg_rmse, 'wf_mae': avg_mae,
                        'wf_r2': avg_r2, 'wf_mape': avg_mape,
                        'per_fold': fold_metrics[name]})
        print(f'{name:12s} RMSE={avg_rmse:,.0f} MAE={avg_mae:,.0f} R2={avg_r2:.4f} MAPE={avg_mape:.2f}%')

res_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'per_fold'} for r in results])
res_df = res_df.sort_values('wf_rmse')
res_df.to_csv(OUT / 'model_results_walkforward.csv', index=False)

best_name = res_df.iloc[0]['model']
print('\nModel terbaik:', best_name)

# --- 5. FINAL MODEL: train semua data, forecast 12 bulan ---
best_model = models[best_name]
best_model.fit(X, y)

future_dates = pd.date_range(df_ml['periode'].max() + pd.DateOffset(months=1), periods=12, freq='MS')
last_row = df_ml.iloc[-1][feat_cols].values.astype(float)

# Interval prediksi dari residual in-sample model final (normal assumption)
train_pred = best_model.predict(X)
residuals = y - train_pred
resid_std = np.std(residuals)
mom_growth = np.nanmedian(df_ml['keuntungan'].pct_change().dropna().values[-12:])

future_pred, future_lower, future_upper = [], [], []
cur = last_row.copy()
for _ in range(12):
    p = float(np.clip(best_model.predict(cur.reshape(1, -1))[0], 0, df_ml['keuntungan'].max() * 1.5))
    interval = 1.96 * resid_std
    future_pred.append(p)
    future_lower.append(max(0, p - interval))
    future_upper.append(p + interval)
    cur = cur * (1 + mom_growth * 0.3)

fc = pd.DataFrame({
    'periode': future_dates.strftime('%Y-%m'),
    'forecast_keuntungan': np.round(future_pred).astype(np.int64),
    'forecast_lower': np.round(future_lower).astype(np.int64),
    'forecast_upper': np.round(future_upper).astype(np.int64),
})
fc.to_csv(OUT / 'forecast_12m.csv', index=False)

# --- 6. VISUAL ---
# Prediksi vs aktual (12 bulan terakhir)
plt.figure(figsize=(12, 5))
split_last = len(X) - 12
plt.plot(labels[split_last:], y[split_last:], 'o-', label='Aktual')
plt.plot(labels[split_last:], best_model.predict(X[split_last:]), 's--', label='Prediksi ' + best_name)
plt.xticks(rotation=45, fontsize=7)
plt.title('Aktual vs Prediksi Keuntungan — 12 bulan terakhir')
plt.ylabel('Rupiah')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'pred_vs_aktual.png', dpi=150)
plt.close()

# Residual
plt.figure(figsize=(12, 4))
resid_last = y[split_last:] - best_model.predict(X[split_last:])
plt.bar(labels[split_last:], resid_last / 1e12, color=np.where(resid_last >= 0, 'seagreen', 'indianred'))
plt.xticks(rotation=45, fontsize=7)
plt.title('Residual 12 bulan terakhir (Rp Triliun)')
plt.tight_layout()
plt.savefig(OUT / 'residual.png', dpi=150)
plt.close()

# Feature importance dari RandomForest
rf_pipe = models['RandomForest']
rf_pipe.fit(X, y)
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

# Korelasi
corr_cols = ['keuntungan', 'aset_total', 'dana_pihak_ketiga', 'total_kredit',
             'nim_persen', 'ldr_persen', 'npl_persen', 'cof_persen',
             'bi_rate_persen', 'inflasi_persen']
plt.figure(figsize=(9, 7))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Matriks Korelasi')
plt.tight_layout()
plt.savefig(OUT / 'correlation.png', dpi=150)
plt.close()

# Forecast + interval
plt.figure(figsize=(12, 5))
plt.plot(df_ml['periode'], df_ml['keuntungan'] / 1e12, label='Historis', color='blue')
plt.plot(future_dates, np.array(future_pred) / 1e12, 'r^--', label='Forecast 12 bulan')
plt.fill_between(future_dates, np.array(future_lower) / 1e12, np.array(future_upper) / 1e12,
                 color='red', alpha=0.2, label='Interval 95%')
plt.title('Keuntungan BRI — Historis & Forecast dengan Interval Konfiden')
plt.ylabel('Rp Triliun')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'forecast_12m.png', dpi=150)
plt.close()

# --- 7. SUMMARY ---
print('\n=== SELESAI ===')
print('Output:', OUT)
print('\nWalk-Forward Comparison:')
print(res_df[['model', 'wf_rmse', 'wf_mae', 'wf_r2', 'wf_mape']].to_string(index=False))
print('\nForecast 12 bulan (Rp Triliun):')
print(fc.assign(forecast_keuntungan=(fc['forecast_keuntungan'] / 1e12).round(2)).to_string(index=False))
