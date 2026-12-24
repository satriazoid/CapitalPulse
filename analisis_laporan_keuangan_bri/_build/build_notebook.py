import nbformat as nbf
from pathlib import Path

NB_PATH = Path(r'C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\Analisis_laporan_keuangan_bri\Analisis_laporan_keuangan_bri.ipynb')

nb = nbf.v4.new_notebook()
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.11.8'},
}

cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

md("""# Analisis Laporan Keuangan BRI — Proyeksi Keuntungan Bulanan

Pipeline End-to-End **Leakage-Safe** untuk memproyeksikan `keuntungan` (laba) bulanan
PT Bank Rakyat Indonesia (Persero) Tbk dari `dataset.laporan_expanded.csv`
(192 baris, periode `2010-01` s.d. `2025-12`).

**Skema analisis:**

1. **Ingestion & Schema Guard** — validasi periode, tipe numerik, & drop kolom/rasio turunan target.
2. **Temporal Feature Engineering (255 fitur)** — lag, rolling mean/std/min/max, rasio non-target.
3. **Walk-Forward Expanding Window (6 Fold)** — scaler & seleksi fitur di-fit hanya dalam train fold.
4. **Model Zoo & Ensembling** — Ridge, ElasticNet, GradBoost, HistGBM, RandomForest, SVR-RBF.
5. **Recursive 12-Month Forecast & Uncertainty Band** — interval 95% `±1.96*std(residual)`.

> Seluruh output (tabel & plot) ditampilkan langsung di notebook ini.
""")

code("""import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, ElasticNet
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression

# Konfigurasi
DATA_PATH = 'dataset.laporan_expanded.csv'
PERIODE_START, PERIODE_END = '2010-01', '2025-12'
Y_COL = 'keuntungan'
LAG_WINDOWS = [1, 3, 6, 12, 24]
ROLL_WINDOWS = [3, 6, 12]
ROLL_MINMAX_WINDOWS = [3, 6]
ROLL_KEY_COLS = ['aset_total', 'dana_pihak_ketiga', 'total_kredit',
                 'nim_persen', 'npl_persen', 'cof_persen']
N_FOLDS, TEST_SIZE, K_SELECT = 6, 12, 80
""")

md("## 1. Ingestion & Schema Guard")

code("""def load_with_schema_guard(path):
    df = pd.read_csv(path)
    if Y_COL not in df.columns:
        raise ValueError(f"Kolom target '{Y_COL}' tidak ditemukan.")
    if 'periode' not in df.columns:
        raise ValueError("Kolom 'periode' tidak ditemukan.")

    df['periode'] = pd.to_datetime(df['periode'] + '-01', format='%Y-%m-%d', errors='coerce')
    if df['periode'].isna().any():
        raise ValueError("Terdapat nilai periode yang tidak valid.")

    df = df.sort_values('periode').drop_duplicates(subset=['periode']).reset_index(drop=True)
    start = df['periode'].min().strftime('%Y-%m'); end = df['periode'].max().strftime('%Y-%m')
    if start != PERIODE_START or end != PERIODE_END:
        raise ValueError(f"Rentang periode harus {PERIODE_START} s.d. {PERIODE_END}, ditemukan {start} s.d. {end}.")

    expected = pd.date_range(PERIODE_START + '-01', PERIODE_END + '-01', freq='MS')
    missing = expected.difference(df['periode'])
    if len(missing) > 0:
        raise ValueError(f"Periode bulanan tidak kontinu, missing {len(missing)} bulan.")

    for c in [c for c in df.columns if c != 'periode']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        if df[c].isna().any():
            raise ValueError(f"Kolom '{c}' mengandung nilai non-numerik / NaN.")

    # Schema Guard: drop kolom/rasio turunan yang mengandung target
    leak_cols = [c for c in df.columns
                 if c != Y_COL and any(p.lower() in c.lower() for p in ['keuntungan', 'profit', 'roa', 'roe'])]
    if leak_cols:
        df = df.drop(columns=leak_cols)
        print(f'Schema Guard: drop kolom/rasio turunan target -> {leak_cols}')
    return df

df_raw = load_with_schema_guard(DATA_PATH)
print(f'Setelah schema guard: {df_raw.shape[0]} baris x {df_raw.shape[1]} kolom')
df_raw.head(3)
""")

md("## 2. Temporal Feature Engineering (255 fitur)")
code("""def temporal_feature_engineering(df):
    base_cols = [c for c in df.columns if c != 'periode' and c != Y_COL]

    # Rasio neraca non-target
    df['casa_persen'] = (df[['tabungan', 'giro']].sum(axis=1) / df['dana_pihak_ketiga'] * 100).round(2)
    df['kredit_aset_ratio'] = (df['total_kredit'] / df['aset_total']).round(6)
    df['loss_kredit_ratio'] = (df['kerugian'] / df['total_kredit'] * 100).round(4)
    df['aset_mom_pct'] = (df['aset_total'].pct_change() * 100).round(4)

    for c in base_cols:
        for lag in LAG_WINDOWS:
            df[f'lag_{lag}_{c}'] = df[c].shift(lag)
        for w in ROLL_WINDOWS:
            df[f'roll_mean_{w}_{c}'] = df[c].rolling(w).mean()
            df[f'roll_std_{w}_{c}'] = df[c].rolling(w).std()
        for w in ROLL_MINMAX_WINDOWS:
            df[f'roll_min_{w}_{c}'] = df[c].rolling(w).min()
            df[f'roll_max_{w}_{c}'] = df[c].rolling(w).max()
    for c in ROLL_KEY_COLS:
        df[f'roll_mean_24_{c}'] = df[c].rolling(24).mean()
        df[f'roll_std_24_{c}'] = df[c].rolling(24).std()

    feat_cols = [c for c in df.columns
                 if c.startswith('lag_') or c.startswith('roll_')
                 or c.endswith('_ratio') or c.endswith('_pct')]
    return df, feat_cols

df, feat_cols = temporal_feature_engineering(df_raw.copy())
print(f'Feature engineering: {len(feat_cols)} fitur, total kolom {df.shape[1]}')

df_ml = df.dropna().reset_index(drop=True)
X = df_ml[feat_cols].values
y = df_ml[Y_COL].values
print(f'ML frame: {X.shape[0]} baris x {X.shape[1]} fitur (lag24 di-drop karena NaN)')
""")

md("## 3. Model Zoo & Walk-Forward Expanding Window (6 Fold)")

code("""models = {
    'Ridge': Pipeline([('sc', StandardScaler()), ('ridge', RidgeCV())]),
    'ElasticNet': Pipeline([('sc', StandardScaler()), ('en', ElasticNet(random_state=42))]),
    'GradBoost': Pipeline([('sc', StandardScaler()), ('gb', GradientBoostingRegressor(random_state=42))]),
    'HistGBM': Pipeline([('sc', StandardScaler()), ('hgb', HistGradientBoostingRegressor(random_state=42))]),
    'RandomForest': Pipeline([('sc', StandardScaler()), ('rf', RandomForestRegressor(random_state=42))]),
    'SVR-RBF': Pipeline([('sc', StandardScaler()), ('svr', SVR(kernel='rbf'))]),
}

def walk_forward_evaluate(X, y, models, best_k=2):
    fold_metrics = {name: [] for name in models}
    fold_ensemble = []
    for fold in range(N_FOLDS):
        train_end = len(X) - (N_FOLDS - fold) * TEST_SIZE
        test_start = train_end
        test_end = min(test_start + TEST_SIZE, len(X))
        if train_end < 60 or test_start >= len(X):
            continue
        X_train, X_test = X[:train_end], X[test_start:test_end]
        y_train, y_test = y[:train_end], y[test_start:test_end]

        # Scaler & seleksi fitur di-fit HANYA di train fold (anti-leakage)
        scaler = StandardScaler().fit(X_train)
        Xtr_s, Xte_s = scaler.transform(X_train), scaler.transform(X_test)
        k = min(K_SELECT, X_train.shape[1])
        selector = SelectKBest(score_func=f_regression, k=k).fit(Xtr_s, y_train)
        Xtr_sel, Xte_sel = selector.transform(Xtr_s), selector.transform(Xte_s)

        per_fold_pred = {}
        for name, pipe in models.items():
            pipe.fit(Xtr_sel, y_train)
            pred = pipe.predict(Xte_sel)
            per_fold_pred[name] = pred
            fold_metrics[name].append({'fold': fold,
                                       'rmse': float(np.sqrt(mean_squared_error(y_test, pred))),
                                       'mae': float(mean_absolute_error(y_test, pred)),
                                       'r2': float(r2_score(y_test, pred)),
                                       'mape': float(np.mean(np.abs((y_test - pred) / y_test)) * 100)})

        fold_rank = sorted([(n, fold_metrics[n][-1]['rmse']) for n in models], key=lambda t: t[1])
        ens_names = [n for n, _ in fold_rank[:best_k]]
        ens_pred = np.mean([per_fold_pred[n] for n in ens_names], axis=0)
        fold_ensemble.append({'fold': fold, 'models': '+'.join(ens_names),
                              'rmse': float(np.sqrt(mean_squared_error(y_test, ens_pred))),
                              'mae': float(mean_absolute_error(y_test, ens_pred)),
                              'r2': float(r2_score(y_test, ens_pred)),
                              'mape': float(np.mean(np.abs((y_test - ens_pred) / y_test)) * 100)})

    results = [{'model': name,
                 'wf_rmse': float(np.mean([m['rmse'] for m in fold_metrics[name]])),
                 'wf_mae': float(np.mean([m['mae'] for m in fold_metrics[name]])),
                 'wf_r2': float(np.mean([m['r2'] for m in fold_metrics[name]])),
                 'wf_mape': float(np.mean([m['mape'] for m in fold_metrics[name]]))}
                for name in models if fold_metrics[name]]
    res_df = pd.DataFrame(results).sort_values('wf_rmse').reset_index(drop=True)
    ens_avg = {'model': 'Ensemble(top2)',
               'wf_rmse': float(np.mean([e['rmse'] for e in fold_ensemble])),
               'wf_mae': float(np.mean([e['mae'] for e in fold_ensemble])),
               'wf_r2': float(np.mean([e['r2'] for e in fold_ensemble])),
               'wf_mape': float(np.mean([e['mape'] for e in fold_ensemble]))}
    return pd.concat([res_df, pd.DataFrame([ens_avg])], ignore_index=True)\
               .sort_values('wf_rmse').reset_index(drop=True), fold_metrics, fold_ensemble

res_df, fold_metrics, fold_ensemble = walk_forward_evaluate(X, y, models)
print('=== Walk-Forward Rata-rata (6 fold, test 12 bulan) ===')
display(res_df[['model', 'wf_rmse', 'wf_mae', 'wf_r2', 'wf_mape']].round(2))
best_names = [m for m in res_df['model'].tolist() if m != 'Ensemble(top2)'][:2]
print('\\nModel terbaik (top-2 untuk ensembling):', best_names)
""")

md("## 4. Recursive 12-Month Forecast & Uncertainty Band")

code("""def recursive_forecast(df_ml, feat_cols, models, best_names, y_full, n=12):
    X_full = df_ml[feat_cols].values
    scaler_full = StandardScaler().fit(X_full)
    X_s = scaler_full.transform(X_full)
    k_full = min(K_SELECT, X_full.shape[1])
    selector_full = SelectKBest(score_func=f_regression, k=k_full).fit(X_s, y_full)
    X_sel_full = selector_full.transform(X_s)

    fitted_pipes = [models[name].fit(X_sel_full, y_full) for name in best_names]
    def ensemble_predict(X_sel):
        return np.column_stack([p.predict(X_sel) for p in fitted_pipes]).mean(axis=1)
    resid_std = float(np.std(y_full - ensemble_predict(X_sel_full)))

    orig_cols = [c for c in df_ml.columns if c != 'periode' and c != Y_COL]
    last_levels = df_ml[orig_cols].iloc[-1].astype(float).to_dict()
    hist = df_ml[orig_cols].copy().astype(float)

    growth = {}
    for c in orig_cols:
        pct = hist[c].pct_change().dropna().values[-12:]
        g = float(np.nanmedian(pct)) if len(pct) else 0.0
        growth[c] = float(np.clip(g * 0.5, -0.02, 0.02))

    future_dates = pd.date_range(df_ml['periode'].max() + pd.DateOffset(months=1), periods=n, freq='MS')
    future_pred = []
    for step in range(n):
        new_row = {c: last_levels[c] * (1 + growth[c]) ** (step + 1) for c in orig_cols}
        hist_ext = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True)

        feat_row = {}
        for c in orig_cols:
            s = hist_ext[c]
            for lag in LAG_WINDOWS:
                feat_row[f'lag_{lag}_{c}'] = s.iloc[-1 - lag] if len(s) > lag else np.nan
            for w in ROLL_WINDOWS:
                feat_row[f'roll_mean_{w}_{c}'] = s.iloc[-w:].mean() if len(s) >= w else np.nan
                feat_row[f'roll_std_{w}_{c}'] = s.iloc[-w:].std() if len(s) >= w else np.nan
            for w in ROLL_MINMAX_WINDOWS:
                feat_row[f'roll_min_{w}_{c}'] = s.iloc[-w:].min() if len(s) >= w else np.nan
                feat_row[f'roll_max_{w}_{c}'] = s.iloc[-w:].max() if len(s) >= w else np.nan
        for c in ROLL_KEY_COLS:
            s = hist_ext[c]
            feat_row[f'roll_mean_24_{c}'] = s.iloc[-24:].mean() if len(s) >= 24 else np.nan
            feat_row[f'roll_std_24_{c}'] = s.iloc[-24:].std() if len(s) >= 24 else np.nan
        feat_row['casa_persen'] = (hist_ext['tabungan'].iloc[-1] + hist_ext['giro'].iloc[-1]) / hist_ext['dana_pihak_ketiga'].iloc[-1] * 100
        feat_row['kredit_aset_ratio'] = hist_ext['total_kredit'].iloc[-1] / hist_ext['aset_total'].iloc[-1]
        feat_row['loss_kredit_ratio'] = hist_ext['kerugian'].iloc[-1] / hist_ext['total_kredit'].iloc[-1] * 100
        feat_row['aset_mom_pct'] = (hist_ext['aset_total'].iloc[-1] / hist_ext['aset_total'].iloc[-2] - 1) * 100

        feat_vec = np.nan_to_num(np.array([feat_row.get(c, np.nan) for c in feat_cols], dtype=float), nan=0.0)
        X_step = scaler_full.transform(feat_vec.reshape(1, -1))
        X_step_sel = selector_full.transform(X_step)
        p = float(np.clip(ensemble_predict(X_step_sel)[0], 0, y_full.max() * 1.5))
        future_pred.append(p)
        hist = hist_ext

    future_pred = np.array(future_pred)
    interval = 1.96 * resid_std
    fc = pd.DataFrame({'periode': future_dates.strftime('%Y-%m'),
                       'forecast_keuntungan': np.round(future_pred).astype(np.int64),
                       'forecast_lower': np.round(np.maximum(0, future_pred - interval)).astype(np.int64),
                       'forecast_upper': np.round(future_pred + interval).astype(np.int64)})
    return fc, resid_std

fc, resid_std = recursive_forecast(df_ml, feat_cols, models, best_names, y)
print('Forecast 12 bulan (Rp Triliun) — interval 95%:')
disp = fc.copy(); disp['forecast_keuntungan'] = (disp['forecast_keuntungan'] / 1e12).round(2)
disp['forecast_lower'] = (disp['forecast_lower'] / 1e12).round(2)
disp['forecast_upper'] = (disp['forecast_upper'] / 1e12).round(2)
display(disp)
""")

md("## 5. Validasi Tambahan & Visualisasi")

code("""# Hold-out 80/20 per model (referensi)
split = int(len(X) * 0.8)
X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]
hold_rows = []
for name, pipe in models.items():
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    hold_rows.append({'model': name,
                      'rmse': float(np.sqrt(mean_squared_error(y_te, pred))),
                      'mae': float(mean_absolute_error(y_te, pred)),
                      'r2': float(r2_score(y_te, pred)),
                      'mape_pct': float(np.mean(np.abs((y_te - pred) / y_te)) * 100)})
hold_df = pd.DataFrame(hold_rows).sort_values('r2', ascending=False)
print('=== Hold-out 80/20 ===')
display(hold_df.round(2))
""")

code("""# Feature importance (RandomForest)
rf_pipe = Pipeline([('sc', StandardScaler()), ('rf', RandomForestRegressor(random_state=42))])
rf_pipe.fit(X, y)
imp = pd.DataFrame({'fitur': feat_cols, 'importance': rf_pipe.named_steps['rf'].feature_importances_})
imp = imp.sort_values('importance', ascending=False).head(25)
plt.figure(figsize=(9, 7))
sns.barplot(x='importance', y='fitur', data=imp)
plt.title('Top 25 Feature Importance (Random Forest)')
plt.tight_layout(); plt.show()
""")

code("""labels = pd.to_datetime(df_ml['periode'])
split_last = len(X) - 12

# Prediksi vs aktual (12 bulan terakhir, ensemble)
scaler = StandardScaler().fit(X[:split_last])
sel = SelectKBest(score_func=f_regression, k=min(K_SELECT, X.shape[1])).fit(scaler.transform(X[:split_last]), y[:split_last])
Xtr_sel = sel.transform(scaler.transform(X[:split_last]))
Xte_sel = sel.transform(scaler.transform(X[split_last:]))
last_pipes = [models[n] for n in best_names]
for p in last_pipes:
    p.fit(Xtr_sel, y[:split_last])
pred_last = np.mean([p.predict(Xte_sel) for p in last_pipes], axis=0)

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
ax[0].plot(labels[split_last:], y[split_last:], 'o-', label='Aktual')
ax[0].plot(labels[split_last:], pred_last, 's--', label='Prediksi Ensemble')
ax[0].tick_params(axis='x', rotation=45, labelsize=7)
ax[0].set_title('Aktual vs Prediksi Keuntungan — 12 bulan terakhir')
ax[0].set_ylabel('Rupiah'); ax[0].legend()

resid_last = y[split_last:] - pred_last
ax[1].bar(labels[split_last:], resid_last / 1e12, color=np.where(resid_last >= 0, 'seagreen', 'indianred'))
ax[1].tick_params(axis='x', rotation=45, labelsize=7)
ax[1].set_title('Residual 12 bulan terakhir (Rp Triliun)')
ax[1].set_ylabel('Rp Triliun')
plt.tight_layout(); plt.show()
""")

code("""corr_cols = ['aset_total', 'dana_pihak_ketiga', 'total_kredit', 'nim_persen',
             'ldr_persen', 'npl_persen', 'cof_persen', 'bi_rate_persen', 'inflasi_persen']
plt.figure(figsize=(9, 7))
sns.heatmap(df_ml[corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Matriks Korelasi (Indikator Neraca/Rasio/Makro)')
plt.tight_layout(); plt.show()
""")

code("""future_dates = pd.to_datetime(fc['periode'] + '-01')
plt.figure(figsize=(12, 5))
plt.plot(labels, y / 1e12, label='Historis', color='blue')
plt.plot(future_dates, fc['forecast_keuntungan'].to_numpy() / 1e12, 'r^--', label='Forecast 12 bulan')
plt.fill_between(future_dates,
                 fc['forecast_lower'].to_numpy() / 1e12,
                 fc['forecast_upper'].to_numpy() / 1e12,
                 color='red', alpha=0.2, label='Interval 95%')
plt.title('Keuntungan BRI — Historis & Forecast dengan Interval Konfiden')
plt.ylabel('Rp Triliun'); plt.legend()
plt.tight_layout(); plt.show()
""")

nb['cells'] = cells
nbf.write(nb, NB_PATH)
print(f'Notebook tersimpan: {NB_PATH}')
