# Peta Project: analisis_laporan_keuangan_bri

Status: peta struktur + rencana. Dibuat read-only dari isi folder.

## Struktur

```
analisis_laporan_keuangan_bri/
├─ rm.ipynb                      # kosong (cells: [], nbformat 4)
├─ dataset.laporan.csv           # data real: 5 metrik × 2 periode
├─ dataset.laporan_expanded.csv  # data sintetik: 192 baris × 20 kolom
├─ scripts/
│  ├─ generate_dataset.py        # builder dataset sintetik
│  └─ analyze_expanded.py        # pipeline ML + visual + forecast
└─ output_analysis/              # artefak pipeline (regenerable)
   ├─ describe.csv
   ├─ features_plus.csv
   ├─ model_results.csv
   ├─ feature_importance.csv
   ├─ forecast_12m.csv
   ├─ pred_vs_aktual.png
   ├─ residual.png
   ├─ feature_importance.png
   ├─ correlation.png
   └─ forecast_12m.png
```

## Peran file

| File | Peran |
|---|---|
| `dataset.laporan.csv` | laporan real: metrik `kas, tabungan, deposito, keuntungan, kerugian`; periode `desember-2024`, `maret-2025` |
| `generate_dataset.py` | seri bulanan 2010-01..2025-12 dari anchor tahunan + tren + musiman + noise |
| `dataset.laporan_expanded.csv` | keluaran generate: 4 neraca + 12 metrik rasio/indeks |
| `analyze_expanded.py` | feature engineering, split 80/20, 4 model + grid, stacking, visual, forecast 12 bulan |
| `output_analysis/*` | metrik, importance, grafik, forecast |

## Alur data

```
anchor BRI (hardcode)
  -> generate_dataset.py -> dataset.laporan_expanded.csv (192x20)
      -> analyze_expanded.py
          ├─ lag 1/3/6/12, roll 3/6/12, ratio, pct -> features_plus.csv
          ├─ split 80/20 kronologis
          ├─ GridSearchCV + TimeSeriesSplit(5): RF, GradBoost, SVR-RBF, Ridge
          ├─ StackingRegressor (RF+GBR -> RidgeCV)
          ├─ eval -> model_results.csv
          ├─ plot: pred_vs_aktual, residual, importance, correlation
          └─ refit semua data -> forecast 12 bulan -> forecast_12m.csv/.png
```

`dataset.laporan.csv` tidak masuk alur; hanya artefak mentah.

## Dependensi

numpy, pandas, matplotlib, seaborn, scikit-learn. Tidak ada `requirements.txt`.

## Masalah terverifikasi

1. `generate_dataset.py:62` menulis ke `C:/System/Code/3-Satriazoid/Datascience/Analisis/...` — folder tidak ada (`Datascience\Analisis` -> not found). Runner kanonik gagal.
2. Data real `dataset.laporan.csv` diabaikan; pipeline model hanya sintetik.
3. Kebocoran target `analyze_expanded.py:49-55`: `keuntungan_aset_ratio`, `keuntungan_deposito_ratio`, `profit_mom_pct` memakai `keuntungan` baris berjalan.
4. `analyze_expanded.py:52`: `casa_persen` dihitung ulang setelah lag/roll -> fitur lag basi vs kolom.
5. `analyze_expanded.py:74-75`: `scaler` dibuat tapi tidak dipakai; tiap model punya pipeline sendiri.
6. `analyze_expanded.py:53`: `npl_aset_ratio` = `kerugian/total_kredit`, bukan NPL -> nama menyesatkan.
7. `analyze_expanded.py:194-201`: drift skalar dikalikan ke semua fitur termasuk persen/rate; forecast datar, tanpa interval.
8. Split statis 80/20, tanpa walk-forward.
9. `rm.ipynb` kosong; `__pycache__` ikut folder; tanpa README folder; MAPE tidak ditampilkan di ringkasan akhir.

## Rencana (urutan)

### Fase 0 - perbaikan wajib
- Ganti hardcode path di `generate_dataset.py:62` ke `Path(__file__).resolve().parent.parent / 'dataset.laporan_expanded.csv'`.
- Hapus `scaler` mati di `analyze_expanded.py:74-75`.
- Hapus fitur bocor (49-52) atau ganti jadi lag 1 target; rename `npl_aset_ratio` -> `loss_kredit_ratio`.
- Tambah `requirements.txt`, hapus `__pycache__`, isi `README.md` folder.

### Fase 1 - integrasi data real
- Parser `dataset.laporan.csv` -> DataFrame long (periode, metrik, nilai).
- Normalisasi satuan (real dalam jutaan, sintetik dalam rupiah penuh).
- Bergabung sebagai titik anchor kalibrasi; sintetik hanya untuk mengisi series.

### Fase 2 - model lebih kompleks
- Walk-forward expanding window, bukan split 80/20.
- Model tambahan: ElasticNet, XGBoost/HistGradientBoosting, LSTM/GRU, Prophet.
- Prediksi target dalam bentuk log-growth, bukan level.
- Interval prediksi: quantile regression / conformal + backtest coverage.
- Forecast rekursif multivariat: update tiap fitur dengan model per-fitur, bukan drift skalar.

### Fase 3 - evaluasi dan laporan
- Skema backtest: RMSE/MAE/MAPE + pinball loss + coverage interval.
- Tabel perbandingan model + grafik walk-forward, bukan satu test set.
- Notebook `rm.ipynb` diisi narasi + hasil.
- Ringkasan akhir menyertakan MAPE.

## Status mode

learn: hanya boleh baca + buat markdown baru. Ubah script (Fase 0-3) butuh mode allow/build/godmode.
