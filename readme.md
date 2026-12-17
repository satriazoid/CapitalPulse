# Project Analisis By Satriazoid

Kumpulan analisis data keuangan dan machine learning dalam Python.

## Folder

| Folder | Isi |
|---|---|
| `Analisis-Forex-2026` | EDA statistik XAU/USD, post-mortem harga tertinggi Juli 2026, diagram Elliott Wave |
| `Analisis_harga_bitcoin_2025` | Peramalan harga Bitcoin harian dengan SVR (lag features, split kronologis) |
| `Analisis_IDX-Daily-Statistic` | Regresi tren waktu IHSG harian, time series, dan clustering |
| `Analisis_laporan_keuangan_bri` | Pipeline EDA + ML untuk proyeksi laba bulanan BRI dari neraca 2010-2025 |

## Struktur

```
CapitalPluse/
├── Analisis-Forex-2026/
│   ├── 01-eda-xauusd.ipynb
│   ├── 02-eda-nonparam-xauusd.ipynb
│   ├── Analisis-Harga-Tertinggi-XAUUSD.ipynb
│   ├── elliott_wave_xauusd.ipynb
│   └── readme.md
├── Analisis_harga_bitcoin_2025/
│   ├── analisis-SVR.ipynb
│   └── readme.md
├── Analisis_IDX-Daily-Statistic/
│   ├── metode-regresi.ipynb / .py
│   ├── metode-time-series-dan-clustering.ipynb / .py
│   └── readme.md
├── Analisis_laporan_keuangan_bri/
│   ├── dataset.laporan_expanded.csv
│   ├── scripts/
│   ├── output_analysis/
│   └── README.md
└── readme.md
```

## Analisis Forex XAU/USD - 2026

> EDA statistik, post-mortem harga tertinggi Juli 2026, dan struktur gelombang Elliott pada XAU/USD.

- `01-eda-xauusd.ipynb` - EDA & statistik dasar: statistik deskriptif, return & distribusi, estimator volatilitas (close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), autokorelasi (Ljung-Box), stasioneritas (ADF/KPSS), efek ARCH, seasonality
- `02-eda-nonparam-xauusd.ipynb` - Skema B, EDA non-parametrik & robust: bootstrap IID vs block bootstrap, stabilitas statistik sepanjang waktu, tail risk (VaR/CVaR + POT-GPD), bootstrap CI per estimator volatilitas, permutation test autokorelasi & seasonality, Hurst exponent, rolling ADF + CUSUM break test, perbandingan Skema A vs B
- `Analisis-Harga-Tertinggi-XAUUSD.ipynb` - kapan harga tertinggi Juli 2026 tercapai, range bulanan, fallback data `XAUUSD=X` → `GC=F` → `GOLD`
- `elliott_wave_xauusd.ipynb` - zigzag pivot 1 tahun + label Wave 1-2-3-4-5 / A-B-C-D-E bila aturan Elliott lolos

**Tools**: Python, Jupyter, yfinance, pandas, numpy, matplotlib, scipy, statsmodels

## Analisis Harga Bitcoin 2025 - SVR

Peramalan harga Bitcoin harian dengan Support Vector Regression.

- Load `BTC-USD` seluruh riwayat, `auto_adjust=True`
- Feature engineering: lag 60 hari (`Lag_1` ... `Lag_60`)
- Split kronologis 80/20 (tanpa shuffle), `StandardScaler` fit hanya di train
- Model `SVR(kernel='rbf', C=1000, gamma=0.1, epsilon=0.1)`
- Evaluasi MAE, RMSE, MAPE + plot aktual vs prediksi

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, yfinance

## Analisis IDX Daily Statistic

Analisis IHSG harian dari `dataset_idx_code_9.csv`.

- Cleaning angka campuran (koma ribuan, koma desimal, `%`)
- Statistik deskriptif + klasifikasi harian (`pd.qcut` 3 kuantil, arah perubahan)
- Regresi tren waktu `Price = intercept + slope * Day_Index`
- Prediksi 5 hari bursa (`pd.bdate_range`) + korelasi antar kolom OHLC
- Notebook kedua: time series dan clustering pada dataset yang sama

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib

## Analisis Laporan Keuangan BRI

Pipeline EDA + machine learning untuk memproyeksikan `keuntungan` (laba) bulanan BRI dari neraca bulanan 2010-01 sampai 2025-12.

- Dataset utama sintetik `dataset.laporan_expanded.csv` (192 baris x 20 kolom), di-anchor ke angka laporan BRI asli
- Feature engineering 255 fitur: lag 1/3/6/12, rolling mean/std/min/max, rasio non-target (rasio yang mengandung target dibuang untuk cegah leakage)
- Split walk-forward expanding window, 6 fold, test 12 bulan per fold
- Model zoo: Ridge, ElasticNet, GradientBoosting, HistGradientBoosting, RandomForest, SVR-RBF
- Forecast 12 bulan rekursif + interval prediksi 95% (`prediksi +/- 1.96 * std(residual)`)

**Output**: `output_analysis/` (describe, feature importance, hasil model, forecast, plot)

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib

## Teknologi

| Kategori | Tools |
|---|---|
| Bahasa | Python |
| Visualisasi | Matplotlib |
| Data | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Statistik | SciPy, Statsmodels |
| Data Source | Yahoo Finance (yfinance), IDX Daily Statistic |
| Notebook | Jupyter |

## Menjalankan

Aktifkan virtual environment di `.venv`, lalu jalankan notebook atau skrip di folder terkait. Tiap folder punya `.gitignore` sendiri.

## Author

satriazoid (satriaalfa77@gmail.com) - Financial Data Analyst & Machine Learning Enthusiast

## Disclaimer

Project ini bukan saran investasi. Hanya untuk edukasi, eksplorasi, dan riset data.