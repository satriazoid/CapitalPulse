# Project Analisis By Satriazoid

Kumpulan analisis data keuangan dan machine learning dalam Python.

## Folder

| Folder | Isi |
|---|---|
| `Analisis-Forex-2026` | EDA statistik XAU/USD, post-mortem harga tertinggi Juli 2026, diagram Elliott Wave |
| `Analisis_dhe_emas_vs_xauusd_rupiah` | Dampak DHE SDA 100% & Bank Emas terhadap USD/IDR vs XAU/USD, dua metode (rolling stats vs GARCH) |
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
├── Analisis_dhe_emas_vs_xauusd_rupiah/
│   ├── 00_fetch_data.py
│   ├── 01_metode_a_rolling_stats.ipynb
│   ├── 02_metode_b_garch_volatility.ipynb
│   ├── compare_two_methods.py
│   ├── data/
│   ├── _build/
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

**Hasil aktual**: puncak Juli 2026 = **$4,215.50 pada 2026-07-06** (sumber `GC=F`); max drawdown 5 tahun **-33.90%** (puncak 2026-01-29 @ $5,318.40 → palung 2026-11-20 @ $3,515.40, belum pulih); Hurst DFA `|return|` = 0.7313 (persistensi volatilitas); rolling ADF 100% window stasioner; CUSUM 14.89% di luar band, break pertama **2025-10-15**; aturan Elliott **FAIL** (lima kaki tidak dimulai/berakhir di ekstrem sama).

**Tools**: Python, Jupyter, yfinance, pandas, numpy, matplotlib, scipy, statsmodels

## Analisis DHE SDA 100% & Bank Emas vs USD/IDR & XAU/USD

Perluasan `Analisis-Forex-2026`: mengevaluasi dampak kebijakan ekonomi domestik (DHE SDA 100%, Bank Emas) dan shock capital outflow global Maret 2026 terhadap USD/IDR dan XAU/USD. Satu dataset, dua metode, satu Final Answer.

- Dataset `data/market_data_2024_2026.csv` (556 baris, `2024-10-01` s/d `2026-12-17`), ticker `IDR=X`, `GC=F`, `DX-Y.NYB`
- 3 window rezim: `1_Baseline` (pra-kebijakan), `2_Post_DHE_BankEmas`, `3_Shock_Mar2026`
- Metode A (`01_metode_a_rolling_stats.ipynb`): rolling std 30d, rolling corr, uji-t Pearson
- Metode B (`02_metode_b_garch_volatility.ipynb`): GARCH(1,1), persistensi shock (α+β), rasio puncak volatilitas
- `_build/drawdown_metrics.py`: max drawdown & recovery per window
- `compare_two_methods.py`: versi konsol tanpa notebook

**Hasil**: DHE SDA **EFEKTIF** (std 30d 233.64 → 144.59 = 0.62x baseline; persistensi GARCH 1.0000 → 0.5868). Dampak Bank Emas ke korelasi XAU/USD–IDR **PARSIAL** (korelasi level bergeser 0.095 → 0.634, tetapi uji-t return p=0.5826 dan GARCH tidak mendukung perubahan struktural).

**Tools**: Python, Jupyter, yfinance, pandas, numpy, scipy, arch, matplotlib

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