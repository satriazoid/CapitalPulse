# CapitalPulse - Projek Analisis Data Keuangan

> Kumpulan analisis data keuangan dan machine learning dalam Python: XAU/USD, DHE emas vs Rupiah, Bitcoin, IHSG, dan laba BRI.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance_%2B_IDX-orange.svg)](https://finance.yahoo.com/)
[![Notebook](https://img.shields.io/badge/Notebook-Jupyter-green.svg)](https://jupyter.org/)

## Project

| Folder | Isi |
|---|---|
| `Analisis-Forex-2026` | EDA statistik XAU/USD, post-mortem harga tertinggi Juli 2026, diagram Elliott Wave |
| `Analisis_dhe_emas_vs_xauusd_rupiah` | Dampak DHE SDA 100% & Bank Emas terhadap USD/IDR vs XAU/USD, dua metode (rolling stats vs GARCH) |
| `Analisis_harga_bitcoin_2025` | Peramalan harga Bitcoin harian dengan SVR (lag features, split kronologis) |
| `Analisis_IDX-Daily-Statistic` | Regresi tren waktu IHSG harian, time series, dan clustering |
| `Analisis_laporan_keuangan_bri` | Notebook leakage-safe: proyeksi laba bulanan BRI dari neraca 2010-2025 (255 fitur, walk-forward, ensembling) |

## 1. Analisis Forex XAU/USD - 2026

> EDA statistik, post-mortem harga tertinggi Juli 2026, dan struktur gelombang Elliott pada XAU/USD.

- `01-eda-xauusd.ipynb` - EDA & statistik dasar: statistik deskriptif, return & distribusi, estimator volatilitas (close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), autokorelasi (Ljung-Box), stasioneritas (ADF/KPSS), efek ARCH, seasonality
- `02-eda-nonparam-xauusd.ipynb` - Skema B, EDA non-parametrik & robust: bootstrap IID vs block bootstrap, stabilitas statistik sepanjang waktu, tail risk (VaR/CVaR + POT-GPD), bootstrap CI per estimator volatilitas, permutation test autokorelasi & seasonality, Hurst exponent, rolling ADF + CUSUM break test, perbandingan Skema A vs B
- `Analisis-Harga-Tertinggi-XAUUSD.ipynb` - kapan harga tertinggi Juli 2026 tercapai, range bulanan, fallback data `XAUUSD=X` menjadi `GC=F` menjadi `GOLD`
- `elliott_wave_xauusd.ipynb` - zigzag pivot 1 tahun + label Wave 1-2-3-4-5 / A-B-C-D-E bila aturan Elliott lolos

### 1.1 Hasil Eksekusi Aktual

| Item | Nilai |
|---|---|
| Puncak Juli 2026 | **$4,215.50 pada 2026-07-06** (sumber `GC=F`) |
| Max drawdown 5 tahun | **-33.90%** (puncak 2026-01-29 @ $5,318.40 menjadi palung 2026-11-20 @ $3,515.40, belum pulih) |
| Hurst DFA `\|return\|` | 0.7313 (persistensi volatilitas) |
| Rolling ADF | 100% window stasioner |
| CUSUM | 14.89% di luar band, break pertama **2025-10-15** |
| Aturan Elliott | **FAIL** (lima kaki tidak dimulai/berakhir di ekstrem sama) |

**Tools**: Python, Jupyter, yfinance, pandas, numpy, matplotlib, scipy, statsmodels

## 2. Analisis DHE SDA 100% & Bank Emas vs USD/IDR & XAU/USD

Perluasan `Analisis-Forex-2026`: mengevaluasi dampak kebijakan ekonomi domestik (DHE SDA 100%, Bank Emas) dan shock capital outflow global Maret 2026 terhadap USD/IDR dan XAU/USD. Satu dataset, dua metode, satu Final Answer.

- Dataset `data/market_data_2024_2026.csv` (556 baris, `2024-10-01` s/d `2026-12-17`), ticker `IDR=X`, `GC=F`, `DX-Y.NYB`
- 3 window rezim: `1_Baseline` (pra-kebijakan), `2_Post_DHE_BankEmas`, `3_Shock_Mar2026`
- Metode A (`01_metode_a_rolling_stats.ipynb`): rolling std 30d, rolling corr, uji-t Pearson
- Metode B (`02_metode_b_garch_volatility.ipynb`): GARCH(1,1), persistensi shock (α+β), rasio puncak volatilitas
- `_build/drawdown_metrics.py`: max drawdown & recovery per window
- `compare_two_methods.py`: versi konsol tanpa notebook

### 2.1 Hasil Eksekusi Aktual

| Item | Nilai |
|---|---|
| DHE SDA 100% | **EFEKTIF** (std 30d 233.64 menjadi 144.59 = 0.62x baseline; persistensi GARCH 1.0000 menjadi 0.5868) |
| Dampak Bank Emas ke korelasi XAU/USD vs IDR | **PARSIAL** (korelasi level bergeser 0.095 menjadi 0.634, tetapi uji-t return p=0.5826 dan GARCH tidak mendukung perubahan struktural) |

**Tools**: Python, Jupyter, yfinance, pandas, numpy, scipy, arch, matplotlib

## 3. Analisis Harga Bitcoin 2025 - SVR

Peramalan harga Bitcoin harian dengan Support Vector Regression.

- Load `BTC-USD` seluruh riwayat, `auto_adjust=True`
- Feature engineering: lag 60 hari (`Lag_1` ... `Lag_60`)
- Split kronologis 80/20 (tanpa shuffle), `StandardScaler` fit hanya di train
- Model `SVR(kernel='rbf', C=1000, gamma=0.1, epsilon=0.1)`
- Evaluasi MAE, RMSE, MAPE + plot aktual vs prediksi

### 3.1 Hasil Eksekusi Aktual

| Item | Nilai |
|---|---|
| Test | 882 sampel |
| MAE / RMSE | 40,392.61 / 47,705.80 USD |
| MAPE | **43.48%** (SVR tertinggal dari tren jangka panjang) |

Detail lengkap ada di `Analisis_harga_bitcoin_2025/readme.md`.

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, yfinance

## 4. Analisis IDX Daily Statistic

Analisis IHSG harian dari `dataset_idx_code_9.csv`.

- Cleaning angka campuran (koma ribuan, koma desimal, `%`)
- Statistik deskriptif + klasifikasi harian (`pd.qcut` 3 kuantil, arah perubahan)
- Regresi tren waktu `Price = intercept + slope * Day_Index`
- Prediksi 5 hari bursa (`pd.bdate_range`) + korelasi antar kolom OHLC
- Notebook kedua: time series dan clustering pada dataset yang sama

### 4.1 Hasil Eksekusi Aktual

| Item | Nilai |
|---|---|
| Regresi tren | R² 0.0077 (tren hampir datar) |
| Cluster optimal | k=2 (silhouette 0.4565) |
| MAE prediksi return | 0.170% |

Detail lengkap ada di `Analisis_IDX-Daily-Statistic/readme.md`.

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib

## 5. Analisis Laporan Keuangan BRI

Pipeline End-to-End **leakage-safe** untuk memproyeksikan `keuntungan` (laba) bulanan BRI dari neraca bulanan 2010-01 sampai 2025-12. Seluruh output ada di dalam notebook.

- Dataset utama sintetik `dataset.laporan_expanded.csv` (192 baris x 20 kolom), di-anchor ke angka laporan BRI asli
- **Schema guard**: validasi periode 2010-01–2025-12, kontinuitas 192 bulan, tipe numerik, dan drop rasio turunan target (`roa_persen`, `roe_persen`)
- **Feature engineering 255 fitur**: lag 1/3/6/12/24, rolling mean/std/min/max, rasio non-target
- **Walk-forward expanding window 6 fold**, test 12 bulan per fold; `StandardScaler` + `SelectKBest` di-fit hanya di train fold
- **Model zoo + ensembling**: Ridge, ElasticNet, GradientBoosting, HistGradientBoosting, RandomForest, SVR-RBF; top-2 di-ensemble
- **Forecast 12 bulan rekursif** + interval prediksi 95% (`prediksi +/- 1.96 * std(residual)`)

### 5.1 Hasil Eksekusi Aktual

| Item | Nilai |
|---|---|
| Model terbaik | **Ridge** (WF-MAPE 5.75%, WF-R2 -0.910) |
| Ensemble top-2 | Ridge + RandomForest (WF-MAPE 6.26%) |
| Forecast 2026 | ~Rp 51.9-56.2 T/bulan (interval 95% ~Rp 50.2-57.8 T) |
| Output | Semua tabel & plot ter-embed di `Analisis_laporan_keuangan_bri.ipynb` |

Detail lengkap ada di `Analisis_laporan_keuangan_bri/readme.md`.

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Quick Start

### Prasyarat

- Python 3.9+
- Virtual environment `.venv`

### Eksekusi

Aktifkan virtual environment di `.venv`, lalu jalankan notebook atau skrip di folder terkait. Tiap folder punya `.gitignore` sendiri.

Contoh:

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe Analisis_laporan_keuangan_bri\scripts\generate_dataset.py
```

## Struktur Folder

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
│   ├── Analisis_laporan_keuangan_bri.ipynb
│   ├── dataset.laporan_expanded.csv
│   ├── scripts/
│   ├── _build/
│   └── readme.md
└── readme.md
```

## Catatan

- Data diambil live dari Yahoo Finance atau snapshot lokal; hasil bisa berubah bila dijalankan ulang.
- Tiap sub-proyek punya readme sendiri dengan detail lengkap, termasuk Hasil Eksekusi Aktual.
- Project ini bukan saran investasi. Hanya untuk edukasi, eksplorasi, dan riset data.

## Author

satriazoid - Financial Data Analyst & Machine Learning Enthusiast

## Lisensi

Project ini dilisensikan di bawah [MIT License](LICENSE).
