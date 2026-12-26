# CapitalPulse - Financial Data Analysis Projects

> A collection of financial data analysis and machine learning projects in Python: XAU/USD, DHE gold vs Rupiah, Bitcoin, IDX (IHSG), and BRI earnings.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance_%2B_IDX-orange.svg)](https://finance.yahoo.com/)
[![Notebook](https://img.shields.io/badge/Notebook-Jupyter-green.svg)](https://jupyter.org/)

## Project

| Folder | Contents |
|---|---|
| `Analisis-Forex-2026` | Statistical EDA of XAU/USD, July 2026 all-time-high post-mortem, Elliott Wave diagram |
| `Analisis_dhe_emas_vs_xauusd_rupiah` | Impact of DHE SDA 100% & Gold Bank on USD/IDR vs XAU/USD, two methods (rolling stats vs GARCH) |
| `Analisis_harga_bitcoin_2025` | Daily Bitcoin price forecasting with SVR (lag features, chronological split) |
| `Analisis_IDX-Daily-Statistic` | IHSG daily time-trend regression, time series, and clustering |
| `Analisis_laporan_keuangan_bri` | Leakage-safe notebook: monthly BRI earnings projection from 2010-2025 balance sheet (255 features, walk-forward, ensembling) |

## 1. Forex Analysis XAU/USD - 2026

> Statistical EDA, July 2026 all-time-high post-mortem, and Elliott wave structure on XAU/USD.

- `01-eda-xauusd.ipynb` - EDA & basic statistics: descriptive stats, returns & distribution, volatility estimators (close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), autocorrelation (Ljung-Box), stationarity (ADF/KPSS), ARCH effects, seasonality
- `02-eda-nonparam-xauusd.ipynb` - Scheme B, non-parametric & robust EDA: IID vs block bootstrap, statistical stability over time, tail risk (VaR/CVaR + POT-GPD), bootstrap CI per volatility estimator, permutation test for autocorrelation & seasonality, Hurst exponent, rolling ADF + CUSUM break test, Scheme A vs B comparison
- `Analisis-Harga-Tertinggi-XAUUSD.ipynb` - when the July 2026 high was reached, monthly range, data fallback from `XAUUSD=X` to `GC=F` to `GOLD`
- `elliott_wave_xauusd.ipynb` - 1-year zigzag pivot + Wave 1-2-3-4-5 / A-B-C-D-E labeling when Elliott rules pass

### 1.1 Actual Results

| Item | Value |
|---|---|
| July 2026 peak | **$4,215.50 on 2026-07-06** (source `GC=F`) |
| 5-year max drawdown | **-33.90%** (peak 2026-01-29 @ $5,318.40 to trough 2026-11-20 @ $3,515.40, not yet recovered) |
| Hurst DFA `\|return\|` | 0.7313 (volatility persistence) |
| Rolling ADF | 100% of windows stationary |
| CUSUM | 14.89% outside band, first break **2025-10-15** |
| Elliott rules | **FAIL** (five legs do not start/end at the same extreme) |

**Tools**: Python, Jupyter, yfinance, pandas, numpy, matplotlib, scipy, statsmodels

## 2. DHE SDA 100% & Gold Bank Analysis vs USD/IDR & XAU/USD

Extension of `Analisis-Forex-2026`: evaluates the impact of domestic policy (DHE SDA 100%, Gold Bank) and the March 2026 global capital-outflow shock on USD/IDR and XAU/USD. One dataset, two methods, one Final Answer.

- Dataset `data/market_data_2024_2026.csv` (556 rows, `2024-10-01` to `2026-12-17`), tickers `IDR=X`, `GC=F`, `DX-Y.NYB`
- 3 regime windows: `1_Baseline` (pre-policy), `2_Post_DHE_BankEmas`, `3_Shock_Mar2026`
- Method A (`01_metode_a_rolling_stats.ipynb`): 30d rolling std, rolling corr, Pearson t-test
- Method B (`02_metode_b_garch_volatility.ipynb`): GARCH(1,1), shock persistence (α+β), volatility peak ratio
- `_build/drawdown_metrics.py`: max drawdown & recovery per window
- `compare_two_methods.py`: console version without notebook

### 2.1 Actual Results

| Item | Value |
|---|---|
| DHE SDA 100% | **EFFECTIVE** (30d std 233.64 → 144.59 = 0.62x baseline; GARCH persistence 1.0000 → 0.5868) |
| Gold Bank impact on XAU/USD vs IDR correlation | **PARTIAL** (level correlation shifted 0.095 → 0.634, but return t-test p=0.5826 and GARCH do not support a structural change) |

**Tools**: Python, Jupyter, yfinance, pandas, numpy, scipy, arch, matplotlib

## 3. Bitcoin Price Analysis 2025 - SVR

Daily Bitcoin price forecasting with Support Vector Regression.

- Load full `BTC-USD` history, `auto_adjust=True`
- Feature engineering: 60-day lags (`Lag_1` ... `Lag_60`)
- Chronological 80/20 split (no shuffle), `StandardScaler` fit on train only
- Model `SVR(kernel='rbf', C=1000, gamma=0.1, epsilon=0.1)`
- Evaluation: MAE, RMSE, MAPE + actual vs predicted plot

### 3.1 Actual Results

| Item | Value |
|---|---|
| Test | 882 samples |
| MAE / RMSE | 40,392.61 / 47,705.80 USD |
| MAPE | **43.48%** (SVR lags the long-term trend) |

Full detail is in `Analisis_harga_bitcoin_2025/readme.md`.

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, yfinance

## 4. IDX Daily Statistic Analysis

Daily IHSG analysis from `dataset_idx_code_9.csv`.

- Mixed-number cleaning (thousand separators, decimal commas, `%`)
- Descriptive statistics + daily classification (`pd.qcut` 3 quantiles, change direction)
- Time-trend regression `Price = intercept + slope * Day_Index`
- 5 trading-day forecast (`pd.bdate_range`) + OHLC cross-correlation
- Second notebook: time series and clustering on the same dataset

### 4.1 Actual Results

| Item | Value |
|---|---|
| Trend regression | R² 0.0077 (nearly flat trend) |
| Optimal cluster | k=2 (silhouette 0.4565) |
| Return prediction MAE | 0.170% |

Full detail is in `Analisis_IDX-Daily-Statistic/readme.md`.

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib

## 5. BRI Financial Statement Analysis

End-to-end **leakage-safe** pipeline projecting BRI's monthly `profit` (earnings) from the monthly balance sheet from 2010-01 to 2025-12. All output is inside the notebook.

- Synthetic main dataset `dataset.laporan_expanded.csv` (192 rows x 20 columns), anchored to actual BRI report figures
- **Schema guard**: validates period 2010-01–2025-12, 192-month continuity, numeric types, drops derived target ratios (`roa_persen`, `roe_persen`)
- **Feature engineering 255 features**: lags 1/3/6/12/24, rolling mean/std/min/max, non-target ratios
- **Walk-forward expanding window 6 folds**, 12-month test per fold; `StandardScaler` + `SelectKBest` fit on train folds only
- **Model zoo + ensembling**: Ridge, ElasticNet, GradientBoosting, HistGradientBoosting, RandomForest, SVR-RBF; top-2 ensembled
- **Recursive 12-month forecast** + 95% prediction interval (`forecast +/- 1.96 * std(residual)`)

### 5.1 Actual Results

| Item | Value |
|---|---|
| Best model | **Ridge** (WF-MAPE 5.75%, WF-R2 -0.910) |
| Top-2 ensemble | Ridge + RandomForest (WF-MAPE 6.26%) |
| 2026 forecast | ~Rp 51.9-56.2 T/month (95% interval ~Rp 50.2-57.8 T) |
| Output | All tables & plots embedded in `Analisis_laporan_keuangan_bri.ipynb` |

Full detail is in `Analisis_laporan_keuangan_bri/readme.md`.

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Quick Start

### Prerequisites

- Python 3.9+
- Virtual environment `.venv`

### Execution

Activate the `.venv` virtual environment, then run the notebook or script in the relevant folder. Each folder has its own `.gitignore`.

Example:

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe Analisis_laporan_keuangan_bri\scripts\generate_dataset.py
```

## Folder Structure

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

## Notes

- Data is fetched live from Yahoo Finance or a local snapshot; results may change when rerun.
- Each sub-project has its own README with full detail, including Actual Results.
- This project is not investment advice. For education, exploration, and research only.

## Author

satriazoid - Financial Data Analyst & Machine Learning Enthusiast

## License

This project is licensed under the [MIT License](LICENSE).