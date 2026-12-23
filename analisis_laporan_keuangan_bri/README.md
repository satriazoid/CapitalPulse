# Analisis Laporan Keuangan BRI

> Pipeline EDA + machine learning untuk memproyeksikan `keuntungan` (laba) bulanan BRI dari data neraca bulanan 2010-01 sampai 2025-12.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Laporan_Keuangan_BRI-orange.svg)](https://www.ir-bri.com/)
[![Model](https://img.shields.io/badge/Model-Ridge_%2B_WalkForward-green.svg)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

Data utama: sintetik (`dataset.laporan_expanded.csv`, 192 baris x 20 kolom) yang di-anchor ke angka laporan BRI asli. File data real opsional `dataset.laporan.csv`; kalau ada, script membaca dan mencetaknya, tapi tidak dipakai untuk seri waktu (2 periode saja tidak cukup untuk model).

## Script

| File | Isi |
|---|---|
| `scripts/generate_dataset.py` | Generator dataset sintetik 192 bulan x 20 kolom, di-anchor ke angka laporan BRI asli (seed 42) |
| `scripts/analyze_expanded.py` | Feature engineering 255 fitur, walk-forward 6 fold, model zoo 6 model, forecast 12 bulan rekursif, seluruh artefak `output_analysis/` |

## 1. Dataset Input

`dataset.laporan_expanded.csv` - 192 baris bulanan (`periode` format `YYYY-MM`), kolom:

| Kelompok | Kolom |
|---|---|
| Neraca | `aset_total`, `kas`, `tabungan`, `giro`, `deposito`, `dana_pihak_ketiga`, `total_kredit` |
| Laba/rugi | `keuntungan` (target), `kerugian`, `beban_operasional` |
| Rasio | `nim_persen`, `casa_persen`, `ldr_persen`, `npl_persen`, `cof_persen`, `roa_persen`, `roe_persen` |
| Makro | `bi_rate_persen`, `inflasi_persen` |

`dataset.laporan.csv` (opsional, format `metrik,desember-2024,maret-2025`, 5 baris) hanya dibaca untuk verifikasi; perlu >= ~30 periode untuk dipakai model.

## 2. Pipeline `analyze_expanded.py`

1. **Feature engineering** - 255 fitur:
   - Lag 1/3/6/12 bulan untuk 18 kolom dasar.
   - Rolling mean/std window 3/6/12, rolling min/max window 3/6.
   - Rasio non-target: `casa_persen`, `kredit_aset_ratio`, `loss_kredit_ratio` (kerugian/total_kredit), `aset_mom_pct`.
   - Rasio yang mengandung target (`keuntungan/aset`, `keuntungan/deposito`, `profit_mom_pct`) sengaja dibuang untuk cegah target leakage.
2. **Split** - walk-forward expanding window, 6 fold, test 12 bulan tiap fold (train 108 -> 168). Tidak ada shuffle (time series).
3. **Model zoo** - Ridge, ElasticNet, GradientBoosting, HistGradientBoosting, RandomForest, SVR-RBF. Semua dibungkus `Pipeline` + `StandardScaler`.
4. **Model final** - model dengan WF-RMSE terbaik di-refit ke seluruh data, lalu forecast 12 bulan rekursif (Ridge + drift mom growth 0.3, clip 0..max*1.5).
5. **Interval prediksi** - `prediksi +/- 1.96 * std(residual in-sample)` sebagai aproksimasi 95% CI.

## 3. Hasil Eksekusi Aktual

Angka di bawah adalah output nyata dari eksekusi `analyze_expanded.py` (bukan placeholder). Dataset sintetik dengan seed tetap, jadi nilai reproducible.

### 3.1 Walk-forward 6 fold

Rata-rata 6 fold, test 12 bulan per fold:

| Model | WF-RMSE | WF-MAE | WF-R2 | WF-MAPE |
|---|---:|---:|---:|---:|
| **Ridge** | **2.743e12** | **2.217e12** | **-0.590** | **4.89%** |
| ElasticNet | 3.380e12 | 2.988e12 | -1.237 | 6.41% |
| GradBoost | 5.316e12 | 4.817e12 | -4.084 | 10.10% |
| RandomForest | 5.419e12 | 4.919e12 | -4.200 | 10.24% |
| HistGBM | 6.396e12 | 5.906e12 | -6.237 | 12.43% |
| SVR-RBF | 21.588e12 | 21.438e12 | -96.385 | 43.04% |

### 3.2 Hold-out 80/20

| Model | R2 | MAPE |
|---|---:|---:|
| Ridge | **0.741** | **2.99%** |
| Model lain | negatif | - |

Model lain negatif R2: pergeseran level keuntungan di luar sampel tidak tertangkap model nonlinear pada data sintetik.

### 3.3 Model produksi & forecast

| Item | Nilai |
|---|---|
| Model terpilih | **Ridge** |
| Alasan | WF-RMSE terbaik; SVR-RBF dan ensemble nonlinear tidak stabil |
| Forecast 2026 | ~Rp 57.4-57.9 triliun/bulan (flat, drift kecil) |
| Interval 95% | ~Rp 56.0-59.3 triliun |
| File | `forecast_12m.csv` |

**Implikasi:** WF-R2 negatif (-0.590) untuk model terbaik berarti model kalah dari baseline rata-rata pada walk-forward. Hold-out R2 0.741 terlihat bagus tapi itu satu split saja. Forecast 2026 praktis flat karena drift yang dipakai kecil, jadi angka ini menggambarkan struktur generator, bukan proyeksi bisnis.

## 4. Output `output_analysis/`

| File | Isi |
|---|---|
| `describe.csv` | Statistik deskriptif 20 kolom input (count/mean/min/quartile/max/std) |
| `features_plus.csv` | Frame lengkap setelah feature engineering (192 baris, 275 kolom: 20 dasar + 255 fitur) |
| `model_results.csv` | Evaluasi hold-out 80/20 per model: rmse, mae, r2, mape_pct, cv_rmse, best_params |
| `model_results_walkforward.csv` | Evaluasi walk-forward rata-rata 6 fold per model |
| `feature_importance.csv` | Top 25 feature importance RandomForest; dominan fitur `dana_pihak_ketiga`, `total_kredit`, `aset_total` (level + rolling) |
| `forecast_12m.csv` | Forecast 12 bulan 2026-01..2026-12: `forecast_keuntungan`, `forecast_lower`, `forecast_upper` |
| `pred_vs_aktual.png` | Aktual vs prediksi model terbaik, 12 bulan terakhir |
| `residual.png` | Bar residual 12 bulan terakhir (Rp triliun), hijau/merah per tanda |
| `feature_importance.png` | Bar chart top 25 fitur |
| `correlation.png` | Heatmap korelasi Pearson keuntungan vs indikator neraca/rasio/makro |
| `forecast_12m.png` | Historis keuntungan + forecast 12 bulan + band interval 95% |

## Quick Start

### Prasyarat

- Python 3.9+
- Virtual environment workspace (`CapitalPluse/.venv`)

### Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Eksekusi

Dari folder `scripts/`:

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe analyze_expanded.py
```

Regenerasi dataset sintetik (opsional):

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe generate_dataset.py
```

Path output di-resolve relatif ke `Path(__file__)`, jadi tidak terikat path Windows absolut.

## Struktur Folder

```
Analisis_laporan_keuangan_bri/
├── README.md
├── .gitignore
├── dataset.laporan_expanded.csv      # data input utama (sintetik, 192x20)
├── scripts/
│   ├── generate_dataset.py           # generator dataset sintetik
│   └── analyze_expanded.py           # feature engineering, training, evaluasi, forecast
└── output_analysis/                  # semua artefak hasil run
```

## Catatan

- Data dominan sintetik (`generate_dataset.py`, seed 42, anchor angka laporan BRI). Angka forecast menggambarkan struktur generator, bukan laporan resmi.
- `dataset.laporan.csv` real hanya 2 periode (des-2024, mar-2025), tidak cukup untuk seri waktu. Perlu >= ~30 periode untuk model kalibrasi real.
- Fitur level neraca berskala triliun, R2 walk-forward negatif karena model linear tidak mengejar perubahan level tajam. Perbaikan potensial: log-transform target, difference target, atau model univariat time series (SARIMA/Prophet) khusus `keuntungan`.
- Analisis bersifat edukasi, bukan rekomendasi investasi.
