# Analisis Laporan Keuangan BRI

> Pipeline End-to-End **Leakage-Safe** untuk memproyeksikan `keuntungan` (laba) bulanan PT Bank Rakyat Indonesia (Persero) Tbk dari neraca bulanan `2010-01` s.d. `2025-12`.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Laporan_Keuangan_BRI-orange.svg)](https://www.ir-bri.com/)
[![Notebook](https://img.shields.io/badge/Notebook-Jupyter-green.svg)](https://jupyter.org/)

Seluruh analisis, tabel, dan plot berada **di dalam notebook** `Analisis_laporan_keuangan_bri.ipynb`. Tidak ada folder `output_analysis/` — output sudah ter-*embed* di notebook.

## File

| File | Isi |
|---|---|
| `Analisis_laporan_keuangan_bri.ipynb` | Notebook utama: schema guard, feature engineering, walk-forward, model zoo, ensembling, forecast, visualisasi (sudah ter-eksekusi dengan output) |
| `dataset.laporan_expanded.csv` | Dataset input 192 baris x 20 kolom, di-*anchor* ke laporan asli BRI |
| `scripts/generate_dataset.py` | Generator dataset sintetik (seed 42) |
| `_build/build_notebook.py` | Builder notebook (regenerasi `.ipynb` dari definisi sel) |

## 1. Dataset Input

`dataset.laporan_expanded.csv` — 192 baris bulanan (`periode` format `YYYY-MM`), kolom:

| Kelompok | Kolom |
|---|---|
| Neraca | `aset_total`, `kas`, `tabungan`, `giro`, `deposito`, `dana_pihak_ketiga`, `total_kredit` |
| Laba/rugi | `keuntungan` (target), `kerugian`, `beban_operasional` |
| Rasio | `nim_persen`, `casa_persen`, `ldr_persen`, `npl_persen`, `cof_persen`, `roa_persen`, `roe_persen` |
| Makro | `bi_rate_persen`, `inflasi_persen` |

## 2. Skema Analisis (End-to-End Leakage-Safe Pipeline)

### 2.1 Ingestion & Schema Guard

- Validasi periode `2010-01`–`2025-12` (gagal keras bila rentang beda).
- Validasi kontinuitas 192 bulan (`pd.date_range` freq `MS`).
- Validasi tipe numerik semua kolom non-`periode` (gagal bila ada NaN/non-numerik).
- **Drop langsung** kolom/rasio turunan yang mengandung target sebelum feature engineering: `roa_persen`, `roe_persen` (keduanya turunan `keuntungan`).

### 2.2 Temporal Feature Engineering (255 fitur)

| Kelompok | Jumlah | Detail |
|---|---:|---|
| Lag | 80 | lag `1/3/6/12/24` x 16 kolom dasar |
| Rolling mean | 54 | window `3/6/12` x 16 kolom + `24` x 6 kolom kunci |
| Rolling std | 54 | window `3/6/12` x 16 kolom + `24` x 6 kolom kunci |
| Rolling min/max | 64 | window `3/6` x 16 kolom (min + max) |
| Rasio non-target | 3 | `kredit_aset_ratio`, `loss_kredit_ratio`, `aset_mom_pct` |
| **Total** | **255** | |

Rasio yang mengandung target (`keuntungan/aset`, `keuntungan/deposito`, `profit_mom_pct`) tidak pernah dibuat.

### 2.3 Walk-Forward Expanding Window (6 Fold)

- 6 fold, test 12 bulan per fold, train bertambah (expanding).
- `StandardScaler` dan `SelectKBest(f_regression, k=80)` di-*fit* **hanya di dalam train fold** — tidak ada data leakage.
- Frame ML efektif: 168 baris x 255 fitur (24 bulan awal terbuang karena lag 24).

### 2.4 Model Zoo & Ensembling

`Ridge`, `ElasticNet`, `GradientBoosting`, `HistGradientBoosting`, `RandomForest`, `SVR-RBF`.
Kandidat terbaik dipilih dari metrik *out-of-fold*; top-2 model di-*ensemble* (rata-rata prediksi) dan dievaluasi dengan skema fold yang sama.

### 2.5 Recursive 12-Month Forecast & Uncertainty Band

- Model terbaik di-*refit* ke seluruh data.
- Proyeksi rekursif 12 bulan: kolom non-target diekstrapolasi dengan momentum 12 bulan terakhir (di-*damp* 0.5, clip ±2%/bulan), lalu lag/rolling dihitung ulang tiap langkah.
- Interval prediksi 95%: `prediksi ± 1.96 * std(residual in-sample)`.

## 3. Hasil Eksekusi Aktual

Angka di bawah adalah output nyata dari eksekusi notebook (bukan placeholder).

### 3.1 Walk-Forward 6 fold (rata-rata, test 12 bulan/fold)

| Model | WF-RMSE | WF-MAE | WF-R2 | WF-MAPE |
|---|---:|---:|---:|---:|
| **Ridge** | **3.255e12** | **2.715e12** | **-0.910** | **5.75%** |
| Ensemble(top2) | 3.450e12 | 2.987e12 | -1.173 | 6.26% |
| RandomForest | 4.494e12 | 3.964e12 | -2.615 | 8.15% |
| GradBoost | 4.568e12 | 3.996e12 | -2.862 | 8.41% |
| HistGBM | 5.683e12 | 5.203e12 | -4.746 | 10.85% |
| ElasticNet | 6.256e12 | 5.932e12 | -6.533 | 11.74% |
| SVR-RBF | 20.825e12 | 20.667e12 | -90.715 | 41.29% |

Model terbaik: **Ridge** (WF-MAPE 5.75%). Top-2 untuk ensembling: `Ridge` + `RandomForest`.

### 3.2 Hold-out 80/20 (referensi)

| Model | RMSE | MAE | R2 | MAPE |
|---|---:|---:|---:|---:|
| RandomForest | 7.304e12 | 6.322e12 | -2.47 | 10.94% |
| GradBoost | 8.049e12 | 7.329e12 | -3.22 | 12.80% |
| ElasticNet | 8.535e12 | 8.177e12 | -3.74 | 14.51% |
| HistGBM | 8.993e12 | 8.188e12 | -4.27 | 14.29% |
| Ridge | 9.247e12 | 8.400e12 | -4.57 | 14.83% |
| SVR-RBF | 28.391e12 | 28.119e12 | -51.47 | 50.15% |

### 3.3 Forecast 12 bulan (Rp Triliun, interval 95%)

| Periode | Forecast | Lower | Upper |
|---|---:|---:|---:|
| 2026-01 | 56.15 | 54.46 | 57.84 |
| 2026-02 | 55.45 | 53.76 | 57.14 |
| 2026-03 | 54.29 | 52.60 | 55.97 |
| 2026-04 | 54.98 | 53.29 | 56.66 |
| 2026-05 | 53.29 | 51.60 | 54.97 |
| 2026-06 | 51.88 | 50.19 | 53.57 |
| 2026-07 | 53.12 | 51.43 | 54.81 |
| 2026-08 | 52.44 | 50.75 | 54.13 |
| 2026-09 | 52.42 | 50.74 | 54.11 |
| 2026-10 | 52.60 | 50.91 | 54.29 |
| 2026-11 | 52.08 | 50.39 | 53.76 |
| 2026-12 | 52.62 | 50.93 | 54.30 |

**Implikasi:** WF-R2 negatif (-0.910) untuk model terbaik berarti model masih kalah dari baseline rata-rata pada walk-forward. MAPE 5.75% relatif rendah, tetapi R2 negatif menandakan level `keuntungan` bergeser di luar sampel dan tidak tertangkap model linear. Forecast 2026 cenderung *soft* (~Rp 52–56 T/bulan) karena momentum 12 bulan terakhir yang dipakai di-*damp*.

## 4. Output di Notebook

| Sel | Output |
|---|---|
| 1 | Schema guard: 192 baris x 18 kolom, drop `roa_persen` & `roe_persen` |
| 2 | Feature engineering: 255 fitur, frame ML 168 x 255 |
| 3 | Tabel walk-forward 6 fold + model terbaik |
| 4 | Tabel forecast 12 bulan + interval 95% |
| 5 | Tabel hold-out 80/20 |
| 6 | Bar chart top 25 feature importance (RandomForest) |
| 7 | Aktual vs prediksi (12 bulan terakhir) + bar residual |
| 8 | Heatmap korelasi indikator neraca/rasio/makro |
| 9 | Plot historis + forecast 12 bulan + band interval 95% |

## Quick Start

### Prasyarat

- Python 3.9+
- Virtual environment workspace (`CapitalPluse/.venv`)

### Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Eksekusi

Buka `Analisis_laporan_keuangan_bri.ipynb` di Jupyter/VS Code dan jalankan semua sel (kernel `python3`).

Regenerasi dataset sintetik (opsional):

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe scripts\generate_dataset.py
```

Regenerasi notebook dari builder (opsional):

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe _build\build_notebook.py
```

## Struktur Folder

```
Analisis_laporan_keuangan_bri/
├── readme.md
├── .gitignore
├── Analisis_laporan_keuangan_bri.ipynb   # notebook utama (output ter-embed)
├── dataset.laporan_expanded.csv          # data input (192x20)
├── scripts/
│   └── generate_dataset.py               # generator dataset sintetik
└── _build/
    └── build_notebook.py                 # builder notebook
```

## Catatan

- Data dominan sintetik (`generate_dataset.py`, seed 42, anchor angka laporan BRI). Angka forecast menggambarkan struktur generator, bukan laporan resmi.
- Fitur level neraca berskala triliun; R2 walk-forward negatif karena model linear tidak mengejar perubahan level tajam. Perbaikan potensial: log-transform target, difference target, atau model univariat time series (SARIMA/Prophet) khusus `keuntungan`.
- Analisis bersifat edukasi, bukan rekomendasi investasi.
