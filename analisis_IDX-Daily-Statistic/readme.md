# Analisis IDX Daily Statistic - Regresi

> Notebook analisis IHSG harian: cleaning angka, statistik deskriptif, klasifikasi harian, regresi tren waktu, prediksi 5 hari ke depan, dan korelasi antar kolom.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-IDX_Daily_Statistic-orange.svg)](https://www.idx.co.id/)
[![Model](https://img.shields.io/badge/Model-Linear_Regression-green.svg)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)

## Notebook

| File | Isi |
|---|---|
| `metode-regresi.ipynb` | Cleaning angka, statistik deskriptif, klasifikasi harian, regresi tren waktu (hari ke-N -> Price), prediksi 5 hari bursa, korelasi antar kolom |
| `metode-time-series-dan-clustering.ipynb` | Analisis time series dan clustering pada dataset yang sama |

## 1. Regresi Tren Waktu (`metode-regresi.ipynb`)

Alur analisis:

0. Konfigurasi & import
1. Load dataset (`dataset_idx_code_9.csv`)
2. Cleaning angka (format ribuan/desimal campuran)
3. Statistik deskriptif
4. Klasifikasi harian (kuantil harga, arah perubahan)
5. Regresi tren waktu: `Day_Index` -> `Price`
6. Prediksi 5 hari bursa ke depan
7. Korelasi antar kolom
8. Visualisasi (tren, perubahan harian, aktual vs prediksi)
9. Ringkasan temuan

### Cleaning angka

CSV memakai format campuran: koma ribuan + titik desimal (`16,675.0`), koma desimal (`16675,5`), atau koma ribuan (`16,675`). Fungsi `clean_numeric` menormalkan ketiganya, membuang `%`, dan mengembalikan `NaN` untuk nilai kosong/tidak valid.

### Klasifikasi harian

| Kolom | Aturan |
|---|---|
| `Price_Category` | `pd.qcut` 3 kuantil: `Low`, `Medium`, `High` |
| `Day_Performance` | `Change % >= 0` -> `Positive`, selain itu `Negative` |

### Regresi tren waktu

Model: `Price = intercept + slope * Day_Index`, dilatih dengan `LinearRegression`.

| Output | Arti |
|---|---|
| Slope | perubahan harga per hari bursa (poin/hari) |
| Intercept | nilai dasar garis tren |
| R-squared | proporsi variasi harga yang dijelaskan tren waktu |

### Prediksi 5 hari ke depan

`Day_Index` dilanjutkan melewati data terakhir, lalu tanggal bursa dibuat dengan `pd.bdate_range` (melewati akhir pekan). Prediksi adalah ekstrapolasi garis tren, bukan model harga intraday.

### Korelasi

Matriks korelasi `Price`, `Open`, `High`, `Low`, `Change %` menunjukkan seberapa erat pergerakan antar kolom. Korelasi tinggi antar OHLC wajar karena semuanya berasal dari bar yang sama.

## Quick Start

### Prasyarat

- Python 3.9+
- Jupyter Notebook / VS Code / Google Colab

### Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Eksekusi

```bash
jupyter notebook metode-regresi.ipynb
```

## Struktur Folder

```
Analisis_IDX-Daily-Statistic/
├── metode-regresi.ipynb
├── metode-regresi.py
├── metode-time-series-dan-clustering.ipynb
├── metode-time-series-dan-clustering.py
├── dataset_idx_code_9.csv
├── readme.md
└── .gitignore
```

## Catatan

- Dataset `dataset_idx_code_9.csv` berisi OHLC harian IHSG periode Jan-Feb 2026.
- Regresi linear hanya menangkap tren monoton; pergerakan harian dan lonjakan tidak dimodelkan.
- Prediksi 5 hari ke depan adalah ekstrapolasi tren, bukan rekomendasi trading.
