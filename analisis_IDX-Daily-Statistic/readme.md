# Analisis IDX Daily Statistic - IHSG 2026

> Dua notebook analisis IHSG harian: regresi tren waktu (cleaning angka, statistik deskriptif, klasifikasi harian, prediksi 5 hari) dan clustering hari bursa (K-Means, momentum, prediksi return).

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-IDX_Daily_Statistic-orange.svg)](https://www.idx.co.id/)
[![Model](https://img.shields.io/badge/Model-Linear_Regression_%2B_KMeans-green.svg)](https://scikit-learn.org/stable/)

## Notebook

| File | Isi |
|---|---|
| `metode-regresi.ipynb` | Cleaning angka, statistik deskriptif, klasifikasi harian, regresi tren waktu (hari ke-N -> Price), prediksi 5 hari bursa, korelasi antar kolom |
| `metode-time-series-dan-clustering.ipynb` | Clustering hari bursa (K-Means pada return & range), momentum score, tren harian, prediksi return hari berikutnya dari rata-rata cluster |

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

## 2. Clustering & Momentum (`metode-time-series-dan-clustering.ipynb`)

Alur analisis:

0. Konfigurasi & import
1. Load dataset (`dataset_idx_code_9.csv`)
2. Cleaning angka (fungsi sama dengan notebook regresi)
3. Feature harian: `Range` (volatilitas intraday %), `Body` (body candle %), `Return`
4. Standardisasi fitur (`StandardScaler`)
5. Pilih jumlah cluster optimal via silhouette score (k = 2..5)
6. Fit K-Means final
7. Momentum score & tren harian
8. Prediksi return hari berikutnya dari rata-rata cluster
9. Visualisasi (scatter cluster, momentum, harga berwarna cluster)
10. Ringkasan temuan

### Fitur clustering

| Fitur | Rumus | Arti |
|---|---|---|
| `Range` | `(High - Low) / Price * 100` | volatilitas intraday relatif |
| `Body` | `(Price - Open) / Open * 100` | arah & kekuatan candle |
| `Return` | `Change %` | perubahan harga harian |

Clustering memakai `Return` dan `Range` saja. `Body` dipakai di momentum score, bukan di clustering.

### Momentum score

`Momentum_Score = 0.3 * Return + 0.7 * Body`. Bobot lebih besar ke `Body` karena body mencerminkan hasil akhir sesi, bukan hanya selisih close. `Momentum_5d` adalah rata-rata bergerak 5 hari dari score ini.

### Prediksi return berbasis cluster

Setiap hari diberi label cluster, lalu return hari berikutnya diprediksi dengan rata-rata return historis cluster tersebut. Ini baseline sederhana, bukan model prediktif serius: MAE-nya dipakai sebagai pembanding, bukan target performa.

## 3. Hasil Eksekusi Aktual

Angka di bawah adalah output nyata dari eksekusi notebook pada `dataset_idx_code_9.csv` (snapshot lokal, bukan data live).

### 3.1 Regresi Tren Waktu (`metode-regresi.ipynb`)

| Item | Nilai |
|---|---|
| Periode | `2026-01-01` s/d `2026-02-27` |
| Hari bursa | 42 |
| Price tertinggi | 16,950.0 (2026-01-20) |
| Price terendah | 16,675.0 (2026-01-01) |
| Slope | **+0.4438 poin/hari** |
| Intercept | 16,803.3715 |
| R-squared | **0.0077** |
| Hari naik | 22 dari 42 (52.4%) |

Prediksi 5 hari bursa ke depan:

| Tanggal | Price |
|---|---:|
| 2026-03-02 | 16,822.0 |
| 2026-03-03 | 16,822.5 |
| 2026-03-04 | 16,822.9 |
| 2026-03-05 | 16,823.3 |
| 2026-03-06 | 16,823.8 |

**Implikasi:** R-squared 0.0077 berarti tren waktu hampir tidak menjelaskan variasi harga (0.77%). Slope positif 0.44 poin/hari secara statistik nyata tapi praktis tidak berarti dibanding rentang harian ~60 poin. Prediksi 5 hari hanya bergerak <2 poin, jadi garis tren, bukan forecast.

### 3.2 Clustering & Momentum (`metode-time-series-dan-clustering.ipynb`)

Silhouette per k:

| k | Silhouette |
|---:|---:|
| 2 | **0.4565** |
| 3 | 0.3888 |
| 4 | 0.4032 |
| 5 | 0.4047 |

Cluster optimal: **k = 2**.

| Cluster | Jumlah hari | Rata-rata Return | Rata-rata Range |
|---|---:|---:|---:|
| 0 | 11 | -0.241% | 0.426% |
| 1 | 31 | +0.106% | 0.211% |

Cluster 0 adalah hari negatif dengan range lebar (hari bergejolak); cluster 1 adalah hari tenang dengan return positif tipis.

| Metrik | Nilai |
|---|---|
| Hari momentum terkuat | 2026-01-19 (+0.37) |
| Persentase hari uptrend | 47.6% |
| Rata-rata momentum | -0.002 |
| Std momentum | 0.165 |
| MAE prediksi return basis cluster | **0.170%** |
| Close terakhir (2026-02-27) | 16,781.2 (cluster 1) |
| Prediksi besok | ret +0.106% -> Price ≈ 16,799.1 |

**Implikasi:** MAE 0.170% setara ~28 poin pada level 16,800, lebih kecil dari range harian rata-rata, tapi model ini hanya memprediksi rata-rata cluster, bukan arah. Cluster 0 (11 hari) menangkap seluruh periode koreksi akhir Januari dan pertengahan Februari.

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
jupyter notebook metode-time-series-dan-clustering.ipynb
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
