# Analisis Harga Bitcoin 2025 - SVR

> Notebook peramalan harga Bitcoin harian dengan Support Vector Regression (SVR): lag features, scaling, split kronologis, dan evaluasi MAE/RMSE/MAPE.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance-orange.svg)](https://finance.yahoo.com/)
[![Model](https://img.shields.io/badge/Model-SVR-green.svg)](https://scikit-learn.org/stable/modules/svm.html#svm-regression)

## Notebook

| File | Isi |
|---|---|
| `analisis-SVR.ipynb` | Peramalan harga Bitcoin dengan SVR: lag features 60 hari, split kronologis, scaling anti-leakage, evaluasi MAE/RMSE/MAPE, plot aktual vs prediksi |

## 1. Analisis SVR (`analisis-SVR.ipynb`)

Alur analisis:

0. Konfigurasi & import
1. Load data (`BTC-USD`, seluruh riwayat, `auto_adjust=True`)
2. Feature engineering: lag 60 hari
3. Split kronologis 80% train / 20% test
4. Standardisasi fitur (`StandardScaler`, fit hanya di train)
5. Latih `SVR(kernel='rbf', C=1000, gamma=0.1, epsilon=0.1)`
6. Evaluasi MAE, RMSE, MAPE
7. Plot aktual vs prediksi pada data test

### Feature engineering

Harga close diubah menjadi matriks lag: `Lag_1` ... `Lag_60` memprediksi `Close` hari ini. Baris dengan NaN akibat shift dibuang, sehingga jumlah sampel = jumlah baris - 60.

### Split kronologis

Split memakai urutan waktu, bukan acak. Data time series tidak boleh di-shuffle: kalau test berisi baris dari masa lalu, model seolah "melihat masa depan" dan metrik jadi terlalu optimis.

### Scaling

`StandardScaler` di-fit hanya pada train, lalu dipakai untuk transform test. Fit pada seluruh data akan membocorkan informasi test ke proses training (data leakage).

### Metrik evaluasi

| Metrik | Arti | Catatan |
|---|---|---|
| MAE | Rata-rata error absolut (USD) | mudah dibaca, satuan sama dengan harga |
| RMSE | Akar rata-rata error kuadrat (USD) | menghukum error besar lebih berat |
| MAPE | Rata-rata error relatif (%) | skala bebas, berguna untuk membandingkan aset |

### Hyperparameter SVR

| Parameter | Nilai | Peran |
|---|---|---|
| `kernel` | `rbf` | memetakan fitur ke ruang non-linear |
| `C` | 1000 | penalti error; besar = fit lebih ketat |
| `gamma` | 0.1 | lebar pengaruh satu sampel |
| `epsilon` | 0.1 | toleransi error tanpa penalti |

## 2. Hasil Eksekusi Aktual

Angka di bawah adalah output nyata dari eksekusi notebook (bukan placeholder). Data diambil live dari Yahoo Finance, jadi nilai bisa bergeser bila dijalankan ulang di tanggal berbeda.

### 2.1 Cakupan Data (`analisis-SVR.ipynb`)

| Item | Nilai |
|---|---|
| Sumber data | `BTC-USD` (Yahoo Finance, `auto_adjust=True`) |
| Periode | `2014-09-17` s/d `2026-12-15` |
| Baris mentah | 4472 bar |
| Lag | 60 hari |
| Sampel setelah drop NaN | 4412 |

### 2.2 Split & Metrik Test (`analisis-SVR.ipynb`)

| Item | Nilai |
|---|---|
| Train | 3530 sampel (80%) |
| Test | 882 sampel (20%) |
| MAE | **40,392.61 USD** |
| RMSE | **47,705.80 USD** |
| MAPE | **43.48%** |

**Implikasi:** MAPE 43.48% berarti error rata-rata hampir setengah harga aktual. SVR dengan lag harga saja tidak menangkap tren naik jangka panjang Bitcoin, jadi prediksi cenderung tertinggal di bawah harga aktual saat tren kuat. Metrik ini bukan indikasi model siap pakai; lihat bagian Catatan.

## Quick Start

### Prasyarat

- Python 3.9+
- Jupyter Notebook / VS Code / Google Colab
- Koneksi internet aktif (data diambil dari Yahoo Finance)

### Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn yfinance jupyter
```

### Eksekusi

```bash
jupyter notebook analisis-SVR.ipynb
```

## Struktur Folder

```
Analisis_harga_bitcoin_2025/
├── analisis-SVR.ipynb
├── dataset_btc.csv
├── readme.md
└── .gitignore
```

## Catatan

- Data diambil live dari Yahoo Finance; hasil bisa berubah bila dijalankan ulang di tanggal berbeda.
- `dataset_btc.csv` adalah snapshot lokal (kolom `Date`, `Close`); notebook versi ini mengambil data langsung dari `yfinance`, bukan dari CSV.
- SVR dengan lag harga saja tidak memodelkan volatilitas atau rezim pasar; MAPE 43.48% di test menunjukkan model tertinggal dari tren, bukan model siap pakai.
- Analisis bersifat edukasi, bukan rekomendasi trading.
