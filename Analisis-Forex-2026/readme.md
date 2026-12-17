# Analisis Forex XAU/USD - 2026

> Kumpulan notebook analisis XAU/USD: EDA statistik, pencarian harga tertinggi Juli 2026, dan struktur gelombang Elliott.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance-orange.svg)](https://finance.yahoo.com/)

## Notebook

| File | Isi |
|---|---|
| `01-eda-xauusd.ipynb` | Tier 1 EDA & statistik dasar: statistik deskriptif, return & distribusi, estimator volatilitas, autokorelasi, stasioneritas, efek ARCH, seasonality |
| `Analisis-Harga-Tertinggi-XAUUSD.ipynb` | Post-mortem Juli 2026: kapan harga tertinggi tercapai, range bulanan, statistik pendukung |
| `elliott_wave_xauusd.ipynb` | Diagram gelombang Elliott 1 tahun terakhir: pivot zigzag + label Wave 1-2-3-4-5 / A-B-C-D-E bila aturan lolos |

## 1. EDA & Statistik Dasar (`01-eda-xauusd.ipynb`)

Alur analisis:

0. Konfigurasi & import
1. Load data (Yahoo Finance)
2. Statistik deskriptif
3. Return & distribusi
4. Estimator volatilitas
5. Autokorelasi
6. Stasioneritas
7. Efek ARCH
8. Seasonality
9. Ringkasan temuan

### Estimator volatilitas

Volatilitas bukan skalar. Estimator berbeda memakai informasi berbeda dari bar yang sama.

| Estimator | Pakai | Catatan |
|---|---|---|
| Close-to-close | Close | paling noisy, butuh banyak bar |
| Parkinson | High, Low | ~5x lebih efisien dari close-to-close |
| Garman-Klass | OHLC | memakai seluruh bar |
| Rogers-Satchell | OHLC | tahan terhadap drift |
| Yang-Zhang | OHLC + gap | menangani opening jump |

### Autokorelasi

Dua pertanyaan berbeda:

- **Return** punya autokorelasi? Kalau ya, ada sinyal linear yang bisa ditangkap ARIMA.
- **Squared return** punya autokorelasi? Kalau ya, ada volatility clustering → GARCH relevan.

Ljung-Box menguji gabungan beberapa lag sekaligus. H0: tidak ada autokorelasi sampai lag ke-k.

## 2. Harga Tertinggi Juli 2026 (`Analisis-Harga-Tertinggi-XAUUSD.ipynb`)

Menjawab: **"Kapan harga emas (XAU/USD) mencapai titik tertinggi di bulan Juli 2026?"**

- Fallback multi-sumber data otomatis: `XAUUSD=X` → `GC=F` → `GOLD`
- Validasi minimal 5 hari trading sebelum sumber dipakai
- Output: harga tertinggi + tanggal + nama hari, harga terendah, range bulanan, close akhir
- Output terformat siap laporan/jurnal trading

## 3. Diagram Gelombang Elliott (`elliott_wave_xauusd.ipynb`)

Menggambar struktur harga 1 tahun terakhir sebagai zigzag pivot dan menandai lima kaki terakhir sebagai **Wave 1-2-3-4-5** (bullish) atau **A-B-C-D-E** (bearish) hanya jika aturan Elliott yang diuji terpenuhi. Jika gagal, pivot ditampilkan tanpa label dan alasan dicetak.

- Sumber data: `GC=F` (default), fallback `XAUUSD=X`
- Parameter: `PIVOT_PCT = 2.0`, `MIN_BARS = 3`
- Kaki terakhir yang belum terkonfirmasi digambar garis putus-putus

### Cara membaca

- **Titik merah** = pivot hasil deteksi otomatis, bukan judgement analis.
- **Label 1-2-3-4-5 / A-B-C-D-E** hanya muncul bila aturan yang diuji lolos.
- **Garis abu-abu putus-putus** = kaki terakhir belum terkonfirmasi; harga masih bisa revisit ekstrem sebelumnya.

## Quick Start

### Prasyarat

- Python 3.9+
- Jupyter Notebook / VS Code / Google Colab
- Koneksi internet aktif (data diambil dari Yahoo Finance)

### Dependencies

```bash
pip install numpy pandas matplotlib scipy statsmodels yfinance jupyter
```

### Eksekusi

```bash
jupyter notebook 01-eda-xauusd.ipynb
jupyter notebook Analisis-Harga-Tertinggi-XAUUSD.ipynb
jupyter notebook elliott_wave_xauusd.ipynb
```

## Struktur Folder

```
Analisis-Forex-2026/
├── 01-eda-xauusd.ipynb
├── Analisis-Harga-Tertinggi-XAUUSD.ipynb
├── elliott_wave_xauusd.ipynb
├── readme.md
└── .gitignore
```

## Catatan

- Data diambil live dari Yahoo Finance; hasil bisa berubah bila dijalankan ulang di tanggal berbeda.
- `GC=F` adalah gold futures, proxy XAU/USD yang tersedia di Yahoo Finance.
- Analisis bersifat retrospektif/edukasi, bukan rekomendasi trading.
