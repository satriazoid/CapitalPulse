# Project Analisis By Satriazoid

Kumpulan analisis data keuangan dan machine learning dalam Python.

## Folder

| Folder | Isi |
|---|---|
| `Analisis-Forex-2026` | Post-mortem analisis harga XAU/USD Juli 2026, struktur Elliott Wave, dan sistem fallback data otomatis |
| `analisis_harga_bitcoin_2025` | Analisis harga Bitcoin 2025 dengan SVR, LSTM, dan fitur lagging |
| `analisis_IDX-Daily-Statistic` | Regresi linier dan time series statistik harian saham IDX |
| `analisis_laporan_keuangan_bri` | Analisis laporan keuangan Bank BRI dengan visualisasi grafik dan prediksi |
| `Prediksi Harga Rumah dengan Ensemble Methods` | Prediksi harga rumah dengan ensemble: Random Forest, XGBoost, LightGBM |

## Analisis Forex XAUUSD - Juli 2026

> **Post-Mortem Analysis**: Identifikasi harga tertinggi, volatilitas, dan struktur pasar XAU/USD selama periode Juli 2026 menggunakan Python.

- Statistik range bulanan (High/Low/Close)
- Sistem fallback multi-sumber data otomatis
- Validasi integritas data historis
- Output terformat untuk laporan/jurnal trading

**Tools**: Python, Jupyter Notebook, Yahoo Finance data source

## Analisis Harga Bitcoin 2025

Analisis pola dan pergerakan harga Bitcoin selama 2025.

- Tren jangka pendek dan menengah
- Perbandingan antar kuartal
- Identifikasi area support/resistance
- Eksperimen prediksi numerik dengan LSTM dan SVR

**Tools**: Pandas, NumPy, TensorFlow, Scikit-learn, Matplotlib, yfinance

## Analisis Keuangan Bank BRI

Analisis performa keuangan Bank Rakyat Indonesia dengan tujuan:

- Analisis tren keuangan dan pergerakan harga
- Identifikasi pola historis jangka pendek dan panjang
- Visualisasi grafik berbasis data statistik

**Metode**: statistik deskriptif, time series, visualisasi harga

**Output**: laporan performa lengkap dengan visualisasi

## Sistem Seleksi Beasiswa (Fuzzy Mamdani)

Penilaian kelayakan beasiswa dengan Fuzzy Logic Mamdani.

**Tujuan**:

- Mengurangi bias subjektif
- Mengolah nilai dengan pendekatan abu-abu
- Menentukan keputusan berbasis derajat keyakinan

**Status output**: Gagal, Digantung (dipertimbangkan), Diterima.
**Defuzzyfikasi**: Center of Gravity (COG)

### Variabel Input

| Input | Nama Variabel | Range | Arti |
|---:|---|---:|---|
| 1 | Skala Faktor | 10-80 | Potensi dasar |
| 2 | Prestasi | 30-90 | Capaikan akademik/non-akademik |
| 3 | Konsistensi | 20-100 | Stabilitas nilai |
| 4 | Progres | 40-100 | Perkembangan performa |

Output 0-100 adalah nilai akhir defuzzyfikasi.

## Teknologi

| Kategori | Tools |
|---|---|
| Bahasa | Python |
| GUI | PyQt5 |
| Visualisasi | Matplotlib |
| Data | Pandas, NumPy |
| Machine Learning | Scikit-learn, TensorFlow, PyTorch |
| Notebook | Jupyter |

## Menjalankan

Aktifkan virtual environment di `.venv`, lalu jalankan notebook atau skrip di folder terkait. Tiap folder punya `.gitignore` sendiri.

## Author

satriazoid (satriaalfa77@gmail.com) - Financial Data Analyst & Machine Learning Enthusiast

## Disclaimer

Project ini bukan saran investasi. Hanya untuk edukasi, eksplorasi, dan riset data.