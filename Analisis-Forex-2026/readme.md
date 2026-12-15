# Analisis Forex XAUUSD - Juli 2026

> **Post-Mortem Analysis**: Identifikasi harga tertinggi, volatilitas, dan struktur pasar XAU/USD selama periode Juli 2026 menggunakan Python.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance-orange.svg)](https://finance.yahoo.com/)

## Deskripsi Proyek

Proyek ini merupakan alat analisis retrospektif untuk menjawab pertanyaan kunci: **"Kapan harga emas (XAU/USD) mencapai titik tertinggi di bulan Juli 2026?"**

Selain menjawab pertanyaan utama, notebook ini juga menyediakan:
- Statistik range bulanan (High/Low/Close)
- Sistem fallback multi-sumber data otomatis
- Validasi integritas data historis
- Output terformat yang siap untuk laporan/jurnal trading

## Quick Start

### Prasyarat
- Python 3.9+
- Jupyter Notebook / Google Colab
- Koneksi internet aktif

### Instalasi & Eksekusi
```bash
# 1. Clone repository
git clone https://github.com/username/analisis-forex-2026.git
cd analisis-forex-2026

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan notebook
jupyter notebook xauusd_july2026_analysis.ipynb
```

### Diagram Gelombang
`elliott_wave_xauusd.ipynb` menggambar struktur harga 1 tahun terakhir sebagai zigzag pivot dan menandai lima kaki terakhir sebagai Wave 1-2-3-4-5 (atau A-B-C-D-E untuk impuls turun) hanya jika aturan Elliott yang diuji terpenuhi. Kaki terakhir yang belum terkonfirmasi digambar garis putus-putus.
