# Analisis Forex XAU/USD - 2026

> Kumpulan notebook analisis XAU/USD: EDA statistik, pencarian harga tertinggi Juli 2026, dan struktur gelombang Elliott.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance-orange.svg)](https://finance.yahoo.com/)

## Notebook

| File | Isi |
|---|---|
| `01-eda-xauusd.ipynb` | Tier 1 EDA & statistik dasar: statistik deskriptif, return & distribusi, estimator volatilitas, autokorelasi, stasioneritas, efek ARCH, seasonality |
| `02-eda-nonparam-xauusd.ipynb` | Skema B non-parametrik & robust: bootstrap IID vs block, tail risk (VaR/CVaR + POT-GPD), permutation test, Hurst, rolling ADF, CUSUM break |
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

## 2. EDA Non-parametrik & Robust (`02-eda-nonparam-xauusd.ipynb`)

Skema B: pertanyaan **sama** dengan Skema A, asumsi **beda**. Skema A memakai asumsi parametrik (normal, estimator momen, p-value asimtotik); Skema B membuang asumsi itu dan memakai **resampling**.

Cakupan:

1. Bootstrap IID + block bootstrap → CI 95% untuk mean/std/skew/kurtosis
2. Stabilitas statistik sepanjang waktu (rolling)
3. Tail risk: VaR/CVaR empiris + POT-GPD
4. Bootstrap CI per estimator volatilitas
5. Permutation test autokorelasi (Ljung-Box)
6. Hurst exponent (R/S + DFA) — long memory
7. Permutation test seasonality
8. Rolling ADF + CUSUM break test
9. Tabel perbandingan Skema A vs Skema B

Konfigurasi: `SYMBOL = "GC=F"`, `PERIOD = "5y"`, `N_BOOT = 2000`, `BLOCK_SIZE = 20`, `N_PERM = 2000`, `RNG = 42`.

**Bootstrap IID** merusak struktur autokorelasi; **block bootstrap (circular)** menjaga autokorelasi lokal. Kalau CI block jauh lebih lebar dari CI IID, presisi IID terlalu optimistis.

## 3. Harga Tertinggi Juli 2026 (`Analisis-Harga-Tertinggi-XAUUSD.ipynb`)

Menjawab: **"Kapan harga emas (XAU/USD) mencapai titik tertinggi di bulan Juli 2026?"**

- Fallback multi-sumber data otomatis: `XAUUSD=X` → `GC=F` → `GOLD`
- Validasi minimal 5 hari trading sebelum sumber dipakai
- Output: harga tertinggi + tanggal + nama hari, harga terendah, range bulanan, close akhir
- Output terformat siap laporan/jurnal trading

## 4. Diagram Gelombang Elliott (`elliott_wave_xauusd.ipynb`)

Menggambar struktur harga 1 tahun terakhir sebagai zigzag pivot dan menandai lima kaki terakhir sebagai **Wave 1-2-3-4-5** (bullish) atau **A-B-C-D-E** (bearish) hanya jika aturan Elliott yang diuji terpenuhi. Jika gagal, pivot ditampilkan tanpa label dan alasan dicetak.

- Sumber data: `GC=F` (default), fallback `XAUUSD=X`
- Parameter: `PIVOT_PCT = 2.0`, `MIN_BARS = 3`
- Kaki terakhir yang belum terkonfirmasi digambar garis putus-putus

### Cara membaca

- **Titik merah** = pivot hasil deteksi otomatis, bukan judgement analis.
- **Label 1-2-3-4-5 / A-B-C-D-E** hanya muncul bila aturan yang diuji lolos.
- **Garis abu-abu putus-putus** = kaki terakhir belum terkonfirmasi; harga masih bisa revisit ekstrem sebelumnya.

## 5. Hasil Eksekusi Aktual

Angka di bawah adalah output nyata dari eksekusi notebook (bukan placeholder). Data diambil live dari Yahoo Finance, jadi nilai bisa bergeser bila dijalankan ulang di tanggal berbeda.

### 5.1 Puncak Harga Juli 2026 (`Analisis-Harga-Tertinggi-XAUUSD.ipynb`)

| Item | Nilai |
|---|---|
| Sumber data terpakai | `GC=F` (fallback: `XAUUSD=X` gagal — 404 / delisted) |
| Periode | `2026-07-01` s/d `2026-07-31` |
| Hari trading | 22 hari |
| **Harga tertinggi** | **$4,215.50** |
| **Tanggal puncak** | **2026-07-06 (Senin)** |
| Harga terendah | $3,963.00 (2026-07-17) |
| Range bulanan | $252.50 |
| Close akhir Juli | $4,107.00 |

Catatan: puncak terjadi di **awal bulan** (hari trading ke-4), lalu harga turun ke palung 2026-07-17 dan hanya pulih sebagian ke $4,107 di akhir bulan. Range $252.50 setara ~6.4% dari harga terendah.

### 5.2 Metrik Drawdown (`02-eda-nonparam-xauusd.ipynb`, sampel 5 tahun)

Dihitung dari seri `Close` `GC=F`, periode `2021-12-17` s/d `2026-12-16` (1257 bar).

| Metrik | Nilai |
|---|---|
| Max drawdown | **-33.90%** |
| Puncak | 2026-01-29 @ $5,318.40 |
| Palung | 2026-11-20 @ $3,515.40 |
| Recovery | belum pulih per 2026-12-16 |
| Durasi puncak → palung | 206 bar |
| Std return harian | 1.5625% |
| Std return tahunan (×√252) | 24.80% |
| Return harian terburuk | -11.41% (2026-01-30) |
| Return harian terbaik | +5.89% (2026-02-03) |

Drawdown -33.90% adalah penurunan terbesar dalam sampel 5 tahun, dan belum kembali ke puncak Januari 2026 sampai akhir periode data.

### 5.3 Uji Stabilitas & Long Memory (`02-eda-nonparam-xauusd.ipynb`)

| Uji | Hasil | Interpretasi |
|---|---|---|
| Hurst R/S (return) | 0.5618 | sedikit persistent |
| Hurst DFA (return) | 0.4808 | mendekati random walk |
| Hurst R/S (\|return\|) | 0.7094 | persistensi volatilitas kuat |
| Hurst DFA (\|return\|) | 0.7313 | persistensi volatilitas kuat |
| Rolling ADF | 100.00% window stasioner (p min/max: 0.0000 / 0.0164) | return stasioner di seluruh window |
| CUSUM break test | 187 dari 1256 titik di luar band 95% (14.89%) | ada structural break |
| Break pertama terdeteksi | **2025-10-15** | titik perubahan rezim |

**Implikasi:** Hurst `|return|` > 0.5 (0.73) memperkuat justifikasi GARCH — volatilitas memang mengelompok. CUSUM 14.89% di luar band berarti model tanpa structural break berisiko bias; break pertama 2025-10-15 bisa dipakai sebagai titik pemisahan rezim.

### 5.4 Tail Risk & Seasonality (`02-eda-nonparam-xauusd.ipynb`)

| Metrik | Nilai |
|---|---|
| Threshold POT (q95%) | 1.9460% |
| Exceedances | 63 dari 1256 |
| GPD ξ (shape) | 0.1442 (>0 → fat tail) |
| GPD σ (scale) | 0.008976 |
| VaR 95% / CVaR 95% (empiris) | 1.946% / 3.002% |
| VaR 99% / CVaR 99% (empiris) | 3.478% / 4.781% |
| VaR 99% / CVaR 99% (GPD) | 3.576% / 4.899% |
| VaR 99.5% / CVaR 99.5% (GPD) | 4.401% / 5.864% |
| Ljung-Box return | p asimtotik 0.3162 / permutation 0.2860 → tidak ada autokorelasi |
| Seasonality day-of-week | p asimtotik 0.6866 / permutation 0.6995 → tidak signifikan |
| Seasonality month | p asimtotik 0.6656 / permutation 0.6830 → tidak signifikan |

GPD ξ > 0 → gunakan GARCH dengan inovasi Student-t, bukan Gaussian. Tidak ada seasonality harian/bulanan yang signifikan, jadi fitur kalender tidak perlu masuk model.

### 5.5 Status Aturan Elliott Wave (`elliott_wave_xauusd.ipynb`)

Periode: 252 bar, `2025-12-16` s/d `2026-12-16`. Parameter `PIVOT_PCT = 2.0`, `MIN_BARS = 3`.

| Aturan | Status |
|---|---|
| Struktur lima kaki dimulai/berakhir di ekstrem sama | **FAIL** |
| Wave 2 tidak menembus titik awal Wave 1 | tidak dievaluasi (gagal di tahap struktur) |
| Wave 3 bukan kaki terpendek | tidak dievaluasi |
| Wave 4 tidak overlap area Wave 1 | tidak dievaluasi |

**Hasil:** `Lima kaki terakhir: tidak terklasifikasi`. Alasan: *"struktur lima kaki tidak dimulai/berakhir di ekstrem yang sama"*. Chart tetap digambar dengan pivot merah tanpa label 1-2-3-4-5 / A-B-C-D-E.

Lima pivot terakhir yang terkonfirmasi:

| Bar | Tipe | Harga | Tanggal |
|---|---|---|---|
| 199 | high | 4,259.00 | 2026-10-02 |
| 202 | low | 4,091.20 | 2026-10-07 |
| 205 | high | 4,242.30 | 2026-10-12 |
| 219 | low | 3,879.30 | 2026-10-30 |
| 222 | high | 4,081.20 | 2026-11-04 |
| 237 | low | 3,425.20 | 2026-11-25 |
| 246 | high | 3,881.20 | 2026-12-09 |
| 249 | low (unconfirmed) | 3,675.80 | 2026-12-14 |

Kaki terakhir (bar 249) masih **unconfirmed** — digambar garis putus-putus, harga masih bisa revisit ekstrem sebelumnya.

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
jupyter notebook 02-eda-nonparam-xauusd.ipynb
jupyter notebook Analisis-Harga-Tertinggi-XAUUSD.ipynb
jupyter notebook elliott_wave_xauusd.ipynb
```

## Struktur Folder

```
Analisis-Forex-2026/
├── 01-eda-xauusd.ipynb
├── 02-eda-nonparam-xauusd.ipynb
├── Analisis-Harga-Tertinggi-XAUUSD.ipynb
├── elliott_wave_xauusd.ipynb
├── readme.md
└── .gitignore
```

## Catatan

- Data diambil live dari Yahoo Finance; hasil bisa berubah bila dijalankan ulang di tanggal berbeda.
- `GC=F` adalah gold futures, proxy XAU/USD yang tersedia di Yahoo Finance.
- Analisis bersifat retrospektif/edukasi, bukan rekomendasi trading.
