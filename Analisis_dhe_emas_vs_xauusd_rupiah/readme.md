# Analisis DHE SDA 100%, Bank Emas, & Gejolak Global vs USD/IDR & XAU/USD

> Dua metode pada satu dataset yang sama: rolling stats (std & korelasi bergulir, uji-t) dan GARCH(1,1) (clustering volatilitas, persistensi shock), untuk menguji efektivitas kebijakan DHE SDA 100% dan dampak Bank Emas terhadap Rupiah dan emas global.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance-orange.svg)](https://finance.yahoo.com/)
[![Model](https://img.shields.io/badge/Model-Rolling_Stats_%2B_GARCH-green.svg)](https://bashtage.github.io/arch/)

Sub-analisis ini merupakan perluasan dari modul `Analisis-Forex-2026` di dalam repositori **CapitalPulse**. Tujuannya adalah mengevaluasi dampak kebijakan ekonomi domestik dalam 2 tahun pemerintahan Prabowo (Oktober 2024 sampai Desember 2026) terhadap stabilitas nilai tukar Rupiah (`USD/IDR`) dan dinamika harga emas global (`XAU/USD`).

Analisis ini dijalankan menggunakan **2 metode berbeda** dalam notebook terpisah (`.ipynb`), namun memproses **1 dataset yang sama persis** agar perbandingan tetap objektif dan menghasilkan **Final Answer** yang terukur.

## Notebook

| File | Isi |
|---|---|
| `00_fetch_data.py` | Ambil data `yfinance` dengan fallback otomatis, simpan ke `data/market_data_2024_2026.csv` |
| `01_metode_a_rolling_stats.ipynb` | Metode A: rolling std 30 hari, rolling correlation, uji-t perubahan return, grafik per window |
| `02_metode_b_garch_volatility.ipynb` | Metode B: GARCH(1,1) per window, conditional volatility, persistensi shock (alpha + beta), grafik |
| `compare_two_methods.py` | Versi skrip konsol dari kedua metode, tanpa notebook |
| `_build/build_notebooks.py` | Generator notebook dari template |
| `_build/drawdown_metrics.py` | Hitung max drawdown & recovery per window |

## 1. Kesepakatan Data & Variabel Perbandingan

* **Periode Data:** `2024-10-01` s.d. `2026-12-18`
* **Aset / Ticker (`yfinance`):**
  * `IDR=X` (USD/IDR)
  * `GC=F` atau `XAUUSD=X` (XAU/USD, harga emas global)
  * `DX-Y.NYB` (DXY, indeks dolar AS)
* **3 Window Perbandingan (Regime/Event):**
  1. **`1_Baseline` (Pra-Kebijakan):** `2024-10-01` s.d. `2025-01-31`
  2. **`2_Post_DHE_BankEmas` (Pasca-Bank Emas & DHE SDA 100%):** `2025-02-01` s.d. `2026-02-28`
  3. **`3_Shock_Mar2026` (Shock Capital Outflow Global):** `2026-03-01` s.d. `2026-04-30` *(titik puncak arus keluar modal asing Maret 2026 sebesar ~US$82 miliar dari pasar negara berkembang)*

## 2. Perbandingan Dua Metode

| Aspek | **Metode A (`01_metode_a_rolling_stats.ipynb`)** | **Metode B (`02_metode_b_garch_volatility.ipynb`)** |
| :--- | :--- | :--- |
| **Fokus** | Perubahan rata-rata, simpangan baku, dan korelasi linear bergulir (*Rolling Correlation*). | Dinamika *clustering* volatilitas dan respons kejut (*shock persistence*). |
| **Algoritma / Tools** | `pandas` (`rolling().std()`, `rolling().corr()`), `scipy.stats` (Uji-t). | `arch` (**GARCH(1,1)**). |
| **Metrik Utama** | 1. Simpangan baku 30 hari USD/IDR per rezim<br>2. Korelasi USD/IDR & DXY<br>3. Korelasi USD/IDR & XAU/USD | 1. *Conditional Volatility* saat shock Maret 2026<br>2. Koefisien persistensi shock (alpha + beta)<br>3. Rasio lonjakan volatilitas vs baseline |
| **Indikator Efektivitas DHE SDA** | Jika simpangan baku 30 hari USD/IDR lebih rendah atau tidak melonjak lebih dari 1.5x baseline saat shock Maret 2026. | Jika persistensi shock (alpha + beta) turun pasca-Februari 2025 dan puncak volatilitas cepat kembali ke baseline. |
| **Indikator Dampak Bank Emas** | Jika korelasi USD/IDR & XAU/USD bergeser signifikan pasca-Februari 2025 (uji-t, *p* kurang dari 0.05). | Deteksi anomali/lonjakan *conditional variance* pasca-rilis Bank Emas. |

## 3. Hasil Eksekusi Aktual

Angka di bawah adalah output nyata dari eksekusi kedua notebook pada dataset yang sama (bukan placeholder).

Dataset: `data/market_data_2024_2026.csv`, **556 baris**, `2024-10-01` s.d. `2026-12-17`.

### 3.1 Metode A: Rolling Stats (`01_metode_a_rolling_stats.ipynb`)

| Window | Baris | Std 30d USD/IDR (akhir) | Corr USD/IDR vs DXY | Corr USD/IDR vs XAU/USD |
| :--- | ---: | ---: | ---: | ---: |
| `1_Baseline` | 85 | 233.64 | 0.2877 | 0.2706 |
| `2_Post_DHE_BankEmas` | 268 | 66.63 | 0.6891 | **-0.4361** |
| `3_Shock_Mar2026` | 43 | 144.59 | -0.7282 | 0.4738 |

**Indikator efektivitas DHE SDA:** baseline std `233.64` turun ke shock std `144.59`, rasio **0.62x**, jadi **EFEKTIF** (di bawah ambang 1.5x).

**Indikator pergeseran korelasi (uji-t):**

| Uji | Hasil |
| :--- | :--- |
| Pearson pra-Feb 2025 | r = 0.0950, p = 0.3869 (tidak signifikan) |
| Pearson pasca-Feb 2025 | r = 0.6344, p = 1.397e-31 (sangat signifikan) |
| Uji-t perubahan return USD/IDR pra vs pasca | t = 0.5515, p = 0.5826, jadi **tidak** berbeda |

Catatan: korelasi *level* bergeser kuat (0.095 ke 0.634), tetapi uji-t pada *return* tidak menolak H0. Artinya pergeseran korelasi level tidak otomatis berarti perubahan hubungan dinamis.

### 3.2 Metode B: GARCH(1,1) (`02_metode_b_garch_volatility.ipynb`)

| Window | Cond. vol akhir | Cond. vol rata-rata | Cond. vol puncak | α | β | Persistensi (α+β) | Rasio puncak vs baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_Baseline` | 1.9771 | 1.0118 | 6.5836 | 0.5463 | 0.4537 | **1.0000** | 6.51x |
| `2_Post_DHE_BankEmas` | 0.4480 | 0.4956 | 1.9004 | 0.2906 | 0.2962 | **0.5868** | 1.88x |
| `3_Shock_Mar2026` | 0.2777 | 0.3305 | 0.8011 | 0.6025 | 0.3010 | **0.9036** | 0.79x |

**Indikator persistensi shock:** α+β turun dari `1.0000` (baseline) ke `0.5868` (pasca-Feb 2025), jadi **YA, turun**.

**Indikator anomali conditional variance:** rasio puncak volatilitas shock Mar 2026 vs pasca-Feb = `0.42x`, jadi **TIDAK** ada anomali (volatilitas justru lebih rendah saat shock).

### 3.3 Final Answer

| Pertanyaan Kunci | Metode A (Rolling Stats) | Metode B (GARCH 1,1) | Final Answer |
| :--- | :--- | :--- | :--- |
| **Efektivitas DHE SDA 100% saat Shock Maret 2026** | std 30d: 233.64 menjadi 144.59 (0.62x baseline), hasilnya **EFEKTIF** | persistensi 1.0000 menjadi 0.5868; rasio puncak 0.79x, hasilnya **EFEKTIF** | **EFEKTIF**: kedua metode sepakat volatilitas Rupiah meredam saat shock |
| **Dampak Bank Emas ke Korelasi XAU/USD vs IDR** | corr level 0.2706 menjadi -0.4361; Pearson pra r=0.095 (p=0.387) vs pasca r=0.634 (p=1.4e-31); uji-t return p=0.5826 | anomali cond. variance pasca-rilis: **TIDAK** (rasio 0.42x) | **PARSIAL**: korelasi *level* bergeser signifikan, tetapi uji-t *return* dan GARCH tidak mendukung perubahan struktural |

### 3.4 Metrik Drawdown (konteks tambahan)

Dihitung dari dataset yang sama via `_build/drawdown_metrics.py`.

| Aset | Max DD | Puncak | Palung | Recovery | Max DD per window (Baseline / Post-DHE / Shock) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `XAU_USD` | **-33.90%** | 2026-01-29 @ 5,318.40 | 2026-11-20 @ 3,515.40 | belum pulih | -8.24% / -12.52% / -17.61% |
| `USD_IDR` | **-7.47%** | 2025-04-09 @ 17,051.90 | 2025-06-12 @ 15,778.00 | 2026-04-10 | -7.08% / -7.47% / -1.71% |

USD/IDR hanya drawdown -1.71% saat window shock Maret 2026, konsisten dengan kesimpulan **EFEKTIF** di atas. XAU/USD justru mengalami drawdown terdalam (-17.61%) di window yang sama, menunjukkan shock global lebih menghantam emas daripada Rupiah.

## Quick Start

### Prasyarat

- Python 3.9+
- Jupyter Notebook / VS Code / Google Colab
- Koneksi internet aktif (data diambil dari Yahoo Finance)

### Dependencies

```bash
pip install yfinance pandas numpy scipy arch matplotlib jupyter
```

### Eksekusi

1. Ambil dataset (cukup sekali):

```bash
python 00_fetch_data.py
```

Output otomatis tersimpan di `data/market_data_2024_2026.csv`.

2. Jalankan kedua notebook secara terpisah, masing-masing **Run All**:

```bash
jupyter notebook 01_metode_a_rolling_stats.ipynb
jupyter notebook 02_metode_b_garch_volatility.ipynb
```

3. Hitung metrik drawdown (opsional, untuk bagian 3.4):

```bash
python _build/drawdown_metrics.py
```

4. Alternatif tanpa notebook:

```bash
python compare_two_methods.py
```

## Struktur Folder

```
Analisis_dhe_emas_vs_xauusd_rupiah/
├── data/
│   └── market_data_2024_2026.csv        # Dataset hasil fetch (identik untuk kedua metode)
├── 00_fetch_data.py                     # Skrip ambil data & fallback otomatis
├── 01_metode_a_rolling_stats.ipynb      # Metode A: Rolling Std, Rolling Corr, Uji-t + Grafik
├── 02_metode_b_garch_volatility.ipynb   # Metode B: GARCH(1,1) & Shock Persistence + Grafik
├── compare_two_methods.py               # Versi skrip (.py) dari kedua metode, output konsol
├── _build/
│   ├── build_notebooks.py               # Generator notebook dari template
│   └── drawdown_metrics.py              # Hitung max drawdown & recovery per window
└── readme.md                            # Dokumentasi utama, perbandingan & Final Answer
```

## Catatan

- Data diambil dari Yahoo Finance; hasil bisa berubah bila dijalankan ulang di tanggal berbeda.
- `GC=F` adalah gold futures, proxy XAU/USD yang tersedia di Yahoo Finance.
- Kedua metode memakai dataset yang sama persis; perbedaan hasil berasal dari asumsi metode, bukan dari data.
- Analisis bersifat edukasi, eksplorasi data kuantitatif, dan riset pasar keuangan, bukan saran investasi.
