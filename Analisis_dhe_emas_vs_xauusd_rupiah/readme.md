# Analisis DHE SDA 100%, Bank Emas, & Gejolak Global vs USD/IDR & XAU/USD

Sub-analisis ini merupakan perluasan dari modul `Analisis-Forex-2026` di dalam repositori **CapitalPulse**. Tujuannya adalah mengevaluasi dampak kebijakan ekonomi domestik dalam 2 tahun pemerintahan Prabowo (Oktober 2024 – Desember 2026) terhadap stabilitas nilai tukar Rupiah (`USD/IDR`) dan dinamika harga emas global (`XAU/USD`).

Analisis ini dijalankan menggunakan **2 metode berbeda** dalam notebook terpisah (`.ipynb`), namun memproses **1 dataset yang sama persis** agar perbandingan tetap objektif dan menghasilkan **Final Answer** yang terukur.

---

## Struktur Folder

```text
CapitalPulse/
└── analisis_dhe_emas_vs_xauusd_rupiah/
    ├── data/
    │   └── market_data_2024_2026.csv        # Dataset hasil fetch (identik untuk kedua metode)
    ├── 00_fetch_data.py                     # Skrip ambil data & fallback otomatis
    ├── 01_metode_a_rolling_stats.ipynb      # Metode A: Rolling Std, Rolling Corr, Uji-t + Grafik
    ├── 02_metode_b_garch_volatility.ipynb   # Metode B: GARCH(1,1) & Shock Persistence + Grafik
    └── README.md                            # Dokumentasi utama, perbandingan & Final Answer
```

---

## 1. Kesepakatan Data & Variabel Perbandingan

* **Periode Data:** `2024-10-01` s.d. `2026-12-18`
* **Aset / Ticker (`yfinance`):**
  * `IDR=X` (USD/IDR)
  * `GC=F` atau `XAUUSD=X` (XAU/USD – Harga Emas Global)
  * `DX-Y.NYB` (DXY – Indeks Dolar AS)
* **3 Window Perbandingan (Regime/Event):**
  1. **`1_Baseline` (Pra-Kebijakan):** `2024-10-01` – `2025-01-31`
  2. **`2_Post_DHE_BankEmas` (Pasca-Bank Emas & DHE SDA 100%):** `2025-02-01` – `2026-02-28`
  3. **`3_Shock_Mar2026` (Shock Capital Outflow Global):** `2026-03-01` – `2026-04-30` *(titik puncak arus keluar modal asing Maret 2026 sebesar ~US$82 miliar dari pasar negara berkembang)*

---

## 2. Perbandingan Dua Metode

| Aspek | **Metode A (`01_metode_a_rolling_stats.ipynb`)** | **Metode B (`02_metode_b_garch_volatility.ipynb`)** |
| :--- | :--- | :--- |
| **Fokus** | Perubahan rata-rata, simpangan baku, dan korelasi linear bergulir (*Rolling Correlation*). | Dinamika *clustering* volatilitas dan respons kejut (*shock persistence*). |
| **Algoritma / Tools** | `pandas` (`rolling().std()`, `rolling().corr()`), `scipy.stats` (Uji-t). | `arch` (**GARCH(1,1)**). |
| **Metrik Utama** | 1. Simpangan baku 30 hari USD/IDR per rezim<br>2. Korelasi USD/IDR & DXY<br>3. Korelasi USD/IDR & XAU/USD | 1. *Conditional Volatility* saat shock Maret 2026<br>2. Koefisien persistensi shock (alpha + beta)<br>3. Rasio lonjakan volatilitas vs baseline |
| **Indikator Efektivitas DHE SDA** | Jika simpangan baku 30 hari USD/IDR lebih rendah atau tidak melonjak lebih dari 1.5x baseline saat shock Maret 2026. | Jika persistensi shock (alpha + beta) turun pasca-Februari 2025 dan puncak volatilitas cepat kembali ke baseline. |
| **Indikator Dampak Bank Emas** | Jika korelasi USD/IDR & XAU/USD bergeser signifikan pasca-Februari 2025 (uji-t, *p* kurang dari 0.05). | Deteksi anomali/lonjakan *conditional variance* pasca-rilis Bank Emas. |

---

## 3. Cara Menjalankan

1. **Install dependensi:**
   ```bash
   pip install yfinance pandas numpy scipy arch matplotlib jupyter
   ```
2. **Ambil dataset (cukup sekali):**
   ```bash
   python 00_fetch_data.py
   ```
   Output otomatis tersimpan di `data/market_data_2024_2026.csv`.
3. **Jalankan kedua notebook secara terpisah:**
   * Buka `01_metode_a_rolling_stats.ipynb` → pilih **Run All**.
   * Buka `02_metode_b_garch_volatility.ipynb` → pilih **Run All**.

---

## 4. Matriks Hasil & Final Answer

*(Isi angka aktual setelah kedua notebook dijalankan)*

| Pertanyaan Kunci | Metode A (Rolling Stats) | Metode B (GARCH 1,1) | Final Answer |
| :--- | :--- | :--- | :--- |
| **Efektivitas DHE SDA 100% saat Shock Maret 2026** | *(bandingkan rata-rata std 30d saat shock vs baseline)* | *(bandingkan conditional vol & persistensi shock)* | **Efektif** jika keduanya meredam; **Parsial** jika hanya salah satu yang lolos |
| **Dampak Bank Emas ke Korelasi XAU/USD–IDR** | *(isi p-value uji-t pra vs pasca Feb 2025)* | *(isi anomali conditional variance pasca-rilis)* | **Signifikan** jika terjadi pergeseran pola (*p* kurang dari 0.05) |

---

## Disclaimer
Analisis ini disusun untuk keperluan edukasi, eksplorasi data kuantitatif, dan riset pasar keuangan, bukan merupakan saran investasi.
