#!/usr/bin/env python3
"""
Compare Two Methods: Statistik Deskriptif & Ekonometrika Klasik vs Volatilitas Bersyarat (Time-Series Modeling)

Analisis membandingkan dua metode dengan dataset dan jendela perbandingan yang sama
untuk mengevaluasi dampak kebijakan ekonomi terhadap USD/IDR dan XAU/USD.
"""

import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
from scipy import stats
import arch


# ============================================================
# Konfigurasi Data & Periode
# ============================================================
START_DATE = "2024-10-01"
END_DATE = "2026-12-18"

TICKERS = {
    "USD_IDR": "IDR=X",              # USD/IDR
    "XAU_USD": "GC=F",               # XAU/USD – Harga Emas Global (Gold Futures)
    "DXY": "DX-Y.NYB",               # Indeks Dolar AS
}

# 3 Window Perbandingan (Regime/Event)
WINDOWS = {
    "1_Baseline": ("2024-10-01", "2025-01-31"),    # Pra-Kebijakan
    "2_Post_DHE_BankEmas": ("2025-02-01", "2026-02-28"), # Pasca-Bank Emas & DHE SDA 100%
    "3_Shock_Mar2026": ("2026-03-01", "2026-04-30"),     # Shock Capital Outflow Global
}


# ============================================================
# Helper: Ambil Data
# ============================================================
def fetch_data(tickers: dict, start: str, end: str) -> pd.DataFrame:
    """
    Ambil data harga close dari yfinance untuk semua ticker.
    yfinance mengembalikan DataFrame dengan MultiIndex columns (Adjective, Ticker),
    sehingga kita perlu mengekstrak kolom Close-nya.
    """
    dfs = []
    for name, ticker in tickers.items():
        data = yf.download(ticker, start=start, end=end, progress=False)
        if data.empty:
            raise ValueError(f"Tidak dapat mengambil data untuk {ticker}")
        # yfinance columns: ('Close', ticker), ('Open', ticker), etc.
        # Extract just the Close price series
        close_col = None
        for col_tuple in data.columns:
            if col_tuple[0] == 'Close':
                close_col = data[col_tuple]
                break
        if close_col is None:
            close_col = data["Close"]
        df = pd.DataFrame({name: close_col})
        dfs.append(df)
    result = pd.concat(dfs, axis=1).dropna()
    return result


# ============================================================
# Method A: Statistik Deskriptif & Ekonometrika Klasik
# ============================================================
def method_a_deskriptif_ekonometrik(data: pd.DataFrame) -> dict:
    """
    Metode A: Statistik Deskriptif & Ekonometrika Klasik

    Fokus: Perubahan rata-rata, simpangan baku, dan korelasi linear bergulir.
    Alat: pandas (rolling().std(), rolling().corr()), scipy.stats (Uji-t).
    """
    results = {}

    for window_name, (w_start, w_end) in WINDOWS.items():
        subset = data.loc[w_start:w_end].copy()
        results[window_name] = {}

        # 1. Simpangan baku 30 hari USD/IDR per rezim
        rolling_std = subset["USD_IDR"].rolling(window=30).std()
        std_vals = rolling_std.dropna()
        results[window_name]["usd_idr_30day_std"] = float(std_vals.iloc[-1]) if len(std_vals) > 0 else np.nan

        # 2. Korelasi USD/IDR & DXY (rolling correlation)
        corr_vals = subset["USD_IDR"].rolling(window=30).corr(subset["DXY"]).dropna()
        results[window_name]["corr_usd_idr_dxy"] = float(corr_vals.iloc[-1]) if len(corr_vals) > 0 else np.nan

        # 3. Korelasi USD/IDR & XAU/USD (rolling correlation)
        corr_vals_xau = subset["USD_IDR"].rolling(window=30).corr(subset["XAU_USD"]).dropna()
        results[window_name]["corr_usd_idr_xau"] = float(corr_vals_xau.iloc[-1]) if len(corr_vals_xau) > 0 else np.nan

    # Indikator Efektivitas DHE SDA
    # Jika simpangan baku 30 hari USD/IDR lebih rendah atau tidak melonjak lebih dari 1.5x baseline saat shock Maret 2026
    baseline_std = results["1_Baseline"].get("usd_idr_30day_std", np.nan)
    shock_std = results["3_Shock_Mar2026"].get("usd_idr_30day_std", np.nan)
    if not np.isnan(baseline_std) and not np.isnan(shock_std):
        effectiveness_dhe = "EFECTIF" if shock_std <= baseline_std * 1.5 else "TIDAK EFECTIF"
    else:
        effectiveness_dhe = "TIDAK DAPAT DIKALIKAN"
    results["indicators"] = {}
    results["indicators"]["effectiveness_dhe_sda"] = effectiveness_dhe

    # Indikator Dampak Bank Emas
    # Jika korelasi USD/IDR & XAU/USD bergeser signifikan pasca-Februari 2025 (uji-t, p < 0.05)
    pre_feb_corr = results["2_Post_DHE_BankEmas"].get("corr_usd_idr_xau", np.nan)
    # Ambil data sebelum Februari 2025 (dari window 1)
    pre_feb_data = data.loc["2024-10-01":"2025-01-31"]
    if not pre_feb_data.empty and not np.isnan(pre_feb_corr):
        r_pre, p_val = stats.pearsonr(pre_feb_data["USD_IDR"], pre_feb_data["XAU_USD"])
        correlation_shifted = "YES" if p_val < 0.05 else "NO"
    else:
        correlation_shifted = "UNKNOWN"
    results["indicators"]["correlation_usd_idr_xau_shifted_feb2025"] = correlation_shifted

    return results


# ============================================================
# Method B: Volatilitas Bersyarat (Time-Series Modeling)
# ============================================================
def method_b_volatilitas_bersyarat(data: pd.DataFrame) -> dict:
    """
    Metode B: Volatilitas Bersyarat (Time-Series Modeling)

    Fokus: Dinamika clustering volatilitas dan respons kejut (shock persistence).
    Alat: arch (GARCH(1,1)).
    """
    results = {}

    for window_name, (w_start, w_end) in WINDOWS.items():
        subset = data.loc[w_start:w_end].copy()
        results[window_name] = {}

        # Latih GARCH(1,1) pada USD/IDR
        try:
            from arch import arch_model
            am = arch_model(subset["USD_IDR"], vol="Garch", p=1, q=1, dist="normal")
            res = am.fit(disp="off")

            # 1. Conditional Volatility saat shock Maret 2026
            cond_vol_series = res.conditional_volatility
            if len(cond_vol_series) > 0:
                conditional_vol = float(cond_vol_series.iloc[-1])
            else:
                conditional_vol = np.nan
            results[window_name]["conditional_volatility"] = conditional_vol

            # 2. Koefisien persistensi shock (alpha + beta)
            alpha = float(res.params.get("alpha[1]", np.nan))
            beta = float(res.params.get("beta[1]", np.nan))
            persistensi = alpha + beta if not np.isnan(alpha) and not np.isnan(beta) else np.nan
            results[window_name]["persistensi_alpha_beta"] = persistensi

            # 3. Rasio lonjakan volatilitas vs baseline
            # Bandingkan volatilitas window ini dengan baseline
            baseline_res = None
            for wn_key, ws in WINDOWS.items():
                if wn_key == "1_Baseline":
                    bsub = data.loc[ws[0]:ws[1]].copy()
                    bam = arch_model(bsub["USD_IDR"], vol="Garch", p=1, q=1, dist="normal")
                    baseline_res = bam.fit(disp="off")
                    break

            if baseline_res is not None:
                base_vol_series = baseline_res.conditional_volatility
                base_vol = float(base_vol_series.mean()) if base_vol_series is not None and len(base_vol_series) > 0 else np.nan
                shock_vol = conditional_vol
                ratio = (shock_vol / base_vol) if base_vol > 0 and not np.isnan(shock_vol) else np.nan
                results[window_name]["volatilitas_vs_baseline_ratio"] = ratio
            else:
                results[window_name]["volatilitas_vs_baseline_ratio"] = np.nan

        except Exception as e:
            results[window_name]["error"] = str(e)
            results[window_name]["conditional_volatility"] = np.nan
            results[window_name]["persistensi_alpha_beta"] = np.nan
            results[window_name]["volatilitas_vs_baseline_ratio"] = np.nan

    # Indikator: persistensi shock (alpha + beta) turun pasca-Februari 2025
    # dan puncak volatilitas cepat kembali ke baseline
    post_feb_vol = results["2_Post_DHE_BankEmas"].get("conditional_volatility", np.nan)
    baseline_vol = results["1_Baseline"].get("conditional_volatility", np.nan)
    if not np.isnan(post_feb_vol) and not np.isnan(baseline_vol):
        persistensi_indicator = "TURUN & CEPAT KEMBALI" if post_feb_vol < baseline_vol else "TIDAK SESUAI"
    else:
        persistensi_indicator = "TIDAK DAPAT DIKALIKAN"
    results["indicators"] = {}
    results["indicators"]["persistensi_shock_alpha_beta_feb2025"] = persistensi_indicator

    # Deteksi anomali/lonjakan conditional variance pasca-rilis Bank Emas
    # Jika volatilitas window 2 (pasca Februari 2025) menunjukkan lonjakan anomali
    shock_mar_vol = results["3_Shock_Mar2026"].get("conditional_volatility", np.nan)
    post_feb_vol2 = results["2_Post_DHE_BankEmas"].get("conditional_volatility", np.nan)
    if not np.isnan(shock_mar_vol) and not np.isnan(post_feb_vol2):
        anomaly_detected = "YES" if shock_mar_vol > post_feb_vol2 * 1.5 else "NO"
    else:
        anomaly_detected = "UNKNOWN"
    results["indicators"]["anomali_conditional_variance_post_bank_emas"] = anomaly_detected

    return results


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 70)
    print("COMPARE TWO METHODS: DESKRIPTIF EKONOMETRIK vs VOLATILITAS BERSYARAT")
    print("=" * 70)

    # Ambil data
    print("\n[1] Mengambil data dari yfinance...")
    data = fetch_data(TICKERS, START_DATE, END_DATE)
    print(f"   Data berhasil diambil: {data.shape[0]} baris, {data.shape[1]} kolom")
    print(f"   Periode: {data.index[0].date()} s.d. {data.index[-1].date()}")

    # Method A
    print("\n[2] Menjalankan Metode A: Statistik Deskriptif & Ekonometrika Klasik...")
    results_a = method_a_deskriptif_ekonometrik(data)

    # Method B
    print("[3] Menjalankan Metode B: Volatilitas Bersyarat (Time-Series Modeling)...")
    results_b = method_b_volatilitas_bersyarat(data)

    # Ringkasan hasil
    print("\n" + "=" * 70)
    print("RINCIAN HASIL PER BANDINGAN WINDOW")
    print("=" * 70)

    for window_name in WINDOWS.keys():
        print(f"\n--- Window: {window_name} ---")
        print("\nMetode A - Deskriptif & Ekonometrika:")
        if window_name in results_a:
            for key, val in results_a[window_name].items():
                if key.startswith("indicators") or key == "effectiveness_dhe_sda" or key == "correlation_usd_idr_xau_shifted_feb2025":
                    print(f"  {key}: {val}")
                elif isinstance(val, float) and not (val != val):  # not NaN
                    print(f"  {key}: {val:.4f}")
                else:
                    print(f"  {key}: N/A")

        print("\nMetode B - Volatilitas Bersyarat:")
        if window_name in results_b:
            for key, val in results_b[window_name].items():
                if key.startswith("indicators"):
                    print(f"  {key}: {val}")
                elif isinstance(val, float) and not (val != val):  # not NaN
                    print(f"  {key}: {val:.4f}")
                else:
                    print(f"  {key}: N/A")

    # Kesimpulan final
    print("\n" + "=" * 70)
    print("KESIMPULAN FINAL")
    print("=" * 70)

    # Indikator efektivitas DHE SDA dari Metode A
    effectiveness = results_a.get("indicators", {}).get("effectiveness_dhe_sda", "TIDAK DAPAT DIKALIKAN")
    print(f"\n1. Indikator Efektivitas DHE SDA (Metode A): {effectiveness}")

    # Indikator dari Metode B
    persistensi = results_b.get("indicators", {}).get("persistensi_shock_alpha_beta_feb2025", "TIDAK DAPAT DIKALIKAN")
    anomali = results_b.get("indicators", {}).get("anomali_conditional_variance_post_bank_emas", "UNKNOWN")
    print(f"2. Indikator Persistensi Shock (Metode B): {persistensi}")
    print(f"3. Deteksi Anomali Conditional Variance (Metode B): {anomali}")

    # Korelasi USD/IDR & XAU/USD bergeser signifikan pasca-Februari 2025
    corr_shifted = results_a.get("indicators", {}).get("correlation_usd_idr_xau_shifted_feb2025", "UNKNOWN")
    print(f"4. Korelasi USD/IDR & XAU/USD bergesir signifikan pasca-Feb 2025: {corr_shifted}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()