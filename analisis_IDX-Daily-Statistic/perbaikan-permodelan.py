# -*- coding: utf-8 -*-
"""
Perbaikan permodelan Analisis IDX Daily Statistic (IHSG Jan-Feb 2026).

Perbaikan yang diterapkan:
  P1 - Bersihkan bar placeholder non-bursa (High==Low==Open==Price, Change=0%),
       yang bukan hari perdagangan nyata.
  P2 - Perbaiki leakage pada prediksi return cluster: rata-rata cluster hanya
       memakai data MASA LALU (expanding), bukan seluruh sampel.
  P3 - Tambah baseline pembanding (naive) berdampingan dengan tiap metrik,
       dan evaluasi out-of-sample (walk-forward sederhana).

Run: python perbaikan-permodelan.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Selalu baca CSV dari folder tempat skrip ini berada, bukan dari working directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset_idx_code_9.csv")


def clean_numeric(value):
    if isinstance(value, str):
        v = value.strip().replace("%", "")
        if v == "":
            return np.nan
        if "," in v and "." in v:
            v = v.replace(",", "")
        elif "," in v:
            if v.count(",") == 1 and len(v.split(",")[1]) <= 2:
                v = v.replace(",", ".")
            else:
                v = v.replace(",", "")
    try:
        return float(v)
    except Exception:
        return np.nan


def load_clean():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    for col in ["Price", "Open", "High", "Low", "Change %"]:
        df[col + "_c"] = df[col].apply(clean_numeric)
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def report_placeholders(df):
    ph = df[df["High_c"] == df["Low_c"]]
    print("Bar placeholder / non-bursa (High==Low, Change=0%):")
    print(ph[["Date", "Price_c", "Change %_c"]].to_string(index=False))
    print(f"  total {len(ph)} bar tidak ikut analisis\n")
    return df[df["High_c"] != df["Low_c"]].reset_index(drop=True)


def walk_forward_mae(y, horizon=5):
    """Walk-forward: fit tren pada data s/d t, prediksi harga t+horizon."""
    errs = []
    for t in range(10, len(y) - horizon):
        X = np.arange(t).reshape(-1, 1)
        m = LinearRegression().fit(X, y[:t])
        pred = m.predict([[t + horizon - 1]])[0]
        errs.append(abs(y[t + horizon - 1] - pred))
    return float(np.mean(errs)) if errs else np.nan


def main():
    df = load_clean()
    print(f"Data awal: {len(df)} bar, periode {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Vol. non-kosong: {df['Vol.'].notna().sum()} dari {len(df)} (kolom di-drop)\n")

    df = report_placeholders(df)
    print(f"Data bersih: {len(df)} hari perdagangan nyata\n")
    print("=" * 70)

    # ---------- REGRESI TREN (P1 + P3) ----------
    print("\n[REGRESI TREN] pada data bersih")
    y = df["Price_c"].values
    idx = np.arange(len(df)).reshape(-1, 1)
    lr = LinearRegression().fit(idx, y)
    r2 = lr.score(idx, y)
    mae_trend = float(np.abs(lr.predict(idx) - y).mean())
    mae_naive = float(np.abs(y[1:] - y[:-1]).mean())  # besok = hari ini
    mae_wf = walk_forward_mae(y)

    print(f"  slope = {lr.coef_[0]:.4f} poin/hari, intercept = {lr.intercept_:.4f}")
    print(f"  R2 in-sample = {r2:.4f}")
    print(f"  MAE tren in-sample = {mae_trend:.2f} poin")
    print(f"  MAE naive persistence (besok=hari ini) = {mae_naive:.2f} poin")
    print(f"  MAE walk-forward (tren, prediksi +5 hari) = {mae_wf:.2f} poin")
    print(f"  => tren {('LEBIH BURUK' if mae_trend > mae_naive else 'LEBIH BAIK')} dari baseline naive")

    # ---------- CLUSTERING DENGAN PREDIKSI KAUSAL (P2 + P3) ----------
    print("\n[CLUSTERING] pada data bersih (fitur: Return, Range)")
    df["Range"] = (df["High_c"] - df["Low_c"]) / df["Price_c"] * 100
    df["Return"] = df["Change %_c"]
    X = StandardScaler().fit_transform(df[["Return", "Range"]].values)
    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X)
    df["Cluster"] = km.labels_

    for c in sorted(df["Cluster"].unique()):
        sub = df[df["Cluster"] == c]
        print(f"  Cluster {c}: {len(sub)} hari, return {sub['Return'].mean():+.3f}%, range {sub['Range'].mean():.3f}%")

    # prediksi return t+1
    nxt = df["Return"].shift(-1)
    m = nxt.notna()

    # 2a. versi notebook LAMA (ada lookahead / leakage)
    pred_leak = df.groupby("Cluster")["Return"].transform("mean")
    mae_leak = float((nxt[m] - pred_leak[m]).abs().mean())

    # 2b. versi kausal (expanding, hanya data masa lalu + cluster hari ini)
    pred_causal = []
    for i in range(len(df)):
        cl = df["Cluster"].iloc[i]
        past = df["Return"].iloc[:i]
        pastcl = df["Cluster"].iloc[:i]
        sel = pastcl == cl
        pred_causal.append(float(past[sel].mean()) if sel.sum() >= 2 else np.nan)
    df["pred_causal"] = pred_causal
    m2 = m & df["pred_causal"].notna() & df["pred_causal"].notna()
    mae_causal = float((nxt[m2] - df["pred_causal"][m2]).abs().mean())

    # baseline
    mae_zero = float((nxt[m] - 0).abs().mean())
    pred_last = df["Return"].shift(1)
    m3 = m & pred_last.notna()
    mae_last = float((nxt[m3] - pred_last[m3]).abs().mean())
    pred_mean = df["Return"].expanding().mean().shift(1)
    m4 = m & pred_mean.notna()
    mae_mean = float((nxt[m4] - pred_mean[m4]).abs().mean())

    print(f"\n  MAE prediksi return t+1:")
    print(f"    cluster mean (versi notebook, lookahead) = {mae_leak:.4f}%")
    print(f"    cluster mean KAUSAL (expanding)          = {mae_causal:.4f}%")
    print(f"    baseline 0% (selalu flat)                = {mae_zero:.4f}%")
    print(f"    baseline persistence (ret t)             = {mae_last:.4f}%")
    print(f"    baseline rata-rata historis              = {mae_mean:.4f}%")

    # akurasi arah
    da_leak = 100 * float((np.sign(pred_leak[m]) == np.sign(nxt[m])).mean())
    da_last = 100 * float((np.sign(pred_last[m3]) == np.sign(nxt[m3])).mean())
    da_zero = 100 * float((np.sign(nxt[m]) >= 0).mean())  # selalu prediksi naik
    print(f"\n  Akurasi arah sign:")
    print(f"    cluster (lookahead) = {da_leak:.1f}%")
    print(f"    baseline persistence = {da_last:.1f}%")
    print(f"    baseline selalu-naik = {da_zero:.1f}%")

    # ---------- RINGKASAN UNTUK README ----------
    print("\n" + "=" * 70)
    print("RINGKASAN ANGKA UNTUK README")
    print(f"data_bersih = {len(df)}")
    print(f"regresi_r2 = {r2:.4f}, mae_trend = {mae_trend:.2f}, mae_naive = {mae_naive:.2f}, mae_wf = {mae_wf:.2f}")
    print(f"mae_leak = {mae_leak:.4f}, mae_causal = {mae_causal:.4f}")
    print(f"mae_zero = {mae_zero:.4f}, mae_last = {mae_last:.4f}, mae_mean = {mae_mean:.4f}")
    print(f"da_leak = {da_leak:.1f}, da_last = {da_last:.1f}, da_zero = {da_zero:.1f}")


if __name__ == "__main__":
    main()
