#!/usr/bin/env python3
"""Ambil dataset pasar 2024-10-01 s.d. 2026-12-18 untuk kedua metode.

Output: data/market_data_2024_2026.csv (identik untuk Metode A & Metode B).
"""

import os
import sys

import pandas as pd
import yfinance as yf

START_DATE = "2024-10-01"
END_DATE = "2026-12-18"

# nama kolom output -> daftar ticker kandidat (fallback berurutan)
TICKERS = {
    "USD_IDR": ["IDR=X"],
    "XAU_USD": ["GC=F", "XAUUSD=X"],
    "DXY": ["DX-Y.NYB"],
}

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "market_data_2024_2026.csv")


def fetch_close(ticker: str) -> pd.Series:
    """Ambil seri Close. yfinance mengembalikan MultiIndex columns -> flatten."""
    raw = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False, auto_adjust=True)
    if raw.empty:
        return pd.Series(dtype="float64", name=ticker)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw[("Close", ticker)]
    else:
        close = raw["Close"]
    close = pd.to_numeric(close, errors="coerce").dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def main() -> int:
    frames = []
    for name, candidates in TICKERS.items():
        series = None
        for ticker in candidates:
            s = fetch_close(ticker)
            if not s.empty:
                series = s.rename(name)
                print(f"[OK] {name}: {ticker} -> {len(s)} baris")
                break
            print(f"[SKIP] {name}: {ticker} kosong/delisted")
        if series is None:
            print(f"[ERROR] Tidak ada ticker valid untuk {name}")
            return 1
        frames.append(series)

    df = pd.concat(frames, axis=1).sort_index()
    df = df.dropna(how="any")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index_label="Date")

    print(f"\nDataset tersimpan: {OUT_PATH}")
    print(f"Baris: {len(df)} | Kolom: {list(df.columns)}")
    print(f"Periode: {df.index[0].date()} s.d. {df.index[-1].date()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())