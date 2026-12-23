"""Hitung metrik drawdown dari dataset yang sama (market_data_2024_2026.csv).

Output dipakai untuk dokumentasi README (bagian hasil eksekusi aktual).
Jalankan: python _build/drawdown_metrics.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "market_data_2024_2026.csv"

WINDOWS = {
    "1_Baseline": ("2024-10-01", "2025-01-31"),
    "2_Post_DHE_BankEmas": ("2025-02-01", "2026-02-28"),
    "3_Shock_Mar2026": ("2026-03-01", "2026-04-30"),
}


def drawdown_stats(s: pd.Series) -> dict:
    peak = s.cummax()
    dd = s / peak - 1.0
    trough_date = dd.idxmin()
    peak_date = s.loc[:trough_date].idxmax()
    peak_val = float(s.loc[peak_date])
    trough_val = float(s.loc[trough_date])
    after = s.loc[trough_date:]
    recovered = after[after >= peak_val]
    recovery_date = recovered.index[0] if len(recovered) else None
    return {
        "max_dd_pct": float(dd.min() * 100),
        "peak_date": peak_date,
        "peak_val": peak_val,
        "trough_date": trough_date,
        "trough_val": trough_val,
        "recovery_date": recovery_date,
        "bars_peak_to_trough": int(len(s.loc[peak_date:trough_date])),
        "bars_trough_to_recovery": int(len(s.loc[trough_date:recovery_date])) if recovery_date is not None else None,
    }


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["Date"], index_col="Date")
    print(f"Dataset: {len(df)} baris | {df.index[0]:%Y-%m-%d} s/d {df.index[-1]:%Y-%m-%d}\n")

    for col in ["XAU_USD", "USD_IDR"]:
        s = df[col].dropna()
        st = drawdown_stats(s)
        print(f"=== {col} ===")
        print(f"Max drawdown        : {st['max_dd_pct']:.2f}%")
        print(f"Peak                : {st['peak_date']:%Y-%m-%d} @ {st['peak_val']:,.2f}")
        print(f"Trough              : {st['trough_date']:%Y-%m-%d} @ {st['trough_val']:,.2f}")
        rec = st["recovery_date"]
        print(f"Recovery            : {rec:%Y-%m-%d}" if rec is not None else "Recovery            : belum pulih")
        print(f"Durasi peak->trough : {st['bars_peak_to_trough']} bar")
        print(f"Durasi trough->rec  : {st['bars_trough_to_recovery'] if st['bars_trough_to_recovery'] is not None else '-'} bar")
        print("Max drawdown per window:")
        for name, (a, b) in WINDOWS.items():
            w = s.loc[a:b]
            if len(w):
                wdd = float((w / w.cummax() - 1.0).min() * 100)
                print(f"  {name:22s}: {wdd:.2f}%")
        print()

    # Return harian untuk konteks volatilitas
    ret = np.log(df["XAU_USD"]).diff().dropna()
    print("=== XAU_USD log return ===")
    print(f"Std harian          : {ret.std() * 100:.4f}%")
    print(f"Std tahunan (x252^0.5): {ret.std() * np.sqrt(252) * 100:.2f}%")
    print(f"Return terburuk     : {ret.min() * 100:.2f}% ({ret.idxmin():%Y-%m-%d})")
    print(f"Return terbaik      : {ret.max() * 100:.2f}% ({ret.idxmax():%Y-%m-%d})")


if __name__ == "__main__":
    main()
