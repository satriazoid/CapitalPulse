from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
date_index = pd.date_range('2010-01-01', '2025-12-01', freq='MS')
N = len(date_index)

def growth_series(anchors, n, trend_amp, season_amp, seed):
    yr = np.array([a[0] for a in anchors], dtype=float)
    val = np.array([a[1] for a in anchors], dtype=float)
    s = np.array([np.interp(2010 + i / 12.0, yr, val) for i in range(n)])
    trend = 1 + trend_amp * np.arange(n) / n
    m = np.array([d.month - 1 for d in date_index])
    season = 1 + season_amp * (0.35 * np.sin(2 * np.pi * (m - 2) / 12)
                               + 0.10 * np.sin(2 * np.pi * m / 12))
    noise = 1 + seed.normal(0, 0.009, n)
    return s * trend * season * noise
asset = growth_series([(2010,249.56e12),(2015,810.56e12),(2020,1484e12),(2023,1963e12),(2025,2135e12)], N, 0.02, 0.02, RNG)
deposits = growth_series([(2010,205.87e12),(2015,770e12),(2020,1226.8e12),(2023,1616e12),(2025,1720e12)], N, 0.01, 0.035, RNG)
loans = growth_series([(2010,176.73e12),(2015,630e12),(2020,1100.3e12),(2023,1410e12),(2025,1485e12)], N, 0.008, 0.025, RNG)
profit = growth_series([(2010,11.04e12),(2015,24.25e12),(2020,30.51e12),(2023,50.63e12),(2025,57.13e12)], N, 0.01, 0.06, RNG)
casa = 0.38 + 0.03 * np.sin(2 * np.pi * (np.arange(N) / 24)) + RNG.normal(0, 0.006, N)
casa = np.clip(casa, 0.28, 0.48)
savings = deposits * casa * 0.55
current = deposits * casa * 0.45
td = deposits * (1 - casa)
cash = np.abs(asset * (0.025 + 0.006 * np.sin(2 * np.pi * np.arange(N) / 12))
              + RNG.normal(0, 1.2e10, N))
nim = np.clip(4.0 + 0.15 * np.sin(2 * np.pi * np.arange(N) / 36) + RNG.normal(0, 0.12, N), 3.2, 5.0)
profit = profit * (nim / 4.0)
loss = np.abs((profit * 0.12 + abs(RNG.normal(0, 1.8e11, N)))
              * (1 + 0.4 * np.sin(2 * np.pi * (np.arange(N) - 6) / 24)))
npl = np.clip(2.3 + 0.5 * np.sin(2 * np.pi * np.arange(N) / 36) + RNG.normal(0, 0.18, N), 1.6, 4.8)
cof = np.clip(2.1 + 0.2 * np.sin(2 * np.pi * np.arange(N) / 24) + RNG.normal(0, 0.06, N), 1.7, 3.1)
expense = asset * RNG.uniform(0.38, 0.46, N) / 100
bi_rate = np.clip(3.5 + 2.0 * np.sin(2 * np.pi * np.arange(N) / 48) + RNG.normal(0, 0.15, N), 3.0, 6.25)
inflasi = np.clip(3.2 + 1.1 * np.sin(2 * np.pi * (np.arange(N) - 4) / 24) + RNG.normal(0, 0.5, N), 1.0, 7.0)
months = [d.strftime('%Y-%m') for d in date_index]
df = pd.DataFrame({
    'periode': months,
    'aset_total': asset.round(0),
    'kas': cash.round(0),
    'tabungan': savings.round(0),
    'giro': current.round(0),
    'deposito': td.round(0),
    'dana_pihak_ketiga': deposits.round(0),
    'total_kredit': loans.round(0),
    'keuntungan': profit.round(0),
    'kerugian': loss.round(0),
    'beban_operasional': expense.round(0),
    'nim_persen': nim.round(2),
    'casa_persen': (casa * 100).round(2),
    'ldr_persen': (loans / deposits * 100).round(2),
    'npl_persen': npl.round(2),
    'cof_persen': cof.round(2),
    'roa_persen': (profit / asset * 100).round(3),
    'roe_persen': (profit / (asset * 0.155) * 100).round(3),
    'bi_rate_persen': bi_rate.round(2),
    'inflasi_persen': inflasi.round(2),
})
df['ldr_persen'] = df['ldr_persen'].clip(76, 94).round(2)
out = Path(__file__).resolve().parent.parent / 'dataset.laporan_expanded.csv'
df.to_csv(out, index=False)
print(df.shape[0], 'rows x', df.shape[1], 'cols ->', out)
print(df.head(3).to_string())
print(df.tail(3).to_string())
