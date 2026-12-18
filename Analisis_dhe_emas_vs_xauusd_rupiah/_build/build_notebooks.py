"""Build 2 notebook (Metode A & B) sesuai readme. Jalankan dari folder induk."""
import json
import os

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(lines):
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(lines, exec_count=None, outputs=None):
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs or [],
        "source": lines,
    }


def nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


W1 = ("2024-10-01", "2025-01-31")
W2 = ("2025-02-01", "2026-02-28")
W3 = ("2026-03-01", "2026-04-30")

A = nb([
    md([
        "# Metode A: Statistik Deskriptif & Ekonometrika Klasik\n",
        "\n",
        "Rolling std USD/IDR, rolling correlation (USD/IDR–DXY, USD/IDR–XAU/USD), dan uji-t Pearson.",
    ]),
    code([
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "from scipy import stats\n",
        "\n",
        "df = pd.read_csv('data/market_data_2024_2026.csv', index_col=0, parse_dates=True)\n",
        "WINDOW = 30\n",
        "print(f'Dataset: {df.shape[0]} baris | {df.index[0].date()} s.d. {df.index[-1].date()}')\n",
        "df.head()",
    ]),
])

for name, (start, end) in [("1_Baseline", W1), ("2_Post_DHE_BankEmas", W2), ("3_Shock_Mar2026", W3)]:
    A["cells"].append(md([f"## Window {name} ({start} s.d. {end})\n"]))
    A["cells"].append(code([
        f"sub = df.loc['{start}':'{end}']\n",
        "print(f'Baris: {len(sub)}')\n",
        "std30 = sub['USD_IDR'].rolling(WINDOW).std().dropna()\n",
        "corr_dxy = sub['USD_IDR'].rolling(WINDOW).corr(sub['DXY']).dropna()\n",
        "corr_xau = sub['USD_IDR'].rolling(WINDOW).corr(sub['XAU_USD']).dropna()\n",
        "print(f'Std 30d USD/IDR (akhir)      : {std30.iloc[-1] if len(std30) > 0 else 'N/A':.2f}')\n",
        "print(f'Korelasi USD/IDR & DXY       : {corr_dxy.iloc[-1] if len(corr_dxy) > 0 else 'N/A':.4f}')\n",
        "print(f'Korelasi USD/IDR & XAU/USD   : {corr_xau.iloc[-1] if len(corr_xau) > 0 else 'N/A':.4f}'",
    ]))

A["cells"].append(md([
    "## Indikator Efektivitas DHE SDA & Dampak Bank Emas\n",
    "Efektif jika std 30d shock Mar 2026 <= 1.5x baseline. Korelasi bergeser signifikan jika p < 0.05.",
]))
A["cells"].append(code([
    "base = df.loc['2024-10-01':'2025-01-31']['USD_IDR'].rolling(WINDOW).std().dropna().iloc[-1]\n",
    "shock = df.loc['2026-03-01':'2026-04-30']['USD_IDR'].rolling(WINDOW).std().dropna().iloc[-1]\n",
    "ratio = shock / base\n",
    "status = 'EFEKTIF' if ratio <= 1.5 else 'TIDAK EFEKTIF'\n",
    "print(f'Baseline std: {base:.2f} | Shock std: {shock:.2f} | Rasio: {ratio:.2f}x -> {status}')\n",
    "\n",
    "pre = df.loc['2024-10-01':'2025-01-31']\n",
    "post = df.loc['2025-02-01':'2026-02-28']\n",
    "r_pre, p_pre = stats.pearsonr(pre['USD_IDR'], pre['XAU_USD'])\n",
    "r_post, p_post = stats.pearsonr(post['USD_IDR'], post['XAU_USD'])\n",
    "print(f'Pearson pra-Feb 2025 : r={r_pre:.4f}, p={p_pre:.4g}')\n",
    "print(f'Pearson pasca-Feb    : r={r_post:.4f}, p={p_post:.4g}')\n",
    "\n",
    "cv = df['USD_IDR'].pct_change().dropna()\n",
    "pre_r = cv.loc['2024-10-01':'2025-01-31']\n",
    "post_r = cv.loc['2025-02-01':'2026-02-28']\n",
    "t_stat, p_shift = stats.ttest_ind(pre_r, post_r, equal_var=False)\n",
    "print(f'Uji-t perubahan return USD/IDR pra vs pasca: t={t_stat:.4f}, p={p_shift:.4g} -> korelasi bergeser: {\"YA\" if p_shift < 0.05 else \"TIDAK\"}')",
]))
A["cells"].append(code([
    "corr_full = df[['USD_IDR', 'XAU_USD']].rolling(WINDOW).corr()['USD_IDR']['XAU_USD']\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(12, 5))\n",
    "corr_full.plot(ax=ax, title='Rolling Correlation USD/IDR vs XAU/USD (30d)')\n",
    "ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)\n",
    "for cx, label in [(df.loc['2025-02-01'].date(), 'DHE/Bank Emas'), (df.loc['2026-03-01'].date(), 'Shock Mar 2026')]:\n",
    "    ax.axvline(pd.Timestamp(cx), color='red', linestyle=':', linewidth=1)\n",
    "    ax.text(pd.Timestamp(cx), ax.get_ylim()[1], label, rotation=90, va='top', ha='right', fontsize=8)\n",
    "ax.set_ylabel('Correlation')\n",
    "ax.set_xlabel('Date')\n",
    "plt.tight_layout()\n",
    "plt.show()",
]))

B = nb([
    md([
        "# Metode B: Volatilitas Bersyarat (GARCH 1,1)\n",
        "\n",
        "Conditional volatility, persistensi shock (alpha + beta), rasio volatilitas vs baseline, dan uji ARCH-LM.",
    ]),
    code([
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "from arch import arch_model\n",
        "\n",
        "df = pd.read_csv('data/market_data_2024_2026.csv', index_col=0, parse_dates=True)\n",
        "print(f'Dataset: {df.shape[0]} baris | {df.index[0].date()} s.d. {df.index[-1].date()}')\n",
        "\n",
        "def fit_garch(series):\n",
        "    ret = series.pct_change().dropna() * 100\n",
        "    res = arch_model(ret, vol='Garch', p=1, q=1, dist='normal').fit(disp='off')\n",
        "    cv = res.conditional_volatility\n",
        "    alpha = res.params.get('alpha[1]', np.nan)\n",
        "    beta = res.params.get('beta[1]', np.nan)\n",
        "    return {\n",
        "        'cond_vol_last': float(cv.iloc[-1]),\n",
        "        'cond_vol_mean': float(cv.mean()),\n",
        "        'cond_vol_max': float(cv.max()),\n",
        "        'alpha': float(alpha),\n",
        "        'beta': float(beta),\n",
        "        'persistence': float(alpha + beta),\n",
        "        'res': res,\n",
        "    }",
    ]),
])

for name, (start, end) in [("1_Baseline", W1), ("2_Post_DHE_BankEmas", W2), ("3_Shock_Mar2026", W3)]:
    var = {"1_Baseline": "g1", "2_Post_DHE_BankEmas": "g2", "3_Shock_Mar2026": "g3"}[name]
    B["cells"].append(md([f"## Window {name} ({start} s.d. {end})\n"]))
    B["cells"].append(code([
        f"sub = df.loc['{start}':'{end}']\n",
        f"{var} = fit_garch(sub['USD_IDR'])\n",
        f"print(f'Conditional volatility akhir  : {{{var}[\"cond_vol_last\"]:.4f}}')\n",
        f"print(f'Conditional volatility rata2  : {{{var}[\"cond_vol_mean\"]:.4f}}')\n",
        f"print(f'Conditional volatility puncak : {{{var}[\"cond_vol_max\"]:.4f}}')\n",
        f"print(f'Alpha: {{{var}[\"alpha\"]:.4f}} | Beta: {{{var}[\"beta\"]:.4f}} | Persistensi: {{{var}[\"persistence\"]:.4f}}')",
    ]))

B["cells"].append(md([
    "## Indikator Persistensi Shock & Anomali Conditional Variance\n",
    "Persistensi turun jika alpha+beta pasca-Feb 2025 < baseline. Anomali jika volatilitas puncak shock Mar 2026 > 1.5x pasca-Feb.",
]))
B["cells"].append(code([
    "base_cv = g1['cond_vol_mean']\n",
    "for label, g in [('1_Baseline', g1), ('2_Post_DHE_BankEmas', g2), ('3_Shock_Mar2026', g3)]:\n",
    "    print(f'{label:<22} persistensi={g[\"persistence\"]:.4f} | rasio vol puncak vs baseline={g[\"cond_vol_max\"]/base_cv:.2f}x')\n",
    "\n",
    "persist_turun = g2['persistence'] < g1['persistence']\n",
    "ratio_shock = g3['cond_vol_max'] / g2['cond_vol_max']\n",
    "anomali = ratio_shock > 1.5\n",
    "print()\n",
    "print(f'Persistensi shock turun pasca-Feb 2025 : {\"YA\" if persist_turun else \"TIDAK\"}')\n",
    "print(f'Rasio puncak volatilitas shock Mar vs pasca-Feb: {ratio_shock:.2f}x -> anomali: {\"YA\" if anomali else \"TIDAK\"}')",
]))
B["cells"].append(code([
    "fig, ax = plt.subplots(figsize=(12, 5))\n",
    "for g, label in [(g1, 'Baseline'), (g2, 'Post DHE/Bank Emas'), (g3, 'Shock Mar 2026')]:\n",
    "    g['res'].conditional_volatility.plot(ax=ax, label=label)\n",
    "ax.set_title('Conditional Volatility USD/IDR (GARCH 1,1) per Window')\n",
    "ax.set_ylabel('Conditional Volatility (% harian)')\n",
    "ax.set_xlabel('Date')\n",
    "ax.legend()\n",
    "plt.tight_layout()\n",
    "plt.show()",
]))

for path, notebook in [
    (os.path.join(OUT_DIR, "01_metode_a_rolling_stats.ipynb"), A),
    (os.path.join(OUT_DIR, "02_metode_b_garch_volatility.ipynb"), B),
]:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(notebook, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"[OK] {path}")
