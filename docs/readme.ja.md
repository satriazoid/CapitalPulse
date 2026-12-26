# CapitalPulse - 金融データ分析プロジェクト

> Pythonによる金融データ分析・機械学習プロジェクト集: XAU/USD、DHEゴールド vs ルピア、ビットコイン、IDX、BRIの利益。

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo_Finance_%2B_IDX-orange.svg)](https://finance.yahoo.com/)
[![Notebook](https://img.shields.io/badge/Notebook-Jupyter-green.svg)](https://jupyter.org/)

## プロジェクト

| フォルダ | 内容 |
|---|---|
| `Analisis-Forex-2026` | XAU/USDの統計EDA、2026年7月の史上最高値のポストモーテム、エリオット波動図 |
| `Analisis_dhe_emas_vs_xauusd_rupiah` | DHE SDA 100%およびゴールド銀行のUSD/IDR vs XAU/USDへの影響、2手法（rolling stats vs GARCH） |
| `Analisis_harga_bitcoin_2025` | SVRによるビットコイン日次価格予測（lag features、時系列分割） |
| `Analisis_IDX-Daily-Statistic` | IHSG日次の時間トレンド回帰、時系列、クラスタリング |
| `Analisis_laporan_keuangan_bri` | リークセーフノートブック: 2010-2025年貸借対照表からのBRI月次利益予測（255特徴量、walk-forward、アンサンブル） |

## 1. Forex分析 XAU/USD - 2026

> XAU/USDの統計EDA、2026年7月の史上最高値のポストモーテム、エリオット波動構造。

- `01-eda-xauusd.ipynb` - EDA・基本統計: 記述統計、リターンと分布、ボラティリティ推定（close-to-close、Parkinson、Garman-Klass、Rogers-Satchell、Yang-Zhang）、自己相関（Ljung-Box）、定常性（ADF/KPSS）、ARCH効果、季節性
- `02-eda-nonparam-xauusd.ipynb` - スキームB、ノンパラメトリック・ロバストEDA: IID vs block bootstrap、経時的な統計的安定性、テールリスク（VaR/CVaR + POT-GPD）、ボラティリティ推定別bootstrap CI、自己相関と季節性のpermutation test、Hurst指数、rolling ADF + CUSUM break test、スキームA vs B比較
- `Analisis-Harga-Tertinggi-XAUUSD.ipynb` - 2026年7月の高値がいつ到達したか、月次レンジ、データフォールバック `XAUUSD=X` → `GC=F` → `GOLD`
- `elliott_wave_xauusd.ipynb` - 1年ジグザグピボット + エリオット規則が成立する場合のWave 1-2-3-4-5 / A-B-C-D-Eラベル付け

### 1.1 実際の結果

| 項目 | 値 |
|---|---|
| 2026年7月の高値 | **2026-07-06に$4,215.50**（出典 `GC=F`） |
| 5年最大ドローダウン | **-33.90%**（2026-01-29の高値 $5,318.40から2026-11-20の安値 $3,515.40、未回復） |
| Hurst DFA `\|return\|` | 0.7313（ボラティリティの持続性） |
| Rolling ADF | 100%の窓が定常 |
| CUSUM | 14.89%がバンド外、最初のbreak **2025-10-15** |
| エリオット規則 | **FAIL**（5本の脚が同じ極値で開始/終了しない） |

**Tools**: Python, Jupyter, yfinance, pandas, numpy, matplotlib, scipy, statsmodels

## 2. DHE SDA 100% & ゴールド銀行分析 vs USD/IDR & XAU/USD

`Analisis-Forex-2026`の拡張: 国内政策（DHE SDA 100%、ゴールド銀行）と2026年3月の世界的資本流出ショックがUSD/IDRとXAU/USDに与えた影響を評価。1データセット、2手法、1つのFinal Answer。

- データセット `data/market_data_2024_2026.csv`（556行、`2024-10-01`〜`2026-12-17`）、ティッカー `IDR=X`、`GC=F`、`DX-Y.NYB`
- 3つのレジーム窓: `1_Baseline`（政策前）、`2_Post_DHE_BankEmas`、`3_Shock_Mar2026`
- 手法A（`01_metode_a_rolling_stats.ipynb`）: 30日rolling std、rolling corr、Pearson t検定
- 手法B（`02_metode_b_garch_volatility.ipynb`）: GARCH(1,1)、ショックの持続性（α+β）、ボラティリティピーク比
- `_build/drawdown_metrics.py`: 窓別の最大ドローダウンと回復
- `compare_two_methods.py`: ノートブックなしのコンソール版

### 2.1 実際の結果

| 項目 | 値 |
|---|---|
| DHE SDA 100% | **有効**（30日std 233.64 → 144.59 = baselineの0.62倍; GARCH持続性 1.0000 → 0.5868） |
| ゴールド銀行のXAU/USD vs IDR相関への影響 | **部分的**（レベル相関は0.095 → 0.634にシフトしたが、リターンt検定 p=0.5826とGARCHは構造変化を支持しない） |

**Tools**: Python, Jupyter, yfinance, pandas, numpy, scipy, arch, matplotlib

## 3. ビットコイン価格分析 2025 - SVR

Support Vector Regressionによるビットコイン日次価格予測。

- `BTC-USD`の全履歴をロード、`auto_adjust=True`
- 特徴量エンジニアリング: 60日ラグ（`Lag_1` ... `Lag_60`）
- 時系列80/20分割（シャッフルなし）、`StandardScaler`はtrainのみでfit
- モデル `SVR(kernel='rbf', C=1000, gamma=0.1, epsilon=0.1)`
- 評価: MAE、RMSE、MAPE + 実績vs予測プロット

### 3.1 実際の結果

| 項目 | 値 |
|---|---|
| Test | 882サンプル |
| MAE / RMSE | 40,392.61 / 47,705.80 USD |
| MAPE | **43.48%**（SVRは長期トレンドに遅れる） |

詳細は `Analisis_harga_bitcoin_2025/readme.md` にあり。

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, yfinance

## 4. IDX日次統計分析

`dataset_idx_code_9.csv`によるIHSG日次分析。

- 混合数値クリーニング（千位区切り、小数点コンマ、`%`）
- 記述統計 + 日次分類（`pd.qcut` 3分位、方向）
- 時間トレンド回帰 `Price = intercept + slope * Day_Index`
- 5営業日予測（`pd.bdate_range`）+ OHLC相互相関
- 2つ目のノートブック: 同一データセットの時系列とクラスタリング

### 4.1 実際の結果

| 項目 | 値 |
|---|---|
| トレンド回帰 | R² 0.0077（ほぼフラット） |
| 最適クラスタ | k=2（silhouette 0.4565） |
| リターン予測MAE | 0.170% |

詳細は `Analisis_IDX-Daily-Statistic/readme.md` にあり。

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib

## 5. BRI財務諸表分析

2010-01から2025-12までの月次貸借対照表からBRIの月次`profit`（利益）を投影するエンドツーエンドの**リークセーフ**パイプライン。すべての出力はノートブック内。

- 合成メインデータセット `dataset.laporan_expanded.csv`（192行 x 20列）、実BRIレポート数値にアンカー
- **スキーマガード**: 期間2010-01–2025-12、192か月の連続性、数値型を検証し、派生ターゲット比率（`roa_persen`、`roe_persen`）をドロップ
- **特徴量エンジニアリング255個**: ラグ 1/3/6/12/24、rolling mean/std/min/max、非ターゲット比率
- **Walk-forward expanding window 6フォールド**、フォールドごとに12か月テスト; `StandardScaler` + `SelectKBest`はtrainフォールドのみでfit
- **モデルズー + アンサンブル**: Ridge、ElasticNet、GradientBoosting、HistGradientBoosting、RandomForest、SVR-RBF; top-2をアンサンブル
- **再帰的12か月予測** + 95%予測区間（`prediksi +/- 1.96 * std(residual)`）

### 5.1 実際の結果

| 項目 | 値 |
|---|---|
| 最良モデル | **Ridge**（WF-MAPE 5.75%、WF-R2 -0.910） |
| Top-2アンサンブル | Ridge + RandomForest（WF-MAPE 6.26%） |
| 2026年予測 | 月額約Rp 51.9-56.2 T（95%区間 約Rp 50.2-57.8 T） |
| 出力 | すべての表・プロットが `Analisis_laporan_keuangan_bri.ipynb` に埋め込み |

詳細は `Analisis_laporan_keuangan_bri/readme.md` にあり。

**Tools**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## クイックスタート

### 前提条件

- Python 3.9+
- 仮想環境 `.venv`

### 実行

`.venv` 仮想環境を有効化し、該当フォルダのノートブックまたはスクリプトを実行。

例:

```powershell
C:\System\Code\3-Satriazoid\Datascience\CapitalPluse\.venv\Scripts\python.exe Analisis_laporan_keuangan_bri\scripts\generate_dataset.py
```

## フォルダ構成

```
CapitalPluse/
├── Analisis-Forex-2026/
│   ├── 01-eda-xauusd.ipynb
│   ├── 02-eda-nonparam-xauusd.ipynb
│   ├── Analisis-Harga-Tertinggi-XAUUSD.ipynb
│   ├── elliott_wave_xauusd.ipynb
│   └── readme.md
├── Analisis_dhe_emas_vs_xauusd_rupiah/
│   ├── 00_fetch_data.py
│   ├── 01_metode_a_rolling_stats.ipynb
│   ├── 02_metode_b_garch_volatility.ipynb
│   ├── compare_two_methods.py
│   ├── data/
│   ├── _build/
│   └── readme.md
├── Analisis_harga_bitcoin_2025/
│   ├── analisis-SVR.ipynb
│   └── readme.md
├── Analisis_IDX-Daily-Statistic/
│   ├── metode-regresi.ipynb / .py
│   ├── metode-time-series-dan-clustering.ipynb / .py
│   └── readme.md
├── Analisis_laporan_keuangan_bri/
│   ├── Analisis_laporan_keuangan_bri.ipynb
│   ├── dataset.laporan_expanded.csv
│   ├── scripts/
│   ├── _build/
│   └── readme.md
└── readme.md
```

## 注意

- データはYahoo Financeまたはローカルスナップショットから取得。再実行で結果が変わる可能性あり。
- 各サブプロジェクトに詳細なREADMEがあり、実際の結果を含む。
- 本プロジェクトは投資助言ではない。教育・調査目的のみ。

## 著者

satriazoid - Financial Data Analyst & Machine Learning Enthusiast

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下でライセンスされています。
