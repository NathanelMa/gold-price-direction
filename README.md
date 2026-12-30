# Daily Gold Price Direction Forecasting

Can the daily direction of the gold price be predicted from market and macroeconomic data?

This project builds a full machine learning pipeline to test that question on 17 years of daily data (2007–2024): cleaning, a leakage-safe time split, technical indicators, cluster-based feature selection, and a tuned XGBoost classifier.

**Short answer:** only weakly. The model reaches 54.4% accuracy on unseen data, against 50.8% for always guessing the more common class.

Built for the Introduction to Data Science course at Tel-Hai Academic College.

## Results

| Metric | Value |
|---|---|
| Test accuracy | 54.4% (majority-class baseline: 50.8%) |
| Test ROC-AUC | 0.529 (approx. 95% confidence interval: 0.495–0.564) |
| Cross-validation ROC-AUC | 0.537 ± 0.002 |
| Test set | 1,075 trading days, all later than the training data |

Confusion matrix on the test set:

| | Predicted down | Predicted up |
|---|---|---|
| **Actual down** | 301 | 245 |
| **Actual up** | 245 | 284 |

### Main findings

- **Only precious-metals features survived selection.** Of 102 engineered features, 21 were kept, all from gold (GLD), silver (SLV) and gold miners (GDX). Stocks, rates, volatility, currencies, oil, copper and inflation were all dropped.
- **Silver is a strong predictor for gold.** Two of the three most important features by gain come from SLV.
- **The signal looks like trend continuation.** The top features are Aroon indicators and price relative to its moving average.

![Feature importance by gain](feature_importance.png)

## Method

1. **Target:** 1 if GLD closes above its opening price on day *t*, otherwise 0. All features use data up to day *t-1* only.
2. **Split:** the first 70% of days (2007 to early 2019) are used for training and the rest (2019–2023) for testing, in time order, with an 80-day gap between them so that rolling windows do not overlap.
3. **Feature engineering:** technical indicators for each symbol, such as Aroon, PPO, Schaff Trend Cycle, Bollinger %B, moving-average ratio and momentum exhaustion.
4. **Feature selection:** features are grouped into 7 clusters by Spearman correlation (Ward linkage, averaged over 100 random half-splits). A cluster is kept only if it stays predictive across 5 random splits of the training data.
5. **Model:** XGBoost classifier on the 21 selected features plus quarter and day of week, tuned with a grid search scored by ROC-AUC.
6. **Evaluation:** one final test on the held-out period.

## Data

Daily data from 2007-01-01 to 2024-01-01, from Yahoo Finance and FRED.

| Group | Symbols |
|---|---|
| Metals and commodities | GLD (target), SLV, GDX, HG=F (copper), CL=F (crude oil), UNG (natural gas) |
| Rates and bonds | TLT, TNX |
| Risk sentiment | GSPC (S&P 500), VIX, MOVE |
| Currencies | DXY, EURUSD, JPYUSD, CNYUSD |
| Macro (FRED) | DFII10 (10-year real yield), DFF (Fed funds rate), CPI |

The notebook reads a file named `data.csv` from the same folder. It needs a `Date` column, columns named `SYMBOL_open`, `SYMBOL_high`, `SYMBOL_low`, `SYMBOL_close`, `SYMBOL_adj-close` and `SYMBOL_volume` for market data, and one column for each FRED series (`DFII10`, `DFF`, `CPI`).

## How to run

Requires Python 3.11.

```bash
pip install jupyter pandas numpy scipy scikit-learn matplotlib seaborn ta xgboost
jupyter notebook notebook.ipynb
```

## Limitations

- The confidence interval for the test ROC-AUC includes 0.5, so the signal is weak and could partly be chance.
- Cross-validation uses shuffled splits. Neighboring days share rolling windows, so its scores are probably optimistic. The time-ordered test set is the more reliable measure.
- There is only one test period, and no trading costs or strategy returns are measured.

## Next steps

- Use walk-forward validation instead of shuffled splits.
- Add sentiment, options-market (GVZ) and central bank data.

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, ta, Matplotlib, seaborn
