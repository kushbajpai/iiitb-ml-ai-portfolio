# 03 · Stock price prediction with RNNs

**Notebook:** [rnn_stock_price_prediction.ipynb](rnn_stock_price_prediction.ipynb) · Team project with **Ritesh Lath**

**Learn the topic:** [concepts from scratch to advanced](learn/1-concepts.md) · [how it was used in this project](learn/2-project-walkthrough.md) · [cheat sheet and self-check](learn/3-cheatsheet-and-questions.md)

## Problem
The task is to predict next-day closing prices for four tech stocks from their own history and their sector peers, comparing Simple RNN, LSTM and GRU models.

## Data
Daily Open/High/Low/Close/Volume for AMZN, GOOGL, IBM and MSFT from January 2006 to January 2018 (NYSE and NASDAQ). The CSVs were supplied with the course and aren't committed here.

## Approach
- Merged the four series into one frame and handled missing values.
- Built sliding windows, scaled features and made a time-ordered train/validation split.
- Ran Simple RNN, LSTM and GRU models with a sweep over unit counts (30, 50 and 70).
- Added a multivariate variant that predicts Open and Close together.

## Result
Best validation RMSE per stock, in price units:

| Stock | Best model | RMSE |
| --- | --- | --- |
| MSFT | GRU (50 units) | **1.43** |
| IBM | GRU (30 units) | **2.04** |
| GOOGL | Simple RNN (30 units) | 13.68 |
| AMZN | Multivariate Simple RNN | 15.03 (Close) |

GRU was the most consistent architecture in the notebook's written comparison.

**Note:** these figures come from the notebook's written conclusion. The committed notebook doesn't include the GRU and multivariate cells that produced them, so they can't be re-run from this repo. The single-stock cells that are included convert predictions back to prices using the Volume column's scaling instead of Close's (`inverse_transform` with the prediction in the last column), which is why they print RMSEs in the hundreds of thousands. The very large AMZN errors in the conclusion most likely come from the same slip rather than from AMZN being unpredictable. The scaler is also fit on the full series before the train/test split. [The walkthrough](learn/2-project-walkthrough.md#step-6-evaluation-and-two-lessons) explains both issues and the fixes.

## What I'd do next
- Fix the inverse scaling with a dedicated Close scaler fit on training data only, and re-run all three architectures in the notebook.
- Predict returns instead of raw prices, and compare against a naive "tomorrow = today" baseline.
- Add exogenous signals (index level, volume shocks) and walk-forward validation.
