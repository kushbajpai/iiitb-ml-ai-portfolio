# 03 · Stock price prediction with RNNs

**Notebook:** [rnn_stock_price_prediction.ipynb](rnn_stock_price_prediction.ipynb) · Team project with **Ritesh Lath**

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

GRU was the most consistent architecture. AMZN only became predictable once Open and Close were modelled together.

## What I'd do next
- Predict returns instead of raw prices, and compare against a naive "tomorrow = today" baseline.
- Add exogenous signals (index level, volume shocks) and walk-forward validation.
