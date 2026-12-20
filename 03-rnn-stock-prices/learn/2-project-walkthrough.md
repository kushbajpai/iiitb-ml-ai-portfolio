# How RNNs were used in the stock-price project

This walks through [rnn_stock_price_prediction.ipynb](../rnn_stock_price_prediction.ipynb), a team project with Ritesh Lath, and links each step to the concept behind it in [1-concepts.md](1-concepts.md). Re-reading the code for this guide turned up two evaluation problems that change how the results should be read. They're explained in step 6, because they're the most useful lessons in the project.

## The task

Predict the **next trading day's closing price** for four tech stocks (AMZN, GOOGL, IBM, MSFT) from the previous 30 days of Open/High/Low/Close/Volume, and compare a Simple RNN, an LSTM and a GRU. This is a many-to-one sequence problem (§5).

## Step 1: Load and combine the data

- Four CSVs (one per stock, January 2006 to January 2018) were loaded with a helper that adds a `Name` column, then concatenated into one frame.
- Missing values: one `Open` and one `Low` were missing, and those rows were dropped. For a time series, forward-filling is usually safer than dropping, because dropping a row silently joins two non-adjacent days. With only two rows affected, it makes little difference here.

## Step 2: Exploratory analysis

- **Volume distributions** per stock and combined (on a log scale, because volume is heavily skewed), and volume over time.
- **Correlation heatmaps** per stock: Open, High, Low and Close are almost perfectly correlated with each other (about 0.99+), and Volume much less. So the five features carry roughly two independent signals: price level and trading activity.
- **Resampling** Close to weekly, monthly, quarterly and yearly means, to see trend and seasonality at different scales (§2). All four stocks trend strongly upward over 2006–2018, which means the test period (the last 20%) contains **prices higher than anything in the training period**. Keep that in mind for step 6.

## Step 3: Turn the series into windows

```python
def create_windowed_data(data, window_size, targetcolumn='Close'):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])          # 30 days × 5 features
        y.append(data[i+window_size][targetcolumn])  # day 31's Close
    return np.array(X), np.array(y)
```

- Window = **30 days**, stride = 1, features = OHLCV, target = Close (§11).
- **Chronological 80/20 split** (`X[:train_size]`, `X[train_size:]`): no shuffling, so the model is tested on the future. That's correct practice (§12).
- Per stock: **2,391 training windows and 598 test windows**, each of shape `(30, 5)`.
- Scaling: `MinMaxScaler` on all five columns, so every feature is in [0, 1].

## Step 4: The models

**Simple RNN**

```python
Sequential([SimpleRNN(units, activation='relu', input_shape=(30, 5)), Dense(1)])
```

**Stacked LSTM**

```python
Sequential([
    LSTM(units, return_sequences=True, activation='relu', input_shape=(30, 5)),
    LSTM(units, activation='relu'),
    Dense(1)])
```

- Both are compiled with Adam and mean squared error loss (a regression output, §4).
- The first LSTM layer uses `return_sequences=True` so the second receives the full sequence (§10).
- Both swap the default tanh for ReLU inside the recurrent layer, which risks exploding activations and disables the fast cuDNN kernels (§7). It worked here because the inputs are scaled to [0, 1] and the sequences are short.

## Step 5: Hyperparameter sweep

For each architecture, the notebook trained models with **30, 50 and 70 units** (20 epochs, batch size 32) and kept the one with the lowest final validation loss:

| Model | 30 units | 50 units | 70 units | Chosen |
| --- | --- | --- | --- | --- |
| Simple RNN (val MSE, scaled) | 0.0009 | 0.0005 | **0.0003** | 70 |
| LSTM (val MSE, scaled) | 0.0045 | **0.0007** | 0.0014 | 50 |

The written conclusion also reports GRU results and a multivariate model that predicts Open and Close together. **Those cells aren't in the committed notebook** (the optional multi-target section is empty), so the README's per-stock table comes from the conclusion text, not from code you can re-run here.

## Step 6: Evaluation, and two lessons

### Lesson 1: inverse-scaling into the wrong column

To report RMSE in dollars, the scaled predictions have to be converted back. The notebook does it like this:

```python
real_predict = target_scalar.inverse_transform(
    np.concatenate((X_test[:, -1, :-1], val_predictions), axis=1))[:, -1]
```

This builds a 5-column array by taking the last day's first **four** columns (Open, High, Low, **Close**) and appending the prediction as the **fifth** column, then reads back column 5. But the scaler's fifth column is **Volume**, not Close. So the predicted price is "un-scaled" using Volume's minimum and maximum, which run to millions of shares.

That's why the notebook prints an RMSE of **502,839** for the Simple RNN, and why the conclusion lists AMZN RMSEs of over a million. Those numbers measure a scaling mix-up, not model quality. It also suggests a different explanation for the conclusion's finding that "AMZN only became predictable when Open and Close were modelled together": the multivariate version most likely un-scaled its outputs correctly, not that it modelled better.

**The fix** is to keep a separate scaler for the target column:

```python
close_scaler = MinMaxScaler().fit(train_close.reshape(-1, 1))
pred_dollars = close_scaler.inverse_transform(val_predictions)
```

### Lesson 2: three kinds of leakage into the evaluation

1. **Scaler fit on the full series.** `scale_data` runs `fit_transform` on all rows before splitting, so the test period's maximum price shapes the training inputs (§11). Because prices trend upward, this matters: without the leak, test prices would fall *outside* [0, 1], which is the realistic and harder situation.
2. **The test set doubles as the validation set.** `validation_data=(X_test, y_test)` is used to choose the number of units, so the reported test loss is optimistic (§12).
3. **Shared variable names across stocks.** `X_train`, `X_test` and `target_scalar` are reassigned inside loops over the four stocks, so a cell can end up evaluating one stock's model with another stock's scaler. Separate variables per stock, or a function that returns everything for one stock, avoids this.

### The missing baseline

There's no naive "tomorrow = today" comparison (§12). For daily closing prices, that baseline is very strong: daily moves are small, so the error of simply repeating today's price is low. Without it, a low RMSE doesn't show that the network learned anything beyond "predict roughly the last value", which is what a smooth prediction line that lags the actual line by a day usually means.

## What the project does show

- A clean, reusable **windowing and chronological split** pipeline (§11, §12).
- How to build Simple RNN and stacked LSTM models and **sweep a hyperparameter** systematically.
- In scaled terms, all the models fit the training period closely. The written comparison favours **GRU as the most consistent architecture**, which fits the general experience that GRUs do well on small datasets (§9). That conclusion needs re-checking once the issues above are fixed.

## If I rebuilt it today

1. **Predict returns, not prices:** `r_t = Close_t / Close_{t−1} − 1`. It's closer to stationary and comparable across stocks (§11).
2. **Fit scalers on the training portion only**, with a separate scaler for the target, and inverse-transform with that scaler.
3. **Three-way chronological split** (train, validation, test) or walk-forward validation, choosing hyperparameters on validation only.
4. **Report against baselines:** the naive forecast, a moving average, and a gradient-boosted model on lag features.
5. **Use the default tanh activation** and add `EarlyStopping`. For more signal, add context features such as index levels, sector peers and volume shocks. (Bidirectional layers are off the table for forecasting, because they'd need future data, §10.)
6. **Re-run the GRU and multivariate experiments** in the notebook itself, so the reported table can be reproduced.

---

← [Concepts](1-concepts.md) · [Cheat sheet and self-check →](3-cheatsheet-and-questions.md)
