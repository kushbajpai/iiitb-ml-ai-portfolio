# RNNs: cheat sheet and self-check

## Formulas at a glance

| Idea | Formula |
| --- | --- |
| RNN step | h_t = tanh(W_x x_t + W_h h_{t−1} + b) |
| SimpleRNN parameters | u·f + u² + u |
| LSTM parameters | 4(u·f + u² + u) |
| GRU parameters | ≈ 3(u·f + u² + u) (Keras adds a little extra bias with `reset_after=True`) |
| LSTM cell update | c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t |
| GRU update | h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t |
| Simple return | r_t = P_t / P_{t−1} − 1 |
| RMSE | √(mean((y − ŷ)²)) |
| MAPE | mean(|y − ŷ| / |y|) × 100 |

(u = units, f = input features)

## Keras input and output shapes

| Layer call | Input | Output |
| --- | --- | --- |
| `SimpleRNN(50)` | (batch, 30, 5) | (batch, 50), last step only |
| `SimpleRNN(50, return_sequences=True)` | (batch, 30, 5) | (batch, 30, 50), every step |
| `LSTM(50, return_state=True)` | (batch, 30, 5) | output, h, c |
| `Bidirectional(LSTM(50))` | (batch, 30, 5) | (batch, 100) |

## A leak-free forecasting skeleton

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

returns = close.pct_change().dropna().values.reshape(-1, 1)     # target: daily returns
n = len(returns); tr, va = int(n*0.7), int(n*0.85)
scaler = StandardScaler().fit(returns[:tr])                      # fit on train only
r = scaler.transform(returns)

def windows(a, w=30):
    X = np.stack([a[i:i+w] for i in range(len(a)-w)])
    return X, a[w:]

X, y = windows(r)
X_tr, y_tr = X[:tr-30], y[:tr-30]
X_va, y_va = X[tr-30:va-30], y[tr-30:va-30]
X_te, y_te = X[va-30:], y[va-30:]

model = keras.Sequential([layers.Input((30, 1)), layers.GRU(32), layers.Dense(1)])
model.compile("adam", "mse")
model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=50,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

pred = scaler.inverse_transform(model.predict(X_te))
naive = np.zeros_like(pred)                                      # naive baseline: "return = 0"
# compare RMSE(pred) with RMSE(naive) on the test period only
```

## Self-check questions

<details><summary>1. Why can one RNN handle sequences of any length?</summary>

It applies the same cell with the same weights at every time step, carrying a fixed-size hidden state. The number of parameters doesn't depend on the sequence length.
</details>

<details><summary>2. What does the hidden state represent?</summary>

A learned, fixed-size summary of everything the network has seen in the sequence so far: its memory.
</details>

<details><summary>3. Why do simple RNNs forget long-range information?</summary>

During backpropagation through time, the gradient is multiplied by the recurrent weights (and tanh derivatives) once per step. Over many steps that product shrinks towards zero, so early inputs barely affect learning: vanishing gradients.
</details>

<details><summary>4. How does the LSTM's cell state help?</summary>

It's updated additively (keep part of the old state, add new information), controlled by gates. When the forget gate is close to 1, information and gradients pass through many steps almost unchanged.
</details>

<details><summary>5. LSTM vs GRU: what's the practical difference?</summary>

GRU merges the forget and input gates into one update gate and has no separate cell state. It has about 25% fewer parameters and trains faster. Accuracy is usually similar, and GRUs often do slightly better on small datasets.
</details>

<details><summary>6. When do you need `return_sequences=True`?</summary>

When the next layer needs the whole sequence: stacking another RNN layer on top, or making a prediction at every time step (sequence labelling).
</details>

<details><summary>7. Why must a time-series split not be shuffled?</summary>

Shuffling lets the model train on days that come after the days it's tested on. It effectively sees the future, which inflates scores that would never hold up in real use.
</details>

<details><summary>8. In the project, why was the printed RMSE about 500,000?</summary>

The prediction was put into the Volume column's position before inverse scaling, so it was un-scaled with Volume's range (millions of shares) instead of Close's. The fix is a dedicated scaler for the target.
</details>

<details><summary>9. Why is fitting the MinMaxScaler on the whole series a leak?</summary>

The scaler's min and max then include test-period prices. The training inputs are shaped by information from the future, and the model never faces the realistic case of test prices above the training range.
</details>

<details><summary>10. What baseline should every next-day price model be compared with?</summary>

The naive forecast: tomorrow's price = today's price (or, for returns, a return of 0). It's hard to beat for liquid stocks, so a model is only useful if it does better.
</details>

<details><summary>11. Why predict returns instead of raw prices?</summary>

Prices trend and are non-stationary, so a model trained on 2006–2015 price levels faces unfamiliar levels in 2016–2018. Returns have a much more stable distribution over time and are comparable across stocks.
</details>

<details><summary>12. What problem does attention solve in encoder-decoder models?</summary>

The bottleneck of squeezing the whole input into one fixed vector. Attention lets each decoder step build its own weighted summary of all the encoder states, focusing on the relevant parts.
</details>

<details><summary>13. Why did transformers replace RNNs for most NLP?</summary>

Self-attention connects any two positions in one step (no long chains for gradients to vanish along) and processes all positions in parallel, which makes training on huge datasets practical.
</details>

## Where this sits in the programme

- **Course:** Deep Learning, RNN module and the RNN assignment (this project). The time-series forecasting module covers the classical side: trend, seasonality and smoothing.
- **Live sessions:** the attention-models and transformers theory sessions extend this topic to encoder-decoder models and self-attention.

## Further reading

- Christopher Olah, [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/), the clearest visual explanation of gates.
- Andrej Karpathy, [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- Jay Alammar, [Visualizing a Neural Machine Translation Model](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/) and [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- Hyndman and Athanasopoulos, [Forecasting: Principles and Practice](https://otexts.com/fpp3/), free online, for classical forecasting and evaluation.

---

← [Project walkthrough](2-project-walkthrough.md) · [Back to project README](../README.md)
