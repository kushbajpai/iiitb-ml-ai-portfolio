# Recurrent neural networks and sequence modelling, from scratch to advanced

This guide covers what makes sequential data different, how RNNs carry memory from step to step, why they forget, how LSTMs and GRUs fix that, how to frame a time series for a neural network without fooling yourself, and how attention and transformers took over. [2-project-walkthrough.md](2-project-walkthrough.md) applies it to the stock-price project.

It assumes the neural-network basics (neurons, activations, backpropagation, Adam) from [project 02's guide](../../02-cnn-waste-segregation/learn/1-concepts.md#1-from-linear-regression-to-a-neuron).

Contents
1. [What makes data sequential](#1-what-makes-data-sequential)
2. [Time-series basics](#2-time-series-basics)
3. [Why feedforward networks fall short](#3-why-feedforward-networks-fall-short)
4. [The recurrent neuron](#4-the-recurrent-neuron)
5. [Sequence problem shapes](#5-sequence-problem-shapes)
6. [Training: backpropagation through time](#6-training-backpropagation-through-time)
7. [Vanishing and exploding gradients](#7-vanishing-and-exploding-gradients)
8. [LSTM](#8-lstm)
9. [GRU](#9-gru)
10. [Stacking, bidirectional RNNs and dropout](#10-stacking-bidirectional-rnns-and-dropout)
11. [Framing a time series for supervised learning](#11-framing-a-time-series-for-supervised-learning)
12. [Honest evaluation for time series](#12-honest-evaluation-for-time-series)
13. [Encoder-decoder models and attention](#13-encoder-decoder-models-and-attention)
14. [Transformers, and where RNNs stand today](#14-transformers-and-where-rnns-stand-today)

---

## 1. What makes data sequential

In most tabular or image problems, examples are independent: shuffling the rows changes nothing. In **sequential data the order carries the meaning**:

- Text: "dog bites man" and "man bites dog" use the same words.
- Time series: stock prices, sensor readings, daily sales.
- Audio, video, DNA, user click streams.

A model for sequences needs to (a) handle inputs of varying length, (b) remember earlier elements when processing later ones, and (c) share what it learns across positions, so a pattern learned at step 5 also works at step 50.

## 2. Time-series basics

Any data indexed by time is a time series. Before reaching for deep learning, it helps to know the vocabulary of classical forecasting:

- **Trend:** long-run upward or downward movement.
- **Seasonality:** a pattern that repeats at a fixed period (weekly, yearly).
- **Cyclic behaviour:** rises and falls without a fixed period (business cycles).
- **Noise:** what's left over.
- **Stationarity:** the mean and variance don't change over time. Many classical models (ARIMA) require it, and **differencing** (y_t − y_{t−1}) is the usual way to get it.
- **Autocorrelation:** how strongly a series correlates with its own past values.

Classical baselines worth knowing: the **naive forecast** (tomorrow = today), moving averages, exponential smoothing (Holt-Winters), and ARIMA/SARIMA. For daily stock prices, the naive forecast is famously hard to beat, which matters a great deal for interpreting results (section 12).

## 3. Why feedforward networks fall short

You *can* feed the last 30 days into a dense network as 30 separate inputs. But:

- The input size is fixed, so a sequence can't be longer or shorter.
- Each position has its own weights, so a pattern learned at days 1–5 must be relearned separately at days 20–25.
- There's no built-in notion that day 29 comes right after day 28.

An RNN fixes all three by processing **one step at a time** with the **same weights**, carrying a summary of the past forward.

## 4. The recurrent neuron

At each time step `t`, an RNN cell takes the current input `x_t` and its own previous output, the **hidden state** `h_{t−1}`:

```
h_t = tanh(W_x · x_t + W_h · h_{t−1} + b)
ŷ_t = W_y · h_t + b_y         (if an output is needed at this step)
```

- `h_t` is the network's **memory**: a fixed-size summary of everything it has seen so far.
- `W_x`, `W_h` and `b` are **shared across all time steps**, which is what lets an RNN handle any length.
- "Unrolling" the loop over time gives what looks like a very deep feedforward network, one layer per time step, all sharing weights.

**Shapes in Keras.** Input is `(batch, timesteps, features)`. In the project that's `(32, 30, 5)`: 30 days, each with Open/High/Low/Close/Volume. `SimpleRNN(50)` keeps a 50-number hidden state, and by default returns only the **last** hidden state, of shape `(batch, 50)`.

**Parameters.** A SimpleRNN with `u` units and `f` input features has `u·f + u·u + u` parameters: input weights, recurrent weights and bias.

## 5. Sequence problem shapes

| Shape | Example | Keras pattern |
| --- | --- | --- |
| Many-to-one | Sentiment of a review, **next-day price from 30 days** | `return_sequences=False` on the last RNN layer |
| One-to-many | Generate a caption from an image | feed the output back as the next input |
| Many-to-many, aligned | POS tag for every word | `return_sequences=True`, a dense layer at each step |
| Many-to-many, unaligned | Translation (lengths differ) | encoder-decoder (section 13) |

The stock project is many-to-one: one window of 30 days in, one number out.

## 6. Training: backpropagation through time

Training unrolls the network over the sequence, computes the loss, and backpropagates through every time step: **backpropagation through time (BPTT)**. Because the weights are shared, the gradient for `W_h` is the *sum* of its contributions at every step. Very long sequences are often cut into chunks (**truncated BPTT**) to save memory and time.

## 7. Vanishing and exploding gradients

The gradient that flows from step `t` back to step `t − k` passes through `W_h` (and the tanh derivative) `k` times. Roughly:

- If the repeated factor is **below 1**, the gradient shrinks exponentially: **vanishing**. The network can't learn that something 50 steps ago matters. In practice a simple RNN remembers about 10 steps.
- If it's **above 1**, the gradient blows up: **exploding**. Training becomes unstable and the loss turns into NaN.

Exploding gradients are fixed with **gradient clipping** (cap the gradient's norm). Vanishing gradients need a different architecture: the gated cells below.

A note for the project: it used `activation='relu'` inside SimpleRNN and LSTM. ReLU doesn't saturate, but it's unbounded, so the hidden state can grow step after step and gradients can explode. That's why tanh is the default for recurrent layers, and why the fast GPU (cuDNN) kernels only work with tanh.

## 8. LSTM

The **long short-term memory** cell (Hochreiter and Schmidhuber, 1997) adds a separate **cell state** `c_t`, a conveyor belt that runs through time with only small, controlled changes. Three **gates**, each a sigmoid layer outputting values between 0 ("block") and 1 ("let through"), decide what happens to it:

```
f_t = σ(W_f·[h_{t−1}, x_t] + b_f)        forget gate: what to erase from memory
i_t = σ(W_i·[h_{t−1}, x_t] + b_i)        input gate: what new information to write
c̃_t = tanh(W_c·[h_{t−1}, x_t] + b_c)     candidate values to write
c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t          update the cell state
o_t = σ(W_o·[h_{t−1}, x_t] + b_o)        output gate: what to reveal
h_t = o_t ⊙ tanh(c_t)                    new hidden state
```

Why it works: the cell state is updated by **addition**, not repeated multiplication. When the forget gate stays near 1, the gradient flows back along `c_t` almost unchanged, so information (and the gradient) can survive hundreds of steps.

An LSTM has four sets of weights (three gates plus the candidate), so about **4 times** the parameters of a SimpleRNN with the same number of units.

## 9. GRU

The **gated recurrent unit** (Cho et al., 2014) simplifies the LSTM:

```
z_t = σ(W_z·[h_{t−1}, x_t])                update gate: how much of the past to keep
r_t = σ(W_r·[h_{t−1}, x_t])                reset gate: how much of the past to use for the candidate
h̃_t = tanh(W·[r_t ⊙ h_{t−1}, x_t])
h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t
```

- There's no separate cell state: the hidden state does both jobs.
- It has two gates instead of three, so about **3 times** a SimpleRNN's parameters, and it's faster to train.
- Accuracy is usually comparable to LSTM. GRUs often do slightly better on smaller datasets because there's less to fit, which matches what the project's summary reports.

## 10. Stacking, bidirectional RNNs and dropout

- **Stacking.** Put RNN layers on top of each other for more capacity. Every layer except the last needs `return_sequences=True`, so the next layer receives a full sequence. The project's LSTM did this with two layers.
- **Bidirectional.** Run one RNN forwards and one backwards and combine them, so each step sees both past and future context. It's great for text tagging, but **not allowed for forecasting**, because the future isn't available at prediction time.
- **Dropout.** `dropout=` applies to the inputs and `recurrent_dropout=` to the hidden-state connections. Standard `Dropout` layers between RNN layers also work.

## 11. Framing a time series for supervised learning

Neural networks need (input, target) pairs, so the series is cut into **sliding windows**:

```
days:   d1 d2 d3 … d30 | d31
        └── X[0] ──────┘   y[0]
           d2 … d31    | d32
           └── X[1] ───┘   y[1]
```

Choices that matter:

- **Window length** (lookback): long enough to capture the relevant patterns, short enough to train on. The project used 30 trading days, about six weeks.
- **Stride:** how far the window moves each time. Stride 1 gives the most samples, but they overlap heavily.
- **Features:** univariate (just Close) or multivariate (OHLCV, plus other stocks or indices).
- **Target:** the raw price, the **return** (percentage change), or the direction (up or down). Prices are non-stationary and trend over years, so models trained on prices struggle when test prices fall outside the training range. Returns are much closer to stationary.
- **Scaling:** RNNs train better on scaled inputs. Fit the scaler on the **training portion only**. If you fit it on the full series, the min and max of future prices leak into training.
- **Inverse scaling:** to report errors in dollars, you must invert the scaling **of the target column specifically**. With a multi-column scaler, the prediction has to go back into the *same column position* it was scaled from. This is easy to get wrong, and the project shows what happens when you do (see the walkthrough).

## 12. Honest evaluation for time series

- **Never shuffle across time.** Train on the past and test on the future. The project correctly used a chronological 80/20 split.
- **Separate validation from test.** If you pick the number of units by looking at test-set loss, the test score is no longer an unbiased estimate.
- **Walk-forward validation.** Train on years 1–5 and test on year 6, then train on 1–6 and test on 7, and so on. This mimics real deployment and shows whether performance is stable over time.
- **Always compare with a naive baseline.** For next-day prices, "tomorrow's close = today's close" gets a very low RMSE because prices move little day to day. A model whose prediction looks like the actual series shifted by one day has usually just learned this baseline. Report your model's RMSE *next to* the naive RMSE.
- **Report errors in meaningful units.** RMSE in dollars, or MAPE in percent, so stocks at different price levels can be compared.

## 13. Encoder-decoder models and attention

For many-to-many problems where input and output lengths differ (translation, summarisation, multi-step forecasting), a **sequence-to-sequence** model uses:

- an **encoder** RNN that reads the input and compresses it into a context vector, its final hidden state
- a **decoder** RNN that generates the output one step at a time from that vector

The weak point is the **bottleneck**: one fixed-size vector has to hold everything about a long input. **Attention** (Bahdanau et al., 2014) removes it. At each decoder step, the model computes a relevance score between the current decoder state and *every* encoder hidden state, turns the scores into weights with softmax, and takes a weighted sum as that step's context. The decoder can "look back" at the relevant parts of the input instead of relying on one summary.

## 14. Transformers, and where RNNs stand today

The **Transformer** ("Attention Is All You Need", 2017) drops recurrence entirely. **Self-attention** lets every position attend directly to every other position in one step, with **positional encodings** to keep track of order. Because nothing has to be processed sequentially, training parallelises across the whole sequence on GPUs, and long-range dependencies are one step away instead of many. Transformers now dominate NLP (BERT, GPT and every modern LLM) and are increasingly used for time series too (Temporal Fusion Transformer, PatchTST, and pre-trained forecasting models).

RNNs still have a place: they're small, fast at inference, process streams one step at a time with constant memory, and are a solid baseline on modest datasets. Newer **state-space models** (S4, Mamba) revisit the recurrent idea with training that parallelises, so the line between RNNs and transformers is blurring again.

For tabular forecasting in industry, **gradient-boosted trees on lag features** (LightGBM or XGBoost) often beat deep models. They're worth trying before an LSTM.

---

Next: [how these ideas were used in the stock-price project →](2-project-walkthrough.md)
