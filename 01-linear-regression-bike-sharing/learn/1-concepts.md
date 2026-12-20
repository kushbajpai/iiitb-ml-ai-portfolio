# Linear regression, from scratch to advanced

This guide builds linear regression up in layers: first the intuition, then the maths, then the statistics that tell you whether a model can be trusted, and finally the extensions (regularisation, gradient descent, model selection) that connect it to the rest of machine learning. [2-project-walkthrough.md](2-project-walkthrough.md) shows how each idea was used in the bike-sharing notebook.

Contents
1. [What regression is](#1-what-regression-is)
2. [Simple linear regression](#2-simple-linear-regression)
3. [How good is the fit? RSS, TSS and R-squared](#3-how-good-is-the-fit-rss-tss-and-r-squared)
4. [Multiple linear regression](#4-multiple-linear-regression)
5. [Preparing data: dummies and scaling](#5-preparing-data-dummies-and-scaling)
6. [Is a coefficient real? t-tests, p-values and the F-test](#6-is-a-coefficient-real-t-tests-p-values-and-the-f-test)
7. [Multicollinearity and VIF](#7-multicollinearity-and-vif)
8. [Feature selection: manual, RFE and hybrid](#8-feature-selection-manual-rfe-and-hybrid)
9. [The assumptions, and residual analysis](#9-the-assumptions-and-residual-analysis)
10. [Solving for the coefficients: normal equation vs gradient descent](#10-solving-for-the-coefficients-normal-equation-vs-gradient-descent)
11. [Beyond straight lines: transformations and polynomial terms](#11-beyond-straight-lines-transformations-and-polynomial-terms)
12. [Regularisation: ridge and lasso](#12-regularisation-ridge-and-lasso)
13. [Model selection and validation](#13-model-selection-and-validation)
14. [Where linear regression sits today](#14-where-linear-regression-sits-today)

---

## 1. What regression is

Supervised learning means learning a mapping from inputs `X` to a known output `y` using labelled examples. When `y` is a **continuous number** (a price, a demand count, a temperature) the task is **regression**. When `y` is a category it is **classification**.

Linear regression makes the simplest useful assumption: the output is a weighted sum of the inputs plus noise.

```
y = β0 + β1·x1 + β2·x2 + … + βp·xp + ε
```

- `β0` is the intercept: the predicted `y` when every `x` is 0.
- Each `βj` is a slope: how much `y` changes when `xj` goes up by one unit, **holding all other features fixed**.
- `ε` is everything the model can't explain.

Its strength is that it is *interpretable*. A business can read the coefficients directly ("each extra degree of temperature adds N rentals"), which is exactly why it was the right tool for BoomBikes.

## 2. Simple linear regression

With one feature, the model is a line: `ŷ = β0 + β1·x`. For each data point, the **residual** is the vertical gap between what happened and what the line predicts:

```
eᵢ = yᵢ − ŷᵢ
```

**Ordinary least squares (OLS)** chooses the line that minimises the **residual sum of squares**:

```
RSS = Σ (yᵢ − ŷᵢ)²
```

Squaring does two things: it stops positive and negative errors cancelling, and it punishes big misses more than small ones. Setting the derivatives of RSS to zero gives a closed form:

```
β1 = Σ (xᵢ − x̄)(yᵢ − ȳ) / Σ (xᵢ − x̄)²      (covariance of x and y ÷ variance of x)
β0 = ȳ − β1·x̄                              (the line always passes through the means)
```

A tiny example. Advertising spend (x) vs sales (y): (1, 3), (2, 5), (3, 7). The means are x̄ = 2, ȳ = 5. The numerator is (−1)(−2) + 0 + (1)(2) = 4, the denominator is 1 + 0 + 1 = 2, so β1 = 2 and β0 = 5 − 2·2 = 1. The fitted line is ŷ = 1 + 2x, and it fits these points perfectly.

## 3. How good is the fit? RSS, TSS and R-squared

RSS on its own is hard to read because it depends on the units of `y`. Compare it with a baseline that ignores `x` entirely and always predicts the mean:

```
TSS = Σ (yᵢ − ȳ)²            total variation in y
ESS = Σ (ŷᵢ − ȳ)²            variation the model explains
TSS = ESS + RSS              (true for OLS with an intercept)

R² = 1 − RSS / TSS
```

R² is the **share of the variation in `y` that the model explains**. 0 means no better than the mean, 1 means a perfect fit. In simple regression R² equals the squared correlation between `x` and `y`.

Other error metrics you'll see:

| Metric | Formula | Read it as |
| --- | --- | --- |
| MSE | RSS / n | average squared error |
| RMSE | √MSE | typical error, in the units of `y` |
| MAE | Σ|eᵢ| / n | typical error, less sensitive to outliers |

**The catch with R²:** it never goes down when you add a feature, even a useless one, because OLS can always set the new coefficient to zero. That's why multiple regression uses **adjusted R²**:

```
Adjusted R² = 1 − (1 − R²) · (n − 1) / (n − p − 1)
```

where `n` is the number of rows and `p` the number of features. It only rises if a new feature improves the fit by more than you'd expect from chance.

## 4. Multiple linear regression

Real outcomes have many drivers. In matrix form, with `X` an n × (p+1) matrix whose first column is all ones (for the intercept):

```
ŷ = Xβ          and OLS minimises   ‖y − Xβ‖²
```

The interpretation changes in one important way: `βj` is now the effect of `xj` **with the other features held constant**. That's powerful, but it also creates new problems that simple regression doesn't have:

- **Overfitting.** More features give more freedom to fit noise. Training R² goes up while performance on new data goes down.
- **Multicollinearity.** If two features move together (temperature and "feels-like" temperature), the model can't tell which one deserves the credit, and their coefficients become unstable (section 7).
- **Feature selection.** You now have to decide which features to keep (section 8).

## 5. Preparing data: dummies and scaling

### Categorical variables

A regression needs numbers, but a number like `season = 1, 2, 3, 4` would imply that winter is "four times" spring. Instead, create **dummy (one-hot) variables**: one 0/1 column per level.

For a variable with `k` levels you only need `k − 1` dummies. The dropped level becomes the **reference category**, and every other dummy's coefficient is read *relative to it*. Keeping all `k` creates perfect multicollinearity, because the columns always add up to 1, which duplicates the intercept. This is the "dummy variable trap", and `pd.get_dummies(..., drop_first=True)` avoids it.

Binary variables that are already 0/1 (holiday, working day, year) need no change.

### Scaling

Scaling doesn't change the predictions of plain OLS, but it matters for three reasons:

1. **Comparable coefficients.** After scaling, the size of a coefficient reflects its importance, not its units.
2. **Faster, more stable optimisation** when gradient descent is used.
3. **Regularisation** penalises coefficient size, so features must be on the same scale for the penalty to be fair.

The two common methods:

| Method | Formula | Range | Note |
| --- | --- | --- | --- |
| Min-max (normalisation) | (x − min) / (max − min) | [0, 1] | keeps 0/1 dummies intact, sensitive to outliers |
| Standardisation | (x − mean) / std | centred on 0 | better when there are outliers |

**The golden rule:** fit the scaler on the training data only (`fit_transform`), then apply that same scaler to the test data (`transform`). Fitting on the full data lets information from the test set leak into training.

## 6. Is a coefficient real? t-tests, p-values and the F-test

A coefficient estimated from a sample could be non-zero by luck. Hypothesis testing asks whether the data is strong enough to reject "this feature has no effect".

For each coefficient:

- Null hypothesis H₀: βj = 0. Alternative H₁: βj ≠ 0.
- Test statistic: `t = β̂j / SE(β̂j)`, the estimate divided by its standard error.
- Under H₀ this follows a **t-distribution** with n − p − 1 degrees of freedom. It's a t-distribution and not a normal one because the error variance is itself estimated from the data, which adds uncertainty.
- The **p-value** is the probability of seeing a t at least this extreme if H₀ were true. If p < 0.05 (the usual significance level), the feature is treated as significant.

The **F-test** asks the same question for the model as a whole: "are all the slopes zero?" A large F-statistic with a tiny p-value means the model explains something real.

Two warnings:

- A significant p-value says the effect is probably not zero. It doesn't say the effect is large or causal.
- p-values assume the model's assumptions hold (section 9). If the residuals misbehave, the p-values can be wrong.

## 7. Multicollinearity and VIF

When features are correlated with each other, the model can produce coefficients that swing wildly between samples, flip sign, or look insignificant even though the features matter together. Predictions may still be fine, but interpretation breaks.

A correlation heatmap only catches pairs. The **variance inflation factor** catches a feature that is explained by a *combination* of others. For feature `j`, regress it on all the other features and take that regression's R²ⱼ:

```
VIFⱼ = 1 / (1 − R²ⱼ)
```

| VIF | Reading |
| --- | --- |
| 1 | no correlation with the other features |
| below 5 | usually acceptable (the rule used in the project) |
| 5 to 10 | worth investigating |
| above 10 | serious multicollinearity |

The usual fixes are to drop one of the overlapping features, combine them, or use ridge regression, which handles correlated features gracefully.

## 8. Feature selection: manual, RFE and hybrid

- **Manual (backward elimination).** Start with everything, then repeatedly drop the worst feature: high p-value (not significant) or high VIF (redundant). Refit after every drop, because removing one feature changes the others' statistics.
- **Automated.** Forward selection, backward selection, or criteria such as AIC/BIC, which reward fit but penalise complexity.
- **Recursive feature elimination (RFE).** Fit a model, rank features by the size of their coefficients, drop the weakest, and repeat until `k` features remain. It's fast but blind to statistics like p-values and VIF.
- **Hybrid (what the project did).** Use RFE to cut a large feature set down to a manageable shortlist, then use manual elimination on p-values and VIF to finish. This combines speed with statistical judgement.

## 9. The assumptions, and residual analysis

OLS gives the best linear unbiased estimates, with trustworthy p-values and confidence intervals, only when these hold:

1. **Linearity.** The relationship between the features and `y` is linear.
2. **Independence.** Errors are independent of each other. Time-ordered data often breaks this, and the Durbin–Watson statistic (≈2 is good) checks it.
3. **Homoscedasticity.** Errors have constant variance across the range of predictions.
4. **Normality of errors.** Residuals are roughly normally distributed. This matters for inference, less for prediction.
5. **No perfect multicollinearity** among the features.

Note that the assumption is about the **errors**, not about `X` or `y` being normally distributed.

You check them by looking at the residuals of the fitted model:

| Plot | Healthy | Problem |
| --- | --- | --- |
| Histogram or Q-Q plot of residuals | bell-shaped, centred at 0 | skewed or heavy tails |
| Residuals vs fitted values | a random cloud around 0 | a funnel (heteroscedasticity) or a curve (non-linearity) |
| Residuals vs time or index | no pattern | waves or trends (autocorrelation) |

## 10. Solving for the coefficients: normal equation vs gradient descent

There are two ways to find β.

**The normal equation** is the closed-form answer you get by setting the gradient of RSS to zero:

```
β = (XᵀX)⁻¹ Xᵀy
```

It's exact and needs no tuning, but inverting XᵀX costs roughly O(p³) for p features, and it fails or becomes unstable when XᵀX is singular or nearly so, which is exactly what perfect or strong multicollinearity causes. A matrix with determinant 0 has no inverse.

**Gradient descent** is iterative. Picture the cost `J(β) = (1/n)·Σ(yᵢ − ŷᵢ)²` as a bowl, and walk downhill:

```
repeat:
    gradient = (2/n) · Xᵀ (Xβ − y)
    β = β − α · gradient          α = learning rate
```

- Too small an α means slow progress. Too large and it overshoots and diverges.
- For linear regression the bowl is convex, so there's one global minimum and gradient descent will find it.
- **Batch** GD uses all rows per step, **stochastic** GD one row, and **mini-batch** GD a small batch: the usual compromise.
- It scales to millions of rows and many features, and it extends naturally to regularised models and neural networks.

A from-scratch version in NumPy:

```python
import numpy as np

def fit_gd(X, y, lr=0.1, epochs=1000):
    X = np.c_[np.ones(len(X)), X]          # add intercept column
    beta = np.zeros(X.shape[1])
    for _ in range(epochs):
        grad = (2 / len(X)) * X.T @ (X @ beta - y)
        beta -= lr * grad
    return beta

X = np.array([[1.0], [2.0], [3.0]]); y = np.array([3.0, 5.0, 7.0])
print(fit_gd(X, y))   # ≈ [1. 2.]  -> ŷ = 1 + 2x, same as the closed form in section 2
```

This is the same algorithm that trains the neural networks in projects 02 and 03. Only the model and the loss change.

## 11. Beyond straight lines: transformations and polynomial terms

"Linear" regression is linear in the **coefficients**, not necessarily in the features. You can still model curves:

- **Polynomial terms**: add `x²`, `x³`. Demand often rises with temperature and then falls when it gets too hot, which is a curve a squared term can capture.
- **Log transforms**: `log(y)` for skewed targets such as prices, which turns multiplicative effects into additive ones. Logs only work for positive values, so use `log(1 + x)` when zeros are possible.
- **Interaction terms**: `x1 · x2`, when the effect of one feature depends on another (for example, temperature matters more on working days).

The more terms you add, the more you risk overfitting, which is what regularisation addresses.

## 12. Regularisation: ridge and lasso

The **bias–variance trade-off**: a simple model may miss real patterns (high bias, underfitting), while a complex model may memorise noise (high variance, overfitting). Regularisation deliberately adds a little bias to cut variance by penalising large coefficients:

```
Ridge (L2):  minimise  RSS + λ · Σ βj²
Lasso (L1):  minimise  RSS + λ · Σ |βj|
Elastic Net: a mix of both
```

| | Ridge | Lasso |
| --- | --- | --- |
| Effect | shrinks all coefficients towards 0 | can set coefficients exactly to 0 |
| Feature selection | no | yes, built in |
| Correlated features | shares weight between them, stable | tends to pick one arbitrarily |
| Closed form | yes: β = (XᵀX + λI)⁻¹Xᵀy, which is always invertible | no, solved iteratively |

`λ` (called `alpha` in scikit-learn) controls the strength: 0 gives plain OLS, and a very large value shrinks everything to zero. Choose it with cross-validation, and always scale the features first.

## 13. Model selection and validation

- **Train/test split.** Train on one part (70% in the project), evaluate once on data the model has never seen. A large gap between train and test scores signals overfitting.
- **Validation set.** If you tune choices (λ, which features to keep), tune them on a validation set, not the test set. Otherwise the test score is optimistic.
- **k-fold cross-validation.** Split the training data into k folds, train on k − 1 and validate on the remaining one, rotate, and average. It gives a more reliable estimate from limited data.
- **Occam's razor.** Between two models that perform about the same, prefer the simpler one. It generalises better and is easier to explain.
- **Information criteria.** AIC and BIC score a model on fit minus a complexity penalty. Lower is better, and BIC penalises extra features more heavily.

## 14. Where linear regression sits today

Linear regression is still the first model to try on tabular regression problems. It's a strong, explainable baseline, and it's the foundation for logistic regression (classification), generalised linear models (counts, rates), and neural networks (a single neuron with no activation is a linear regression). More flexible models, such as tree ensembles (random forest, gradient boosting/XGBoost), usually predict better on non-linear data but give up the clean coefficient-level explanations. A good habit is to build the linear model first, then check whether a complex model beats it by enough to justify the loss of interpretability.

---

Next: [how these ideas were used in the bike-sharing project →](2-project-walkthrough.md)
