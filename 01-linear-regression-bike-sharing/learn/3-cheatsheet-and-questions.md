# Linear regression: cheat sheet and self-check

## Formulas at a glance

| Idea | Formula |
| --- | --- |
| Model | ŷ = β0 + β1x1 + … + βpxp |
| Residual | e = y − ŷ |
| RSS | Σ(y − ŷ)² |
| TSS | Σ(y − ȳ)² |
| R² | 1 − RSS/TSS |
| Adjusted R² | 1 − (1 − R²)(n − 1)/(n − p − 1) |
| RMSE | √(RSS/n) |
| Simple-regression slope | Σ(x − x̄)(y − ȳ) / Σ(x − x̄)² |
| Normal equation | β = (XᵀX)⁻¹Xᵀy |
| Gradient step | β ← β − α · (2/n)Xᵀ(Xβ − y) |
| t-statistic | β̂ / SE(β̂) |
| VIF | 1 / (1 − R²ⱼ) |
| Ridge | RSS + λΣβ² |
| Lasso | RSS + λΣ|β| |

## The workflow used in the project

```
load → drop IDs / leaky columns → EDA (uni, bi, multivariate)
     → dummy-encode categoricals (drop_first) → train/test split
     → fit scaler on train, transform test
     → RFE shortlist → OLS → drop by p-value / VIF → repeat
     → residual analysis → predict test → R² on test
```

## statsmodels vs scikit-learn

| | statsmodels `OLS` | scikit-learn `LinearRegression` |
| --- | --- | --- |
| Intercept | add it yourself with `sm.add_constant` | added automatically |
| Output | full summary: p-values, SE, F, AIC/BIC, Durbin–Watson | coefficients and predictions only |
| Best for | inference and explanation | pipelines, RFE, cross-validation |

## Self-check questions

Try answering each one before opening it.

<details><summary>1. Why does R² always increase when you add a feature, and what fixes that?</summary>

OLS can always set the new coefficient to zero, so the fit can't get worse on training data. Adjusted R² adds a penalty for each extra feature, so it only rises if the feature helps more than chance would.
</details>

<details><summary>2. Why drop one dummy per categorical variable?</summary>

All k dummies always add up to 1, which exactly duplicates the intercept column. That's perfect multicollinearity, and XᵀX can't be inverted. The dropped level becomes the reference that the other coefficients are compared against.
</details>

<details><summary>3. In the project, why were `casual` and `registered` removed?</summary>

They add up to the target `cnt`. Keeping them would leak the answer into the features and give a meaningless, near-perfect fit.
</details>

<details><summary>4. What does a VIF of 10 mean?</summary>

R²ⱼ = 0.9: 90% of that feature's variance is explained by the other features, so its coefficient's variance is inflated tenfold compared with having no correlation.
</details>

<details><summary>5. `temp` had the highest VIF. Why wasn't it dropped?</summary>

Dropping it cut R² from about 83% to 76%. Temperature is the main driver of demand, so a correlated seasonal dummy was dropped instead. VIF flags overlap, but deciding which overlapping feature to keep needs domain judgement.
</details>

<details><summary>6. Which assumption is about the errors being normal, and does it matter for prediction?</summary>

Normality of residuals. It mainly matters for inference (p-values and confidence intervals). Point predictions can still be good when it's mildly violated.
</details>

<details><summary>7. What does a funnel shape in the residuals vs fitted plot mean, and how would you fix it?</summary>

Heteroscedasticity: error variance grows with the prediction. Options are transforming the target (for example a log), weighted least squares, or robust standard errors.
</details>

<details><summary>8. When would you use gradient descent instead of the normal equation?</summary>

With many features (inversion is O(p³)), with very large datasets, when XᵀX is close to singular, or when using penalties such as lasso that have no closed form.
</details>

<details><summary>9. Ridge or lasso: which one can do feature selection, and why?</summary>

Lasso. The L1 penalty has corners at zero, so the optimum often lands exactly on βj = 0. Ridge's L2 penalty shrinks coefficients smoothly but rarely makes them exactly zero.
</details>

<details><summary>10. Why fit the scaler only on the training set?</summary>

Fitting on all the data uses the test set's min/max (or mean/std), which leaks information about the test set into training and makes the test score optimistic.
</details>

<details><summary>11. Train R² is 0.83 and test R² is 0.80. What does that tell you?</summary>

The model generalises well: the small gap means little overfitting. A large gap (say 0.95 train and 0.6 test) would signal overfitting.
</details>

<details><summary>12. Does a significant coefficient mean the feature causes the outcome?</summary>

No. It means the association is unlikely to be zero given the model. Causation needs a study design, such as an experiment or A/B test, or a causal-inference method.
</details>

## Where this sits in the programme

- **Course:** Machine Learning 1, Module 1 (linear regression), Module 2 (the bike-sharing assignment) and Module 6 (model selection). Machine Learning 2, Module 1 (advanced regression and regularisation).
- **Live sessions:** introduction to ML and linear regression, live coding on simple and multiple regression, gradient descent, the pre-assignment session, model selection (theory and Python demo), and advanced regression.

## Further reading

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapters 3 and 6. Free at [statlearning.com](https://www.statlearning.com/).
- Bishop, *Pattern Recognition and Machine Learning*, chapter 3, for the probabilistic view of linear models.
- [statsmodels OLS documentation](https://www.statsmodels.org/stable/regression.html)
- [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html), including ridge, lasso and elastic net.

---

← [Project walkthrough](2-project-walkthrough.md) · [Back to project README](../README.md)
