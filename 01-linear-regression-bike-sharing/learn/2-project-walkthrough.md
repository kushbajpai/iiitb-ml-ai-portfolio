# How linear regression was used in the bike-sharing project

This walks through [bike_sharing_linear_regression.ipynb](../bike_sharing_linear_regression.ipynb) step by step and links each step back to the concept behind it in [1-concepts.md](1-concepts.md). Numbers are taken from the notebook's saved outputs.

## The business question

BoomBikes wanted to know **which factors drive daily bike demand, and by how much**. That makes this an *explanation* problem as much as a prediction problem: management needs coefficients it can act on, not a black box. This is why linear regression with careful statistical checks was the right choice (concepts §1).

## Step 1: Understand and clean the data

- **Data:** 730 days (2018–2019), one row per day, target `cnt` = total rentals.
- **Dropped columns, and why:**
  - `instant` is just a row index, and `dteday` is already captured by `yr`, `mnth` and `weekday`.
  - `casual` and `registered` add up to `cnt`. Keeping them would be **target leakage**: the model would "predict" demand from a breakdown of demand itself.
- **Missing values:** none, so no imputation was needed.
- **Decoding categories:** `season`, `mnth`, `weekday` and `weathersit` were stored as integer codes. They were mapped to labels ("Spring", "Jan", "Light Rain") so they could be dummy-encoded properly instead of being treated as numbers (§5).

## Step 2: Exploratory data analysis

- **Univariate:** count plots for categories, and histograms and box plots for numeric features, to see distributions and outliers.
- **Bivariate:** a pair plot and correlation heatmap of the numeric features, scatter plots of each against `cnt`, and bar plots of `cnt` by category. These showed demand rising with temperature, higher in 2019 than in 2018, and lower in bad weather.
- **Collinearity spotted early:** `temp` and `atemp` ("feels-like" temperature) were almost perfectly correlated. Keeping both would inflate their VIFs and make the coefficients meaningless (§7), so `atemp` was dropped and `temp` kept as the more direct measure.

## Step 3: Prepare the data for modelling

| Step | What was done | Concept |
| --- | --- | --- |
| Dummy encoding | `pd.get_dummies(..., drop_first=True)` on season, month, weekday and weather | Avoids the dummy-variable trap. The dropped level is the reference (§5) |
| Weather levels | Weather has 4 levels in the data dictionary, but "Heavy Rain" never occurs, so only 3 levels and 2 dummies appear | Check the data, not just the dictionary |
| Train/test split | 70/30 with `random_state=100` (510 train rows, 220 test rows) | Hold-out evaluation (§13) |
| Scaling | `MinMaxScaler` on `temp`, `hum`, `windspeed` and `cnt`. It's **fit on train only** and applied with `transform` to test | Prevents leakage. Min-max keeps the 0/1 dummies untouched (§5) |

After encoding there were about 28 candidate features: too many to inspect one by one, which leads to the next step.

## Step 4: Feature selection (hybrid: RFE, then manual)

**RFE first.** `RFE(LinearRegression(), n_features_to_select=21)` gave a 21-feature shortlist (§8).

**Then manual backward elimination with statsmodels OLS**, which, unlike scikit-learn, reports p-values, standard errors and the F-statistic (§6). Each iteration refit the model and recomputed VIFs:

| Iteration | Dropped | Reason |
| --- | --- | --- |
| 1 | — | Baseline on the 21 RFE features. All p < 0.05, but some VIFs were high |
| 2 | `weekday_Mon`, `weekday_Tue` | High VIF. They overlap with `workingday`, which carries the same information |
| 3 | `hum` | High VIF |
| 4 | `season_Summer`, `mnth_Aug`, `mnth_May`, `mnth_Jul` | p-values above 0.05 after the earlier drops |
| 5 | `season_Spring` | High VIF |

**A judgement call worth noting.** `temp` had the highest VIF at one point. Dropping it was tried, but R² fell to 76.2%, because temperature is the single strongest driver of demand. Instead, the correlated *seasonal* variable was dropped. This is the kind of reasoning that pure automation (RFE alone) can't do: VIF tells you features overlap, but domain sense tells you which one to keep.

## Step 5: The final model

13 features, every p-value below 0.05, every VIF below 5 (highest: `temp` at 4.73).

| Feature | Coefficient | Interpretation (cnt is min-max scaled) |
| --- | --- | --- |
| const | 0.251 | baseline demand |
| `temp` | **+0.410** | strongest driver: warmer days, more riders |
| `yr` | **+0.235** | 2019 much higher than 2018: the business is growing |
| `season_Winter` | +0.098 | winter higher than the reference season (fall), once temperature is accounted for |
| `mnth_Sep` | +0.066 | September is a strong month |
| `workingday` | +0.019 | slightly more rentals on working days (commuters) |
| `weathersit_Light Rain` | **−0.298** | rain or snow sharply cuts demand |
| `windspeed` | −0.160 | windy days are worse |
| `mnth_Jan` / `Feb` / `Dec` / `Nov` | −0.135 / −0.101 / −0.081 / −0.058 | the coldest months are weak |
| `weathersit_Mist Cloudy` | −0.077 | mist hurts a little |
| `holiday` | −0.076 | fewer rentals on holidays |

Model-level statistics: R² = 0.829, adjusted R² = 0.824, F-statistic = 184.7 (p ≈ 1.6e-180), Durbin–Watson = 2.009.

Because the features are scaled 0–1, coefficients can be compared directly: `temp` matters about 2.5 times as much as `windspeed`. Be careful with the dummies: `season_Winter` is positive only *relative to fall and after controlling for temperature*. It doesn't mean winter is the busiest season in raw terms.

## Step 6: Residual analysis

The assumptions were checked on the training residuals (§9):

- **Histogram of residuals:** roughly bell-shaped and centred on 0, so normality is reasonable. The summary shows some left skew (−0.68) and heavy tails (kurtosis 5.3), which come from a few days with unusually low demand.
- **Residuals vs fitted values:** a random cloud with no funnel, so homoscedasticity is reasonable.
- **Durbin–Watson ≈ 2.0:** no strong autocorrelation, which is reassuring for daily data.

## Step 7: Evaluation on the test set

The test set was scaled with the *training* scaler, reduced to the same 13 columns, and given the constant term. Then:

- **Test R² = 0.801** against train R² = 0.829. The small gap means the model generalises: it isn't overfitting.
- A `y_test` vs `y_pred` scatter plot showed a tight positive line.

## What this project shows about linear regression

1. **Explanation needs statistics, not just a score.** p-values, VIF and residual checks are what make the coefficients trustworthy enough to give to a business.
2. **Leakage is easy to miss.** Dropping `casual` and `registered`, and fitting the scaler on train only, were both necessary for an honest test score.
3. **Automation plus judgement beats either alone.** RFE narrowed the search, and human judgement (keep `temp`, drop correlated seasons) produced a better model.

## If I rebuilt it today

- **Ridge or lasso** (§12) to handle the correlated seasonal and monthly dummies without manual elimination, with λ tuned by cross-validation.
- **A squared temperature term** (§11), since demand likely drops on very hot days, a curve the current model can't represent.
- **k-fold cross-validation** (§13) instead of a single split, for a steadier estimate from only 730 rows.
- **Separate models for casual and registered riders.** They respond differently to holidays and weekends, which the combined `cnt` blurs.
- **A tree-based benchmark** (random forest or XGBoost) to measure how much accuracy the interpretable model gives up.

---

← [Concepts](1-concepts.md) · [Cheat sheet and self-check →](3-cheatsheet-and-questions.md)
