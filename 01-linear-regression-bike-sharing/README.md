# 01 · Bike-sharing demand with linear regression

**Notebook:** [bike_sharing_linear_regression.ipynb](bike_sharing_linear_regression.ipynb) · **Subjective answers:** [subjective_questions.pdf](subjective_questions.pdf)

**Learn the topic:** [concepts from scratch to advanced](learn/1-concepts.md) · [how it was used in this project](learn/2-project-walkthrough.md) · [cheat sheet and self-check](learn/3-cheatsheet-and-questions.md)

## Problem
BoomBikes, a US bike-sharing provider, lost revenue during COVID-19 and wanted to know which factors drive daily demand, so it could plan for the recovery.

## Data
The data is two years (2018–2019) of daily rental counts with weather and calendar features: 730 rows in `day.csv`. It comes from the UCI [Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (Capital Bikeshare, Washington D.C.) and was supplied with the course. The CSV isn't committed here. Fields are described in [data_dictionary.txt](data_dictionary.txt).

## Approach
1. EDA on the categorical and numeric features, plus correlations.
2. Dummy encoding (season, month, weekday, weather), min-max scaling and a 70/30 train/test split.
3. RFE to shortlist features, then backward elimination with statsmodels OLS until every p-value is below 0.05 and every VIF is below 5.
4. Residual analysis to check normality and homoscedasticity, then prediction on the test set.

## Result
| Metric | Value |
| --- | --- |
| Train R² | **0.829** (adjusted 0.824) |
| Test R² | **0.801** |

The final model has 13 features. Temperature (+0.41) and year (+0.23) are the strongest positive drivers. Light rain (−0.30), wind speed (−0.16) and the winter months pull demand down.

## What I'd do next
- Try regularised models (ridge or lasso) and a tree-based model to capture non-linear effects of temperature.
- Model registered and casual riders separately, since they respond differently to holidays.
