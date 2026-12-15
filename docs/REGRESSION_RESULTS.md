# Predicting 90-day customer spending

**ETAI Final Project · Regression results and model choice · 14 December 2026**

> **Historical comparison.** These scores and explanations describe the earlier regression implementation. See the [current regression guide](REGRESSION_GUIDE.md) for updated results with the shared classifier preprocessing and spend-specific feature selection.

## Which model performed best in the earlier experiment?

**Ridge with the 11 historical inputs in `shared_annual_imputation`** minimised average annual error in euros in this experiment. Its mean absolute error was **€1,318.26** across six complete validation years. It used fewer inputs and beat the 29-feature Ridge in five of six years, by €26.92 per purchase on average across years.

**Ridge performed best among the 29-feature models in this experiment.** It had the lowest mean MAE and RMSE and the highest mean R² of the four models tested with those inputs. Its MAE lead over Random Forest was only €1.44. The current implementation uses a new preprocessing pipeline and fits a selector inside each fold.

### Results for all ten configurations

Each row summarises the same 2,271 purchases with known future spending from 2019 through 2024. The table ranks models by mean yearly MAE. The last column gives each purchase equal weight instead of each year.

| Model | Inputs | MAE (€) | RMSE (€) | R² | MAE SD (€) | Pooled MAE (€) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 11 history | **1,318.26** | 2,116.41 | 0.3849 | 167.38 | 1,320.17 |
| Ridge | 15 with basket | 1,320.01 | **2,096.58** | **0.3898** | 173.17 | **1,319.81** |
| Ridge | 11 lifetime | 1,333.36 | 2,097.91 | 0.3882 | 165.34 | 1,332.79 |
| Ridge | 29 group | 1,345.17 | 2,121.60 | 0.3771 | 178.02 | 1,342.31 |
| Random Forest | 29 group | 1,346.61 | 2,167.28 | 0.3702 | 192.36 | 1,351.17 |
| Random Forest | 11 lifetime | 1,347.39 | 2,183.10 | 0.3584 | 159.16 | 1,348.75 |
| Gradient Boosting | 29 group | 1,374.52 | 2,190.12 | 0.3557 | 163.11 | 1,375.05 |
| Gradient Boosting | 11 lifetime | 1,386.31 | 2,189.12 | 0.3492 | 139.26 | 1,385.94 |
| Decision Tree | 11 lifetime | 1,411.27 | 2,256.23 | 0.3094 | 106.39 | 1,408.20 |
| Decision Tree | 29 group | 1,439.41 | 2,287.94 | 0.2924 | 152.85 | 1,438.56 |

The two leading configurations are close. The 15-feature version had a mean yearly MAE €1.75 higher than the 11-history model but gave the lowest RMSE and the highest R². It also edged ahead on pooled MAE by €0.37. These differences are small enough that the choice of metric matters. The 11-feature model is simpler and meets the project's stated MAE criterion.

For perspective, predicting the median spend from each year's training set produced a mean annual MAE of €1,704.70. The recommended Ridge reduced that error by **€386.44, or 22.7%**. It beat the median baseline in five years. In 2020, the median's MAE was €1,295.18 and Ridge's was €1,394.26.

### Reading the numbers

- **MAE** gives the average absolute miss in euros. Lower is better. It treats an overestimate and an underestimate of the same size equally.
- **RMSE** gives larger misses more influence. A model can have a lower RMSE even if its typical absolute error is higher.
- **R²** compares squared errors with predicting that validation year's mean. Higher is better. A negative value means the mean would have done better. A mean annual R² of 0.3849 is neither a percentage accuracy score nor a single R² over all years.
- **MAE SD** measures how much the six annual MAEs varied. A stable model can still make consistently large errors. For example, the 11-lifetime Decision Tree had the smallest spread but the second-highest mean error.

## What was predicted and how it was tested

For a purchase made today, the classifier estimates whether the customer will purchase again within 90 days. The regressor estimates total spending on those later purchases, conditional on a return. At prediction time it runs only for IDs the classifier flags as positive. The scores below measure regression on actual returners with observed spend. They do not measure errors introduced by the classifier.

### Past spending and future spending

`spend_90d` covers the previous 90 days. The target `spend_next_90d` covers the next 90 days. For purchase **10003981** on 27 January 2018, six earlier transactions totalled €3,274.94. Five later purchases totalled €2,502.77. Only the earlier total was available as a predictor. The current €1,252.99 purchase belongs to neither total. Both fitted models exclude the future target and the observed return flag from their features.

### Dates and sample sizes

Of 6,534 raw purchases, 6,469 had usable dates. Of these, 3,621 were followed by a return and 3,425 also had an observed spend. The other 196 returning purchases had unknown spend. The pipeline learned preprocessing statistics from all eligible purchases in each training window and fitted the spending model only on labelled returners.

Training starts on 11 July 2015. Each fold uses only earlier purchases and excludes the 90 days immediately before 1 January of the validation year. The last column shows the first and last eligible purchases in that year, in month-day order.

| Year | Last training date | Training labels | Scored purchases | Scored period |
| --- | ---: | ---: | ---: | ---: |
| 2019 | 2018-10-02 | 1,006 | 331 | 01-01 to 12-31 |
| 2020 | 2019-09-28 | 1,362 | 393 | 01-03 to 12-28 |
| 2021 | 2020-10-02 | 1,706 | 419 | 01-03 to 12-31 |
| 2022 | 2021-10-02 | 2,159 | 295 | 01-01 to 12-27 |
| 2023 | 2022-10-02 | 2,503 | 430 | 01-01 to 12-31 |
| 2024 | 2023-10-02 | 2,867 | 403 | 01-01 to 12-31 |

A new model was fitted for each year. For example, the 2024 scores use 403 validation purchases and a model trained through 2 October 2023. The models delivered for prediction were refitted later using all eligible data. The 2024 scores belong to the validation fits.

### How missing values were handled

Both Ridge versions use the group's temporal imputation rules and robust scaling. Missing or incoherent annual spending is estimated from six-month spending plus the historical median difference between annual and six-month spending. The estimate uses customer history when available, falls back to earlier customers' pooled history, and cannot exceed known lifetime spend. New customers receive specific defaults. Same-day observations are kept together when calculating expanding statistics. The pipeline learns its caps, imputations and scaling within each training window.

## Which features helped?

The four feature sets have different contents. Two happen to contain 11 inputs.

| Label | Configuration | Inputs |
| --- | --- | --- |
| 11 history | `shared_annual_imputation` | Recency, tenure, prior purchase count, purchase counts over 30, 90 and 180 days, spend over 30, 90, 180 and 365 days, and an annual-spend missingness flag. |
| 11 lifetime | `without_current_basket` | The same ten numeric inputs with lifetime spend in place of the missingness flag. |
| 15 with basket | `all_predictors` | The 11 lifetime inputs plus the current purchase amount, cost, line count and invoice count. |
| 29 group | `group_numeric_29` | The group's original numeric list, including basket values, historical statistics, ratios, calendar fields and customer history flags. It excludes categorical encodings and the classifier's repurchase-rate feature. |

The two main sets share six predictors. Moving to 29 changes which inputs are present, including some of the shorter spending windows. Performance differences reflect the whole choice of inputs. The comparison cannot isolate the effect of adding 18 variables or of changing imputation alone.

### Ridge with 11 historical inputs versus 29 group inputs

MAEs are in euros. The last column shows the size of the advantage calculated from unrounded scores.

| Year | 11 history MAE | 29 group MAE | 11 history R² | 29 group R² | Lower MAE by |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019 | **1,577.02** | 1,645.43 | 0.2612 | 0.2105 | 11 by €68.41 |
| 2020 | **1,394.26** | 1,422.11 | 0.0955 | 0.0762 | 11 by €27.84 |
| 2021 | **1,368.50** | 1,378.85 | 0.4897 | 0.4807 | 11 by €10.36 |
| 2022 | **1,090.30** | 1,183.24 | 0.4961 | 0.4613 | 11 by €92.94 |
| 2023 | **1,255.96** | 1,265.66 | 0.4790 | 0.4828 | 11 by €9.70 |
| 2024 | 1,223.51 | **1,175.75** | 0.4881 | 0.5514 | 29 by €47.76 |

The 11-feature model had its largest advantage in 2022. In 2023 its MAE was lower while its R² was slightly lower too, which means the 29-feature model did better on squared error. The 2024 result clearly favoured 29 inputs on both measures. Across all six years the 11-feature model reduced average annual MAE by 2.0% relative to the 29-feature version.

Both Ridge versions in this comparison used the same imputation strategies. The 11-history model can still use lifetime spending to check annual-spend consistency even though the final regression does not receive lifetime spend as an input.

## Comparing the four models on 29 inputs

All four used the same rows, transformations, chronological splits and tuning budget. Bold values show the lowest MAE in euros within each year.

| Year | Ridge | Random Forest | Gradient Boosting | Decision Tree |
| --- | ---: | ---: | ---: | ---: |
| 2019 | 1,645.43 | **1,567.27** | 1,585.79 | 1,688.13 |
| 2020 | 1,422.11 | **1,299.09** | 1,324.19 | 1,310.43 |
| 2021 | **1,378.85** | 1,379.99 | 1,427.47 | 1,473.44 |
| 2022 | 1,183.24 | **1,165.68** | 1,267.17 | 1,330.35 |
| 2023 | **1,265.66** | 1,557.31 | 1,502.71 | 1,527.21 |
| 2024 | 1,175.75 | **1,110.34** | 1,139.78 | 1,306.89 |

**Ridge** fits a linear relationship and shrinks the coefficients to limit sensitivity to individual predictors. It won 2021 by only €1.13 over Random Forest, then won 2023 by €291.64. Those two years outweighed its losses in the other four. It also had the lowest mean RMSE in this group, €2,121.60.

**Random Forest** averages many trees. It had the lowest MAE in 2019, 2020, 2022 and 2024. Across those four years its advantages over Ridge totalled €284.15. Its 2023 shortfall alone was larger than that. Removing 2023 from the average would put Random Forest ahead by €56.60 per year. This sensitivity makes the €1.44 six-year margin weak evidence of a lasting difference.

![Annual MAE differences. The 11-feature Ridge beat the 29-feature Ridge in five years. On 29 inputs, the large Ridge advantage in 2023 outweighed four smaller Random Forest wins.](regression_annual_differences.png)

**Gradient Boosting** fits successive trees to correct errors left by earlier trees. It achieved the best 2024 RMSE and R². Its relatively high errors in 2021–2023 put it third for six-year MAE.

**Decision Tree** splits customers into groups and predicts a value for each group. Its 2020 MAE was only €11.34 behind Random Forest, but it never led on yearly MAE. It had the highest six-year MAE and RMSE and the lowest average R² among the four.

### How tuning worked

Each model had ten Optuna trials per outer year. Trials used earlier years inside the training period. The inner search weighted each year's MAE by its number of eligible validation purchases. The outer comparison then gave equal weight to the six annual scores. All models used the same 90-day gap. The following table gives the selected settings for the 29-feature runs, rounded for readability.

| Year | Ridge α | Forest trees / share / leaf | Boost trees / rate / depth / leaf | Tree depth / leaf |
| --- | ---: | ---: | ---: | ---: |
| 2019 | 273.24 | 115 / 0.922 / 29 | 149 / 0.0378 / 1 / 29 | 5 / 54 |
| 2020 | 218.46 | 179 / 0.705 / 14 | 188 / 0.0265 / 2 / 31 | 12 / 57 |
| 2021 | 903.75 | 188 / 0.645 / 14 | 167 / 0.0251 / 1 / 13 | 12 / 22 |
| 2022 | 560.98 | 165 / 0.552 / 26 | 95 / 0.0270 / 3 / 39 | 3 / 45 |
| 2023 | 790.56 | 122 / 0.987 / 22 | 81 / 0.1187 / 3 / 36 | 3 / 75 |
| 2024 | 368.38 | 273 / 0.724 / 15 | 104 / 0.0980 / 1 / 17 | 2 / 59 |

For Ridge, a higher α means stronger shrinkage. For the forest, share is the fraction of features considered at each split. In boosting, rate is the learning rate. Depth limits how many splits a tree can make along a path. Leaf gives the minimum number of training examples in a terminal node. The exact values and inner scores are in the [full tuning results](../results/regression_29_models/all_folds.csv).

## What the two most recent periods tell us

### 2024 was the last complete validation year

| Model | Inputs | MAE (€) | RMSE (€) | R² |
| --- | --- | ---: | ---: | ---: |
| Random Forest | 29 group | **1,110.34** | 1,950.82 | 0.5712 |
| Gradient Boosting | 29 group | 1,139.78 | **1,915.68** | **0.5865** |
| Ridge | 29 group | 1,175.75 | 1,995.53 | 0.5514 |
| Ridge | 11 history | 1,223.51 | 2,131.55 | 0.4881 |
| Decision Tree | 29 group | 1,306.89 | 2,214.75 | 0.4474 |

Random Forest saved **€65.40** in MAE relative to the 29-feature Ridge. Gradient Boosting had the strongest fit on large errors, with RMSE €35.15 below Random Forest. Its R² of 0.5865 applies to 2024 alone. No single model won every metric. These outcomes have already informed the comparison, so 2024 cannot serve as a fresh independent test.

### Early 2025 is a diagnostic

The available period covers 3 January to 15 February. Of 78 purchases, 49 were followed by a return and only 25 had recorded future spending. Those 25 purchases came from 23 customers. The models trained through 1 October 2024 using 3,311 labelled returns. No 2025 scores enter the six-year ranking.

| Model | Inputs | MAE (€) | RMSE (€) | R² |
| --- | --- | ---: | ---: | ---: |
| Random Forest | 29 group | **874.62** | **1,067.13** | **-0.9734** |
| Decision Tree | 29 group | 896.40 | 1,250.46 | -1.7098 |
| Gradient Boosting | 29 group | 959.06 | 1,100.61 | -1.0992 |
| Ridge | 29 group | 1,081.61 | 1,432.01 | -2.5537 |
| Ridge | 11 history | 1,145.82 | 1,369.87 | -2.2520 |

Random Forest had the lowest error in this small sample. Every R² was negative. Mean observed spend was €770.53, compared with €2,148.90 in 2024, and the 2025 sample had much less variation. A smaller error in euros can therefore coincide with a worse R². Missing spending for 24 of the 49 returners also limits how representative this sample is. The later test purchases have no published outcomes in the project.

## What SHAP and LIME explain

Both fitted Ridge models were explained on the same random sample of 150 labelled purchases, with seed 42. SHAP used 50 of those rows as its reference. These are descriptions of fitted models on historical data. They do not establish causal effects or provide new validation scores.

### Most influential inputs

Mean absolute SHAP values measure how far an input moves the raw prediction from the reference value on average, in either direction. A larger value indicates greater influence in this sample.

| Rank | 11 history | Mean absolute SHAP | 29 group | Mean absolute SHAP |
| ---: | --- | ---: | --- | ---: |
| 1 | Spend in 365 days | €1,095.73 | Spend in 365 days | €568.96 |
| 2 | Purchases in 180 days | €320.65 | Lifetime spend | €407.99 |
| 3 | Spend in 90 days | €199.84 | Spend in 90 days | €156.23 |
| 4 | Spend in 30 days | €190.82 | Prior purchase count | €146.85 |
| 5 | Purchases in 30 days | €150.69 | Purchases in 365 days | €133.48 |

Annual spending dominated both models. In the 29-feature version, annual and lifetime spending together accounted for 42.5% of the sum of mean absolute SHAP values. They contain overlapping information, so their individual ranks depend on what else is in the model. The share does not measure variance explained.

### One purchase explained

For purchase 10003981, the observed spend over the following 90 days was **€2,502.77**. This row was part of the final training data. It illustrates how a prediction was formed.

| Explanation | Ridge with 11 history | Ridge with 29 group |
| --- | ---: | ---: |
| SHAP reference prediction | €2,012.56 | €1,982.75 |
| Sum of feature contributions | +€134.74 | −€154.33 |
| Ridge prediction | €2,147.30 | €1,828.42 |
| Amount underestimated | €355.47 | €674.35 |
| LIME approximation | €1,774.24 | €2,263.23 |
| LIME local R² | 0.1524 | 0.1284 |

In the 11-feature model, the 180-day purchase count contributed −€520.61 and recent 90-day spend contributed +€213.50. In the 29-feature model, lifetime spend contributed −€294.31 and purchase month −€241.04. Recent spend and tenure added €166.91 and €165.13. Annual spend contributed only €1.34 to this particular 29-feature prediction because its value was close to the reference average.

### How closely the explanations matched Ridge

SHAP reconstructed both raw Ridge outputs to numerical precision across all 150 rows. The deployed predictor floors negative estimates at zero. That changes one of the 150 raw output values for the 29-feature model and none for the 11-feature model.

LIME fitted a simpler local model using 5,000 perturbed examples per purchase. Its R² measures how closely that approximation follows Ridge around a purchase. It answers a different question from the predictive R² measured against actual future spending.

| LIME diagnostic | 11 history | 29 group |
| --- | ---: | ---: |
| Mean local R² | 0.3058 | 0.2931 |
| Median local R² | 0.2411 | 0.2208 |
| Local R² below 0.5 | 112 of 150 | 121 of 150 |
| Median absolute gap to raw Ridge | €223.07 | €252.21 |
| Mean absolute gap to raw Ridge | €498.41 | €433.95 |

For the example above, all 12 LIME feature directions on the 29-feature model agreed with SHAP, but the approximation exceeded Ridge by €434.81. Use SHAP for euro contributions. Treat LIME as a secondary check on direction, particularly when its local R² is low.

## Previous fitted models

**Lowest MAE in the earlier run** — Ridge with 11 history inputs and [its 810 predictions](../results/ridge_11_vs_29/predictions_ridge_shared_annual_11.csv).

**Earlier default** — Ridge with 29 group inputs and [its 810 predictions](../results/regression_29_models/predictions.csv).

Both saved pipelines include preprocessing. Each used 6,469 historical purchases to fit its transformations and 3,425 observed return outcomes to fit Ridge. The latest training purchase was 15 February 2025. The first test purchase was 24 May 2025, so every retained training label passed the 90-day cutoff.

| Final fitting or prediction detail | 11 history | 29 group |
| --- | ---: | ---: |
| Tuned Ridge α | 191.4997 | 631.4981 |
| Final inner tuning MAE | €1,282.31 | €1,300.59 |
| Mean predicted spend on positive test rows | €2,236.09 | €2,591.20 |
| Median predicted spend | €1,572.27 | €1,901.01 |
| Predictions at zero | 5 | 16 |
| Maximum predicted spend | €9,262.71 | €10,376.47 |

The final search tuned α again on all eligible training data. Its inner MAE was used for tuning, so use the outer six-year scores when reporting performance. The 29-feature model predicts €355.11 more on average for the same purchases. Without test labels, the difference does not show which prediction is closer.

### Earlier predictions

The classifier marked 810 of 986 purchases positive. Both output files contain exactly those 810 IDs, one row each, with finite, nonnegative predictions. The remaining 176 have a negative classification decision and are omitted. Use the same input schema and one classifier decision per ID for a new batch.

These historical model files were fitted with Python 3.12.14, scikit-learn 1.9.1 and joblib 1.6.0. Use the current guide for training and scoring with this branch.

## Appendix A · All complete-year scores

Each column compares models on the same year's purchases. Bold identifies the best value among all ten configurations in that year. The grouped 29-feature comparison above ranks a smaller set. All ten rows use full-year validation, with each model tuned on earlier data.

### Mean absolute error in euros

| Model | Inputs | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 11 history | 1,577.02 | 1,394.26 | 1,368.50 | **1,090.30** | 1,255.96 | 1,223.51 |
| Ridge | 15 with basket | 1,594.31 | 1,410.43 | **1,364.36** | 1,123.17 | 1,254.43 | 1,173.36 |
| Ridge | 11 lifetime | 1,574.97 | 1,435.87 | 1,406.18 | 1,164.67 | **1,249.41** | 1,169.07 |
| Ridge | 29 group | 1,645.43 | 1,422.11 | 1,378.85 | 1,183.24 | 1,265.66 | 1,175.75 |
| Random Forest | 29 group | **1,567.27** | 1,299.09 | 1,379.99 | 1,165.68 | 1,557.31 | **1,110.34** |
| Random Forest | 11 lifetime | 1,589.22 | 1,353.56 | 1,376.45 | 1,179.88 | 1,421.52 | 1,163.70 |
| Gradient Boosting | 29 group | 1,585.79 | 1,324.19 | 1,427.47 | 1,267.17 | 1,502.71 | 1,139.78 |
| Gradient Boosting | 11 lifetime | 1,608.50 | 1,433.21 | 1,412.34 | 1,246.29 | 1,389.66 | 1,227.86 |
| Decision Tree | 11 lifetime | 1,588.59 | **1,297.65** | 1,457.23 | 1,379.11 | 1,427.76 | 1,317.30 |
| Decision Tree | 29 group | 1,688.13 | 1,310.43 | 1,473.44 | 1,330.35 | 1,527.21 | 1,306.89 |

### Root mean squared error in euros

| Model | Inputs | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 11 history | 2,440.99 | 1,922.94 | 2,177.37 | **1,595.51** | 2,430.13 | 2,131.55 |
| Ridge | 15 with basket | 2,445.89 | 1,961.14 | **2,148.42** | 1,624.10 | 2,376.52 | 2,023.40 |
| Ridge | 11 lifetime | 2,423.26 | 1,970.25 | 2,181.04 | 1,645.78 | **2,367.29** | 1,999.81 |
| Ridge | 29 group | 2,523.26 | 1,943.34 | 2,196.50 | 1,649.76 | 2,421.20 | 1,995.53 |
| Random Forest | 29 group | 2,459.38 | 1,773.57 | 2,250.95 | 1,607.05 | 2,961.91 | 1,950.82 |
| Random Forest | 11 lifetime | 2,495.16 | 1,822.48 | 2,392.77 | 1,639.85 | 2,730.09 | 2,018.27 |
| Gradient Boosting | 29 group | 2,488.55 | **1,758.85** | 2,344.31 | 1,728.41 | 2,904.90 | **1,915.68** |
| Gradient Boosting | 11 lifetime | 2,473.65 | 1,851.92 | 2,249.07 | 1,798.54 | 2,732.47 | 2,029.07 |
| Decision Tree | 11 lifetime | **2,413.68** | 1,769.91 | 2,505.11 | 2,073.89 | 2,698.86 | 2,075.93 |
| Decision Tree | 29 group | 2,659.06 | 1,838.75 | 2,246.70 | 1,920.64 | 2,847.70 | 2,214.75 |

### R² by validation year

| Model | Inputs | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 11 history | 0.2612 | 0.0955 | 0.4897 | **0.4961** | 0.4790 | 0.4881 |
| Ridge | 15 with basket | 0.2582 | 0.0592 | **0.5031** | 0.4779 | 0.5017 | 0.5387 |
| Ridge | 11 lifetime | 0.2718 | 0.0504 | 0.4879 | 0.4639 | **0.5056** | 0.5494 |
| Ridge | 29 group | 0.2105 | 0.0762 | 0.4807 | 0.4613 | 0.4828 | 0.5514 |
| Random Forest | 29 group | 0.2500 | 0.2305 | 0.4546 | 0.4888 | 0.2260 | 0.5712 |
| Random Forest | 11 lifetime | 0.2280 | 0.1875 | 0.3837 | 0.4677 | 0.3424 | 0.5411 |
| Gradient Boosting | 29 group | 0.2321 | **0.2433** | 0.4084 | 0.4087 | 0.2555 | **0.5865** |
| Gradient Boosting | 11 lifetime | 0.2413 | 0.1611 | 0.4555 | 0.3597 | 0.3412 | 0.5361 |
| Decision Tree | 11 lifetime | **0.2776** | 0.2337 | 0.3245 | 0.1487 | 0.3574 | 0.5145 |
| Decision Tree | 29 group | 0.1232 | 0.1729 | 0.4567 | 0.2698 | 0.2845 | 0.4474 |

## Appendix B · Evidence and reproducibility

The earlier [group experiments](../results/regression_group_experiments/group_models_expanding_2017_22.csv) used shorter validation periods and a different feature pipeline. Their Ridge result of €1,266.54 averaged 2017–2022, and the €1,262.03 check for 2023 used 300 purchases. The complete 2023 comparison above uses 430. The earlier scores are useful for tracing development but do not enter the ranking.

| Evidence | Files |
| --- | --- |
| Feature lists and scoring procedure | [Regression configuration](../config_regression.yaml), [model code](../src/regression.py), [preprocessing](../src/regression_preprocessing.py) |
| Original six configurations | [Fold results](../results/regression_nested_cv.csv), [summary](../results/regression_model_comparison.csv) |
| Ridge with 11 or 29 inputs | [Comparison script](../compare_regression_features.py), [yearly results](../results/ridge_11_vs_29/yearly.csv), [early 2025](../results/ridge_11_vs_29/partial_2025.csv) |
| Four models with 29 inputs | [Yearly results](../results/regression_29_models/yearly.csv), [summary](../results/regression_29_models/summary.csv), [early 2025](../results/regression_29_models/partial_2025.csv) |
| Explanations for 11 inputs | [SHAP](../results/explainability/ridge_shared_annual_11/shap_global.csv), [LIME](../results/explainability/ridge_shared_annual_11/lime_local.html), [fidelity](../results/explainability/ridge_shared_annual_11/lime_fidelity.csv) |
| Explanations for 29 inputs | [SHAP](../results/explainability/regression_29/shap_global.csv), [LIME](../results/explainability/regression_29/lime_local.html), [fidelity](../results/explainability/regression_29/lime_fidelity.csv) |

The comparison script now runs with the updated classification settings. The files linked above preserve the earlier results.
