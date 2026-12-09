# Exploratory Data Analysis report
Breast Cancer Wisconsin (Diagnostic) dataset -- `sklearn.datasets.load_breast_cancer()`.
- **Dimensions:** 569 rows x 32 columns (569 samples, 30 numerical features + target + diagnosis).

## First 10 rows
|    |   mean radius |   mean texture |   mean perimeter |   mean area |   mean smoothness |   mean compactness |   target | diagnosis   |
|---:|--------------:|---------------:|-----------------:|------------:|------------------:|-------------------:|---------:|:------------|
|  0 |         17.99 |          10.38 |           122.8  |      1001   |           0.1184  |            0.2776  |        0 | malignant   |
|  1 |         20.57 |          17.77 |           132.9  |      1326   |           0.08474 |            0.07864 |        0 | malignant   |
|  2 |         19.69 |          21.25 |           130    |      1203   |           0.1096  |            0.1599  |        0 | malignant   |
|  3 |         11.42 |          20.38 |            77.58 |       386.1 |           0.1425  |            0.2839  |        0 | malignant   |
|  4 |         20.29 |          14.34 |           135.1  |      1297   |           0.1003  |            0.1328  |        0 | malignant   |
|  5 |         12.45 |          15.7  |            82.57 |       477.1 |           0.1278  |            0.17    |        0 | malignant   |
|  6 |         18.25 |          19.98 |           119.6  |      1040   |           0.09463 |            0.109   |        0 | malignant   |
|  7 |         13.71 |          20.83 |            90.2  |       577.9 |           0.1189  |            0.1645  |        0 | malignant   |
|  8 |         13    |          21.82 |            87.5  |       519.8 |           0.1273  |            0.1932  |        0 | malignant   |
|  9 |         12.46 |          24.04 |            83.97 |       475.9 |           0.1186  |            0.2396  |        0 | malignant   |

*(first 6 features shown for width; all 30 are present in the data)*

## Summary statistics (`describe().T`)
|                         |   count |    mean |     std |     min |     25% |     50% |      75% |      max |
|:------------------------|--------:|--------:|--------:|--------:|--------:|--------:|---------:|---------:|
| mean radius             |     569 |  14.127 |   3.524 |   6.981 |  11.7   |  13.37  |   15.78  |   28.11  |
| mean texture            |     569 |  19.29  |   4.301 |   9.71  |  16.17  |  18.84  |   21.8   |   39.28  |
| mean perimeter          |     569 |  91.969 |  24.299 |  43.79  |  75.17  |  86.24  |  104.1   |  188.5   |
| mean area               |     569 | 654.889 | 351.914 | 143.5   | 420.3   | 551.1   |  782.7   | 2501     |
| mean smoothness         |     569 |   0.096 |   0.014 |   0.053 |   0.086 |   0.096 |    0.105 |    0.163 |
| mean compactness        |     569 |   0.104 |   0.053 |   0.019 |   0.065 |   0.093 |    0.13  |    0.345 |
| mean concavity          |     569 |   0.089 |   0.08  |   0     |   0.03  |   0.062 |    0.131 |    0.427 |
| mean concave points     |     569 |   0.049 |   0.039 |   0     |   0.02  |   0.034 |    0.074 |    0.201 |
| mean symmetry           |     569 |   0.181 |   0.027 |   0.106 |   0.162 |   0.179 |    0.196 |    0.304 |
| mean fractal dimension  |     569 |   0.063 |   0.007 |   0.05  |   0.058 |   0.062 |    0.066 |    0.097 |
| radius error            |     569 |   0.405 |   0.277 |   0.112 |   0.232 |   0.324 |    0.479 |    2.873 |
| texture error           |     569 |   1.217 |   0.552 |   0.36  |   0.834 |   1.108 |    1.474 |    4.885 |
| perimeter error         |     569 |   2.866 |   2.022 |   0.757 |   1.606 |   2.287 |    3.357 |   21.98  |
| area error              |     569 |  40.337 |  45.491 |   6.802 |  17.85  |  24.53  |   45.19  |  542.2   |
| smoothness error        |     569 |   0.007 |   0.003 |   0.002 |   0.005 |   0.006 |    0.008 |    0.031 |
| compactness error       |     569 |   0.025 |   0.018 |   0.002 |   0.013 |   0.02  |    0.032 |    0.135 |
| concavity error         |     569 |   0.032 |   0.03  |   0     |   0.015 |   0.026 |    0.042 |    0.396 |
| concave points error    |     569 |   0.012 |   0.006 |   0     |   0.008 |   0.011 |    0.015 |    0.053 |
| symmetry error          |     569 |   0.021 |   0.008 |   0.008 |   0.015 |   0.019 |    0.023 |    0.079 |
| fractal dimension error |     569 |   0.004 |   0.003 |   0.001 |   0.002 |   0.003 |    0.005 |    0.03  |
| worst radius            |     569 |  16.269 |   4.833 |   7.93  |  13.01  |  14.97  |   18.79  |   36.04  |
| worst texture           |     569 |  25.677 |   6.146 |  12.02  |  21.08  |  25.41  |   29.72  |   49.54  |
| worst perimeter         |     569 | 107.261 |  33.603 |  50.41  |  84.11  |  97.66  |  125.4   |  251.2   |
| worst area              |     569 | 880.583 | 569.357 | 185.2   | 515.3   | 686.5   | 1084     | 4254     |
| worst smoothness        |     569 |   0.132 |   0.023 |   0.071 |   0.117 |   0.131 |    0.146 |    0.223 |
| worst compactness       |     569 |   0.254 |   0.157 |   0.027 |   0.147 |   0.212 |    0.339 |    1.058 |
| worst concavity         |     569 |   0.272 |   0.209 |   0     |   0.114 |   0.227 |    0.383 |    1.252 |
| worst concave points    |     569 |   0.115 |   0.066 |   0     |   0.065 |   0.1   |    0.161 |    0.291 |
| worst symmetry          |     569 |   0.29  |   0.062 |   0.156 |   0.25  |   0.282 |    0.318 |    0.664 |
| worst fractal dimension |     569 |   0.084 |   0.018 |   0.055 |   0.071 |   0.08  |    0.092 |    0.208 |

## Target labels
Encoding: **0 = malignant, 1 = benign** (scikit-learn's native encoding, kept as-is).

| class | label | count | percentage |
|---|---|---|---|
| 0 | malignant | 212 | 37.26% |
| 1 | benign | 357 | 62.74% |

## Missing values and duplicate rows
- **Missing values:** 0 total across all cells (this dataset is complete).
- **Duplicate rows:** 0 duplicates found, no action needed.

## Five informative features (ranked on the TRAINING split only)
Ranked by absolute Pearson correlation with the target; cross-checked with the ANOVA F-score. Used for interpretation only -- all 30 features are fed to the models.

| rank | feature | abs. corr. with target | ANOVA F-score |
|---|---|---|---|
| 1 | worst concave points | 0.798 | 795.2 |
| 2 | worst perimeter | 0.783 | 719.6 |
| 3 | mean concave points | 0.780 | 703.4 |
| 4 | worst radius | 0.776 | 687.4 |
| 5 | mean perimeter | 0.745 | 565.5 |

## Class means for the top-5 features
|                      |   benign mean |   malignant mean |
|:---------------------|--------------:|-----------------:|
| worst concave points |         0.073 |            0.183 |
| worst perimeter      |        86.564 |          140.258 |
| mean concave points  |         0.025 |            0.088 |
| worst radius         |        13.32  |           20.967 |
| mean perimeter       |        77.675 |          114.831 |

## Two observations supported by the data
1. **Class imbalance.** The data is imbalanced: 212 malignant (37.3%) vs 357 benign (62.7%). A model that always predicts benign would already score ~63% accuracy, which is why accuracy alone is misleading here.
2. **The top feature separates the classes.** For 'worst concave points' (the feature most correlated with the target), the malignant-class mean is 0.183 versus 0.073 for benign on the training split -- malignant tumours have larger values, matching the clinical intuition that malignant tissue is more irregular.
3. **Strong multicollinearity.** Size features are near-duplicates: mean radius correlates with mean perimeter at r=0.998 and with mean area at r=0.987. This matters for interpreting linear-model coefficients (they share signal) but not for the Random Forest.

## Figures
- `figures/class_distribution.png`
- `figures/correlation_heatmap.png`
- `figures/top5_feature_distributions.png`
