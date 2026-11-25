# ML Foundation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline%20Compliant-orange?logo=scikit-learn&logoColor=white)
![Testing](https://img.shields.io/badge/Tests-Zero%20Leakage%20Verified-brightgreen)

A code-first, modular machine learning engineering repository covering **leak-free feature engineering**, **from-scratch custom Scikit-Learn estimators**, **dimensionality reduction (PCA)**, and **supervised learning**.

---

## Core Engineering Standards

* **Strict Zero Data Leakage:** All custom transformers learn parameters ($\mu$, $\sigma$, quartiles, empirical quantiles, sampling pools, and principal eigenvectors) exclusively inside `.fit()` on training partitions before transforming validation or test data.
* **Native Scikit-Learn Compatibility:** Custom estimators inherit from `BaseEstimator` and `TransformerMixin`, supporting `ColumnTransformer`, `Pipeline`, `sklearn.base.clone()`, and `GridSearchCV`.
* **Mathematical Parity Verification:** From-scratch algorithms (`ManualPCA`) are benchmarked directly against `scikit-learn` reference implementations to verify numerical precision ($10^{-10}$ tolerance).

---

## Repository Structure

```text
ML Foundation/
├── artifacts/                                              # Serialized models and intermediate pipeline outputs
├── data/                                                   # Local datasets and benchmark inputs
├── modules/
│   ├── feature_engineering/
│   │   ├── __init__.py                                     # Package exports for feature engineering estimators
│   │   ├── transformers.py                                 # Custom imputers & outlier cappers (BaseEstimator)
│   │   ├── master_pipeline_benchmark.py                    # End-to-end pre-PCA ablation benchmark
│   │   ├── outlier_detection_and_treatment.py              # Linear vs. tree sensitivity & IQR capping comparison
│   │   ├── outlier_zscore.py                               # 3-Sigma empirical rule for Gaussian features
│   │   ├── outlier_iqr.py                                  # Tukey's IQR proximity fences for skewed features
│   │   ├── outlier_percentile_winsorization.py             # Empirical percentile trimming & Winsorization
│   │   ├── feature_construction_and_splitting.py           # Domain synthesis & tidy atomic string splitting
│   │   └── curse_of_dimensionality_simulation.py           # Distance concentration & Hughes phenomenon simulation
│   ├── dimensionality_reduction/
│   │   ├── __init__.py                                     # Dimensionality reduction package marker
│   │   ├── pca_geometric_intuition.py                      # 90° orthogonal axis rotation & variance conservation
│   │   ├── pca_math_foundations.py                         # Covariance matrix & eigendecomposition 360° proof
│   │   ├── manual_pca_from_scratch.py                      # From-scratch ManualPCA estimator (3D → 2D projection)
│   │   ├── pca_mnist_benchmark.py                          # High-dimensional MNIST (784D → 100D) KNN benchmark
│   │   └── pca_variance_selection_and_limitations.py       # Cumulative variance elbow selector & failure modes
│   └── regression/
│       ├── __init__.py                                     # Supervised regression package marker
│       └── simple_linear_regression_intuition.py           # Best-fit line, stochastic error & slope/intercept diagnostics
├── notebooks/                                              # Exploratory data analysis & prototyping notebooks
├── tests/
│   ├── __init__.py
│   └── test_transformers.py                                # Unit tests for bound immutability, NaN handling & GridSearchCV
├── visualizations/                                         # Generated statistical, geometric, and model diagnostics
├── requirements.txt
└── README.md
```

---

## Custom Estimator Library

| Estimator | Module | Mechanism | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **`RandomSampleImputer`** | `feature_engineering/transformers.py` | Samples with replacement from observed training values to impute missing entries while preserving variance. | `random_state=42` |
| **`ZScoreCapper`** | `feature_engineering/transformers.py` | Clamps symmetric/Gaussian features outside $[\mu - k\sigma,\ \mu + k\sigma]$. | `factor=3.0` |
| **`IQRCapper`** | `feature_engineering/transformers.py` | Clamps skewed features outside Tukey's fences $[Q_1 - k\cdot IQR,\ Q_3 + k\cdot IQR]$. | `factor=1.5` |
| **`Winsorizer`** | `feature_engineering/transformers.py` | Clamps tail observations to learned empirical quantiles $[P_{\alpha},\ P_{100-\alpha}]$. | `lower_quantile=0.01`, `upper_quantile=0.99` |
| **`ManualPCA`** | `dimensionality_reduction/manual_pca_from_scratch.py` | Mean-centers data, computes covariance eigendecomposition, and projects onto top-$k$ eigenvectors. | `n_components=2` |

---

## Quickstart & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the automated data-leakage and estimator unit test suite
pytest -v

# 3. Run module diagnostics
python modules/feature_engineering/master_pipeline_benchmark.py
python modules/dimensionality_reduction/manual_pca_from_scratch.py
python modules/regression/simple_linear_regression_intuition.py
```

---

## Curriculum & Engineering Roadmap

* [x] **Missing Data Handling:** Univariate imputation, Missing Indicators, Random Sample Imputation, and MICE (`IterativeImputer`)
* [x] **Feature Encoding & Discretization:** One-Hot, Ordinal, Frequency/Target encoding, and Quantile/K-Means binning
* [x] **Outlier Detection & Treatment:** Z-Score ($3\sigma$), Tukey's IQR Proximity Rule, and Percentile Winsorization
* [x] **Feature Construction & Splitting:** Domain feature synthesis and Tidy Data atomic string extraction
* [x] **High-Dimensional Diagnostics & Testing:** Curse of Dimensionality simulation and automated `pytest` verification
* [x] **Feature Extraction (PCA):** Geometric rotation, covariance eigendecomposition, from-scratch `ManualPCA`, MNIST 784D benchmark, cumulative variance selection, and failure modes
* [ ] **Supervised Learning — Linear Models:** Simple Linear Regression (in progress), OLS mathematical formulation, Multiple Linear Regression, Polynomial Regression, and Regularization (Ridge/Lasso/ElasticNet)