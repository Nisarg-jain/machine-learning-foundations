# ML Foundation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline%20Compliant-orange?logo=scikit-learn&logoColor=white)
![Testing](https://img.shields.io/badge/Tests-Zero%20Leakage%20%26%20Parity%20Verified-brightgreen)

A code-first, modular machine learning engineering repository covering **leak-free feature engineering**, **from-scratch custom Scikit-Learn estimators**, **dimensionality reduction (PCA)**, and **supervised regression (OLS, Normal Equation, & Gradient Descent)**.

---

## Core Engineering Standards

* **Strict Zero Data Leakage:** All custom transformers learn parameters ($\mu$, $\sigma$, quartiles, empirical quantiles, sampling pools, and principal eigenvectors) exclusively inside `.fit()` on training partitions before transforming validation or test data.
* **Native Scikit-Learn Compatibility:** Custom estimators inherit from `BaseEstimator` and `TransformerMixin` / `RegressorMixin`, supporting `ColumnTransformer`, `Pipeline`, `sklearn.base.clone()`, `cross_val_score()`, and `GridSearchCV`.
* **Mathematical Parity Verification:** From-scratch algorithms (`ManualPCA`, `ManualSimpleLinearRegression`, `ManualMultipleLinearRegression`, `ManualGradientDescentRegressor`, and `ManualBatchGDRegressor`) are benchmarked directly against `scikit-learn` reference implementations to verify numerical precision ($10^{-10}$ closed-form tolerance).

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
│       ├── simple_linear_regression_intuition.py           # Best-fit line, stochastic error & slope/intercept diagnostics
│       ├── manual_simple_linear_regression.py              # Closed-form 1D OLS estimator & Scikit-Learn parity check
│       ├── regression_metrics.py                           # MAE, MSE, RMSE, R², and Adjusted R² evaluation module
│       ├── multiple_linear_regression_intuition.py         # 3D regression plane intuition & evaluation metrics
│       ├── mlr_matrix_formulation.py                       # Design matrix (X) predictions & e^T e matrix loss expansion
│       ├── normal_equation_and_complexity.py               # Normal Equation derivation & O(m³) inversion benchmark
│       ├── manual_multiple_linear_regression.py            # From-scratch n-D OLS estimator (10D Diabetes & 1D parity)
│       ├── linear_regression_assumptions.py                # 5 core assumptions: Linearity, VIF, Q-Q, Homoscedasticity, DW
│       ├── gd_1d_intuition_and_steps.py                    # 1D Gradient Descent intercept optimization & parabolic descent
│       ├── gd_2d_math_and_surface.py                       # 1D InterceptGDRegressor & 3D paraboloid loss bowl descent
│       ├── manual_gradient_descent_regressor.py            # Joint 2-parameter (m, b) GD estimator & LR/scaling dynamics
│       ├── bgd_nd_theory_and_intercept.py                  # Batch vs. Mini-Batch vs. SGD comparison & n-D intercept grad
│       ├── bgd_nd_weight_gradients.py                      # n-D weight derivatives & vectorized dot-product speedup
│       └── manual_batch_gd_regressor.py                    # Full vectorized n-D Batch GD regressor on Diabetes dataset
├── notebooks/                                              # Exploratory data analysis & prototyping notebooks
├── tests/
│   ├── __init__.py
│   ├── test_transformers.py                                # Unit tests for imputers, cappers, NaN handling & GridSearchCV
│   └── test_regression_and_pca.py                          # Unit tests for ManualPCA, OLS estimators, VIF, R²_adj & DW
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
| **`ManualSimpleLinearRegression`** | `regression/manual_simple_linear_regression.py` | Solves 1D slope $m$ and intercept $b$ via closed-form Ordinary Least Squares. | — |
| **`ManualMultipleLinearRegression`** | `regression/manual_multiple_linear_regression.py` | Prepends bias column of $1$s and solves $\boldsymbol{\beta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ for $n$-D inputs. | — |
| **`ManualGradientDescentRegressor`** | `regression/manual_gradient_descent_regressor.py` | Optimizes 1D slope $m$ and intercept $b$ jointly via iterative partial-derivative updates. | `learning_rate=0.001`, `epochs=150`, `tol=1e-7` |
| **`ManualBatchGDRegressor`** | `regression/manual_batch_gd_regressor.py` | Vectorized $n$-D Batch Gradient Descent computing full-dataset gradients $-\frac{2}{n}(\mathbf{y}-\hat{\mathbf{y}})^T\mathbf{X}$ per epoch. | `learning_rate=0.5`, `epochs=1000`, `tol=1e-8` |

---

## Quickstart & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full automated pytest suite (Transformers, PCA, OLS & Diagnostics)
pytest -v

# 3. Run regression & optimization modules
python modules/regression/manual_multiple_linear_regression.py
python modules/regression/linear_regression_assumptions.py
python modules/regression/manual_batch_gd_regressor.py
```

---

## Curriculum & Engineering Roadmap

* [x] **Missing Data Handling:** Univariate imputation, Missing Indicators, Random Sample Imputation, and MICE (`IterativeImputer`)
* [x] **Feature Encoding & Discretization:** One-Hot, Ordinal, Frequency/Target encoding, and Quantile/K-Means binning
* [x] **Outlier Detection & Treatment:** Z-Score ($3\sigma$), Tukey's IQR Proximity Rule, and Percentile Winsorization
* [x] **Feature Construction & Splitting:** Domain feature synthesis and Tidy Data atomic string extraction
* [x] **High-Dimensional Diagnostics & Testing:** Curse of Dimensionality simulation and automated `pytest` verification
* [x] **Feature Extraction (PCA):** Geometric rotation, covariance eigendecomposition, from-scratch `ManualPCA`, MNIST 784D benchmark, cumulative variance selection, and failure modes
* [x] **Closed-Form Linear Regression & Diagnostics:** Simple Linear Regression (1D OLS), Evaluation Metrics (`MAE`, `MSE`, `RMSE`, $R^2$, $\text{Adjusted } R^2$), Multiple Linear Regression (3D Plane & Normal Equation), and the 5 Core Assumptions (`VIF`, Q-Q Normality, Homoscedasticity, Durbin-Watson)
* [x] **Iterative Optimization — Batch Gradient Descent:** 1D/2D intuition, 3D paraboloid loss surface, learning rate stability, non-convex traps, feature scaling, and vectorized $n$-D `ManualBatchGDRegressor`
* [ ] **Iterative Optimization & Regularization (Next):** Stochastic Gradient Descent (SGD), Mini-Batch Gradient Descent, `SGDRegressor`, Polynomial Regression, and Ridge / Lasso / ElasticNet regularization