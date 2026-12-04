import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import load_diabetes, make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

print("=" * 72)
print("MULTIPLE LINEAR REGRESSION (PART 3): FROM-SCRATCH ESTIMATOR & PARITY")
print("=" * 72)


class ManualMultipleLinearRegression(BaseEstimator, RegressorMixin):
    """
    Scikit-Learn compliant Multiple Linear Regression fitted via
    closed-form Ordinary Least Squares (Normal Equation).
    Supports both 1D (Simple) and n-D (Multiple) feature matrices.
    """

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        # Step 1: Prepend bias column of 1s at index 0 -> shape (n, m + 1)
        X_design = np.insert(X_arr, 0, 1.0, axis=1)

        # Step 2: Solve Normal Equation: beta = (X^T X)^(-1) X^T y
        XtX = X_design.T @ X_design
        Xty = X_design.T @ y_arr
        betas = np.linalg.inv(XtX) @ Xty

        # Step 3: Split intercept (beta_0) and feature weights (beta_1 ... beta_m)
        self.intercept_ = float(betas[0])
        self.coef_ = betas[1:]
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])
        X_arr = np.asarray(X, dtype=float)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        return (X_arr @ self.coef_) + self.intercept_


# -----------------------------------------------------------
# 1. BENCHMARK ON 10-FEATURE DIABETES DATASET (442 x 10)
# -----------------------------------------------------------
diabetes = load_diabetes()
X_diab, y_diab = diabetes.data, diabetes.target
feature_names = diabetes.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X_diab, y_diab, test_size=0.2, random_state=2
)

manual_mlr = ManualMultipleLinearRegression().fit(X_train, y_train)
sklearn_mlr = LinearRegression().fit(X_train, y_train)

y_pred_manual = manual_mlr.predict(X_test)
y_pred_sklearn = sklearn_mlr.predict(X_test)

r2_manual = float(r2_score(y_test, y_pred_manual))
r2_sklearn = float(r2_score(y_test, y_pred_sklearn))
rmse_manual = float(np.sqrt(mean_squared_error(y_test, y_pred_manual)))
mae_manual = float(mean_absolute_error(y_test, y_pred_manual))

assert np.allclose(manual_mlr.coef_, sklearn_mlr.coef_, atol=1e-10), "Diabetes coef_ mismatch!"
assert np.isclose(manual_mlr.intercept_, sklearn_mlr.intercept_, atol=1e-10), "Diabetes intercept_ mismatch!"
assert np.allclose(y_pred_manual, y_pred_sklearn, atol=1e-10), "Diabetes predictions mismatch!"

print(f"\n--- 1. Diabetes Dataset Benchmark ({X_diab.shape[0]} rows, {X_diab.shape[1]} features) ---")
print(f"Manual Intercept (beta_0):  {manual_mlr.intercept_:.6f}")
print(f"Sklearn Intercept (beta_0): {sklearn_mlr.intercept_:.6f}")
print(f"Manual Coefficients:        {np.round(manual_mlr.coef_, 2)}")
print(f"Sklearn Coefficients:       {np.round(sklearn_mlr.coef_, 2)}")
print(f"Holdout R² (Manual vs SK):  {r2_manual:.6f} vs {r2_sklearn:.6f}")
print(f"Holdout RMSE: {rmse_manual:.4f} | MAE: {mae_manual:.4f}")
print("Parity Check 1 Passed: 10D Multiple Linear Regression matches Scikit-Learn to 1e-10.")

# -----------------------------------------------------------
# 2. END-OF-VIDEO TASK: VERIFY ON 1D SIMPLE LINEAR REGRESSION
# -----------------------------------------------------------
X_1d, y_1d = make_regression(n_samples=150, n_features=1, noise=18.0, random_state=42)
X1_tr, X1_te, y1_tr, y1_te = train_test_split(X_1d, y_1d, test_size=0.2, random_state=42)

manual_1d = ManualMultipleLinearRegression().fit(X1_tr, y1_tr)
sklearn_1d = LinearRegression().fit(X1_tr, y1_tr)

assert np.allclose(manual_1d.coef_, sklearn_1d.coef_, atol=1e-10), "1D slope mismatch!"
assert np.isclose(manual_1d.intercept_, sklearn_1d.intercept_, atol=1e-10), "1D intercept mismatch!"
assert np.allclose(manual_1d.predict(X1_te), sklearn_1d.predict(X1_te), atol=1e-10), "1D prediction mismatch!"

print("\n--- 2. Single-Feature (1D) Generalization Check ---")
print(
    f"Manual 1D -> slope: {manual_1d.coef_[0]:.6f}, intercept: {manual_1d.intercept_:.6f} | "
    f"Sklearn 1D -> slope: {sklearn_1d.coef_[0]:.6f}, intercept: {sklearn_1d.intercept_:.6f}"
)
print("Parity Check 2 Passed: Generalizes seamlessly to 1D Simple Linear Regression.")

# -----------------------------------------------------------
# 3. DIAGNOSTIC VISUALIZATION: PREDICTIONS & FEATURE WEIGHTS
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

# Panel 1: Actual vs. Predicted Disease Progression on Holdout Set
axes[0].scatter(y_test, y_pred_manual, color="steelblue", alpha=0.8, edgecolors="k", linewidths=0.4)
min_val = min(y_test.min(), y_pred_manual.min())
max_val = max(y_test.max(), y_pred_manual.max())
axes[0].plot([min_val, max_val], [min_val, max_val], color="crimson", linestyle="--", lw=2, label="Ideal Fit (y = ŷ)")
axes[0].set_title(f"1. Diabetes Holdout: Actual vs. Predicted (R² = {r2_manual:.3f})")
axes[0].set_xlabel("Actual Target Value")
axes[0].set_ylabel("Predicted Target Value")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend(loc="upper left")

# Panel 2: Learned Feature Coefficients (beta_1 ... beta_10)
colors = ["crimson" if w < 0 else "seagreen" for w in manual_mlr.coef_]
axes[1].barh(feature_names, manual_mlr.coef_, color=colors, alpha=0.85)
axes[1].axvline(0, color="black", lw=0.9)
axes[1].set_title("2. Learned Normal Equation Weights (coef_)")
axes[1].set_xlabel("Coefficient Magnitude (βⱼ)")
axes[1].grid(axis="x", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("visualizations/mlr_diabetes_parity.png", dpi=150)
plt.close()
print("\nSaved visualization -> 'visualizations/mlr_diabetes_parity.png'")