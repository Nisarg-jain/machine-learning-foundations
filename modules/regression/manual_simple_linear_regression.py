import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

print("=" * 72)
print("SIMPLE LINEAR REGRESSION: OLS DERIVATION & FROM-SCRATCH CLASS")
print("=" * 72)


class ManualSimpleLinearRegression:
    """Simple Linear Regression fitted via closed-form Ordinary Least Squares (OLS)."""

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X_train, y_train):
        x = np.asarray(X_train, dtype=float).reshape(-1)
        y = np.asarray(y_train, dtype=float).reshape(-1)

        if x.shape[0] != y.shape[0] or x.shape[0] < 2:
            raise ValueError("X_train and y_train must have matching lengths (>= 2).")

        x_mean = np.mean(x)
        y_mean = np.mean(y)

        x_diff = x - x_mean
        y_diff = y - y_mean

        numerator = np.sum(x_diff * y_diff)
        denominator = np.sum(x_diff ** 2)

        if np.isclose(denominator, 0.0):
            raise ValueError("Variance of X_train is zero; slope is undefined.")

        self.coef_ = float(numerator / denominator)
        self.intercept_ = float(y_mean - self.coef_ * x_mean)
        return self

    def predict(self, X_test):
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        x = np.asarray(X_test, dtype=float).reshape(-1)
        return self.coef_ * x + self.intercept_


# -----------------------------------------------------------
# 1. GENERATE PLACEMENT DATASET & SPLIT TRAIN / TEST
# -----------------------------------------------------------
np.random.seed(42)
n_students = 200

cgpa = np.round(np.random.uniform(5.0, 9.6, size=n_students), 2)
noise = np.random.normal(loc=0.0, scale=0.35, size=n_students)
package_lpa = np.round(0.58 * cgpa - 0.95 + noise, 2)

df = pd.DataFrame({"cgpa": cgpa, "package_lpa": package_lpa})

X = df[["cgpa"]].values
y = df["package_lpa"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------------------------
# 2. FIT MANUAL OLS & SCIKIT-LEARN LINEAR REGRESSION
# -----------------------------------------------------------
manual_lr = ManualSimpleLinearRegression().fit(X_train, y_train)
sklearn_lr = LinearRegression().fit(X_train, y_train)

sk_slope = float(sklearn_lr.coef_[0])
sk_intercept = float(sklearn_lr.intercept_)

print("\n--- Parameter Comparison (OLS Closed Form) ---")
print(f"Manual   -> slope (m): {manual_lr.coef_:.10f} | intercept (b): {manual_lr.intercept_:.10f}")
print(f"Sklearn  -> slope (m): {sk_slope:.10f} | intercept (b): {sk_intercept:.10f}")

assert np.isclose(manual_lr.coef_, sk_slope, atol=1e-10), "Slope mismatch!"
assert np.isclose(manual_lr.intercept_, sk_intercept, atol=1e-10), "Intercept mismatch!"

y_pred_manual = manual_lr.predict(X_test)
y_pred_sklearn = sklearn_lr.predict(X_test)
assert np.allclose(y_pred_manual, y_pred_sklearn, atol=1e-10), "Prediction mismatch!"

print("Parity Check: ManualSimpleLinearRegression matches sklearn.linear_model.LinearRegression to 1e-10.")

# -----------------------------------------------------------
# 3. VISUALIZE OLS FIT & RESIDUALS
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, ax = plt.subplots(figsize=(8.5, 5.2))

ax.scatter(X_train[:, 0], y_train, color="steelblue", alpha=0.6, label="Train Samples")
ax.scatter(X_test[:, 0], y_test, color="darkorange", alpha=0.85, label="Test Samples")

x_grid = np.linspace(df["cgpa"].min(), df["cgpa"].max(), 100)
ax.plot(
    x_grid,
    manual_lr.predict(x_grid),
    color="crimson",
    lw=2.3,
    label=f"OLS Line: y = {manual_lr.coef_:.2f}x {manual_lr.intercept_:+.2f}",
)

ax.set_title("Simple Linear Regression — OLS Best-Fit Line")
ax.set_xlabel("CGPA")
ax.set_ylabel("Package (LPA)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left")

plt.tight_layout()
plt.savefig("visualizations/ols_vs_sklearn_parity.png", dpi=150)
plt.close()
print("Saved visualization -> 'visualizations/ols_vs_sklearn_parity.png'")