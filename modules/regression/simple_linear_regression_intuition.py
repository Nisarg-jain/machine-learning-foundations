import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

print("=" * 72)
print("SUPERVISED LEARNING: SIMPLE LINEAR REGRESSION (INTUITION + SKLEARN)")
print("=" * 72)

# -----------------------------------------------------------
# 1. GENERATE REALISTIC PLACEMENT DATASET ("SORT OF LINEAR")
# -----------------------------------------------------------
np.random.seed(42)
n_students = 200

cgpa = np.round(np.random.uniform(5.0, 9.6, size=n_students), 2)
# True underlying relationship + stochastic real-world noise (interview, company tier, etc.)
stochastic_error = np.random.normal(loc=0.0, scale=0.35, size=n_students)
package_lpa = np.round(0.58 * cgpa - 0.95 + stochastic_error, 2)

df = pd.DataFrame({"cgpa": cgpa, "package_lpa": package_lpa})
print(f"\nDataset Shape: {df.shape}")
print(df.head())

# -----------------------------------------------------------
# 2. TRAIN-TEST SPLIT (ENFORCING 2D FEATURE MATRIX X)
# -----------------------------------------------------------
# Note: X must be 2D (n_samples, 1) for Scikit-Learn estimators
X = df[["cgpa"]]
y = df["package_lpa"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain Samples: {X_train.shape[0]} | Test Samples: {X_test.shape[0]}")

# -----------------------------------------------------------
# 3. FIT SIMPLE LINEAR REGRESSION & INSPECT PARAMETERS
# -----------------------------------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)

slope_m = float(lr.coef_[0])
intercept_b = float(lr.intercept_)

print("\n--- Learned Best-Fit Line Parameters ---")
print(f"Slope / Weight (m = coef_[0]):     {slope_m:.4f} LPA per +1.0 CGPA")
print(f"Intercept / Offset (b = intercept_): {intercept_b:.4f} LPA")
print(f"Equation: Package = ({slope_m:.4f} * CGPA) + ({intercept_b:.4f})")

# Verify exact parity between lr.predict() and manual y = m*x + b
sample_cgpa = float(X_test.iloc[0, 0])
actual_pkg = float(y_test.iloc[0])
pred_sklearn = float(lr.predict(X_test.iloc[[0]])[0])
pred_manual = slope_m * sample_cgpa + intercept_b

assert np.isclose(pred_sklearn, pred_manual), "Manual equation diverged from lr.predict()!"
print(
    f"\nSample Inference (CGPA = {sample_cgpa:.2f}): "
    f"Actual = {actual_pkg:.2f} LPA | Predicted = {pred_sklearn:.2f} LPA"
)

# -----------------------------------------------------------
# 4. HOLDOUT EVALUATION METRICS
# -----------------------------------------------------------
y_pred = lr.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Holdout Test Metrics ---")
print(f"MAE:  {mae:.4f} LPA | RMSE: {rmse:.4f} LPA | R² Score: {r2:.4f}")

# -----------------------------------------------------------
# 5. VISUALIZE BEST-FIT LINE, RESIDUALS & SLOPE/INTERCEPT INTUITION
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Panel 1: Scatter Data, Best-Fit Line & Residual Errors
axes[0].scatter(X_train["cgpa"], y_train, color="steelblue", alpha=0.6, label="Train Data")
axes[0].scatter(X_test["cgpa"], y_test, color="darkorange", alpha=0.85, label="Test Data")

x_line = np.linspace(df["cgpa"].min(), df["cgpa"].max(), 100).reshape(-1, 1)
y_line = lr.predict(pd.DataFrame(x_line, columns=["cgpa"]))
axes[0].plot(
    x_line, y_line, color="crimson", lw=2.4,
    label=f"Best Fit: y = {slope_m:.2f}x {intercept_b:+.2f}"
)

# Highlight vertical stochastic residual lines on a subset of test points
for idx in range(min(12, len(X_test))):
    xi = float(X_test.iloc[idx, 0])
    yi = float(y_test.iloc[idx])
    y_hat = float(y_pred[idx])
    axes[0].plot([xi, xi], [yi, y_hat], color="gray", linestyle=":", lw=1.2, alpha=0.8)

axes[0].set_title("1. Best-Fit Line & Stochastic Residuals (CGPA vs. Package)")
axes[0].set_xlabel("CGPA")
axes[0].set_ylabel("Package (LPA)")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend(loc="upper left")

# Panel 2: Geometric Meaning of Slope (m) and Intercept (b)
x_full = np.linspace(0, 10, 100)
y_full = slope_m * x_full + intercept_b
axes[1].plot(x_full, y_full, color="crimson", lw=2.3, label="Regression Line Extended to x = 0")
axes[1].axhline(0, color="black", lw=0.8, alpha=0.5)
axes[1].axvline(0, color="black", lw=0.8, alpha=0.5)

# Mark y-intercept (0, b)
axes[1].scatter([0], [intercept_b], color="purple", s=80, zorder=5, label=f"Intercept b = {intercept_b:.2f}")
axes[1].annotate(
    f"Offset b = {intercept_b:.2f}\n(Baseline at CGPA = 0)",
    xy=(0, intercept_b), xytext=(1.2, intercept_b - 0.5),
    arrowprops=dict(arrowstyle="->", color="purple"), fontsize=9, color="purple"
)

# Draw unit slope triangle from x=6 to x=8
x0, x1 = 6.0, 8.0
y0, y1 = slope_m * x0 + intercept_b, slope_m * x1 + intercept_b
axes[1].plot([x0, x1], [y0, y0], color="seagreen", linestyle="--", lw=1.8)
axes[1].plot([x1, x1], [y0, y1], color="seagreen", linestyle="--", lw=1.8)
axes[1].text((x0 + x1) / 2, y0 - 0.35, "ΔCGPA = +2.0", ha="center", color="seagreen", fontsize=9)
axes[1].text(x1 + 0.25, (y0 + y1) / 2, f"ΔPkg = +{y1 - y0:.2f}\n(Slope m = {slope_m:.2f})", color="seagreen", fontsize=9)

axes[1].set_title("2. Geometric Meaning of Slope (m) & Intercept (b)")
axes[1].set_xlabel("CGPA (x)")
axes[1].set_ylabel("Predicted Package (y)")
axes[1].set_xlim(-0.5, 10.2)
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend(loc="upper left")

plt.tight_layout()
plt.savefig("visualizations/simple_linear_regression_fit.png", dpi=150)
plt.close()
print("\nSaved regression visualization -> 'visualizations/simple_linear_regression_fit.png'")