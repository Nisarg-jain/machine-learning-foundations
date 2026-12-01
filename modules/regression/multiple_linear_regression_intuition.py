import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

print("=" * 72)
print("MULTIPLE LINEAR REGRESSION: GEOMETRIC PLANE INTUITION & SKLEARN")
print("=" * 72)

# -----------------------------------------------------------
# 1. GENERATE 2-FEATURE REGRESSION DATASET (3D SPACE: X1, X2, Y)
# -----------------------------------------------------------
X, y = make_regression(
    n_samples=100,
    n_features=2,
    n_informative=2,
    n_targets=1,
    noise=50.0,
    random_state=42,
)

df = pd.DataFrame(X, columns=["feature_1", "feature_2"])
df["target"] = y
print(f"\nDataset Shape: {df.shape} (2 Input Features + 1 Continuous Target)")
print(df.head())

# -----------------------------------------------------------
# 2. TRAIN-TEST SPLIT & MODEL TRAINING
# -----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df[["feature_1", "feature_2"]], df["target"], test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)

beta_0 = float(lr.intercept_)
beta_1, beta_2 = float(lr.coef_[0]), float(lr.coef_[1])

print("\n--- Learned Hyperplane Parameters (n + 1 = 3 Coefficients) ---")
print(f"Intercept (beta_0):          {beta_0:.4f}")
print(f"Weight 1  (beta_1, X1 tilt): {beta_1:.4f}")
print(f"Weight 2  (beta_2, X2 tilt): {beta_2:.4f}")
print(f"Plane Equation: y = ({beta_0:.2f}) + ({beta_1:.2f} * X1) + ({beta_2:.2f} * X2)")

# Verify exact parity between lr.predict() and manual plane equation
y_pred = lr.predict(X_test)
y_pred_manual = beta_0 + beta_1 * X_test["feature_1"].values + beta_2 * X_test["feature_2"].values
assert np.allclose(y_pred, y_pred_manual, atol=1e-10), "Hyperplane equation mismatch!"
print("Parity Check: Manual hyperplane equation matches lr.predict() to 1e-10.")

# -----------------------------------------------------------
# 3. HOLDOUT EVALUATION (MAE, MSE, RMSE, R² & ADJUSTED R²)
# -----------------------------------------------------------
mae = float(mean_absolute_error(y_test, y_pred))
mse = float(mean_squared_error(y_test, y_pred))
rmse = float(np.sqrt(mse))
r2 = float(r2_score(y_test, y_pred))

n_test, k_features = X_test.shape
adj_r2 = float(1.0 - ((1.0 - r2) * (n_test - 1)) / (n_test - k_features - 1))

print("\n--- Holdout Evaluation Metrics ---")
print(f"MAE:         {mae:.4f}")
print(f"MSE:         {mse:.4f}")
print(f"RMSE:        {rmse:.4f}")
print(f"R² Score:    {r2:.4f}")
print(f"Adjusted R²: {adj_r2:.4f}")

# -----------------------------------------------------------
# 4. 3D VISUALIZATION: SCATTER CLOUD + BEST-FIT REGRESSION PLANE
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig = plt.figure(figsize=(10, 6.8))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    X_train["feature_1"], X_train["feature_2"], y_train,
    color="steelblue", alpha=0.75, s=40, label="Train Observations"
)
ax.scatter(
    X_test["feature_1"], X_test["feature_2"], y_test,
    color="darkorange", alpha=0.9, s=55, edgecolors="k", linewidths=0.5, label="Test Observations"
)

# Build 2D meshgrid over (feature_1, feature_2) to render the fitted plane
x1_grid = np.linspace(df["feature_1"].min(), df["feature_1"].max(), 25)
x2_grid = np.linspace(df["feature_2"].min(), df["feature_2"].max(), 25)
X1_mesh, X2_mesh = np.meshgrid(x1_grid, x2_grid)
Z_mesh = beta_0 + beta_1 * X1_mesh + beta_2 * X2_mesh

ax.plot_surface(X1_mesh, X2_mesh, Z_mesh, color="crimson", alpha=0.32, edgecolor="none")

# Proxy artist for clean legend entry on 3D surface
plane_proxy = plt.Line2D([0], [0], linestyle="none", marker="s", markersize=10, color="crimson", alpha=0.45)
handles, labels = ax.get_legend_handles_labels()
handles.append(plane_proxy)
labels.append(f"Best-Fit Plane (R² = {r2:.2f})")
ax.legend(handles, labels, loc="upper left")

ax.set_title("Multiple Linear Regression — 3D Scatter & Best-Fit Plane")
ax.set_xlabel("Feature 1 (X1)")
ax.set_ylabel("Feature 2 (X2)")
ax.set_zlabel("Target (Y)")
ax.view_init(elev=22, azim=35)

plt.tight_layout()
plt.savefig("visualizations/multiple_linear_regression_plane.png", dpi=150)
plt.close()
print("\nSaved 3D regression plane visualization -> 'visualizations/multiple_linear_regression_plane.png'")