import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

print("=" * 72)
print("BATCH GRADIENT DESCENT (PART 1): 3 GD VARIANTS & n-D INTERCEPT GRADIENT")
print("=" * 72)


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error loss: (1 / n) * sum((y_i - y_hat_i)^2)."""
    return float(np.mean((y_true - y_pred) ** 2))


def intercept_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact partial derivative dL / d(beta_0) = -2 * mean(y - y_hat)."""
    return float(-2.0 * np.mean(y_true - y_pred))


# -----------------------------------------------------------
# 1. UPDATE BUDGET COMPARISON: BATCH VS. MINI-BATCH VS. SGD
# -----------------------------------------------------------
n_rows_demo = 300
epochs_demo = 50
batch_size_demo = 30

updates_bgd = epochs_demo * 1
updates_mbgd = epochs_demo * int(np.ceil(n_rows_demo / batch_size_demo))
updates_sgd = epochs_demo * n_rows_demo

print(f"\n--- 1. Gradient Update Count Comparison (N={n_rows_demo} rows, {epochs_demo} epochs) ---")
print(f"  Batch GD (batch={n_rows_demo}):       {updates_bgd:5d} updates (1 per epoch — full dataset average)")
print(f"  Mini-Batch GD (batch={batch_size_demo}):   {updates_mbgd:5d} updates ({n_rows_demo // batch_size_demo} per epoch — balanced)")
print(f"  Stochastic GD (batch=1):     {updates_sgd:5d} updates ({n_rows_demo} per epoch — 1 per row)")

# -----------------------------------------------------------
# 2. VERIFY 2-ROW CONCRETE EXPANSION VS. VECTORIZED FORMULA
# -----------------------------------------------------------
# Concrete 2-row, 2-feature example from video [00:10:53]
X_toy = np.array([[8.1, 120.0], [7.5, 95.0]], dtype=float)
y_toy = np.array([3.2, 3.5], dtype=float)
beta_0_init = 0.0
betas_init = np.array([1.0, 1.0], dtype=float)

# Explicit row-by-row calculation
y1_hat = beta_0_init + betas_init[0] * X_toy[0, 0] + betas_init[1] * X_toy[0, 1]
y2_hat = beta_0_init + betas_init[0] * X_toy[1, 0] + betas_init[1] * X_toy[1, 1]
grad_explicit = -(2.0 / 2.0) * ((y_toy[0] - y1_hat) + (y_toy[1] - y2_hat))

# Vectorized formula: -2 * np.mean(y - y_hat)
y_hat_vec = X_toy @ betas_init + beta_0_init
grad_vectorized = intercept_gradient(y_toy, y_hat_vec)

# Central finite-difference verification
eps = 1e-6
loss_plus = mse_loss(y_toy, X_toy @ betas_init + (beta_0_init + eps))
loss_minus = mse_loss(y_toy, X_toy @ betas_init + (beta_0_init - eps))
grad_numeric = (loss_plus - loss_minus) / (2.0 * eps)

assert np.isclose(grad_explicit, grad_vectorized, atol=1e-12)
assert np.isclose(grad_vectorized, grad_numeric, rtol=1e-7)
print("\n--- 2. Intercept Partial Derivative Verification (2-Row Proof) ---")
print(f"  Explicit 2-row sum: {grad_explicit:.6f}")
print(f"  Vectorized formula: {grad_vectorized:.6f}")
print(f"  Numerical gradient: {grad_numeric:.6f}")

# -----------------------------------------------------------
# 3. ISOLATED INTERCEPT CONVERGENCE ON 10-FEATURE DIABETES DATA
# -----------------------------------------------------------
X_diab, y_diab = load_diabetes(return_X_y=True)
ols = LinearRegression().fit(X_diab, y_diab)

# Hold the 10 feature weights fixed at OLS values and optimize beta_0 from 0.0
fixed_weights = ols.coef_.copy()
beta_0_curr = 0.0
lr = 0.25
epochs = 30

b0_history = [beta_0_curr]
loss_history = [mse_loss(y_diab, X_diab @ fixed_weights + beta_0_curr)]

for _ in range(epochs):
    y_pred_curr = X_diab @ fixed_weights + beta_0_curr
    grad_b0 = intercept_gradient(y_diab, y_pred_curr)
    beta_0_curr = beta_0_curr - lr * grad_b0
    b0_history.append(beta_0_curr)
    loss_history.append(mse_loss(y_diab, X_diab @ fixed_weights + beta_0_curr))

assert np.isclose(beta_0_curr, ols.intercept_, atol=1e-6), "Intercept failed to converge to OLS!"
print(f"\n--- 3. 10-Feature Diabetes Intercept Convergence (30 Epochs, lr={lr}) ---")
print(f"  Start beta_0 = 0.0 -> Final beta_0 = {beta_0_curr:.6f} | OLS intercept_ = {ols.intercept_:.6f}")

# -----------------------------------------------------------
# 4. SAVE PART 1 DIAGNOSTIC VISUALIZATION
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

# Panel 1: Intercept Convergence from 0.0 to ~152.13
axes[0].plot(b0_history, marker="o", markersize=4, color="steelblue", lw=2.2, label="Batch GD Intercept β₀(t)")
axes[0].axhline(ols.intercept_, color="crimson", linestyle="--", lw=1.8, label=f"OLS Target β₀* = {ols.intercept_:.2f}")
axes[0].set_title("1. n-D Intercept Convergence on Diabetes (442 × 10)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Intercept Value (β₀)")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend(loc="lower right")

# Panel 2: MSE Loss Drop Across Epochs
axes[1].plot(loss_history, marker="s", markersize=4, color="seagreen", lw=2.2, label="MSE Cost L(β₀)")
axes[1].set_title("2. Mean Squared Error Minimization Across 30 Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE Loss")
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig("visualizations/bgd_part1_intercept_and_variants.png", dpi=150)
plt.close()
print("\nSaved Part 1 diagnostic plot -> 'visualizations/bgd_part1_intercept_and_variants.png'")