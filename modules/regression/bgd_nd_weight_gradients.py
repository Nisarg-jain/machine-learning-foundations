import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

print("=" * 72)
print("BATCH GRADIENT DESCENT (PART 2): WEIGHT DERIVATIVES & VECTORIZATION")
print("=" * 72)


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error loss: (1 / n) * sum((y_i - y_hat_i)^2)."""
    return float(np.mean((y_true - y_pred) ** 2))


def compute_weight_gradients_loop(X: np.ndarray, y: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    """Compute dL / d(beta_j) = -(2 / n) * sum((y_i - y_hat_i) * x_ij) column by column."""
    n_samples, n_features = X.shape
    residuals = y - y_hat
    grads = np.zeros(n_features, dtype=float)
    for j in range(n_features):
        grads[j] = -(2.0 / n_samples) * np.sum(residuals * X[:, j])
    return grads


def compute_weight_gradients_vectorized(X: np.ndarray, y: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    """Vectorized weight gradients: -(2 / n) * ((y - y_hat)^T @ X)."""
    n_samples = X.shape[0]
    residuals = y - y_hat
    return -(2.0 / n_samples) * (residuals @ X)


# -----------------------------------------------------------
# 1. CONCRETE 2-ROW, 2-FEATURE EXPLICIT DERIVATION PROOF
# -----------------------------------------------------------
X_toy = np.array([[8.1, 120.0], [7.5, 95.0]], dtype=float)
y_toy = np.array([3.2, 3.5], dtype=float)
b0_init = 0.0
betas_init = np.array([1.0, 1.0], dtype=float)

# Row-by-row predictions and manual chain-rule derivatives
y1_hat = b0_init + betas_init[0] * X_toy[0, 0] + betas_init[1] * X_toy[0, 1]
y2_hat = b0_init + betas_init[0] * X_toy[1, 0] + betas_init[1] * X_toy[1, 1]

grad_b1_explicit = -(2.0 / 2.0) * ((y_toy[0] - y1_hat) * X_toy[0, 0] + (y_toy[1] - y2_hat) * X_toy[1, 0])
grad_b2_explicit = -(2.0 / 2.0) * ((y_toy[0] - y1_hat) * X_toy[0, 1] + (y_toy[1] - y2_hat) * X_toy[1, 1])

y_hat_toy = X_toy @ betas_init + b0_init
grads_toy_vec = compute_weight_gradients_vectorized(X_toy, y_toy, y_hat_toy)

assert np.isclose(grad_b1_explicit, grads_toy_vec[0], atol=1e-12)
assert np.isclose(grad_b2_explicit, grads_toy_vec[1], atol=1e-12)

print("\n--- 1. Concrete 2-Row, 2-Feature Chain-Rule Proof ---")
print(f"  Explicit dL/d(beta_1): {grad_b1_explicit:10.4f} | Vectorized[0]: {grads_toy_vec[0]:10.4f}")
print(f"  Explicit dL/d(beta_2): {grad_b2_explicit:10.4f} | Vectorized[1]: {grads_toy_vec[1]:10.4f}")

# -----------------------------------------------------------
# 2. 10-FEATURE DIABETES PARITY: LOOP VS. VECTORIZED VS. NUMERIC
# -----------------------------------------------------------
diabetes = load_diabetes()
X_diab, y_diab = diabetes.data, diabetes.target
feature_names = diabetes.feature_names
n_samples, n_features = X_diab.shape

# Standard initialization from Part 2: intercept_ = 0.0, coef_ = ones(m)
intercept_curr = 0.0
coef_curr = np.ones(n_features, dtype=float)
y_hat_init = (X_diab @ coef_curr) + intercept_curr

grads_loop = compute_weight_gradients_loop(X_diab, y_diab, y_hat_init)
grads_vec = compute_weight_gradients_vectorized(X_diab, y_diab, y_hat_init)

# Central finite-difference check across all 10 feature weights
eps = 1e-5
grads_numeric = np.zeros(n_features, dtype=float)
for j in range(n_features):
    coef_plus = coef_curr.copy()
    coef_minus = coef_curr.copy()
    coef_plus[j] += eps
    coef_minus[j] -= eps

    loss_plus = mse_loss(y_diab, (X_diab @ coef_plus) + intercept_curr)
    loss_minus = mse_loss(y_diab, (X_diab @ coef_minus) + intercept_curr)
    grads_numeric[j] = (loss_plus - loss_minus) / (2.0 * eps)

assert np.allclose(grads_loop, grads_vec, atol=1e-10), "Loop vs. Vectorized gradient mismatch!"
assert np.allclose(grads_vec, grads_numeric, rtol=1e-5, atol=1e-5), "Vectorized vs. Finite-Difference mismatch!"

print(f"\n--- 2. Diabetes (442 x 10) Initial Weight Gradients (coef_ = ones(10)) ---")
for fname, g_vec, g_num in zip(feature_names, grads_vec, grads_numeric):
    print(f"  Feature '{fname:4s}' -> Vectorized dL/d(beta): {g_vec:10.6f} | Finite-Diff: {g_num:10.6f}")
print("Parity Check Passed: Loop, Vectorized, and Numerical gradients match.")

# Demonstrate one simultaneous parameter update step
lr = 0.5
intercept_grad = -2.0 * np.mean(y_diab - y_hat_init)
intercept_next = intercept_curr - lr * intercept_grad
coef_next = coef_curr - lr * grads_vec
print(
    f"\nSingle Update Step (lr={lr}):"
    f"\n  intercept_: 0.0000 -> {intercept_next:.4f}"
    f"\n  coef_[:3]:  [1.0000, 1.0000, 1.0000] -> {np.round(coef_next[:3], 4)}"
)

# -----------------------------------------------------------
# 3. RUNTIME BENCHMARK: PYTHON COLUMN LOOP VS. MATRIX DOT PRODUCT
# -----------------------------------------------------------
rng = np.random.default_rng(42)
n_bench = 2000
feature_grid = [10, 50, 100, 250, 500, 1000, 2000]
loop_times_ms = []
vec_times_ms = []

print(f"\n--- 3. Gradient Computation Speedup (n={n_bench} rows, 200 passes) ---")
for m_dim in feature_grid:
    X_b = rng.normal(size=(n_bench, m_dim))
    y_b = rng.normal(size=n_bench)
    y_hat_b = rng.normal(size=n_bench)

    t0 = time.perf_counter()
    for _ in range(200):
        _ = compute_weight_gradients_loop(X_b, y_b, y_hat_b)
    t_loop = (time.perf_counter() - t0) * 1000.0
    loop_times_ms.append(t_loop)

    t0 = time.perf_counter()
    for _ in range(200):
        _ = compute_weight_gradients_vectorized(X_b, y_b, y_hat_b)
    t_vec = (time.perf_counter() - t0) * 1000.0
    vec_times_ms.append(t_vec)

    print(f"  m = {m_dim:4d} features | Loop: {t_loop:7.2f} ms | Vectorized: {t_vec:6.2f} ms ({t_loop / max(t_vec, 1e-6):.1f}x faster)")

# -----------------------------------------------------------
# 4. SAVE PART 2 DIAGNOSTIC VISUALIZATION
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

# Panel 1: Initial Feature Weight Gradients on Diabetes Dataset
bar_colors = ["crimson" if g < 0 else "steelblue" for g in grads_vec]
axes[0].barh(feature_names, grads_vec, color=bar_colors, alpha=0.85)
axes[0].axvline(0, color="black", lw=0.9)
axes[0].set_title("1. Initial Weight Gradients ∂L/∂βⱼ on Diabetes (β₀=0, βⱼ=1)")
axes[0].set_xlabel("Gradient Value ∂L/∂βⱼ (Negative → Weight Increases)")
axes[0].grid(axis="x", linestyle=":", alpha=0.6)

# Panel 2: Python Column Loop vs. Vectorized Dot Product Runtime
axes[1].plot(feature_grid, loop_times_ms, marker="o", color="crimson", lw=2.2, label="Python Column Loop O(m) calls")
axes[1].plot(feature_grid, vec_times_ms, marker="s", color="seagreen", lw=2.2, label="Vectorized Matrix Dot Product -(2/n)(y - ŷ)ᵀX")
axes[1].set_title(f"2. Vectorization Speedup Across Feature Counts (n = {n_bench})")
axes[1].set_xlabel("Number of Input Features (m)")
axes[1].set_ylabel("Time for 200 Gradient Evaluations (ms)")
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend(loc="upper left")

plt.tight_layout()
plt.savefig("visualizations/bgd_part2_weight_gradients.png", dpi=150)
plt.close()
print("\nSaved Part 2 diagnostic plot -> 'visualizations/bgd_part2_weight_gradients.png'")