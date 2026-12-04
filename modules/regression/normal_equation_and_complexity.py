import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

print("=" * 72)
print("MULTIPLE LINEAR REGRESSION (PART 2): NORMAL EQUATION & O(m³) SCALING")
print("=" * 72)


def solve_normal_equation(X_raw: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
    """Compute beta = (X^T X)^(-1) X^T y with leading bias column of 1s."""
    n_samples = X_raw.shape[0]
    X_design = np.hstack([np.ones((n_samples, 1), dtype=float), X_raw])
    y_col = y_raw.reshape(-1, 1)

    XtX = X_design.T @ X_design
    Xty = X_design.T @ y_col
    beta = np.linalg.inv(XtX) @ Xty
    return beta.reshape(-1)


# -----------------------------------------------------------
# 1. VERIFY NORMAL EQUATION PARITY AGAINST SCIKIT-LEARN
# -----------------------------------------------------------
X_raw, y_raw = make_regression(
    n_samples=200,
    n_features=4,
    n_informative=4,
    noise=12.0,
    random_state=42,
)

beta_ols = solve_normal_equation(X_raw, y_raw)
sk_lr = LinearRegression().fit(X_raw, y_raw)
beta_sklearn = np.concatenate([[sk_lr.intercept_], sk_lr.coef_])

print("\n--- Parameter Comparison: Normal Equation vs. Scikit-Learn ---")
print(f"Normal Equation beta: {np.round(beta_ols, 8)}")
print(f"Scikit-Learn beta:    {np.round(beta_sklearn, 8)}")

assert np.allclose(beta_ols, beta_sklearn, atol=1e-10), "Normal Equation diverged from Sklearn!"
print("Parity Check Passed: Exact match to 1e-10 precision.")

# -----------------------------------------------------------
# 2. BENCHMARK O(m³) MATRIX INVERSION VS. GRADIENT STEPS
# -----------------------------------------------------------
rng = np.random.default_rng(42)
n_fixed = 2000
feature_counts = [10, 50, 100, 250, 500, 1000, 1500, 2000]

normal_eq_times_ms = []
gd_epoch_times_ms = []

print(f"\n--- Computational Scaling Benchmark (Fixed n={n_fixed} rows) ---")
for m in feature_counts:
    X_bench = rng.normal(size=(n_fixed, m))
    X_design_bench = np.hstack([np.ones((n_fixed, 1)), X_bench])
    y_bench = rng.normal(size=(n_fixed, 1))

    # Time Normal Equation: (X^T X)^(-1) X^T y
    t0 = time.perf_counter()
    XtX = X_design_bench.T @ X_design_bench
    _ = np.linalg.inv(XtX) @ (X_design_bench.T @ y_bench)
    t_normal = (time.perf_counter() - t0) * 1000.0
    normal_eq_times_ms.append(t_normal)

    # Time 50 iterations of Batch Gradient Descent (no matrix inversion)
    beta_gd = np.zeros((m + 1, 1))
    lr = 0.01
    t0 = time.perf_counter()
    for _ in range(50):
        grad = (2.0 / n_fixed) * (X_design_bench.T @ (X_design_bench @ beta_gd - y_bench))
        beta_gd -= lr * grad
    t_gd = (time.perf_counter() - t0) * 1000.0
    gd_epoch_times_ms.append(t_gd)

    print(
        f"  Features m = {m:4d} | Normal Eq: {t_normal:7.2f} ms | "
        f"Gradient Descent (50 steps): {t_gd:7.2f} ms"
    )

# -----------------------------------------------------------
# 3. SAVE SCALING DIAGNOSTIC VISUALIZATION
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, ax = plt.subplots(figsize=(9, 5.2))

ax.plot(
    feature_counts, normal_eq_times_ms, marker="o", lw=2.3, color="crimson",
    label="Normal Equation — O(m³) Matrix Inversion"
)
ax.plot(
    feature_counts, gd_epoch_times_ms, marker="s", lw=2.3, color="steelblue",
    label="Gradient Descent (50 steps) — O(k·n·m) Linear in m"
)

ax.set_title(f"Why Gradient Descent Scales: Normal Equation vs. Iterative Updates (n = {n_fixed})")
ax.set_xlabel("Number of Input Features (m)")
ax.set_ylabel("Execution Time (milliseconds)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left")

plt.tight_layout()
plt.savefig("visualizations/normal_equation_complexity.png", dpi=150)
plt.close()
print("\nSaved complexity benchmark plot -> 'visualizations/normal_equation_complexity.png'")