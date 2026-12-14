import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

print("=" * 72)
print("GRADIENT DESCENT (PART 1): 1D INTERCEPT OPTIMIZATION & STEP MECHANICS")
print("=" * 72)


def compute_loss(x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    """Sum of Squared Residuals loss L(b) = sum((y_i - (m*x_i + b))^2)."""
    return float(np.sum((y - (m * x + b)) ** 2))


def compute_db_gradient(x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    """Exact derivative dL/db = -2 * sum(y_i - m*x_i - b)."""
    return float(-2.0 * np.sum(y - (m * x + b)))


def run_1d_intercept_gd(
    x: np.ndarray,
    y: np.ndarray,
    fixed_m: float,
    b_init: float = 0.0,
    learning_rate: float = 0.1,
    epochs: int = 15,
    tol: float = 1e-6,
) -> list[dict]:
    """Iteratively optimize intercept b while holding slope m constant."""
    b_curr = float(b_init)
    history = [
        {
            "epoch": 0,
            "b": b_curr,
            "loss": compute_loss(x, y, fixed_m, b_curr),
            "grad_b": compute_db_gradient(x, y, fixed_m, b_curr),
            "step_size": 0.0,
        }
    ]

    for epoch in range(1, epochs + 1):
        grad_b = compute_db_gradient(x, y, fixed_m, b_curr)
        step_size = learning_rate * grad_b
        b_next = b_curr - step_size
        loss_next = compute_loss(x, y, fixed_m, b_next)

        history.append(
            {
                "epoch": epoch,
                "b": b_next,
                "loss": loss_next,
                "grad_b": grad_b,
                "step_size": step_size,
            }
        )

        if abs(b_next - b_curr) < tol:
            break
        b_curr = b_next

    return history


# -----------------------------------------------------------
# 1. GENERATE DATASET & COMPUTE GROUND-TRUTH OLS PARAMETERS
# -----------------------------------------------------------
X, y = make_regression(
    n_samples=4,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=80.0,
    random_state=13,
)
x_1d = X.reshape(-1)

ols = LinearRegression().fit(X, y)
true_m = float(ols.coef_[0])
true_b = float(ols.intercept_)

print(f"\nGround-Truth OLS Parameters -> Slope (m): {true_m:.4f} | Intercept (b): {true_b:.4f}")

# -----------------------------------------------------------
# 2. STEP-BY-STEP ITERATION TRACE FROM b_init = 0.0 (lr = 0.1)
# -----------------------------------------------------------
history_zero = run_1d_intercept_gd(
    x_1d, y, fixed_m=true_m, b_init=0.0, learning_rate=0.1, epochs=15
)

print("\n--- Epoch-by-Epoch Trace (Starting at b = 0.0, lr = 0.1) ---")
for row in history_zero[:8]:
    print(
        f"  Epoch {row['epoch']:2d} | b = {row['b']:8.4f} | "
        f"dL/db = {row['grad_b']:9.3f} | step = {row['step_size']:8.4f} | "
        f"Loss = {row['loss']:10.2f}"
    )

final_b_zero = history_zero[-1]["b"]
assert np.isclose(final_b_zero, true_b, atol=1e-4), "Failed to converge from b=0!"

# -----------------------------------------------------------
# 3. CONVERGENCE FROM EXTREME NEGATIVE START (b_init = -100.0)
# -----------------------------------------------------------
history_neg100 = run_1d_intercept_gd(
    x_1d, y, fixed_m=true_m, b_init=-100.0, learning_rate=0.1, epochs=15
)
final_b_neg100 = history_neg100[-1]["b"]
assert np.isclose(final_b_neg100, true_b, atol=1e-4), "Failed to converge from b=-100!"

print(
    f"\nConvergence Parity Check:"
    f"\n  Start b =    0.0 -> Converged b = {final_b_zero:.6f} (OLS = {true_b:.6f})"
    f"\n  Start b = -100.0 -> Converged b = {final_b_neg100:.6f} (OLS = {true_b:.6f})"
)

# -----------------------------------------------------------
# 4. VISUALIZE LINE SHIFTING & PARABOLIC LOSS DESCENT
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Panel 1: Regression Line Marching Toward OLS Best-Fit Line Across Epochs
axes[0].scatter(x_1d, y, color="navy", s=65, zorder=5, label="Observations (n=4)")
x_grid = np.linspace(x_1d.min() - 0.3, x_1d.max() + 0.3, 100)

epochs_to_plot = [0, 1, 2, 3, len(history_neg100) - 1]
alphas = [0.35, 0.5, 0.65, 0.8, 1.0]
for ep_idx, alpha_val in zip(epochs_to_plot, alphas):
    if ep_idx < len(history_neg100):
        b_ep = history_neg100[ep_idx]["b"]
        axes[0].plot(
            x_grid,
            true_m * x_grid + b_ep,
            color="seagreen",
            alpha=alpha_val,
            lw=1.8,
            label=f"Epoch {ep_idx}: b = {b_ep:.2f}",
        )

axes[0].plot(
    x_grid,
    true_m * x_grid + true_b,
    color="crimson",
    linestyle="--",
    lw=2.4,
    label=f"OLS Target: b = {true_b:.2f}",
)
axes[0].set_title("1. Line Convergence with Fixed Slope m (Start b = -100)")
axes[0].set_xlabel("Feature (X)")
axes[0].set_ylabel("Target (Y)")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend(loc="upper left", fontsize=8.5)

# Panel 2: 1D Parabolic Cost Curve L(b) & Gradient Descent Trajectory
b_range = np.linspace(-115.0, true_b + 115.0, 200)
loss_curve = [compute_loss(x_1d, y, true_m, b_val) for b_val in b_range]

axes[1].plot(b_range, loss_curve, color="steelblue", lw=2.3, label="Loss Parabola L(b)")
traj_b = [row["b"] for row in history_neg100[:7]]
traj_loss = [row["loss"] for row in history_neg100[:7]]

axes[1].plot(
    traj_b, traj_loss, marker="o", color="darkorange", lw=1.8, markersize=7,
    label="GD Steps (Large -> Small)"
)
axes[1].scatter(
    [true_b], [compute_loss(x_1d, y, true_m, true_b)],
    color="crimson", s=110, zorder=6, label=f"Global Minimum (b = {true_b:.2f})"
)
axes[1].set_title("2. Parabolic Loss Surface L(b) & Step Shrinkage")
axes[1].set_xlabel("Intercept Parameter (b)")
axes[1].set_ylabel("Sum of Squared Errors L(b)")
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend(loc="upper center", fontsize=8.5)

plt.tight_layout()
plt.savefig("visualizations/gd_1d_intercept_convergence.png", dpi=150)
plt.close()
print("\nSaved visualization -> 'visualizations/gd_1d_intercept_convergence.png'")