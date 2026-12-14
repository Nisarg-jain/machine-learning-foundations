import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

print("=" * 72)
print("GRADIENT DESCENT (PART 2): 1D CLASS, LEARNING RATE & 3D LOSS SURFACE")
print("=" * 72)


class InterceptGDRegressor:
    """1D Gradient Descent optimizer for intercept b with fixed slope m."""

    def __init__(self, fixed_m: float, learning_rate: float = 0.001, epochs: int = 100, b_init: float = -120.0):
        self.fixed_m = float(fixed_m)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.b_init = float(b_init)
        self.b_ = None
        self.b_history_ = []
        self.loss_history_ = []

    def _loss(self, x: np.ndarray, y: np.ndarray, b_val: float) -> float:
        return float(np.sum((y - (self.fixed_m * x + b_val)) ** 2))

    def fit(self, X, y):
        x = np.asarray(X, dtype=float).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        b_curr = self.b_init
        self.b_history_ = [b_curr]
        self.loss_history_ = [self._loss(x, y_arr, b_curr)]

        for _ in range(self.epochs):
            grad_b = -2.0 * np.sum(y_arr - (self.fixed_m * x + b_curr))
            b_curr = b_curr - self.learning_rate * grad_b
            self.b_history_.append(b_curr)
            self.loss_history_.append(self._loss(x, y_arr, b_curr))

        self.b_ = float(b_curr)
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=float).reshape(-1)
        return self.fixed_m * x + self.b_


def loss_2d(x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    """Sum of Squared Errors L(m, b) = sum((y_i - m*x_i - b)^2)."""
    return float(np.sum((y - m * x - b) ** 2))


def analytical_gradients_2d(x: np.ndarray, y: np.ndarray, m: float, b: float) -> tuple[float, float]:
    """Exact partial derivatives (dL/dm, dL/db) derived via chain rule."""
    residuals = y - m * x - b
    grad_m = float(-2.0 * np.sum(residuals * x))
    grad_b = float(-2.0 * np.sum(residuals))
    return grad_m, grad_b


# -----------------------------------------------------------
# 1. GENERATE 100-SAMPLE DATASET & COMPUTE OLS REFERENCE
# -----------------------------------------------------------
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20.0,
    random_state=13,
)
x_1d = X.reshape(-1)

ols = LinearRegression().fit(X, y)
true_m = float(ols.coef_[0])
true_b = float(ols.intercept_)
print(f"\nOLS Ground Truth (n=100) -> Slope (m): {true_m:.4f} | Intercept (b): {true_b:.4f}")

# -----------------------------------------------------------
# 2. LEARNING RATE STABILITY PROOF (n=100 -> Stability Limit lr = 1/n = 0.01)
# -----------------------------------------------------------
gd_slow = InterceptGDRegressor(fixed_m=true_m, learning_rate=0.0001, epochs=40, b_init=-120.0).fit(X, y)
gd_opt = InterceptGDRegressor(fixed_m=true_m, learning_rate=0.001, epochs=40, b_init=-120.0).fit(X, y)
gd_bounce = InterceptGDRegressor(fixed_m=true_m, learning_rate=0.01, epochs=40, b_init=-120.0).fit(X, y)

# Full 100-epoch convergence check at lr = 0.001
gd_converged = InterceptGDRegressor(fixed_m=true_m, learning_rate=0.001, epochs=100, b_init=-120.0).fit(X, y)
assert np.isclose(gd_converged.b_, true_b, atol=1e-4), "1D GDRegressor failed to converge!"

print("\n--- 1D InterceptGDRegressor Learning Rate Comparison (40 Epochs) ---")
print(f"  lr = 0.0001 (Too Slow):   final b = {gd_slow.b_:8.3f} (Still far from {true_b:.3f})")
print(f"  lr = 0.0010 (Optimal):    final b = {gd_opt.b_:8.3f} (100 epochs -> {gd_converged.b_:.6f})")
print(f"  lr = 0.0100 (Oscillating): bounces between {min(gd_bounce.b_history_):.1f} and {max(gd_bounce.b_history_):.1f}")

# -----------------------------------------------------------
# 3. FINITE-DIFFERENCE GRADIENT CHECK FOR (dL/dm, dL/db)
# -----------------------------------------------------------
test_m, test_b = 10.0, -50.0
eps = 1e-6

ana_dm, ana_db = analytical_gradients_2d(x_1d, y, test_m, test_b)
num_dm = (loss_2d(x_1d, y, test_m + eps, test_b) - loss_2d(x_1d, y, test_m - eps, test_b)) / (2.0 * eps)
num_db = (loss_2d(x_1d, y, test_m, test_b + eps) - loss_2d(x_1d, y, test_m, test_b - eps)) / (2.0 * eps)

assert np.isclose(ana_dm, num_dm, rtol=1e-6), "Analytical dL/dm does not match numerical gradient!"
assert np.isclose(ana_db, num_db, rtol=1e-6), "Analytical dL/db does not match numerical gradient!"

print("\n--- 2D Partial Derivative Verification at (m=10.0, b=-50.0) ---")
print(f"  dL/dm -> Analytical: {ana_dm:12.4f} | Numerical: {num_dm:12.4f}")
print(f"  dL/db -> Analytical: {ana_db:12.4f} | Numerical: {num_db:12.4f}")
print("Gradient Check Passed: Exact chain-rule derivatives verified.")

# -----------------------------------------------------------
# 4. SIMULTANEOUS 2-PARAMETER DESCENT DOWN 3D PARABOLOID BOWL
# -----------------------------------------------------------
m_curr, b_curr = 100.0, -120.0
lr_2d = 0.0015
epochs_2d = 60

traj_m = [m_curr]
traj_b = [b_curr]
traj_loss = [loss_2d(x_1d, y, m_curr, b_curr)]

for _ in range(epochs_2d):
    dm, db = analytical_gradients_2d(x_1d, y, m_curr, b_curr)
    m_curr = m_curr - lr_2d * dm
    b_curr = b_curr - lr_2d * db
    traj_m.append(m_curr)
    traj_b.append(b_curr)
    traj_loss.append(loss_2d(x_1d, y, m_curr, b_curr))

assert np.isclose(m_curr, true_m, atol=1e-2) and np.isclose(b_curr, true_b, atol=1e-2)
print(
    f"\n2D Paraboloid Descent (60 epochs) -> Converged (m={m_curr:.4f}, b={b_curr:.4f}) "
    f"vs OLS (m={true_m:.4f}, b={true_b:.4f})"
)

# -----------------------------------------------------------
# 5. GENERATE 2x2 DIAGNOSTIC VISUALIZATION
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig = plt.figure(figsize=(15, 11))

# Panel 1: Effect of Learning Rate (Loss vs. Epochs)
ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(gd_slow.loss_history_, label="lr = 0.0001 (Too Low - Slow)", color="steelblue", lw=2)
ax1.plot(gd_opt.loss_history_, label="lr = 0.0010 (Optimal - Smooth Elbow)", color="seagreen", lw=2.3)
ax1.plot(gd_bounce.loss_history_, label="lr = 0.0100 (Stability Limit - Bouncing)", color="crimson", linestyle="--", lw=1.8)
ax1.set_title("1. Effect of Learning Rate on Cost Convergence (n = 100)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Sum of Squared Errors L(b)")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper right", fontsize=8.5)

# Panel 2: Parameter b Convergence Across Epochs
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(gd_converged.b_history_, color="darkorange", lw=2.2, label="Learned Intercept b(t)")
ax2.axhline(true_b, color="crimson", linestyle="--", lw=1.8, label=f"OLS Intercept ({true_b:.2f})")
ax2.set_title("2. Intercept Stabilization Across 100 Epochs (lr = 0.001)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Intercept Value (b)")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="lower right")

# Panel 3: 3D Paraboloid Loss Surface L(m, b) & Descent Path
ax3 = fig.add_subplot(2, 2, 3, projection="3d")
m_grid = np.linspace(-40.0, 110.0, 45)
b_grid = np.linspace(-130.0, 120.0, 45)
M_mesh, B_mesh = np.meshgrid(m_grid, b_grid)
L_mesh = np.array(
    [[loss_2d(x_1d, y, m_val, b_val) for m_val in m_grid] for b_val in b_grid]
)

ax3.plot_surface(M_mesh, B_mesh, L_mesh, cmap="viridis", alpha=0.55, edgecolor="none")
ax3.plot(traj_m, traj_b, traj_loss, color="crimson", marker="o", markersize=3.5, lw=2.2, label="GD Trajectory")
ax3.scatter([true_m], [true_b], [loss_2d(x_1d, y, true_m, true_b)], color="black", s=70, zorder=6, label="Global Minimum")
ax3.set_title("3. 3D Paraboloid Loss Bowl L(m, b) Descent")
ax3.set_xlabel("Slope (m)")
ax3.set_ylabel("Intercept (b)")
ax3.set_zlabel("Cost L(m, b)")
ax3.view_init(elev=28, azim=42)

# Panel 4: 2D Contour Map of Loss Bowl
ax4 = fig.add_subplot(2, 2, 4)
contours = ax4.contourf(M_mesh, B_mesh, L_mesh, levels=22, cmap="viridis", alpha=0.8)
plt.colorbar(contours, ax=ax4, label="Cost L(m, b)")
ax4.plot(traj_m, traj_b, color="white", marker="o", markersize=3.5, lw=1.8, label="Gradient Descent Path")
ax4.scatter([true_m], [true_b], color="crimson", edgecolors="white", s=90, zorder=6, label="OLS Global Minimum")
ax4.set_title("4. Top-Down Contour Projection of 2D Optimization")
ax4.set_xlabel("Slope (m)")
ax4.set_ylabel("Intercept (b)")
ax4.legend(loc="upper right", fontsize=8.5)

plt.tight_layout()
plt.savefig("visualizations/gd_2d_loss_surface_and_diagnostics.png", dpi=150)
plt.close()
print("\nSaved 3D loss surface & diagnostics -> 'visualizations/gd_2d_loss_surface_and_diagnostics.png'")