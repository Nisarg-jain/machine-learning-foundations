import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

print("=" * 72)
print("GRADIENT DESCENT (PART 3): FULL 2-PARAMETER ESTIMATOR & DYNAMICS")
print("=" * 72)


class ManualGradientDescentRegressor(BaseEstimator, RegressorMixin):
    """
    Scikit-Learn compliant Simple Linear Regression trained via
    Batch Gradient Descent over both slope (m) and intercept (b).
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        epochs: int = 150,
        m_init: float = 100.0,
        b_init: float = -120.0,
        tol: float = 1e-7,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.m_init = m_init
        self.b_init = b_init
        self.tol = tol

    def _compute_loss(self, x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
        return float(np.sum((y - (m * x + b)) ** 2))

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if X_arr.ndim == 2 and X_arr.shape[1] != 1:
            raise ValueError("ManualGradientDescentRegressor expects a single input feature.")

        x = X_arr.reshape(-1)
        m_curr = float(self.m_init)
        b_curr = float(self.b_init)

        self.m_history_ = [m_curr]
        self.b_history_ = [b_curr]
        self.loss_history_ = [self._compute_loss(x, y_arr, m_curr, b_curr)]

        for _ in range(int(self.epochs)):
            residuals = y_arr - (m_curr * x + b_curr)

            # Simultaneous partial derivatives dL/db and dL/dm
            grad_b = -2.0 * np.sum(residuals)
            grad_m = -2.0 * np.sum(residuals * x)

            m_next = m_curr - float(self.learning_rate) * grad_m
            b_next = b_curr - float(self.learning_rate) * grad_b

            self.m_history_.append(m_next)
            self.b_history_.append(b_next)
            self.loss_history_.append(self._compute_loss(x, y_arr, m_next, b_next))

            if max(abs(m_next - m_curr), abs(b_next - b_curr)) < float(self.tol):
                m_curr, b_curr = m_next, b_next
                break

            m_curr, b_curr = m_next, b_next

        self.coef_ = np.array([m_curr], dtype=float)
        self.intercept_ = float(b_curr)
        self.n_features_in_ = 1
        return self

    def predict(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])
        x = np.asarray(X, dtype=float).reshape(-1)
        return x * self.coef_[0] + self.intercept_


# -----------------------------------------------------------
# 1. VERIFY CONVERGENCE PARITY & CROSS-VALIDATION COMPATIBILITY
# -----------------------------------------------------------
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20.0,
    random_state=13,
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

gd_model = ManualGradientDescentRegressor(learning_rate=0.001, epochs=200, m_init=100.0, b_init=-120.0)
gd_model.fit(X_train, y_train)

ols_model = LinearRegression().fit(X_train, y_train)

print("\n--- 1. Parameter & Holdout Parity vs. Closed-Form OLS ---")
print(f"Manual GD -> slope (m): {gd_model.coef_[0]:.6f} | intercept (b): {gd_model.intercept_:.6f}")
print(f"Sklearn   -> slope (m): {ols_model.coef_[0]:.6f} | intercept (b): {ols_model.intercept_:.6f}")

assert np.isclose(gd_model.coef_[0], ols_model.coef_[0], atol=1e-5), "Slope m did not converge!"
assert np.isclose(gd_model.intercept_, ols_model.intercept_, atol=1e-5), "Intercept b did not converge!"

r2_gd = float(r2_score(y_test, gd_model.predict(X_test)))
r2_ols = float(r2_score(y_test, ols_model.predict(X_test)))
cv_scores = cross_val_score(
    ManualGradientDescentRegressor(learning_rate=0.001, epochs=200), X, y, cv=5, scoring="r2"
)

print(f"Holdout R² (GD vs OLS): {r2_gd:.6f} vs {r2_ols:.6f}")
print(f"5-Fold Cross-Val R²:    {cv_scores.mean():.4f} ± {cv_scores.std():.4f} (BaseEstimator clone verified)")

# -----------------------------------------------------------
# 2. EXPERIMENT A: NON-CONVEX LOSS LOCAL MINIMUM TRAP
# -----------------------------------------------------------
def non_convex_loss(theta: float) -> float:
    return 0.15 * (theta ** 2) + np.sin(2.2 * theta)


def non_convex_grad(theta: float) -> float:
    return 0.30 * theta + 2.2 * np.cos(2.2 * theta)


def trace_1d_nonconvex(theta_start: float, lr: float = 0.08, steps: int = 25) -> list[float]:
    path = [theta_start]
    curr = theta_start
    for _ in range(steps):
        curr = curr - lr * non_convex_grad(curr)
        path.append(curr)
    return path


path_local_trap = trace_1d_nonconvex(theta_start=2.3)    # Gets trapped in higher right-side valley
path_global_find = trace_1d_nonconvex(theta_start=-1.8)  # Converges into deeper global minimum

# -----------------------------------------------------------
# 3. EXPERIMENT B: FEATURE SCALING IMPACT ON CONTOUR GEOMETRY
# -----------------------------------------------------------
# Stretch feature X by 12x to create an elongated, ill-conditioned loss ravine
X_unscaled = X * 12.0
gd_unscaled = ManualGradientDescentRegressor(
    learning_rate=0.00008, epochs=45, m_init=25.0, b_init=-100.0
).fit(X_unscaled, y)
ols_unscaled = LinearRegression().fit(X_unscaled, y)

X_scaled = StandardScaler().fit_transform(X_unscaled)
gd_scaled = ManualGradientDescentRegressor(
    learning_rate=0.002, epochs=45, m_init=25.0, b_init=-100.0
).fit(X_scaled, y)
ols_scaled = LinearRegression().fit(X_scaled, y)

print("\n--- 2. Feature Scaling Convergence Check (45 Epochs) ---")
print(
    f"Unscaled Ravine -> Intercept = {gd_unscaled.intercept_:7.2f} "
    f"(Target = {ols_unscaled.intercept_:7.2f}, slow drift along canyon)"
)
print(
    f"Scaled Bowl     -> Intercept = {gd_scaled.intercept_:7.2f} "
    f"(Target = {ols_scaled.intercept_:7.2f}, converged cleanly)"
)

# -----------------------------------------------------------
# 4. GENERATE 2x2 DIAGNOSTIC DASHBOARD
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

# Panel 1: 2D Contour Trajectory for Joint (m, b) Optimization
ax = axes[0, 0]
m_vals = np.linspace(-30.0, 110.0, 60)
b_vals = np.linspace(-130.0, 60.0, 60)
M_g, B_g = np.meshgrid(m_vals, b_vals)
x_tr_1d = X_train.reshape(-1)
L_g = np.array([[np.sum((y_train - (mv * x_tr_1d + bv)) ** 2) for mv in m_vals] for bv in b_vals])

cf = ax.contourf(M_g, B_g, L_g, levels=22, cmap="viridis", alpha=0.82)
plt.colorbar(cf, ax=ax, label="Loss L(m, b)")
ax.plot(
    gd_model.m_history_[:40], gd_model.b_history_[:40],
    color="white", marker="o", markersize=3.5, lw=1.8, label="Joint GD Trajectory"
)
ax.scatter(
    [ols_model.coef_[0]], [ols_model.intercept_],
    color="crimson", edgecolors="white", s=95, zorder=6, label="OLS Minimum (m*, b*)"
)
ax.set_title("1. Top-Down Contour Path: Joint (m, b) Optimization")
ax.set_xlabel("Slope (m)")
ax.set_ylabel("Intercept (b)")
ax.legend(loc="upper right", fontsize=8.5)

# Panel 2: Learning Rate Regimes on Joint (m, b) Cost
ax = axes[0, 1]
for lr_val, label_txt, col in [
    (0.00015, "lr = 0.00015 (Too Slow)", "steelblue"),
    (0.0015, "lr = 0.0015 (Optimal)", "seagreen"),
    (0.0092, "lr = 0.0092 (Zig-Zag Overshoot)", "darkorange"),
]:
    trial = ManualGradientDescentRegressor(learning_rate=lr_val, epochs=35, m_init=100.0, b_init=-120.0).fit(X_train, y_train)
    ax.plot(trial.loss_history_, label=label_txt, color=col, lw=2)

ax.set_title("2. Effect of Learning Rate on 2-Parameter Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Sum of Squared Errors")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper right", fontsize=8.5)

# Panel 3: Non-Convex Loss Local Minimum Trap
ax = axes[1, 0]
theta_grid = np.linspace(-3.2, 3.5, 300)
ax.plot(theta_grid, [non_convex_loss(t) for t in theta_grid], color="navy", lw=2.3, label="Non-Convex Loss L(θ)")
ax.plot(
    path_local_trap, [non_convex_loss(t) for t in path_local_trap],
    marker="o", markersize=4, color="crimson", lw=1.6, label="Start θ=2.3 → Trapped in Local Min"
)
ax.plot(
    path_global_find, [non_convex_loss(t) for t in path_global_find],
    marker="s", markersize=4, color="seagreen", lw=1.6, label="Start θ=-1.8 → Reaches Global Min"
)
ax.set_title("3. Non-Convex Loss: Initialization & Local Minima Trap")
ax.set_xlabel("Parameter (θ)")
ax.set_ylabel("Loss L(θ)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper center", fontsize=8.5)

# Panel 4: Feature Scaling Impact (Unscaled Ravine vs. Scaled Circular Bowl)
ax = axes[1, 1]
ax.plot(gd_unscaled.b_history_, color="crimson", lw=2.1, label="Unscaled Feature (Slow Ravine Drift)")
ax.axhline(ols_unscaled.intercept_, color="crimson", linestyle=":", lw=1.4, label=f"Unscaled Target ({ols_unscaled.intercept_:.1f})")
ax.plot(gd_scaled.b_history_, color="seagreen", lw=2.2, label="StandardScaled Feature (Fast Circular Descent)")
ax.axhline(ols_scaled.intercept_, color="seagreen", linestyle="--", lw=1.4, label=f"Scaled Target ({ols_scaled.intercept_:.1f})")
ax.set_title("4. Feature Scaling: Intercept Convergence Over 45 Epochs")
ax.set_xlabel("Epoch")
ax.set_ylabel("Intercept (b)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.savefig("visualizations/gd_complete_diagnostics.png", dpi=150)
plt.close()
print("\nSaved complete GD diagnostics -> 'visualizations/gd_complete_diagnostics.png'")