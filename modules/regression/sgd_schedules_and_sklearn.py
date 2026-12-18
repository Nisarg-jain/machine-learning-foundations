import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import load_diabetes, make_regression
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted


class ScheduledSGDRegressor(BaseEstimator, RegressorMixin):
    """
    Scikit-Learn compliant SGD Regressor supporting either a constant
    learning rate or inverse-time decay: lr(t) = t0 / (t + t1).
    """

    def __init__(
        self,
        schedule: str = "decay",
        eta0: float = 0.01,
        t0: float = 50.0,
        t1: float = 500.0,
        epochs: int = 50,
        random_state=None,
    ):
        self.schedule = schedule
        self.eta0 = eta0
        self.t0 = t0
        self.t1 = t1
        self.epochs = epochs
        self.random_state = random_state

    def _get_lr(self, t_step: int) -> float:
        if self.schedule == "constant":
            return float(self.eta0)
        if self.schedule == "decay":
            return float(self.t0) / (t_step + float(self.t1))
        raise ValueError(f"Unknown schedule '{self.schedule}'. Use 'constant' or 'decay'.")

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        n_samples, n_features = X_arr.shape
        total_steps = int(self.epochs) * n_samples
        tail_start = max(0, total_steps - 500)
        rng = np.random.default_rng(self.random_state)

        self.intercept_ = 0.0
        self.coef_ = np.ones(n_features, dtype=float)

        self.epoch_loss_history_ = []
        self.epoch_intercept_history_ = [self.intercept_]
        self.tail_intercept_steps_ = []
        self.lr_curve_ = []

        for epoch in range(int(self.epochs)):
            for j in range(n_samples):
                t_step = epoch * n_samples + j
                lr = self._get_lr(t_step)
                if t_step % 50 == 0:
                    self.lr_curve_.append((t_step, lr))

                idx = int(rng.integers(0, n_samples))
                x_row = X_arr[idx]
                y_row = y_arr[idx]

                y_hat = float(np.dot(x_row, self.coef_) + self.intercept_)
                residual = y_row - y_hat

                self.intercept_ = float(self.intercept_ - lr * (-2.0 * residual))
                self.coef_ = self.coef_ - lr * (-2.0 * residual * x_row)

                if t_step >= tail_start:
                    self.tail_intercept_steps_.append(self.intercept_)

            self.epoch_intercept_history_.append(self.intercept_)
            epoch_preds = np.dot(X_arr, self.coef_) + self.intercept_
            self.epoch_loss_history_.append(float(np.mean((y_arr - epoch_preds) ** 2)))

        self.n_features_in_ = n_features
        return self

    def predict(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return np.dot(X_arr, self.coef_) + self.intercept_


def run_batch_gd_timed(X: np.ndarray, y: np.ndarray, lr: float, epochs: int) -> float:
    """Measure wall-clock time (ms) for fixed epochs of vectorized Batch GD."""
    n_samples, n_features = X.shape
    intercept = 0.0
    coef = np.ones(n_features, dtype=float)

    t0 = time.perf_counter()
    for _ in range(epochs):
        residuals = y - (np.dot(X, coef) + intercept)
        intercept -= lr * (-2.0 * float(np.mean(residuals)))
        coef -= lr * (-2.0 * np.dot(residuals, X) / n_samples)
    return (time.perf_counter() - t0) * 1000.0


def trace_1d_contour_paths():
    """Generate 1D regression trajectories comparing smooth BGD (30 ep) vs noisy SGD (1 ep)."""
    X_1d, y_1d = make_regression(n_samples=100, n_features=1, noise=20.0, random_state=13)
    x = X_1d.reshape(-1)
    ols_1d = LinearRegression().fit(X_1d, y_1d)

    # Batch GD: 30 full-batch epochs from (-40, 60)
    m_bgd, b_bgd = -40.0, 60.0
    bgd_path = [(m_bgd, b_bgd)]
    for _ in range(30):
        res = y_1d - (m_bgd * x + b_bgd)
        m_bgd -= 0.06 * (-2.0 * float(np.mean(res * x)))
        b_bgd -= 0.06 * (-2.0 * float(np.mean(res)))
        bgd_path.append((m_bgd, b_bgd))

    # Stochastic GD: 1 single epoch (100 random single-row updates)
    rng = np.random.default_rng(7)
    m_sgd, b_sgd = -40.0, 60.0
    sgd_path = [(m_sgd, b_sgd)]
    for _ in range(len(x)):
        idx = int(rng.integers(0, len(x)))
        res_i = float(y_1d[idx] - (m_sgd * x[idx] + b_sgd))
        m_sgd -= 0.04 * (-2.0 * res_i * x[idx])
        b_sgd -= 0.04 * (-2.0 * res_i)
        sgd_path.append((m_sgd, b_sgd))

    return x, y_1d, float(ols_1d.coef_[0]), float(ols_1d.intercept_), bgd_path, sgd_path


def trace_non_convex_escape():
    """Compare deterministic GD vs noisy SGD on tilted double-well loss f(theta)."""
    def f(theta):
        return 0.15 * theta**4 - 0.8 * theta**2 - 0.25 * theta

    def df(theta):
        return 0.6 * theta**3 - 1.6 * theta - 0.25

    theta_start = -2.1
    lr = 0.05
    steps = 120

    # Deterministic GD gets stuck in left shallow local minimum (~ -1.55)
    t_det = theta_start
    det_path = [t_det]
    for _ in range(steps):
        grad = float(np.clip(df(t_det), -15.0, 15.0))
        t_det = float(np.clip(t_det - lr * grad, -2.8, 2.8))
        det_path.append(t_det)

    # Noisy SGD adds gradient variance (simulating single-row noise)
    rng = np.random.default_rng(42)
    t_sgd = theta_start
    sgd_path = [t_sgd]
    for _ in range(steps):
        noisy_grad = df(t_sgd) + float(rng.normal(0.0, 10.0))
        noisy_grad = float(np.clip(noisy_grad, -15.0, 15.0))
        t_sgd = float(np.clip(t_sgd - lr * noisy_grad, -2.8, 2.8))
        sgd_path.append(t_sgd)

    return f, det_path, sgd_path


if __name__ == "__main__":
    print("=" * 72)
    print("STOCHASTIC GRADIENT DESCENT (PART 2): SCHEDULES & SKLEARN SGDREGRESSOR")
    print("=" * 72)

    # -----------------------------------------------------------
    # 1. LOAD DIABETES & FIXED-EPOCH TIMING PARADOX
    # -----------------------------------------------------------
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    ols = LinearRegression().fit(X_train, y_train)
    r2_ols = float(r2_score(y_test, ols.predict(X_test)))

    # Constant LR (0.01) vs Inverse-Time Decay Schedule (t0=50, t1=500)
    # Note: Video illustration uses (t0=5, t1=50, n=100): lr(0)=0.100, lr(99)=0.0336
    video_lr_start = 5.0 / (0 + 50.0)
    video_lr_end_ep1 = 5.0 / (99 + 50.0)
    print("\n--- 1. Video Learning Schedule Check (t0=5, t1=50, n=100) ---")
    print(f"  Step t=0:  lr = {video_lr_start:.4f}")
    print(f"  Step t=99: lr = {video_lr_end_ep1:.4f}")

    # Scale t0, t1 proportionally for Diabetes (353 rows * 50 epochs = 17,650 steps)
    # Integral ~ 50 * ln((17650+500)/500) = 179.6 ~ constant 0.01 * 17650 = 176.5
    t0_start = time.perf_counter()
    sgd_const = ScheduledSGDRegressor(
        schedule="constant", eta0=0.01, epochs=50, random_state=42
    ).fit(X_train, y_train)
    sgd_const_ms = (time.perf_counter() - t0_start) * 1000.0

    t0_start = time.perf_counter()
    sgd_sched = ScheduledSGDRegressor(
        schedule="decay", t0=50.0, t1=500.0, epochs=50, random_state=42
    ).fit(X_train, y_train)
    sgd_sched_ms = (time.perf_counter() - t0_start) * 1000.0

    bgd_50_ms = run_batch_gd_timed(X_train, y_train, lr=0.01, epochs=50)

    print("\n--- 2. Fixed-Epoch Wall-Clock Comparison (50 Epochs on Diabetes) ---")
    print(f"  Batch GD (50 updates):         {bgd_50_ms:6.2f} ms  <-- faster at equal epochs")
    print(f"  SGD Constant (17,650 updates): {sgd_const_ms:6.2f} ms")
    print(f"  SGD Decay    (17,650 updates): {sgd_sched_ms:6.2f} ms")

    # Compare final 500-step intercept jitter
    std_const = float(np.std(sgd_const.tail_intercept_steps_))
    std_sched = float(np.std(sgd_sched.tail_intercept_steps_))
    r2_const = float(r2_score(y_test, sgd_const.predict(X_test)))
    r2_sched = float(r2_score(y_test, sgd_sched.predict(X_test)))

    print("\n--- 3. Constant LR vs. Inverse-Time Decay (Last 500 Updates) ---")
    print(f"  Constant (lr=0.01)    -> R²: {r2_const:.4f} | Tail intercept std: {std_const:.3f}")
    print(f"  Decay (t0=50, t1=500) -> R²: {r2_sched:.4f} | Tail intercept std: {std_sched:.3f}")
    print(f"  Final decayed lr:     {sgd_sched._get_lr(50 * len(X_train) - 1):.5f}")

    assert r2_sched > 0.35, "Scheduled SGD failed to converge!"
    assert std_sched < std_const, "Learning schedule should reduce late-stage intercept jitter!"
    _ = clone(sgd_sched)  # Confirm BaseEstimator cloning compliance

    # -----------------------------------------------------------
    # 4. SCIKIT-LEARN SGDREGRESSOR BENCHMARK
    # -----------------------------------------------------------
    sk_const = SGDRegressor(
        loss="squared_error",
        learning_rate="constant",
        eta0=0.01,
        max_iter=100,
        random_state=42,
    ).fit(X_train, y_train)
    r2_sk_const = float(r2_score(y_test, sk_const.predict(X_test)))
    rmse_sk_const = float(np.sqrt(mean_squared_error(y_test, sk_const.predict(X_test))))

    sk_inv = SGDRegressor(
        loss="squared_error",
        learning_rate="invscaling",
        eta0=0.1,
        power_t=0.25,
        max_iter=100,
        random_state=42,
    ).fit(X_train, y_train)
    r2_sk_inv = float(r2_score(y_test, sk_inv.predict(X_test)))
    rmse_sk_inv = float(np.sqrt(mean_squared_error(y_test, sk_inv.predict(X_test))))

    print("\n--- 4. Scikit-Learn SGDRegressor (loss='squared_error') ---")
    print(f"  OLS Baseline:              R²: {r2_ols:.4f}")
    print(f"  SGDRegressor (constant):   R²: {r2_sk_const:.4f} | RMSE: {rmse_sk_const:.2f} | iters: {sk_const.n_iter_}")
    print(f"  SGDRegressor (invscaling): R²: {r2_sk_inv:.4f} | RMSE: {rmse_sk_inv:.2f} | iters: {sk_inv.n_iter_}")

    assert r2_sk_const > 0.30, "SGDRegressor (constant) underperformed!"
    assert r2_sk_inv > 0.35, "SGDRegressor (invscaling) underperformed!"

    # -----------------------------------------------------------
    # 5. NON-CONVEX ESCAPE & 2D CONTOUR TRACE
    # -----------------------------------------------------------
    f_nc, det_path, sgd_nc_path = trace_non_convex_escape()
    print("\n--- 5. Non-Convex Tilted Double-Well (Local min ~ -1.55, Global min ~ +1.71) ---")
    print(f"  Deterministic GD final theta: {det_path[-1]:+.3f} (f={f_nc(det_path[-1]):+.3f})")
    print(f"  Noisy SGD final theta:        {sgd_nc_path[-1]:+.3f} (f={f_nc(sgd_nc_path[-1]):+.3f})")

    # -----------------------------------------------------------
    # 6. GENERATE 2x2 DIAGNOSTIC DASHBOARD
    # -----------------------------------------------------------
    os.makedirs("visualizations", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # Panel 1: BGD (30 Epochs) vs. SGD (1 Epoch) on 2D Contour Surface
    ax = axes[0, 0]
    x_1d, y_1d, m_ols, b_ols, bgd_path, sgd_path = trace_1d_contour_paths()
    m_vals = np.linspace(-50.0, 50.0, 60)
    b_vals = np.linspace(-25.0, 75.0, 60)
    M_g, B_g = np.meshgrid(m_vals, b_vals)
    L_g = np.array([[np.mean((y_1d - (mv * x_1d + bv)) ** 2) for mv in m_vals] for bv in b_vals])

    cf = ax.contourf(M_g, B_g, L_g, levels=22, cmap="viridis", alpha=0.82)
    plt.colorbar(cf, ax=ax, label="MSE Loss")
    bgd_arr = np.array(bgd_path)
    sgd_arr = np.array(sgd_path)
    ax.plot(bgd_arr[:, 0], bgd_arr[:, 1], color="white", lw=2.2, marker="o", markersize=3, label="Batch GD (30 epochs)")
    ax.plot(sgd_arr[:, 0], sgd_arr[:, 1], color="darkorange", lw=1.2, alpha=0.9, label="SGD (1 epoch, 100 steps)")
    ax.scatter([m_ols], [b_ols], color="crimson", edgecolors="white", s=95, zorder=6, label="OLS Minimum")
    ax.set_title("1. Contour Path: Smooth Batch GD vs. Noisy SGD")
    ax.set_xlabel("Slope (m)")
    ax.set_ylabel("Intercept (b)")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Non-Convex Local Minimum vs. Noisy Escape
    ax = axes[0, 1]
    t_grid = np.linspace(-2.5, 2.5, 300)
    ax.plot(t_grid, f_nc(t_grid), color="navy", lw=2.2, label="Non-Convex Loss f(θ)")
    ax.plot(det_path, [f_nc(v) for v in det_path], color="crimson", marker="o", markersize=3, lw=1.6, label="Deterministic GD (Trapped)")
    ax.scatter(sgd_nc_path[::3], [f_nc(v) for v in sgd_nc_path[::3]], color="seagreen", s=22, alpha=0.7, label="Noisy SGD Samples")
    ax.scatter([sgd_nc_path[-1]], [f_nc(sgd_nc_path[-1])], color="seagreen", edgecolors="black", s=95, zorder=6, label="Noisy SGD Final θ")
    ax.set_title("2. Non-Convex Surface: Why Noise Helps Escape Shallow Valleys")
    ax.set_xlabel("Parameter (θ)")
    ax.set_ylabel("Loss f(θ)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", fontsize=8)

    # Panel 3: Learning Rate Decay Curve vs. Constant Baseline
    ax = axes[1, 0]
    steps_t, lrs_decay = zip(*sgd_sched.lr_curve_)
    ax.plot(steps_t, lrs_decay, color="steelblue", lw=2.3, label="Decay: 50 / (t + 500)")
    ax.axhline(0.01, color="crimson", linestyle="--", lw=1.8, label="Constant lr = 0.01")
    ax.set_title("3. Inverse-Time Learning Rate Schedule Across 50 Epochs")
    ax.set_xlabel("Cumulative Update Step (t)")
    ax.set_ylabel("Learning Rate η(t)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    # Panel 4: Late-Stage Intercept Jitter (Final 500 Updates)
    ax = axes[1, 1]
    tail_x = np.arange(len(sgd_const.tail_intercept_steps_))
    ax.plot(tail_x, sgd_const.tail_intercept_steps_, color="crimson", alpha=0.75, lw=1.1, label=f"Constant lr=0.01 (std={std_const:.2f})")
    ax.plot(tail_x, sgd_sched.tail_intercept_steps_, color="seagreen", alpha=0.95, lw=1.4, label=f"Decay Schedule (std={std_sched:.2f})")
    ax.axhline(ols.intercept_, color="black", linestyle="--", lw=1.4, label=f"OLS intercept_ ({ols.intercept_:.2f})")
    ax.set_title("4. Tail-Stage Intercept Jitter (Last 500 Updates)")
    ax.set_xlabel("Update Step Within Tail Window")
    ax.set_ylabel("Intercept (β₀)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("visualizations/sgd_part2_schedules_and_sklearn.png", dpi=150)
    plt.close()
    print("\nSaved Part 2 diagnostic dashboard -> 'visualizations/sgd_part2_schedules_and_sklearn.png'")