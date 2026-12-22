import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import load_diabetes, make_regression
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.utils.validation import check_is_fitted


class ManualMiniBatchGDRegressor(BaseEstimator, RegressorMixin):
    """
    Scikit-Learn compliant Multiple Linear Regression trained via
    Mini-Batch Gradient Descent (generalizing Batch GD and SGD).

    - batch_size == n_samples -> Exact Batch Gradient Descent
    - batch_size == 1         -> Stochastic Gradient Descent
    - 1 < batch_size < n      -> Mini-Batch Gradient Descent
    """

    def __init__(
        self,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        epochs: int = 100,
        random_state=None,
    ):
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        if int(self.batch_size) < 1:
            raise ValueError("batch_size must be at least 1.")

        n_samples, n_features = X_arr.shape
        effective_batch_size = min(int(self.batch_size), n_samples)
        n_batches = n_samples // effective_batch_size
        lr = float(self.learning_rate)
        rng = np.random.default_rng(self.random_state)

        # Standard initialization: intercept_ = 0.0, coef_ = ones(m)
        self.intercept_ = 0.0
        self.coef_ = np.ones(n_features, dtype=float)

        total_updates = int(self.epochs) * n_batches
        tail_start = max(0, total_updates - 200)
        update_step = 0

        self.epoch_loss_history_ = []
        self.intercept_history_ = [self.intercept_]
        self.tail_intercept_steps_ = []
        self.n_batches_per_epoch_ = n_batches

        for _ in range(int(self.epochs)):
            for _ in range(n_batches):
                if effective_batch_size == n_samples:
                    X_batch = X_arr
                    y_batch = y_arr
                else:
                    # Distinct random row indices per mini-batch (no duplicates inside a batch)
                    idx = rng.choice(n_samples, size=effective_batch_size, replace=False)
                    X_batch = X_arr[idx]
                    y_batch = y_arr[idx]

                # 1. Vectorized forward pass over the mini-batch
                y_hat = np.dot(X_batch, self.coef_) + self.intercept_
                residuals = y_batch - y_hat

                # 2. Exact mini-batch MSE partial derivatives (divided by batch size B)
                intercept_grad = -2.0 * float(np.mean(residuals))
                coef_grad = -2.0 * np.dot(residuals, X_batch) / effective_batch_size

                # 3. Simultaneous parameter update
                self.intercept_ = float(self.intercept_ - lr * intercept_grad)
                self.coef_ = self.coef_ - lr * coef_grad

                if update_step >= tail_start:
                    self.tail_intercept_steps_.append(self.intercept_)
                update_step += 1

            self.intercept_history_.append(self.intercept_)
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


def trace_1d_variant_contours():
    """Compare Batch GD, Mini-Batch GD, and SGD trajectories on a 1D regression bowl."""
    X_1d, y_1d = make_regression(n_samples=100, n_features=1, noise=20.0, random_state=13)
    x = X_1d.reshape(-1)
    ols_1d = LinearRegression().fit(X_1d, y_1d)

    def run_path(batch_size: int, lr: float, updates: int, seed: int = 7) -> np.ndarray:
        rng = np.random.default_rng(seed)
        m, b = -40.0, 60.0
        path = [(m, b)]
        for _ in range(updates):
            if batch_size == len(x):
                xb, yb = x, y_1d
            else:
                idx = rng.choice(len(x), size=batch_size, replace=False)
                xb, yb = x[idx], y_1d[idx]
            res = yb - (m * xb + b)
            m -= lr * (-2.0 * float(np.mean(res * xb)))
            b -= lr * (-2.0 * float(np.mean(res)))
            path.append((m, b))
        return np.array(path)

    path_bgd = run_path(batch_size=100, lr=0.06, updates=30)
    path_mbgd = run_path(batch_size=15, lr=0.06, updates=45)
    path_sgd = run_path(batch_size=1, lr=0.04, updates=100)
    return x, y_1d, float(ols_1d.coef_[0]), float(ols_1d.intercept_), path_bgd, path_mbgd, path_sgd


if __name__ == "__main__":
    print("=" * 72)
    print("MINI-BATCH GRADIENT DESCENT: HYBRID ESTIMATOR & 3-VARIANT COMPARISON")
    print("=" * 72)

    # -----------------------------------------------------------
    # 1. LOAD DIABETES DATASET (442 x 10) & OLS REFERENCE
    # -----------------------------------------------------------
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )
    n_train = X_train.shape[0]

    ols = LinearRegression().fit(X_train, y_train)
    r2_ols = float(r2_score(y_test, ols.predict(X_test)))
    rmse_ols = float(np.sqrt(mean_squared_error(y_test, ols.predict(X_test))))
    print("\n--- 1. Closed-Form OLS Baseline (Diabetes 442 x 10, random_state=2) ---")
    print(f"  OLS Intercept: {ols.intercept_:.4f} | Holdout R²: {r2_ols:.6f} | RMSE: {rmse_ols:.4f}")

    # -----------------------------------------------------------
    # 2. SINGLE MINI-BATCH FINITE-DIFFERENCE GRADIENT CHECK (B=35)
    # -----------------------------------------------------------
    rng_chk = np.random.default_rng(42)
    idx_chk = rng_chk.choice(n_train, size=35, replace=False)
    Xb_chk, yb_chk = X_train[idx_chk], y_train[idx_chk]
    w_chk = np.ones(X_train.shape[1], dtype=float)
    b_chk = 0.0
    eps = 1e-5

    def batch_mse(w_vec, b_val):
        return float(np.mean((yb_chk - (np.dot(Xb_chk, w_vec) + b_val)) ** 2))

    res_chk = yb_chk - (np.dot(Xb_chk, w_chk) + b_chk)
    ana_db = -2.0 * float(np.mean(res_chk))
    ana_dw = -2.0 * np.dot(res_chk, Xb_chk) / len(Xb_chk)

    num_db = (batch_mse(w_chk, b_chk + eps) - batch_mse(w_chk, b_chk - eps)) / (2.0 * eps)
    num_dw = np.zeros_like(w_chk)
    for j in range(w_chk.shape[0]):
        wp, wm = w_chk.copy(), w_chk.copy()
        wp[j] += eps
        wm[j] -= eps
        num_dw[j] = (batch_mse(wp, b_chk) - batch_mse(wm, b_chk)) / (2.0 * eps)

    assert np.isclose(ana_db, num_db, rtol=1e-5, atol=1e-4), "Mini-batch intercept grad mismatch!"
    assert np.allclose(ana_dw, num_dw, rtol=1e-5, atol=1e-4), "Mini-batch weight grad mismatch!"
    print("\n--- 2. Mini-Batch Gradient Check Passed (Finite Differences, B=35) ---")
    print(f"  dL_B/db    -> Analytical: {ana_db:10.4f} | Numeric: {num_db:10.4f}")
    print(f"  dL_B/dw[0] -> Analytical: {ana_dw[0]:10.5f} | Numeric: {num_dw[0]:10.5f}")

    # -----------------------------------------------------------
    # 3. GENERALIZATION PROOF: B = n REPRODUCES EXACT BATCH GD
    # -----------------------------------------------------------
    mb_as_bgd = ManualMiniBatchGDRegressor(
        batch_size=n_train, learning_rate=0.5, epochs=100, random_state=42
    ).fit(X_train, y_train)

    ref_b = 0.0
    ref_w = np.ones(X_train.shape[1], dtype=float)
    for _ in range(100):
        res_ref = y_train - (np.dot(X_train, ref_w) + ref_b)
        ref_b -= 0.5 * (-2.0 * float(np.mean(res_ref)))
        ref_w -= 0.5 * (-2.0 * np.dot(res_ref, X_train) / n_train)

    assert np.isclose(mb_as_bgd.intercept_, ref_b, atol=1e-12), "B=n intercept failed BGD parity!"
    assert np.allclose(mb_as_bgd.coef_, ref_w, atol=1e-12), "B=n coef_ failed BGD parity!"
    print("  Generalization Check Passed: batch_size=n matches full Batch GD to 1e-12.")

    # -----------------------------------------------------------
    # 4. TRAIN MINI-BATCH GD (B = 35, lr = 0.15, epochs = 200)
    # -----------------------------------------------------------
    batch_size_main = n_train // 10  # 35 rows -> 10 batches/epoch
    t0 = time.perf_counter()
    mb_model = ManualMiniBatchGDRegressor(
        batch_size=batch_size_main, learning_rate=0.15, epochs=200, random_state=42
    ).fit(X_train, y_train)
    mb_ms = (time.perf_counter() - t0) * 1000.0

    r2_mb = float(r2_score(y_test, mb_model.predict(X_test)))
    rmse_mb = float(np.sqrt(mean_squared_error(y_test, mb_model.predict(X_test))))
    assert r2_mb > 0.35, "Mini-Batch GD failed to converge on Diabetes!"

    # Reproducibility & BaseEstimator clone check
    mb_repeat = ManualMiniBatchGDRegressor(
        batch_size=batch_size_main, learning_rate=0.15, epochs=200, random_state=42
    ).fit(X_train, y_train)
    assert np.allclose(mb_model.coef_, mb_repeat.coef_, atol=1e-12), "Not reproducible!"
    cv_scores = cross_val_score(clone(mb_model), X, y, cv=5, scoring="r2")

    print("\n--- 3. ManualMiniBatchGDRegressor Benchmark (B=35, lr=0.15, 200 ep) ---")
    print(f"  Holdout R²: {r2_mb:.6f} | RMSE: {rmse_mb:.4f} | b0: {mb_model.intercept_:.3f} | Time: {mb_ms:.2f} ms")
    print(f"  5-Fold CV R² (clone verified): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # -----------------------------------------------------------
    # 5. TAIL-STAGE JITTER COMPARISON (1 / sqrt(B) VARIANCE DROP)
    # -----------------------------------------------------------
    sgd_tail = ManualMiniBatchGDRegressor(
        batch_size=1, learning_rate=0.08, epochs=10, random_state=42
    ).fit(X_train, y_train)
    mb_tail = ManualMiniBatchGDRegressor(
        batch_size=batch_size_main, learning_rate=0.08, epochs=200, random_state=42
    ).fit(X_train, y_train)
    bgd_tail = ManualMiniBatchGDRegressor(
        batch_size=n_train, learning_rate=0.08, epochs=400, random_state=42
    ).fit(X_train, y_train)

    std_sgd = float(np.std(sgd_tail.tail_intercept_steps_))
    std_mb = float(np.std(mb_tail.tail_intercept_steps_))
    std_bgd = float(np.std(bgd_tail.tail_intercept_steps_))
    assert std_bgd < std_mb < std_sgd, f"Expected jitter ordering BGD < MB < SGD, got {std_bgd:.3f}, {std_mb:.3f}, {std_sgd:.3f}"

    print("\n--- 4. Tail-Stage Intercept Jitter (Last 200 Updates, Same lr=0.08) ---")
    print(f"  SGD (B=1)          -> std = {std_sgd:.3f}")
    print(f"  Mini-Batch (B=35)  -> std = {std_mb:.3f}  (~{std_sgd / max(std_mb, 1e-6):.1f}x calmer than SGD)")
    print(f"  Batch GD (B=353)   -> std = {std_bgd:.3f}")

    # Equal-epoch (60 epochs, lr=0.1) convergence curve comparison
    sgd_60 = ManualMiniBatchGDRegressor(batch_size=1, learning_rate=0.1, epochs=60, random_state=42).fit(X_train, y_train)
    mb_60 = ManualMiniBatchGDRegressor(batch_size=batch_size_main, learning_rate=0.1, epochs=60, random_state=42).fit(X_train, y_train)
    bgd_60 = ManualMiniBatchGDRegressor(batch_size=n_train, learning_rate=0.1, epochs=60, random_state=42).fit(X_train, y_train)

    # -----------------------------------------------------------
    # 6. SCIKIT-LEARN SGDREGRESSOR.PARTIAL_FIT() WORKAROUND
    # -----------------------------------------------------------
    sk_mb = SGDRegressor(
        loss="squared_error",
        learning_rate="constant",
        eta0=0.1,
        random_state=42,
    )
    rng_sk = np.random.default_rng(42)
    for _ in range(100):
        idx_sk = rng_sk.choice(n_train, size=batch_size_main, replace=False)
        sk_mb.partial_fit(X_train[idx_sk], y_train[idx_sk])

    r2_sk_mb = float(r2_score(y_test, sk_mb.predict(X_test)))
    rmse_sk_mb = float(np.sqrt(mean_squared_error(y_test, sk_mb.predict(X_test))))
    assert r2_sk_mb > 0.30, "SGDRegressor.partial_fit() underperformed!"

    print("\n--- 5. Scikit-Learn SGDRegressor.partial_fit() (100 batches of B=35) ---")
    print(f"  Holdout R²: {r2_sk_mb:.6f} | RMSE: {rmse_sk_mb:.4f} | b0: {float(sk_mb.intercept_[0]):.3f}")

    # Full-epoch BGD benchmark for Panel 4 bar chart
    bgd_1k = ManualMiniBatchGDRegressor(
        batch_size=n_train, learning_rate=0.5, epochs=1000, random_state=42
    ).fit(X_train, y_train)
    r2_bgd_1k = float(r2_score(y_test, bgd_1k.predict(X_test)))

    # -----------------------------------------------------------
    # 7. GENERATE 2x2 DIAGNOSTIC DASHBOARD
    # -----------------------------------------------------------
    os.makedirs("visualizations", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # Panel 1: 2D Contour Trajectory — BGD vs. Mini-Batch GD vs. SGD
    ax = axes[0, 0]
    x_1d, y_1d, m_ols, b_ols, p_bgd, p_mb, p_sgd = trace_1d_variant_contours()
    m_vals = np.linspace(-50.0, 50.0, 60)
    b_vals = np.linspace(-25.0, 75.0, 60)
    M_g, B_g = np.meshgrid(m_vals, b_vals)
    L_g = np.array([[np.mean((y_1d - (mv * x_1d + bv)) ** 2) for mv in m_vals] for bv in b_vals])

    cf = ax.contourf(M_g, B_g, L_g, levels=22, cmap="viridis", alpha=0.82)
    plt.colorbar(cf, ax=ax, label="MSE Loss")
    ax.plot(p_bgd[:, 0], p_bgd[:, 1], color="white", lw=2.3, marker="o", markersize=3, label="Batch GD (B=100, 30 updates)")
    ax.plot(p_mb[:, 0], p_mb[:, 1], color="gold", lw=1.9, marker="s", markersize=2.8, label="Mini-Batch (B=15, 45 updates)")
    ax.plot(p_sgd[:, 0], p_sgd[:, 1], color="darkorange", lw=1.1, alpha=0.9, label="SGD (B=1, 100 updates)")
    ax.scatter([m_ols], [b_ols], color="crimson", edgecolors="white", s=95, zorder=6, label="OLS Minimum")
    ax.set_title("1. Contour Trajectories: Batch vs. Mini-Batch vs. SGD")
    ax.set_xlabel("Slope (m)")
    ax.set_ylabel("Intercept (b)")
    ax.legend(loc="upper right", fontsize=8)

    # Panel 2: Train MSE vs. Epochs (Same lr=0.1, 60 Epochs)
    ax = axes[0, 1]
    ep_axis = range(1, 61)
    ax.plot(ep_axis, bgd_60.epoch_loss_history_, color="crimson", lw=2.2, label="Batch GD (B=353, 60 updates)")
    ax.plot(ep_axis, mb_60.epoch_loss_history_, color="steelblue", lw=2.2, label="Mini-Batch (B=35, 600 updates)")
    ax.plot(ep_axis, sgd_60.epoch_loss_history_, color="seagreen", lw=1.9, alpha=0.9, label="SGD (B=1, 21,180 updates)")
    ax.set_title("2. Diabetes Train MSE Over 60 Epochs (Same lr = 0.1)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Tail-Stage Intercept Jitter (Last 200 Updates at lr=0.08)
    ax = axes[1, 0]
    tx = np.arange(len(sgd_tail.tail_intercept_steps_))
    ax.plot(tx, sgd_tail.tail_intercept_steps_, color="darkorange", alpha=0.65, lw=1.1, label=f"SGD B=1 (std={std_sgd:.2f})")
    ax.plot(tx, mb_tail.tail_intercept_steps_, color="steelblue", alpha=0.95, lw=1.6, label=f"Mini-Batch B=35 (std={std_mb:.2f})")
    ax.plot(tx, bgd_tail.tail_intercept_steps_, color="crimson", lw=2.0, label=f"Batch GD B=353 (std={std_bgd:.2f})")
    ax.axhline(ols.intercept_, color="black", linestyle="--", lw=1.2, label=f"OLS intercept_ ({ols.intercept_:.2f})")
    ax.set_title("3. Tail-Stage Intercept Orbit (1 / √B Variance Reduction)")
    ax.set_xlabel("Update Step Within Final 200-Update Window")
    ax.set_ylabel("Intercept (β₀)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 4: Holdout R² Comparison Across Implementations
    ax = axes[1, 1]
    labels = ["Manual\nBatch GD\n(1k ep)", "Manual\nMini-Batch\n(B=35, 200 ep)", "Sklearn\npartial_fit\n(100 batches)", "Closed-Form\nOLS"]
    r2_vals = [r2_bgd_1k, r2_mb, r2_sk_mb, r2_ols]
    colors = ["crimson", "steelblue", "seagreen", "darkorange"]
    bars = ax.bar(labels, r2_vals, color=colors, alpha=0.88, width=0.55)
    ax.axhline(r2_ols, color="darkorange", linestyle="--", lw=1.4, label=f"OLS Baseline ({r2_ols:.4f})")
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0.0, max(r2_vals) + 0.08)
    ax.set_title("4. Holdout R² Comparison on Diabetes (442 × 10)")
    ax.set_ylabel("Holdout R² Score")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("visualizations/minibatch_gd_comparison.png", dpi=150)
    plt.close()
    print("\nSaved diagnostic dashboard -> 'visualizations/minibatch_gd_comparison.png'")