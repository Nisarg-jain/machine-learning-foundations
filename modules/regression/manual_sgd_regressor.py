import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.utils.validation import check_is_fitted


class ManualSGDRegressor(BaseEstimator, RegressorMixin):
    """
    Scikit-Learn compliant Multiple Linear Regression trained via
    Stochastic Gradient Descent (1 randomly sampled row per parameter update).
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        epochs: int = 50,
        random_state=None,
    ):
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

        n_samples, n_features = X_arr.shape
        lr = float(self.learning_rate)
        rng = np.random.default_rng(self.random_state)

        # Standard initialization: intercept_ = 0.0, coef_ = ones(m)
        self.intercept_ = 0.0
        self.coef_ = np.ones(n_features, dtype=float)

        self.epoch_loss_history_ = []
        self.intercept_history_ = [self.intercept_]
        self.first_epoch_row_losses_ = []

        for epoch in range(int(self.epochs)):
            for _ in range(n_samples):
                # Randomly pick 1 row index per update (stochastic sampling with replacement)
                idx = int(rng.integers(0, n_samples))
                x_row = X_arr[idx]
                y_row = y_arr[idx]

                # 1. Single-row scalar prediction & residual
                y_hat = float(np.dot(x_row, self.coef_) + self.intercept_)
                residual = y_row - y_hat

                if epoch == 0:
                    self.first_epoch_row_losses_.append(float(residual ** 2))

                # 2. Single-row partial derivatives (no mean / no division by n)
                intercept_grad = -2.0 * residual
                coef_grad = -2.0 * residual * x_row

                # 3. Immediate parameter update
                self.intercept_ = float(self.intercept_ - lr * intercept_grad)
                self.coef_ = self.coef_ - lr * coef_grad

            self.intercept_history_.append(self.intercept_)

            # Diagnostic full-dataset MSE logging (omit when dataset exceeds RAM)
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


def run_batch_gd_baseline(X: np.ndarray, y: np.ndarray, lr: float, epochs: int) -> list[float]:
    """Compact Batch GD loop at matching lr & epochs for convergence comparison."""
    n_samples, n_features = X.shape
    intercept = 0.0
    coef = np.ones(n_features, dtype=float)
    losses = []

    for _ in range(epochs):
        y_hat = np.dot(X, coef) + intercept
        residuals = y - y_hat
        losses.append(float(np.mean(residuals ** 2)))
        intercept -= lr * (-2.0 * float(np.mean(residuals)))
        coef -= lr * (-2.0 * np.dot(residuals, X) / n_samples)

    return losses


if __name__ == "__main__":
    print("=" * 72)
    print("STOCHASTIC GRADIENT DESCENT (PART 1): FROM-SCRATCH ESTIMATOR & CHECKS")
    print("=" * 72)

    # -----------------------------------------------------------
    # 1. LOAD 10-FEATURE DIABETES DATASET & OLS REFERENCE
    # -----------------------------------------------------------
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    ols = LinearRegression().fit(X_train, y_train)
    r2_ols = float(r2_score(y_test, ols.predict(X_test)))
    print(f"\n--- 1. Closed-Form OLS Baseline (Diabetes 442 x 10) ---")
    print(f"  OLS Intercept: {ols.intercept_:.4f} | Holdout R²: {r2_ols:.6f}")

    # -----------------------------------------------------------
    # 2. SINGLE-ROW GRADIENT VERIFICATION (FINITE DIFFERENCES)
    # -----------------------------------------------------------
    x_sample = X_train[0]
    y_sample = y_train[0]
    w_test = np.ones(X_train.shape[1], dtype=float)
    b_test = 0.0
    eps = 1e-5

    def single_loss(w_vec, b_val):
        return float((y_sample - (np.dot(x_sample, w_vec) + b_val)) ** 2)

    y_hat_sample = float(np.dot(x_sample, w_test) + b_test)
    res_sample = y_sample - y_hat_sample
    ana_db = -2.0 * res_sample
    ana_dw = -2.0 * res_sample * x_sample

    num_db = (single_loss(w_test, b_test + eps) - single_loss(w_test, b_test - eps)) / (2.0 * eps)
    num_dw = np.zeros_like(w_test)
    for j in range(w_test.shape[0]):
        w_plus = w_test.copy()
        w_minus = w_test.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        num_dw[j] = (single_loss(w_plus, b_test) - single_loss(w_minus, b_test)) / (2.0 * eps)

    assert np.isclose(ana_db, num_db, rtol=1e-5, atol=1e-4), "Single-row intercept grad mismatch!"
    assert np.allclose(ana_dw, num_dw, rtol=1e-5, atol=1e-4), "Single-row weight grad mismatch!"
    print("\n--- 2. Single-Row Gradient Check Passed (Finite Differences) ---")
    print(f"  dL_i / db -> Analytical: {ana_db:10.4f} | Numeric: {num_db:10.4f}")
    print(f"  dL_i / dw[0] -> Analytical: {ana_dw[0]:9.5f} | Numeric: {num_dw[0]:9.5f}")

    # -----------------------------------------------------------
    # 3. FIT MANUAL SGD (lr=0.01, epochs=50 -> 17,650 UPDATES)
    # -----------------------------------------------------------
    sgd = ManualSGDRegressor(learning_rate=0.01, epochs=50, random_state=42).fit(X_train, y_train)
    y_pred_sgd = sgd.predict(X_test)
    r2_sgd = float(r2_score(y_test, y_pred_sgd))
    rmse_sgd = float(np.sqrt(mean_squared_error(y_test, y_pred_sgd)))

    bgd_losses = run_batch_gd_baseline(X_train, y_train, lr=0.01, epochs=50)

    print("\n--- 3. ManualSGDRegressor vs. Batch GD (Same lr=0.01, 50 Epochs) ---")
    print(f"  SGD (17,650 updates) -> Holdout R²: {r2_sgd:.6f} | RMSE: {rmse_sgd:.4f} | b0: {sgd.intercept_:.3f}")
    print(f"  SGD Final Train MSE:  {sgd.epoch_loss_history_[-1]:.2f}")
    print(f"  BGD (50 updates) MSE: {bgd_losses[-1]:.2f} (barely moved at same lr & epochs)")

    assert r2_sgd > 0.35, "SGD failed to reach expected Diabetes R²!"
    assert abs(sgd.intercept_ - ols.intercept_) < 15.0, "SGD intercept drifted far from OLS!"
    assert sgd.epoch_loss_history_[-1] < bgd_losses[-1], "SGD should beat BGD after 50 epochs at lr=0.01!"

    # -----------------------------------------------------------
    # 4. STOCHASTICITY, REPRODUCIBILITY & BASEESTIMATOR COMPLIANCE
    # -----------------------------------------------------------
    sgd_repeat = ManualSGDRegressor(learning_rate=0.01, epochs=50, random_state=42).fit(X_train, y_train)
    assert np.allclose(sgd.coef_, sgd_repeat.coef_, atol=1e-12), "Fixed random_state not reproducible!"

    seeds = [1, 7, 13, 21, 99]
    seed_r2s = []
    seed_intercepts = []
    seed_models = []
    for seed in seeds:
        m_seed = ManualSGDRegressor(learning_rate=0.01, epochs=50, random_state=seed).fit(X_train, y_train)
        seed_models.append(m_seed)
        seed_r2s.append(float(r2_score(y_test, m_seed.predict(X_test))))
        seed_intercepts.append(m_seed.intercept_)

    assert not np.allclose(seed_models[0].coef_, seed_models[1].coef_), "Different seeds produced identical weights!"
    print("\n--- 4. Stochastic Variation Across 5 Random Seeds ---")
    print(f"  Seeds:      {seeds}")
    print(f"  Holdout R²: {[round(v, 4) for v in seed_r2s]} (mean={np.mean(seed_r2s):.4f})")
    print(f"  Intercepts: {[round(v, 2) for v in seed_intercepts]} (OLS={ols.intercept_:.2f})")

    cv_scores = cross_val_score(
        clone(ManualSGDRegressor(learning_rate=0.01, epochs=50, random_state=42)),
        X, y, cv=5, scoring="r2",
    )
    print(f"  5-Fold CV R² (BaseEstimator clone verified): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # -----------------------------------------------------------
    # 5. GENERATE 2x2 DIAGNOSTIC VISUALIZATION
    # -----------------------------------------------------------
    os.makedirs("visualizations", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel 1: SGD vs. Batch GD Train MSE over 50 Epochs (lr=0.01)
    ax = axes[0, 0]
    ax.plot(range(1, 51), bgd_losses, color="crimson", lw=2.2, label="Batch GD (50 updates total)")
    ax.plot(range(1, 51), sgd.epoch_loss_history_, color="seagreen", lw=2.2, label="SGD (17,650 updates total)")
    ax.set_title("1. Train MSE Across 50 Epochs (Same lr = 0.01)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    # Panel 2: Noisy Single-Row Squared Errors (First 120 Updates of Epoch 1)
    ax = axes[0, 1]
    ax.plot(
        range(1, 121), sgd.first_epoch_row_losses_[:120],
        color="steelblue", lw=1.2, alpha=0.9, label="Per-row squared error (yᵢ - ŷᵢ)²"
    )
    ax.set_title("2. Epoch 1 Stochastic Noise (First 120 Random Row Updates)")
    ax.set_xlabel("Single-Row Update Step")
    ax.set_ylabel("Single-Sample Squared Error")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    # Panel 3: Intercept Convergence & Floor Jitter
    ax = axes[1, 0]
    ax.plot(sgd.intercept_history_, color="darkorange", lw=2.0, label="SGD intercept_ (random_state=42)")
    ax.axhline(ols.intercept_, color="crimson", linestyle="--", lw=1.8, label=f"OLS intercept_ ({ols.intercept_:.2f})")
    ax.set_title("3. Intercept β₀ Trajectory: Fast Jump + Tiny Jitter Near Minimum")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Intercept Value (β₀)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    # Panel 4: Seed-to-Seed Holdout R² Variation vs. Deterministic OLS
    ax = axes[1, 1]
    ax.bar([f"Seed {s}" for s in seeds], seed_r2s, color="steelblue", alpha=0.85, width=0.52)
    ax.axhline(r2_ols, color="crimson", linestyle="--", lw=1.8, label=f"OLS Baseline ({r2_ols:.4f})")
    ax.set_ylim(min(seed_r2s) - 0.04, max(seed_r2s + [r2_ols]) + 0.04)
    ax.set_title("4. Non-Deterministic SGD Holdout R² Across Random Seeds")
    ax.set_ylabel("Holdout R² Score")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("visualizations/sgd_part1_manual_regressor.png", dpi=150)
    plt.close()
    print("\nSaved Part 1 diagnostic dashboard -> 'visualizations/sgd_part1_manual_regressor.png'")