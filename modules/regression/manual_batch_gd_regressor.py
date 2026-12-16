import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import load_diabetes, make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.utils.validation import check_is_fitted

print("=" * 72)
print("BATCH GRADIENT DESCENT (PART 3): FULL n-D ESTIMATOR & TUNING")
print("=" * 72)


class ManualBatchGDRegressor(BaseEstimator, RegressorMixin):
    """
    Scikit-Learn compliant Multiple Linear Regression trained via
    vectorized Batch Gradient Descent across all n samples per epoch.
    """

    def __init__(
        self,
        learning_rate: float = 0.5,
        epochs: int = 1000,
        tol: float = 1e-8,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tol = tol

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        n_samples, n_features = X_arr.shape
        lr = float(self.learning_rate)

        # Standard initialization: intercept_ = 0.0, coef_ = ones(m)
        self.intercept_ = 0.0
        self.coef_ = np.ones(n_features, dtype=float)

        self.loss_history_ = []
        self.intercept_history_ = [self.intercept_]

        for _ in range(int(self.epochs)):
            # 1. Vectorized forward pass
            y_hat = np.dot(X_arr, self.coef_) + self.intercept_
            residuals = y_arr - y_hat
            self.loss_history_.append(float(np.mean(residuals ** 2)))

            # 2. Vectorized partial derivatives
            intercept_grad = -2.0 * np.mean(residuals)
            coef_grad = -2.0 * np.dot(residuals, X_arr) / n_samples

            # 3. Simultaneous parameter update
            new_intercept = self.intercept_ - lr * intercept_grad
            new_coef = self.coef_ - lr * coef_grad

            max_step = max(
                abs(new_intercept - self.intercept_),
                float(np.max(np.abs(new_coef - self.coef_))),
            )

            self.intercept_ = float(new_intercept)
            self.coef_ = new_coef
            self.intercept_history_.append(self.intercept_)

            if max_step < float(self.tol):
                break

        self.n_features_in_ = n_features
        return self

    def predict(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])
        X_arr = np.asarray(X, dtype=float)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        return np.dot(X_arr, self.coef_) + self.intercept_


# -----------------------------------------------------------
# 1. EXACT WEIGHT PARITY PROOF ON WELL-CONDITIONED 5D DATA
# -----------------------------------------------------------
X_well, y_well = make_regression(
    n_samples=200,
    n_features=5,
    n_informative=5,
    noise=10.0,
    random_state=42,
)

bgd_well = ManualBatchGDRegressor(learning_rate=0.1, epochs=1500, tol=1e-10).fit(X_well, y_well)
ols_well = LinearRegression().fit(X_well, y_well)

assert np.isclose(bgd_well.intercept_, ols_well.intercept_, atol=1e-7), "5D intercept mismatch!"
assert np.allclose(bgd_well.coef_, ols_well.coef_, atol=1e-7), "5D weights mismatch!"
assert np.allclose(bgd_well.predict(X_well), ols_well.predict(X_well), atol=1e-7), "5D prediction mismatch!"

print("\n--- 1. Exact Parameter Parity Check (Well-Conditioned 5D Data) ---")
print(f"  Batch GD coef_: {np.round(bgd_well.coef_, 6)} | intercept_: {bgd_well.intercept_:.6f}")
print(f"  Sklearn  coef_: {np.round(ols_well.coef_, 6)} | intercept_: {ols_well.intercept_:.6f}")
print("Parity Check 1 Passed: Exact match to 1e-7 tolerance.")

# -----------------------------------------------------------
# 2. LOAD 10-FEATURE DIABETES DATASET & CLOSED-FORM OLS BASELINE
# -----------------------------------------------------------
diabetes = load_diabetes()
X, y = diabetes.data, diabetes.target
feature_names = diabetes.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

ols = LinearRegression().fit(X_train, y_train)
y_pred_ols = ols.predict(X_test)
r2_ols = float(r2_score(y_test, y_pred_ols))
rmse_ols = float(np.sqrt(mean_squared_error(y_test, y_pred_ols)))

print("\n--- 2. Closed-Form OLS Baseline (Diabetes 442 x 10, random_state=2) ---")
print(f"  OLS Intercept:  {ols.intercept_:.6f}")
print(f"  OLS Coef:       {np.round(ols.coef_, 2)}")
print(f"  OLS Holdout R²: {r2_ols:.6f} | RMSE: {rmse_ols:.4f}")

# -----------------------------------------------------------
# 3. COMPARE TUNING REGIMES: UNDERTRAINED -> 1K EPOCHS -> 25K EPOCHS
# -----------------------------------------------------------
configs = [
    ("Undertrained (lr=0.01, epochs=100)", 0.01, 100),
    ("Video Benchmark (lr=0.5, epochs=1000)", 0.5, 1000),
    ("Extended Descent (lr=0.5, epochs=25000)", 0.5, 25000),
]

fitted_models = {}
print("\n--- 3. Batch GD Hyperparameter Progression on Diabetes ---")
for label, lr_val, ep_val in configs:
    t0 = time.perf_counter()
    model = ManualBatchGDRegressor(learning_rate=lr_val, epochs=ep_val).fit(X_train, y_train)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = model.predict(X_test)
    r2_val = float(r2_score(y_test, preds))
    rmse_val = float(np.sqrt(mean_squared_error(y_test, preds)))
    fitted_models[label] = (model, r2_val)

    print(
        f"  {label:42s} -> R²: {r2_val:+.6f} | RMSE: {rmse_val:7.4f} | "
        f"b0: {model.intercept_:7.3f} | Time: {elapsed_ms:6.2f} ms"
    )

model_1k, r2_1k = fitted_models["Video Benchmark (lr=0.5, epochs=1000)"]
model_25k, r2_25k = fitted_models["Extended Descent (lr=0.5, epochs=25000)"]

assert np.isclose(model_25k.intercept_, ols.intercept_, atol=1e-1), "Diabetes intercept did not converge!"
assert np.isclose(r2_25k, r2_ols, atol=1e-2), "Diabetes holdout R² did not match OLS!"
assert model_25k.loss_history_[-1] < model_1k.loss_history_[-1], "Training MSE did not decrease!"
print("Parity Check 2 Passed: Diabetes intercept and holdout R² match closed-form OLS.")

# -----------------------------------------------------------
# 4. SCIKIT-LEARN BASEESTIMATOR CLONE & CROSS-VALIDATION CHECK
# -----------------------------------------------------------
cloned_bgd = clone(ManualBatchGDRegressor(learning_rate=0.5, epochs=1000))
cv_r2 = cross_val_score(cloned_bgd, X, y, cv=5, scoring="r2")
print(f"5-Fold Cross-Validation R² (lr=0.5, epochs=1000): {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

# -----------------------------------------------------------
# 5. GENERATE 2x2 DIAGNOSTIC VISUALIZATION
# -----------------------------------------------------------
os.makedirs("visualizations", exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

# Panel 1: Holdout R² Across Tuning Configurations
ax = axes[0, 0]
bar_labels = ["lr=0.01\n100 ep", "lr=0.5\n1,000 ep", "lr=0.5\n25,000 ep", "Closed-Form\nOLS"]
bar_r2s = [
    max(fitted_models["Undertrained (lr=0.01, epochs=100)"][1], -0.25),
    r2_1k,
    r2_25k,
    r2_ols,
]
bar_colors = ["crimson", "steelblue", "seagreen", "darkorange"]
ax.bar(bar_labels, bar_r2s, color=bar_colors, alpha=0.88, width=0.55)
ax.axhline(0, color="black", lw=0.9)
ax.axhline(r2_ols, color="darkorange", linestyle="--", lw=1.4, label=f"OLS Holdout R² ({r2_ols:.3f})")
ax.set_title("1. Holdout R² Progression Across Hyperparameters")
ax.set_ylabel("Holdout R² Score (Clipped at -0.25 for readability)")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(loc="lower right")

# Panel 2: Training MSE Loss Curve (First 1,000 Epochs at lr=0.5)
ax = axes[0, 1]
ax.plot(model_1k.loss_history_, color="steelblue", lw=2.2, label="Train MSE Loss (lr = 0.5)")
ax.set_title("2. Training MSE Loss Curve Over 1,000 Epochs")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean Squared Error (MSE)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper right")

# Panel 3: Intercept Convergence (Jumps to OLS Mean on Epoch 1 at lr=0.5)
ax = axes[1, 0]
ax.plot(model_1k.intercept_history_[:15], marker="o", color="darkorange", lw=2.2, label="Batch GD intercept_ (lr = 0.5)")
ax.axhline(ols.intercept_, color="crimson", linestyle="--", lw=1.8, label=f"OLS intercept_ ({ols.intercept_:.2f})")
ax.set_title("3. Intercept β₀ Convergence (Curvature = 2.0 → 1-Step Jump at lr=0.5)")
ax.set_xlabel("Epoch (First 15 Epochs)")
ax.set_ylabel("Intercept Value (β₀)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower right")

# Panel 4: Learned Feature Weights (1k Epochs vs. 25k Epochs vs. OLS)
ax = axes[1, 1]
x_idx = np.arange(len(feature_names))
width = 0.27
ax.bar(x_idx - width, model_1k.coef_, width=width, color="steelblue", alpha=0.85, label="BGD (1,000 epochs)")
ax.bar(x_idx, model_25k.coef_, width=width, color="seagreen", alpha=0.85, label="BGD (25,000 epochs)")
ax.bar(x_idx + width, ols.coef_, width=width, color="darkorange", alpha=0.85, label="Closed-Form OLS")
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(x_idx)
ax.set_xticklabels(feature_names)
ax.set_title("4. Feature Weights (coef_): Collinear s1/s2 Tradeoff vs. OLS")
ax.set_ylabel("Coefficient Weight (βⱼ)")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(loc="upper left", fontsize=8.5)

plt.tight_layout()
plt.savefig("visualizations/bgd_part3_diabetes_convergence.png", dpi=150)
plt.close()
print("\nSaved Part 3 diagnostic dashboard -> 'visualizations/bgd_part3_diabetes_convergence.png'")