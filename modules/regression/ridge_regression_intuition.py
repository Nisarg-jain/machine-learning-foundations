import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def true_quadratic(x: np.ndarray) -> np.ndarray:
    """True underlying curve: y = 0.7x^2 - 2.8x + 3.0."""
    return 0.7 * (x ** 2) - 2.8 * x + 3.0


def ridge_objective_1d(x: np.ndarray, y: np.ndarray, m: float, b: float, alpha: float) -> tuple[float, float, float]:
    """Return (sse, l2_penalty, total_ridge_loss) for a 1D line."""
    sse = float(np.sum((y - (m * x + b)) ** 2))
    penalty = float(alpha * (m ** 2))
    return sse, penalty, sse + penalty


def build_poly_ridge_pipeline(degree: int, alpha: float) -> Pipeline:
    """Leak-free Polynomial + StandardScaler + Ridge pipeline."""
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


if __name__ == "__main__":
    print("=" * 74)
    print("RIDGE REGRESSION (PART 1): GEOMETRIC INTUITION & L2 SHRINKAGE DIAGNOSTICS")
    print("=" * 74)

    # -----------------------------------------------------------
    # 1. TOY 2-POINT GEOMETRIC & PENALTY PROOF (alpha = 1.0)
    # -----------------------------------------------------------
    x_toy = np.array([1.0, 2.0])
    y_toy = np.array([1.0, 2.5])
    X_toy = x_toy.reshape(-1, 1)
    alpha_toy = 1.0

    ols_toy = LinearRegression().fit(X_toy, y_toy)
    ridge_toy = Ridge(alpha=alpha_toy).fit(X_toy, y_toy)

    # Closed-form 1D Ridge formula with unpenalized intercept:
    # m_ridge = sum((x - x_bar)*(y - y_bar)) / (sum((x - x_bar)^2) + alpha)
    xc = x_toy - x_toy.mean()
    yc = y_toy - y_toy.mean()
    m_closed = float(np.sum(xc * yc) / (np.sum(xc ** 2) + alpha_toy))
    b_closed = float(y_toy.mean() - m_closed * x_toy.mean())

    assert np.isclose(ridge_toy.coef_[0], m_closed, atol=1e-10), "1D Ridge slope mismatch!"
    assert np.isclose(ridge_toy.intercept_, b_closed, atol=1e-10), "1D Ridge intercept mismatch!"

    sse_ols, pen_ols, tot_ols = ridge_objective_1d(x_toy, y_toy, ols_toy.coef_[0], ols_toy.intercept_, alpha_toy)
    sse_mid, pen_mid, tot_mid = ridge_objective_1d(x_toy, y_toy, 1.0, 0.25, alpha_toy)
    sse_opt, pen_opt, tot_opt = ridge_objective_1d(x_toy, y_toy, ridge_toy.coef_[0], ridge_toy.intercept_, alpha_toy)

    assert tot_opt < tot_mid < tot_ols
    print("\n--- 1. 2-Point Geometric Penalty Proof (alpha = 1.0) ---")
    print(f"  OLS Line    (m={ols_toy.coef_[0]:.2f}, b={ols_toy.intercept_:+.2f}) -> SSE={sse_ols:.3f} | Penalty={pen_ols:.3f} | Total={tot_ols:.3f}")
    print(f"  Mid Line    (m=1.00, b=+0.25) -> SSE={sse_mid:.3f} | Penalty={pen_mid:.3f} | Total={tot_mid:.3f}")
    print(f"  Ridge Opt   (m={ridge_toy.coef_[0]:.2f}, b={ridge_toy.intercept_:+.2f}) -> SSE={sse_opt:.3f} | Penalty={pen_opt:.3f} | Total={tot_opt:.3f}")

    # -----------------------------------------------------------
    # 2. DIABETES DATASET (442 x 10): OLS VS. RIDGE ALPHA SWEEP
    # -----------------------------------------------------------
    diabetes = load_diabetes()
    X_d, y_d = diabetes.data, diabetes.target
    feature_names = diabetes.feature_names
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_d, y_d, test_size=0.2, random_state=45)

    ols_d = LinearRegression().fit(Xd_tr, yd_tr)
    r2_ols_d = float(r2_score(yd_te, ols_d.predict(Xd_te)))
    norm_ols_d = float(np.linalg.norm(ols_d.coef_))

    ridge_zero = Ridge(alpha=0.0).fit(Xd_tr, yd_tr)
    assert np.allclose(ridge_zero.coef_, ols_d.coef_, atol=1e-5), "Ridge(alpha=0) != OLS!"
    assert np.isclose(ridge_zero.intercept_, ols_d.intercept_, atol=1e-5)

    alphas_d = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    r2_scores_d = []
    l2_norms_d = []
    coef_matrix_d = []

    print(f"\n--- 2. Diabetes (442 x 10) Ridge Sweep (OLS Test R²={r2_ols_d:.4f}, ||w||₂={norm_ols_d:.1f}) ---")
    for a in alphas_d:
        m_a = Ridge(alpha=a).fit(Xd_tr, yd_tr)
        r2_val = float(r2_score(yd_te, m_a.predict(Xd_te)))
        norm_val = float(np.linalg.norm(m_a.coef_))
        r2_scores_d.append(r2_val)
        l2_norms_d.append(norm_val)
        coef_matrix_d.append(m_a.coef_)
        print(f"  alpha = {a:<7g} -> Test R² = {r2_val:.5f} | ||w||₂ = {norm_val:7.2f} | s1={m_a.coef_[4]:+7.1f}, s2={m_a.coef_[5]:+7.1f}")

    # Monotonic L2 norm shrinkage check (universal property of Ridge)
    for i in range(len(l2_norms_d) - 1):
        assert l2_norms_d[i + 1] < l2_norms_d[i], "L2 weight norm must strictly decrease with alpha!"
    coef_matrix_d = np.array(coef_matrix_d)
    print("Verification Passed: Ridge(alpha=0) matches OLS; ||w||₂ shrinks monotonically with alpha.")

    # -----------------------------------------------------------
    # 3. DEGREE-16 POLYNOMIAL + RIDGE (OVERFIT -> OPTIMAL -> UNDERFIT)
    # -----------------------------------------------------------
    rng = np.random.default_rng(42)
    n_poly = 100
    X_poly = 5.0 * rng.random((n_poly, 1)) - 2.0
    y_poly = true_quadratic(X_poly[:, 0]) + rng.normal(0.0, 1.5, n_poly)

    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(X_poly, y_poly, test_size=0.25, random_state=42)
    x_grid = np.linspace(float(X_poly.min()), float(X_poly.max()), 300).reshape(-1, 1)

    poly_alphas = [
        (0.0, "alpha = 0 (Overfit)", "crimson"),
        (15.0, "alpha = 15 (Balanced)", "seagreen"),
        (200.0, "alpha = 200 (Underfit)", "steelblue"),
    ]

    poly_results = {}
    print("\n--- 3. Degree-16 Polynomial Regression + Scaled Ridge ---")
    for a, label, col in poly_alphas:
        pipe = build_poly_ridge_pipeline(degree=16, alpha=a).fit(Xp_tr, yp_tr)
        tr_mse = float(mean_squared_error(yp_tr, pipe.predict(Xp_tr)))
        te_mse = float(mean_squared_error(yp_te, pipe.predict(Xp_te)))
        te_r2 = float(r2_score(yp_te, pipe.predict(Xp_te)))
        w_norm = float(np.linalg.norm(pipe.named_steps["ridge"].coef_))
        poly_results[a] = {
            "label": label,
            "color": col,
            "grid_pred": pipe.predict(x_grid),
            "te_mse": te_mse,
            "te_r2": te_r2,
            "w_norm": w_norm,
        }
        print(f"  {label:24s} -> Train MSE={tr_mse:5.2f} | Test MSE={te_mse:7.2f} | Test R²={te_r2:+.4f} | ||w||₂={w_norm:.2f}")

    assert poly_results[200.0]["w_norm"] < poly_results[15.0]["w_norm"] < poly_results[0.0]["w_norm"]
    assert poly_results[15.0]["te_mse"] < poly_results[0.0]["te_mse"]
    assert poly_results[15.0]["te_mse"] < poly_results[200.0]["te_mse"]

    # -----------------------------------------------------------
    # 4. GENERATE 2x2 DIAGNOSTIC DASHBOARD
    # -----------------------------------------------------------
    os.makedirs("visualizations", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # Panel 1: 2-Point Geometric Penalty Tradeoff
    ax = axes[0, 0]
    xg_toy = np.linspace(0.7, 2.3, 100)
    ax.scatter(x_toy, y_toy, color="black", s=95, zorder=6, label="Training Points (n=2)")
    ax.plot(xg_toy, ols_toy.coef_[0] * xg_toy + ols_toy.intercept_, color="crimson", lw=2.2,
            label=f"OLS (m={ols_toy.coef_[0]:.2f}, Loss={tot_ols:.2f})")
    ax.plot(xg_toy, 1.0 * xg_toy + 0.25, color="darkorange", linestyle="--", lw=2.0,
            label=f"Mid (m=1.00, Loss={tot_mid:.2f})")
    ax.plot(xg_toy, ridge_toy.coef_[0] * xg_toy + ridge_toy.intercept_, color="seagreen", lw=2.4,
            label=f"Ridge Opt (m={ridge_toy.coef_[0]:.2f}, Loss={tot_opt:.2f})")
    ax.set_title("1. 2-Point Intuition: Flatter Slope Beats Zero SSE (α = 1.0)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Diabetes Coefficient Shrinkage Path (Highlighting s1 & s2)
    ax = axes[0, 1]
    for j, name in enumerate(feature_names):
        is_collinear = name in ("s1", "s2")
        ax.plot(
            alphas_d,
            coef_matrix_d[:, j],
            marker="o" if is_collinear else None,
            lw=2.5 if is_collinear else 1.2,
            alpha=0.95 if is_collinear else 0.55,
            label=f"{name} (collinear)" if is_collinear else None,
        )
    ax.set_xscale("log")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_title("2. Diabetes L2 Coefficient Path (Smooth Shrinkage Toward 0)")
    ax.set_xlabel("alpha / λ (log scale)")
    ax.set_ylabel("Coefficient Weight (βⱼ)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=9)

    # Panel 3: Diabetes Holdout R² & L2 Weight Norm Across Alpha
    ax = axes[1, 0]
    ax.plot(alphas_d, r2_scores_d, marker="s", color="steelblue", lw=2.3, label="Ridge Holdout R²")
    ax.axhline(r2_ols_d, color="crimson", linestyle="--", lw=1.6, label=f"OLS Baseline ({r2_ols_d:.4f})")
    ax.set_xscale("log")
    ax.set_title("3. Diabetes Holdout R² Across Regularization Strength α")
    ax.set_xlabel("alpha / λ (log scale)")
    ax.set_ylabel("Holdout R² Score")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=9)

    # Panel 4: Degree-16 Polynomial Regression With Scaled Ridge
    ax = axes[1, 1]
    ax.scatter(Xp_tr, yp_tr, color="steelblue", alpha=0.6, s=26, label="Train points")
    ax.scatter(Xp_te, yp_te, color="black", marker="^", alpha=0.75, s=30, label="Test points")
    ax.plot(x_grid, true_quadratic(x_grid[:, 0]), color="black", linestyle=":", lw=2.0, label="True Quadratic")
    for a, _, _ in poly_alphas:
        info = poly_results[a]
        ax.plot(x_grid, info["grid_pred"], color=info["color"], lw=2.1, label=f"{info['label']} (R²={info['te_r2']:.2f})")
    ax.set_ylim(float(y_poly.min()) - 2.5, float(y_poly.max()) + 2.5)
    ax.set_title("4. Degree-16 Polynomial + Ridge: Overfit vs. Optimal vs. Underfit")
    ax.set_xlabel("Input Feature (x)")
    ax.set_ylabel("Target (y)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", fontsize=8)

    plt.tight_layout()
    plt.savefig("visualizations/ridge_regression_intuition.png", dpi=150)
    plt.close()
    print("\nSaved diagnostic dashboard -> 'visualizations/ridge_regression_intuition.png'")