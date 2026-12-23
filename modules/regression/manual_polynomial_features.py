import itertools
import math
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures as SklearnPolynomialFeatures
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class ManualPolynomialFeatures(BaseEstimator, TransformerMixin):
    """
    Scikit-Learn compliant Polynomial Feature expansion transformer built
    from scratch via combinations with replacement.

    Matches sklearn.preprocessing.PolynomialFeatures column ordering exactly
    for both include_bias=True and include_bias=False.
    """

    def __init__(self, degree: int = 2, include_bias: bool = True):
        self.degree = degree
        self.include_bias = include_bias

    def _validate_2d(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D input array, got {X_arr.ndim}D.")
        return X_arr

    def fit(self, X, y=None):
        if (
            not isinstance(self.degree, (int, np.integer))
            or isinstance(self.degree, bool)
            or self.degree < 0
        ):
            raise ValueError("degree must be a non-negative integer.")

        X_arr = self._validate_2d(X)
        n_features = X_arr.shape[1]
        min_deg = 0 if self.include_bias else 1

        exponent_rows = []
        for d in range(min_deg, int(self.degree) + 1):
            for comb in itertools.combinations_with_replacement(range(n_features), d):
                row = np.zeros(n_features, dtype=int)
                for feat_idx in comb:
                    row[feat_idx] += 1
                exponent_rows.append(row)

        if exponent_rows:
            self.powers_ = np.vstack(exponent_rows)
        else:
            self.powers_ = np.empty((0, n_features), dtype=int)

        self.n_features_in_ = n_features
        self.n_output_features_ = self.powers_.shape[0]
        return self

    def transform(self, X) -> np.ndarray:
        check_is_fitted(self, ["powers_", "n_features_in_", "n_output_features_"])
        X_arr = self._validate_2d(X)

        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} input features, got {X_arr.shape[1]}."
            )

        n_samples = X_arr.shape[0]
        X_poly = np.empty((n_samples, self.n_output_features_), dtype=float)

        for out_idx, exp_row in enumerate(self.powers_):
            col = np.ones(n_samples, dtype=float)
            for feat_idx, power in enumerate(exp_row):
                if power > 0:
                    col *= X_arr[:, feat_idx] ** power
            X_poly[:, out_idx] = col

        return X_poly

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, ["powers_", "n_features_in_"])
        if input_features is None:
            base_names = [f"x{i}" for i in range(self.n_features_in_)]
        else:
            base_names = list(input_features)
            if len(base_names) != self.n_features_in_:
                raise ValueError("Length of input_features must match n_features_in_.")

        names = []
        for exp_row in self.powers_:
            terms = []
            for name, power in zip(base_names, exp_row):
                if power == 1:
                    terms.append(name)
                elif power > 1:
                    terms.append(f"{name}^{power}")
            names.append(" ".join(terms) if terms else "1")
        return np.array(names, dtype=object)


if __name__ == "__main__":
    print("=" * 72)
    print("POLYNOMIAL REGRESSION: MANUAL FEATURE EXPANSION & BIAS-VARIANCE STUDY")
    print("=" * 72)

    # -----------------------------------------------------------
    # 1. EXACT SCIKIT-LEARN PARITY & COMBINATORIAL COUNT CHECKS
    # -----------------------------------------------------------
    rng = np.random.default_rng(42)
    for n_feat in [1, 2, 3]:
        X_chk = rng.normal(loc=0.5, scale=1.5, size=(30, n_feat))
        for deg in [1, 2, 3, 4]:
            for inc_bias in [True, False]:
                manual_pf = ManualPolynomialFeatures(degree=deg, include_bias=inc_bias)
                sk_pf = SklearnPolynomialFeatures(degree=deg, include_bias=inc_bias)

                Z_manual = manual_pf.fit_transform(X_chk)
                Z_sk = sk_pf.fit_transform(X_chk)

                expected_cols = math.comb(n_feat + deg, deg) - (0 if inc_bias else 1)
                assert manual_pf.n_output_features_ == expected_cols
                assert np.array_equal(manual_pf.powers_, sk_pf.powers_), "powers_ mismatch!"
                assert np.allclose(Z_manual, Z_sk, atol=1e-10), "Transformed matrix mismatch!"

    # Validation guard checks
    try:
        ManualPolynomialFeatures(degree=2).transform(np.ones((5, 2)))
        raise AssertionError("Expected NotFittedError before fit()!")
    except NotFittedError:
        pass

    print("\n--- 1. Parity Check Passed vs. sklearn PolynomialFeatures ---")
    print("  Verified n_features=[1,2,3], degree=[1,2,3,4], include_bias=[True,False] to 1e-10.")

    # -----------------------------------------------------------
    # 2. EXPERIMENT 1: 1D QUADRATIC CURVE (UNDERFIT -> OPTIMAL -> OVERFIT)
    # -----------------------------------------------------------
    n_samples_1d = 70
    X_1d = 6.0 * rng.random((n_samples_1d, 1)) - 3.0
    # True underlying curve: y = 0.8x^2 + 0.8x + 2 + Gaussian noise
    y_1d = (0.8 * (X_1d[:, 0] ** 2) + 0.8 * X_1d[:, 0] + 2.0) + rng.normal(0.0, 1.2, n_samples_1d)

    X1_tr, X1_te, y1_tr, y1_te = train_test_split(X_1d, y_1d, test_size=0.35, random_state=42)

    # Plain Linear Regression (degree 1)
    lr_plain = LinearRegression().fit(X1_tr, y1_tr)
    r2_deg1 = float(r2_score(y1_te, lr_plain.predict(X1_te)))

    # Degree-2 Polynomial Regression (include_bias=False avoids duplicate bias column)
    pipe_deg2_nobias = Pipeline([
        ("poly", ManualPolynomialFeatures(degree=2, include_bias=False)),
        ("lr", LinearRegression(fit_intercept=True)),
    ]).fit(X1_tr, y1_tr)

    pipe_deg2_withbias = Pipeline([
        ("poly", ManualPolynomialFeatures(degree=2, include_bias=True)),
        ("lr", LinearRegression(fit_intercept=False)),
    ]).fit(X1_tr, y1_tr)

    assert np.allclose(
        pipe_deg2_nobias.predict(X1_te), pipe_deg2_withbias.predict(X1_te), atol=1e-10
    ), "include_bias equivalence failed!"

    r2_deg2 = float(r2_score(y1_te, pipe_deg2_nobias.predict(X1_te)))
    lr_d2 = pipe_deg2_nobias.named_steps["lr"]
    print("\n--- 2. 1D Quadratic Curve (True: y = 0.80x² + 0.80x + 2.00 + noise) ---")
    print(f"  Degree 1 (Plain Linear)  -> Test R²: {r2_deg1:+.4f} (Underfitting)")
    print(f"  Degree 2 (Polynomial)    -> Test R²: {r2_deg2:+.4f} (Optimal)")
    print(
        f"  Recovered weights        -> x²: {lr_d2.coef_[1]:.3f} | "
        f"x: {lr_d2.coef_[0]:.3f} | intercept: {lr_d2.intercept_:.3f}"
    )

    # Degree sweep (1..15) with StandardScaler after expansion for numerical conditioning
    degrees_sweep = list(range(1, 16))
    train_mses, test_mses = [], []
    fitted_curves = {}
    x_grid_1d = np.linspace(X_1d.min(), X_1d.max(), 250).reshape(-1, 1)

    for d in degrees_sweep:
        pipe_d = Pipeline([
            ("poly", ManualPolynomialFeatures(degree=d, include_bias=False)),
            ("scaler", StandardScaler()),
            ("lr", LinearRegression()),
        ]).fit(X1_tr, y1_tr)

        train_mses.append(float(mean_squared_error(y1_tr, pipe_d.predict(X1_tr))))
        test_mses.append(float(mean_squared_error(y1_te, pipe_d.predict(X1_te))))
        if d in (1, 2, 15):
            fitted_curves[d] = pipe_d.predict(x_grid_1d)

    assert test_mses[1] < test_mses[0], "Degree 2 should strongly outperform Degree 1!"
    assert train_mses[14] < train_mses[1], "Degree 15 should achieve lower train MSE!"
    assert test_mses[14] > test_mses[1], "Degree 15 should overfit (higher test MSE than Degree 2)!"
    print(
        f"  Bias-Variance Check      -> d=1 Test MSE: {test_mses[0]:.2f} | "
        f"d=2 Test MSE: {test_mses[1]:.2f} | d=15 Test MSE: {test_mses[14]:.2f} (Train: {train_mses[14]:.2f})"
    )

    # GridSearchCV & clone() compliance verification
    grid = GridSearchCV(
        clone(
            Pipeline([
                ("poly", ManualPolynomialFeatures(include_bias=False)),
                ("scaler", StandardScaler()),
                ("lr", LinearRegression()),
            ])
        ),
        param_grid={"poly__degree": [1, 2, 3, 4, 5]},
        cv=5,
        scoring="r2",
    ).fit(X1_tr, y1_tr)
    print(
        f"  GridSearchCV (5-fold CV) -> Best Degree: {grid.best_params_['poly__degree']} "
        f"| Best CV R²: {grid.best_score_:.4f}"
    )

    # -----------------------------------------------------------
    # 3. EXPERIMENT 2: 2D -> 3D CURVED SURFACE (INTERACTION TERMS)
    # -----------------------------------------------------------
    n_samples_3d = 200
    X_2d = 6.0 * rng.random((n_samples_3d, 2)) - 3.0
    x_col, y_col = X_2d[:, 0], X_2d[:, 1]
    # True surface from video: z = x^2 + y^2 + 0.2x + 0.2y + 0.1xy + 2 + noise
    z_target = (
        x_col**2 + y_col**2 + 0.2 * x_col + 0.2 * y_col + 0.1 * x_col * y_col + 2.0
        + rng.normal(0.0, 0.8, n_samples_3d)
    )

    X2_tr, X2_te, z_tr, z_te = train_test_split(X_2d, z_target, test_size=0.25, random_state=42)

    plane_lr = LinearRegression().fit(X2_tr, z_tr)
    r2_3d_deg1 = float(r2_score(z_te, plane_lr.predict(X2_te)))

    pf_2d_deg2 = ManualPolynomialFeatures(degree=2, include_bias=True)
    Z2_tr = pf_2d_deg2.fit_transform(X2_tr)
    Z2_te = pf_2d_deg2.transform(X2_te)
    surf_lr = LinearRegression(fit_intercept=False).fit(Z2_tr, z_tr)
    r2_3d_deg2 = float(r2_score(z_te, surf_lr.predict(Z2_te)))

    # Degree-6 feature explosion check matching video [00:25:01]
    pf_2d_deg6 = ManualPolynomialFeatures(degree=6, include_bias=True).fit(X2_tr)
    assert pf_2d_deg2.n_output_features_ == 6
    assert pf_2d_deg6.n_output_features_ == 28
    assert r2_3d_deg2 > 0.90 and r2_3d_deg2 > r2_3d_deg1 + 0.5

    print("\n--- 3. 2D -> 3D Surface (True: x² + y² + 0.2x + 0.2y + 0.1xy + 2 + noise) ---")
    print(f"  Degree 2 Terms ({pf_2d_deg2.n_output_features_}): {list(pf_2d_deg2.get_feature_names_out(['x', 'y']))}")
    print(f"  Degree 6 Terms ({pf_2d_deg6.n_output_features_}): combinatorial growth confirmed")
    print(f"  Degree 1 (Flat Plane)     -> Test R²: {r2_3d_deg1:+.4f}")
    print(f"  Degree 2 (Curved Surface) -> Test R²: {r2_3d_deg2:+.4f}")

    # -----------------------------------------------------------
    # 4. GENERATE 2x2 DIAGNOSTIC DASHBOARD
    # -----------------------------------------------------------
    os.makedirs("visualizations", exist_ok=True)
    fig = plt.figure(figsize=(15.5, 10.5))

    # Panel 1: 1D Fits (Degree 1 vs. 2 vs. 15)
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.scatter(X1_tr, y1_tr, color="steelblue", alpha=0.75, s=36, label="Train points")
    ax1.scatter(X1_te, y1_te, color="seagreen", alpha=0.85, marker="^", s=42, label="Test points")
    ax1.plot(x_grid_1d, fitted_curves[1], color="crimson", linestyle="--", lw=2.0, label="Degree 1 (Underfit)")
    ax1.plot(x_grid_1d, fitted_curves[2], color="black", lw=2.4, label="Degree 2 (Optimal)")
    ax1.plot(x_grid_1d, fitted_curves[15], color="darkorange", lw=1.6, alpha=0.9, label="Degree 15 (Overfit)")
    ax1.set_ylim(float(y_1d.min()) - 2.0, float(y_1d.max()) + 3.0)
    ax1.set_title("1. 1D Polynomial Regression: Underfit vs. Optimal vs. Overfit")
    ax1.set_xlabel("Input Feature (x)")
    ax1.set_ylabel("Target (y)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper center", fontsize=8.5)

    # Panel 2: Train vs. Test MSE Across Degrees 1..15 (Log Scale)
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(degrees_sweep, train_mses, marker="o", color="steelblue", lw=2.2, label="Train MSE")
    ax2.plot(degrees_sweep, test_mses, marker="s", color="crimson", lw=2.2, label="Test MSE")
    ax2.axvline(2, color="seagreen", linestyle="--", lw=1.6, label="Optimal Degree (d = 2)")
    ax2.set_yscale("log")
    ax2.set_xticks(degrees_sweep)
    ax2.set_title("2. Bias-Variance Curve: Train vs. Test MSE (Log Scale)")
    ax2.set_xlabel("Polynomial Degree (d)")
    ax2.set_ylabel("Mean Squared Error (log scale)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5)

    # Panel 3: 3D Curved Surface Fit vs. Flat Linear Plane
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    gx = np.linspace(-3.0, 3.0, 22)
    gy = np.linspace(-3.0, 3.0, 22)
    GX, GY = np.meshgrid(gx, gy)
    G_flat = np.column_stack([GX.ravel(), GY.ravel()])
    Z_plane = plane_lr.predict(G_flat).reshape(GX.shape)
    Z_surf = surf_lr.predict(pf_2d_deg2.transform(G_flat)).reshape(GX.shape)

    ax3.scatter(X2_tr[:, 0], X2_tr[:, 1], z_tr, color="navy", alpha=0.45, s=14, label="Observations")
    ax3.plot_surface(GX, GY, Z_plane, color="crimson", alpha=0.28, edgecolor="none")
    ax3.plot_surface(GX, GY, Z_surf, cmap="viridis", alpha=0.68, edgecolor="none")
    ax3.set_title(f"3. 3D Surface: Flat Plane (R²={r2_3d_deg1:.2f}) vs. Degree 2 (R²={r2_3d_deg2:.2f})")
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_zlabel("z")
    ax3.view_init(elev=24, azim=38)

    # Panel 4: Combinatorial Feature Expansion C(m + d, d)
    ax4 = fig.add_subplot(2, 2, 4)
    d_vals = [1, 2, 3, 4, 5]
    for m_in, col in [(2, "seagreen"), (5, "steelblue"), (10, "crimson")]:
        counts = [math.comb(m_in + d, d) for d in d_vals]
        ax4.plot(d_vals, counts, marker="o", lw=2.2, color=col, label=f"m = {m_in} input features")
    ax4.set_yscale("log")
    ax4.set_xticks(d_vals)
    ax4.set_title("4. Feature Explosion: Output Columns C(m + d, d) (with bias)")
    ax4.set_xlabel("Polynomial Degree (d)")
    ax4.set_ylabel("Output Feature Count (log scale)")
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("visualizations/polynomial_regression_diagnostics.png", dpi=150)
    plt.close()
    print("\nSaved diagnostic dashboard -> 'visualizations/polynomial_regression_diagnostics.png'")