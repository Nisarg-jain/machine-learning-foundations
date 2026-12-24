import math
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures as SklearnPolynomialFeatures
from sklearn.preprocessing import StandardScaler

from modules.regression.bias_variance_tradeoff import compute_bias_variance_mc, true_signal
from modules.regression.manual_minibatch_gd_regressor import ManualMiniBatchGDRegressor
from modules.regression.manual_polynomial_features import ManualPolynomialFeatures
from modules.regression.ridge_regression_intuition import (
    build_poly_ridge_pipeline,
    ridge_objective_1d,
)


# -------------------------------------------------------------------
# 1. MANUAL MINI-BATCH GD REGRESSOR TESTS
# -------------------------------------------------------------------
def test_minibatch_gd_generalizes_exact_batch_gd():
    X, y = load_diabetes(return_X_y=True)
    n_samples, n_features = X.shape

    mb_full = ManualMiniBatchGDRegressor(
        batch_size=n_samples, learning_rate=0.5, epochs=50, random_state=42
    ).fit(X, y)

    # Independent Batch GD reference loop
    ref_b = 0.0
    ref_w = np.ones(n_features, dtype=float)
    for _ in range(50):
        residuals = y - (np.dot(X, ref_w) + ref_b)
        ref_b -= 0.5 * (-2.0 * float(np.mean(residuals)))
        ref_w -= 0.5 * (-2.0 * np.dot(residuals, X) / n_samples)

    assert mb_full.n_batches_per_epoch_ == 1
    assert np.isclose(mb_full.intercept_, ref_b, atol=1e-12)
    assert np.allclose(mb_full.coef_, ref_w, atol=1e-12)

    # batch_size larger than n_samples clamps cleanly to n_samples
    mb_clamped = ManualMiniBatchGDRegressor(
        batch_size=n_samples + 100, learning_rate=0.5, epochs=50, random_state=42
    ).fit(X, y)
    assert np.allclose(mb_clamped.coef_, mb_full.coef_, atol=1e-12)


def test_minibatch_gd_reproducibility_1d_and_jitter_order():
    X, y = load_diabetes(return_X_y=True)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=2)

    m1 = ManualMiniBatchGDRegressor(batch_size=35, learning_rate=0.15, epochs=50, random_state=42).fit(X_train, y_train)
    m2 = ManualMiniBatchGDRegressor(batch_size=35, learning_rate=0.15, epochs=50, random_state=42).fit(X_train, y_train)
    m3 = ManualMiniBatchGDRegressor(batch_size=35, learning_rate=0.15, epochs=50, random_state=7).fit(X_train, y_train)

    assert np.allclose(m1.coef_, m2.coef_, atol=1e-12)
    assert np.isclose(m1.intercept_, m2.intercept_, atol=1e-12)
    assert not np.allclose(m1.coef_, m3.coef_)

    # Tail-stage intercept jitter strictly shrinks as batch size increases
    sgd_tail = ManualMiniBatchGDRegressor(batch_size=1, learning_rate=0.08, epochs=5, random_state=42).fit(X_train, y_train)
    mb_tail = ManualMiniBatchGDRegressor(batch_size=35, learning_rate=0.08, epochs=150, random_state=42).fit(X_train, y_train)
    bgd_tail = ManualMiniBatchGDRegressor(batch_size=len(X_train), learning_rate=0.08, epochs=400, random_state=42).fit(X_train, y_train)

    assert (
        np.std(bgd_tail.tail_intercept_steps_)
        < np.std(mb_tail.tail_intercept_steps_)
        < np.std(sgd_tail.tail_intercept_steps_)
    )

    # 1D array input handling & convergence
    rng = np.random.default_rng(0)
    x_1d = rng.normal(0.0, 1.0, size=100)
    y_1d = 3.5 * x_1d - 1.2 + rng.normal(0.0, 0.2, size=100)
    model_1d = ManualMiniBatchGDRegressor(
        batch_size=20, learning_rate=0.05, epochs=60, random_state=42
    ).fit(x_1d, y_1d)

    assert model_1d.n_features_in_ == 1
    assert model_1d.coef_.shape == (1,)
    assert model_1d.predict(x_1d).shape == (100,)
    assert np.isclose(model_1d.coef_[0], 3.5, atol=0.3)
    assert np.isclose(model_1d.intercept_, -1.2, atol=0.3)


def test_minibatch_gd_validation_and_sklearn_compliance():
    X, y = load_diabetes(return_X_y=True)

    with pytest.raises(NotFittedError):
        ManualMiniBatchGDRegressor().predict(X)

    with pytest.raises(ValueError):
        ManualMiniBatchGDRegressor(batch_size=0).fit(X, y)

    with pytest.raises(ValueError):
        ManualMiniBatchGDRegressor(batch_size=-5).fit(X, y)

    with pytest.raises(ValueError):
        ManualMiniBatchGDRegressor().fit(X, y[:-1])

    cloned = clone(ManualMiniBatchGDRegressor(batch_size=35, learning_rate=0.15, epochs=200, random_state=42))
    scores = cross_val_score(cloned, X, y, cv=3, scoring="r2")

    assert np.all(np.isfinite(scores))
    assert scores.mean() > 0.35


# -------------------------------------------------------------------
# 2. MANUAL POLYNOMIAL FEATURES TESTS
# -------------------------------------------------------------------
@pytest.mark.parametrize("n_features", [1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
@pytest.mark.parametrize("include_bias", [True, False])
def test_manual_polynomial_features_sklearn_parity(n_features, degree, include_bias):
    rng = np.random.default_rng(42)
    X = rng.normal(loc=0.5, scale=1.5, size=(25, n_features))

    manual_pf = ManualPolynomialFeatures(degree=degree, include_bias=include_bias)
    sk_pf = SklearnPolynomialFeatures(degree=degree, include_bias=include_bias)

    Z_manual = manual_pf.fit_transform(X)
    Z_sk = sk_pf.fit_transform(X)

    expected_cols = math.comb(n_features + degree, degree) - (0 if include_bias else 1)
    assert manual_pf.n_output_features_ == expected_cols
    assert np.array_equal(manual_pf.powers_, sk_pf.powers_)
    assert np.allclose(Z_manual, Z_sk, atol=1e-10)


def test_manual_polynomial_features_names_validation_and_gridsearch():
    X_2d = np.array([[2.0, 3.0], [4.0, 5.0]])

    pf_bias = ManualPolynomialFeatures(degree=2, include_bias=True).fit(X_2d)
    assert list(pf_bias.get_feature_names_out(["x", "y"])) == ["1", "x", "y", "x^2", "x y", "y^2"]

    pf_nobias = ManualPolynomialFeatures(degree=2, include_bias=False).fit(X_2d)
    assert list(pf_nobias.get_feature_names_out(["x", "y"])) == ["x", "y", "x^2", "x y", "y^2"]

    with pytest.raises(NotFittedError):
        ManualPolynomialFeatures(degree=2).transform(X_2d)

    with pytest.raises(NotFittedError):
        ManualPolynomialFeatures(degree=2).get_feature_names_out(["x", "y"])

    with pytest.raises(ValueError):
        ManualPolynomialFeatures(degree=-1).fit(X_2d)

    with pytest.raises(ValueError):
        ManualPolynomialFeatures(degree=1.5).fit(X_2d)

    with pytest.raises(ValueError):
        ManualPolynomialFeatures(degree=True).fit(X_2d)

    with pytest.raises(ValueError):
        pf_bias.transform(np.ones((2, 3)))

    with pytest.raises(ValueError):
        pf_bias.get_feature_names_out(["only_one"])

    # GridSearchCV integration on noisy quadratic data (shuffled KFold prevents sorted-slice folds)
    rng = np.random.default_rng(7)
    X_q = np.linspace(-3.0, 3.0, 60).reshape(-1, 1)
    y_q = true_signal(X_q[:, 0]) + rng.normal(0.0, 0.8, size=60)

    pipe = clone(
        Pipeline([
            ("poly", ManualPolynomialFeatures(include_bias=False)),
            ("scaler", StandardScaler()),
            ("lr", LinearRegression()),
        ])
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        pipe, param_grid={"poly__degree": [1, 2, 3, 4]}, cv=cv, scoring="r2"
    ).fit(X_q, y_q)

    assert grid.best_params_["poly__degree"] in [2, 3]
    assert grid.best_score_ > 0.85


# -------------------------------------------------------------------
# 3. BIAS-VARIANCE & RIDGE INTUITION HELPER TESTS
# -------------------------------------------------------------------
def test_bias_variance_decomposition_identity():
    x_design = np.linspace(-3.0, 3.0, 25)
    res = compute_bias_variance_mc(
        x_design=x_design,
        degrees=[1, 2, 8],
        noise_std=1.5,
        n_trials=200,
        seed=42,
    )

    for i in range(3):
        assert np.isclose(res["noiseless_mse"][i], res["bias_sq"][i] + res["variance"][i], atol=1e-10)

    assert res["bias_sq"][0] > 4.0
    assert res["bias_sq"][1] < 0.05
    assert res["variance"][0] < res["variance"][1] < res["variance"][2]
    assert res["train_mse"][2] < res["train_mse"][0]


def test_ridge_objective_and_monotonic_shrinkage():
    x_toy = np.array([1.0, 2.0])
    y_toy = np.array([1.0, 2.5])

    sse_ols, pen_ols, tot_ols = ridge_objective_1d(x_toy, y_toy, m=1.5, b=-0.5, alpha=1.0)
    sse_opt, pen_opt, tot_opt = ridge_objective_1d(x_toy, y_toy, m=0.5, b=1.0, alpha=1.0)

    assert np.isclose(sse_ols, 0.0) and np.isclose(pen_ols, 2.25) and np.isclose(tot_ols, 2.25)
    assert np.isclose(sse_opt, 0.5) and np.isclose(pen_opt, 0.25) and np.isclose(tot_opt, 0.75)
    assert tot_opt < tot_ols

    rng = np.random.default_rng(42)
    X_poly = np.linspace(-2.0, 3.0, 60).reshape(-1, 1)
    y_poly = true_signal(X_poly[:, 0]) + rng.normal(0.0, 1.2, size=60)

    norms = [
        float(np.linalg.norm(build_poly_ridge_pipeline(degree=10, alpha=a).fit(X_poly, y_poly).named_steps["ridge"].coef_))
        for a in [0.01, 1.0, 15.0, 200.0]
    ]
    assert norms[0] > norms[1] > norms[2] > norms[3]