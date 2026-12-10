import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modules.dimensionality_reduction.manual_pca_from_scratch import ManualPCA
from modules.regression.linear_regression_assumptions import compute_vif, durbin_watson_stat
from modules.regression.manual_multiple_linear_regression import ManualMultipleLinearRegression
from modules.regression.manual_simple_linear_regression import ManualSimpleLinearRegression
from modules.regression.regression_metrics import adjusted_r2_score


# -------------------------------------------------------------------
# 1. MANUAL PCA ESTIMATOR TESTS
# -------------------------------------------------------------------
def test_manual_pca_sklearn_parity():
    rng = np.random.default_rng(42)
    X = rng.normal(loc=[5.0, -2.0, 10.0, 0.5], scale=[2.0, 1.5, 3.0, 0.8], size=(120, 4))

    manual_pca = ManualPCA(n_components=2)
    sk_pca = SklearnPCA(n_components=2, random_state=42)

    Z_manual = manual_pca.fit_transform(X)
    Z_sk = sk_pca.fit_transform(X)

    assert np.allclose(Z_manual, Z_sk, atol=1e-10)
    assert np.allclose(manual_pca.components_, sk_pca.components_, atol=1e-10)
    assert np.allclose(
        manual_pca.explained_variance_ratio_, sk_pca.explained_variance_ratio_, atol=1e-10
    )


def test_manual_pca_zero_data_leakage():
    rng = np.random.default_rng(7)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(80, 3))
    X_test = rng.normal(loc=50.0, scale=10.0, size=(30, 3))

    pca = ManualPCA(n_components=2).fit(X_train)
    learned_mean = pca.mean_.copy()
    learned_components = pca.components_.copy()

    _ = pca.transform(X_test)

    assert np.allclose(pca.mean_, learned_mean, atol=1e-12)
    assert np.allclose(pca.components_, learned_components, atol=1e-12)


def test_manual_pca_pipeline_clone_and_gridsearch():
    X, y = make_classification(
        n_samples=100, n_features=6, n_informative=4, random_state=42
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", ManualPCA(n_components=2)),
        ("clf", LogisticRegression(random_state=42)),
    ])

    cloned_pipe = clone(pipe)
    grid = GridSearchCV(cloned_pipe, param_grid={"pca__n_components": [2, 3, 4]}, cv=3)
    grid.fit(X, y)

    assert grid.best_params_["pca__n_components"] in [2, 3, 4]
    assert grid.best_score_ > 0.6


def test_manual_pca_validation_errors():
    X = np.ones((10, 3))

    with pytest.raises(NotFittedError):
        ManualPCA(n_components=2).transform(X)

    with pytest.raises(ValueError):
        ManualPCA(n_components=4).fit(X)

    with pytest.raises(ValueError):
        ManualPCA(n_components=0).fit(X)


# -------------------------------------------------------------------
# 2. SIMPLE & MULTIPLE LINEAR REGRESSION TESTS
# -------------------------------------------------------------------
def test_manual_simple_linear_regression_parity():
    X, y = make_regression(n_samples=100, n_features=1, noise=10.0, random_state=42)

    manual_lr = ManualSimpleLinearRegression().fit(X, y)
    sk_lr = LinearRegression().fit(X, y)

    assert np.isclose(manual_lr.coef_, sk_lr.coef_[0], atol=1e-10)
    assert np.isclose(manual_lr.intercept_, sk_lr.intercept_, atol=1e-10)
    assert np.allclose(manual_lr.predict(X), sk_lr.predict(X), atol=1e-10)


def test_manual_simple_linear_regression_edge_cases():
    X_const = np.full((20, 1), 5.0)
    y = np.arange(20, dtype=float)

    with pytest.raises(ValueError):
        ManualSimpleLinearRegression().fit(X_const, y)

    with pytest.raises(RuntimeError):
        ManualSimpleLinearRegression().predict(X_const)


@pytest.mark.parametrize("n_features", [1, 5])
def test_manual_multiple_linear_regression_parity(n_features):
    X, y = make_regression(
        n_samples=150, n_features=n_features, n_informative=n_features, noise=8.0, random_state=42
    )

    manual_mlr = ManualMultipleLinearRegression().fit(X, y)
    sk_mlr = LinearRegression().fit(X, y)

    assert np.allclose(manual_mlr.coef_, sk_mlr.coef_, atol=1e-10)
    assert np.isclose(manual_mlr.intercept_, sk_mlr.intercept_, atol=1e-10)
    assert np.allclose(manual_mlr.predict(X), sk_mlr.predict(X), atol=1e-10)


def test_manual_multiple_linear_regression_sklearn_compliance():
    X, y = make_regression(n_samples=120, n_features=4, noise=5.0, random_state=42)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", ManualMultipleLinearRegression()),
    ])

    cloned_pipe = clone(pipe)
    grid = GridSearchCV(cloned_pipe, param_grid={"scaler__with_std": [True, False]}, cv=3)
    grid.fit(X, y)

    assert grid.best_score_ > 0.95

    with pytest.raises(NotFittedError):
        ManualMultipleLinearRegression().predict(X)


# -------------------------------------------------------------------
# 3. REGRESSION METRICS & ASSUMPTION DIAGNOSTICS TESTS
# -------------------------------------------------------------------
def test_adjusted_r2_penalizes_noise_features():
    base_adj = adjusted_r2_score(r2=0.80, n_samples=50, n_features=1)
    inflated_adj = adjusted_r2_score(r2=0.80, n_samples=50, n_features=4)

    assert inflated_adj < base_adj

    with pytest.raises(ValueError):
        adjusted_r2_score(r2=0.80, n_samples=5, n_features=4)


def test_compute_vif_identifies_multicollinearity():
    rng = np.random.default_rng(42)
    x1 = rng.normal(0, 1, 200)
    x2 = rng.normal(0, 1, 200)
    x3_collinear = 3.0 * x1 + rng.normal(0, 0.05, 200)

    df = pd.DataFrame({"x1": x1, "x2": x2, "x3_collinear": x3_collinear})
    vif_df = compute_vif(df).set_index("feature")

    assert vif_df.loc["x2", "VIF"] < 1.5
    assert vif_df.loc["x1", "VIF"] > 10.0
    assert vif_df.loc["x3_collinear", "VIF"] > 10.0


def test_durbin_watson_autocorrelation_detection():
    rng = np.random.default_rng(42)
    white_noise = rng.normal(0, 1, 500)
    random_walk = np.cumsum(white_noise)

    dw_independent = durbin_watson_stat(white_noise)
    dw_autocorrelated = durbin_watson_stat(random_walk)

    assert 1.8 <= dw_independent <= 2.2
    assert dw_autocorrelated < 0.2