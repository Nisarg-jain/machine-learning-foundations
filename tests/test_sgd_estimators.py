import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.exceptions import NotFittedError
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from modules.regression.manual_sgd_regressor import ManualSGDRegressor
from modules.regression.sgd_schedules_and_sklearn import ScheduledSGDRegressor


# -------------------------------------------------------------------
# 1. MANUAL SGD REGRESSOR TESTS
# -------------------------------------------------------------------
def test_manual_sgd_reproducibility_and_stochasticity():
    X, y = load_diabetes(return_X_y=True)

    m1 = ManualSGDRegressor(learning_rate=0.01, epochs=25, random_state=42).fit(X, y)
    m2 = ManualSGDRegressor(learning_rate=0.01, epochs=25, random_state=42).fit(X, y)
    m3 = ManualSGDRegressor(learning_rate=0.01, epochs=25, random_state=7).fit(X, y)

    assert np.allclose(m1.coef_, m2.coef_, atol=1e-12)
    assert np.isclose(m1.intercept_, m2.intercept_, atol=1e-12)
    assert not np.allclose(m1.coef_, m3.coef_)


def test_manual_sgd_handles_1d_input_and_converges():
    rng = np.random.default_rng(0)
    x_1d = rng.normal(0.0, 1.0, size=120)
    y_1d = 4.0 * x_1d - 2.5 + rng.normal(0.0, 0.3, size=120)

    model = ManualSGDRegressor(learning_rate=0.02, epochs=15, random_state=42).fit(x_1d, y_1d)
    preds = model.predict(x_1d)

    assert model.n_features_in_ == 1
    assert model.coef_.shape == (1,)
    assert preds.shape == (120,)
    assert np.isclose(model.coef_[0], 4.0, atol=0.5)
    assert np.isclose(model.intercept_, -2.5, atol=0.5)


def test_manual_sgd_validation_and_sklearn_compliance():
    X, y = load_diabetes(return_X_y=True)

    with pytest.raises(NotFittedError):
        ManualSGDRegressor().predict(X)

    with pytest.raises(ValueError):
        ManualSGDRegressor().fit(X, y[:-1])

    cloned = clone(ManualSGDRegressor(learning_rate=0.01, epochs=30, random_state=42))
    scores = cross_val_score(cloned, X, y, cv=3, scoring="r2")

    assert np.all(np.isfinite(scores))
    assert scores.mean() > 0.35


# -------------------------------------------------------------------
# 2. SCHEDULED SGD REGRESSOR TESTS
# -------------------------------------------------------------------
def test_scheduled_sgd_decay_formula_and_invalid_schedule():
    sched = ScheduledSGDRegressor(schedule="decay", t0=5.0, t1=50.0)
    assert np.isclose(sched._get_lr(0), 0.1)
    assert np.isclose(sched._get_lr(50), 0.05)
    assert sched._get_lr(1000) < sched._get_lr(100) < sched._get_lr(0)

    const = ScheduledSGDRegressor(schedule="constant", eta0=0.01)
    assert const._get_lr(0) == const._get_lr(500) == 0.01

    with pytest.raises(ValueError):
        ScheduledSGDRegressor(schedule="invalid")._get_lr(0)


def test_scheduled_sgd_reduces_tail_jitter_and_clones():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    with pytest.raises(NotFittedError):
        ScheduledSGDRegressor().predict(X_test)

    with pytest.raises(ValueError):
        ScheduledSGDRegressor().fit(X_train, y_train[:-1])

    sgd_const = ScheduledSGDRegressor(
        schedule="constant", eta0=0.01, epochs=50, random_state=42
    ).fit(X_train, y_train)
    sgd_decay = ScheduledSGDRegressor(
        schedule="decay", t0=50.0, t1=500.0, epochs=50, random_state=42
    ).fit(X_train, y_train)

    assert np.std(sgd_decay.tail_intercept_steps_) < np.std(sgd_const.tail_intercept_steps_)
    assert r2_score(y_test, sgd_decay.predict(X_test)) > 0.35
    assert clone(sgd_decay).get_params() == sgd_decay.get_params()