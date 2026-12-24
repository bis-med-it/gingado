import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from gingado.benchmark import RegressionBenchmark


def _data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(300, 2))
    y = np.sin(3 * X[:, 0]) + 0.2 * rng.normal(size=300)
    return X, y


def test_compare_uses_the_benchmark_scoring():
    X, y = _data()
    bm = RegressionBenchmark(cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_absolute_error",
                             ensemble_method=None, param_grid={"n_estimators": [100]}, random_state=0).fit(X, y)
    bm.compare(X, y, candidates=[LinearRegression().fit(X, y)])
    assert bm.model_comparison_.scoring == "neg_mean_absolute_error"
    # the random forest has the lower mean absolute error on this non-linear signal, so it stays the benchmark
    assert not isinstance(bm.model_comparison_.best_params_["candidate_estimator"], LinearRegression)


def test_score_takes_y():
    X, y = _data()
    bm = RegressionBenchmark(param_grid={"n_estimators": [10]}, random_state=0).fit(X, y)
    assert np.isfinite(bm.score(X, y))
