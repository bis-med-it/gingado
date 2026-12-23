import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from gingado.estimators import MachineControl


def _data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 20)).cumsum(axis=0), columns=[f"c{i}" for i in range(20)])
    y = pd.Series(X.iloc[:, :3].mean(axis=1) + rng.normal(scale=0.1, size=40), name="treated")
    return X, y


def _fit(estimator, scale=1):
    X, y = _data()
    mc = MachineControl(cluster_alg=None, estimator=estimator, manifold=PCA(n_components=2), with_placebo=False)
    return mc.fit(X * scale, y * scale)


def test_control_quality_test_is_the_share_of_closer_controls():
    for estimator in [LinearRegression(), DummyRegressor()]:
        mc = _fit(estimator)
        d = mc.distances_
        assert mc.control_quality_test_ == 100 * np.mean(d[:-1] < d[-1])


def test_control_quality_test_does_not_depend_on_the_scale_of_the_data():
    assert _fit(DummyRegressor(), 1).control_quality_test_ == _fit(DummyRegressor(), 100).control_quality_test_
