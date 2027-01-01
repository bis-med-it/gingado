"""Fitting one synthetic control must never refit another."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge

from gingado.estimators import MachineControl


def panel(n):
    x = pd.DataFrame(np.random.default_rng(4).normal(size=(24, n)))
    return x, (x[0] - x[1]).rename("target")


def test_independent_fits_even_with_the_same_components():
    estimator = Ridge(random_state=15)
    projection = PCA(n_components=2, random_state=18)
    settings = {
        "cluster_alg": None,
        "estimator": estimator,
        "manifold": projection,
        "with_placebo": False,
    }
    first = MachineControl(**settings, random_state=7)
    second = MachineControl(**settings, random_state=8)
    x, y = panel(4)
    first.fit(x, y)
    before = first.predict(x, y).copy()
    second.fit(*panel(6))

    pd.testing.assert_frame_equal(first.predict(x, y), before)
    assert not hasattr(estimator, "coef_")
    assert not hasattr(projection, "components_")
    assert estimator.random_state == 15
    assert projection.random_state == 18
    assert first.estimator_.random_state == 7
    assert first.manifold_ is not second.manifold_
    assert first.pipeline.named_steps["estimator"] is first.estimator_
    with pytest.raises(NotFittedError):
        clone(first).predict(x, y)


def test_default_benchmark_has_private_fitted_state(monkeypatch):
    # Exercise the default estimator while keeping the grid small for CI.
    control = MachineControl(cluster_alg=None, manifold=PCA(2), with_placebo=False)
    other = MachineControl(cluster_alg=None, manifold=PCA(2), with_placebo=False)
    monkeypatch.setattr(control.estimator, "param_grid", {"n_estimators": [50]})
    monkeypatch.setattr(control.estimator, "cv", 2)
    x, y = panel(4)
    control.fit(x, y)
    before = control.predict(x, y)
    other.fit(*panel(6))
    pd.testing.assert_frame_equal(control.predict(x, y), before)
    assert control.estimator_ is not other.estimator_


def test_placebo_models_do_not_reuse_the_fitted_estimator():
    x, y = panel(4)
    x.columns = x.columns.astype(str)
    control = MachineControl(
        cluster_alg=None, estimator=Ridge(random_state=19), manifold=PCA(2)
    ).fit(x, y)
    control.predict(x, y)
    assert control.estimator_.random_state == 19
    assert len(control.placebo_models_) == 4
    assert all(m is not control.estimator_ for m in control.placebo_models_.values())
    assert control.placebo_predict_.shape == x.shape


def test_refit_clones_the_clusterer_and_updates_the_pipeline():
    from sklearn.cluster import KMeans

    cluster = KMeans(n_clusters=1, random_state=11, n_init=1)
    model = MachineControl(
        cluster_alg=cluster, estimator=Ridge(), manifold=PCA(2), with_placebo=False
    )
    assert model.pipeline.named_steps["donor_pool"] is cluster
    model.fit(*panel(4))
    previous = model.cluster_alg_
    model.fit(*panel(6))
    assert not hasattr(cluster, "labels_")
    assert model.pipeline.named_steps["donor_pool"] is model.cluster_alg_
    assert len(previous.labels_) == 5
    assert len(model.cluster_alg_.labels_) == 7
