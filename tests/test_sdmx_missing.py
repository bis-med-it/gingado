"""Missing values after an SDMX join must respect the caller's fill policy."""

import pandas as pd
import pytest

from gingado import augmentation


@pytest.mark.parametrize("fill", [0, -1, None])
def test_fill_only_after_propagation(monkeypatch, fill):
    dates = pd.date_range("2020", periods=3, name="TIME_PERIOD")
    X = pd.DataFrame({"input": [1, 2, 3]}, index=dates)
    remote = pd.DataFrame({"rate": [4.0]}, index=dates[1:2])
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: remote.copy())
    result = augmentation.AugmentSDMX(fillna=fill).fit_transform(X)
    expected = pd.Series([fill, 4.0, 4.0], index=dates, name="rate")
    pd.testing.assert_series_equal(result["rate"], expected)
    assert list(X.columns) == ["input"]


def test_fill_without_propagation(monkeypatch):
    dates = pd.date_range("2020", periods=3, name="TIME_PERIOD")
    X = pd.DataFrame({"input": [1, 2, 3]}, index=dates)
    remote = pd.DataFrame({"rate": [4.0]}, index=dates[:1])
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: remote)
    transform = augmentation.AugmentSDMX(propagate_last_known_value=False, fillna=-1)
    assert transform.fit(X).transform(X)["rate"].tolist() == [4, -1, -1]
