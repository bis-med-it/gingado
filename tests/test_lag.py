"""A lagged row must retain the timestamp of the observation it predicts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from gingado.utils import Lag


@pytest.mark.parametrize("rows", [5, 7])
def test_lags_follow_the_new_window_and_drop_only_its_history(rows):
    train = pd.DataFrame({"rate": range(5)}, index=pd.date_range("2020", periods=5))
    dates = pd.date_range("2021", periods=rows, name="date", tz="UTC")
    test = pd.DataFrame({"rate": np.arange(10, 10 + rows)}, index=dates)
    transform = Lag(lags=2, jump=1, keep_contemporaneous_X=True).fit(train)

    actual = transform.transform(test)
    expected = pd.DataFrame(
        {
            "rate": range(13, 10 + rows),
            "rate_lag_2": range(11, 8 + rows),
            "rate_lag_3": range(10, 7 + rows),
        },
        index=dates[3:],
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("keep", [True, False])
def test_unnamed_features_and_unindexed_inputs(keep):
    X = np.array([[2], [4], [8]])
    y = pd.Series([1, 2, 3], index=pd.date_range("2000", periods=3))
    lag = Lag(keep_contemporaneous_X=keep).fit(X, y)
    values = [[4, 2], [8, 4]] if keep else [[2], [4]]
    pd.testing.assert_frame_equal(lag.transform(X), pd.DataFrame(values))
    frame = pd.DataFrame(X, index=[10, 20, 30])
    pd.testing.assert_frame_equal(
        lag.transform(frame), pd.DataFrame(values, index=[20, 30])
    )


def test_transform_does_not_refit_on_incompatible_features():
    lag = Lag()
    with pytest.raises(NotFittedError):
        lag.transform([[1], [2]])
    lag.fit(np.ones((3, 1)))
    with pytest.raises(ValueError, match="features"):
        lag.transform(np.ones((3, 2)))
    assert lag.n_features_in_ == 1


def test_short_window_keeps_the_schema_without_borrowing_history():
    train = pd.DataFrame({"x": [1, 2, 3]})
    lag = Lag(lags=2).fit(train)
    short = pd.DataFrame({"x": [4]}, index=pd.date_range("2024", periods=1))
    result = lag.transform(short)
    assert result.empty
    assert result.columns.tolist() == ["x_lag_1", "x_lag_2"]
    pd.testing.assert_index_equal(result.index, short.index[:0])
