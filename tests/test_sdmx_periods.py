"""Request and join the calendar periods represented by the current input."""

import pandas as pd
import pytest

from gingado import augmentation


@pytest.mark.parametrize(
    "start, step, code, first, last, remote_date",
    [
        ("2021-01-04", "B", "D", "2021-01-04", "2021-01-06", "2021-01-04"),
        ("2021-01-03", "W-SUN", "W", "2020-W53", "2021-W02", "2020-12-28"),
        ("2021-01-01", "MS", "M", "2021-01", "2021-03", "2021-01-01"),
        ("2020-01-31", "ME", "M", "2020-01", "2020-03", "2020-01-01"),
        ("2020-12-31", "QE", "Q", "2020-Q4", "2021-Q2", "2020-10-01"),
        ("2021-01-01", "YS", "A", "2021", "2023", "2021-01-01"),
    ],
)
def test_sdmx_periods(monkeypatch, start, step, code, first, last, remote_date):
    dates = pd.date_range(start, periods=3, freq=step)
    X = pd.DataFrame({"amount": [1, 2, 3]}, index=dates)

    def fetch(*, sources, keys, params, verbose):
        assert keys == {"FREQ": code}
        assert params == {"startPeriod": first, "endPeriod": last}
        index = pd.DatetimeIndex([remote_date], name="TIME_PERIOD")
        return pd.DataFrame({"rate": [5.0]}, index=index)

    monkeypatch.setattr(augmentation, "load_SDMX_data", fetch)
    result = augmentation.AugmentSDMX(propagate_last_known_value=False).fit_transform(X)
    pd.testing.assert_index_equal(result.index, dates)
    assert result["rate"].tolist() == [5, 0, 0]


def test_irregular_trading_days_and_later_query(monkeypatch):
    train = pd.DataFrame(
        {"x": [1, 2, 3]},
        index=pd.to_datetime(["2020-02-06", "2020-02-07", "2020-02-11"]),
    )
    test = pd.DataFrame({"x": [4]}, index=pd.to_datetime(["2021-05-07"]))

    calls = []

    def fetch(**query):
        assert query["keys"] == {"FREQ": "D"}
        calls.append(query["params"])
        index = train.index if len(calls) == 1 else test.index
        return pd.DataFrame({"observed": 5}, index=index)

    monkeypatch.setattr(augmentation, "load_SDMX_data", fetch)
    result = augmentation.AugmentSDMX().fit(train).transform(test)
    pd.testing.assert_frame_equal(result, test.assign(observed=5))
    assert calls == [
        {"startPeriod": "2020-02-06", "endPeriod": "2020-02-11"},
        {"startPeriod": "2021-05-07", "endPeriod": "2021-05-07"},
    ]


def test_ambiguous_frequency_is_not_silently_treated_as_daily():
    X = pd.DataFrame(
        {"x": [1, 2, 3]},
        index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-04-01"]),
    )
    with pytest.raises(ValueError, match="frequency"):
        augmentation.AugmentSDMX().fit(X)


def test_conflicting_rows_in_a_period_are_rejected(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=3, freq="MS")
    remote = pd.DataFrame(
        {"rate": [2, 3]}, index=pd.to_datetime(["2024-01-01", "2024-01-31"])
    )
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: remote)
    with pytest.raises(ValueError, match="Multiple SDMX rows"):
        augmentation.AugmentSDMX().fit_transform(
            pd.DataFrame({"x": [1, 2, 3]}, index=dates)
        )


def test_later_window_uses_training_features_and_order(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=3, name="TIME_PERIOD")
    X = pd.DataFrame({"x": [1, 2, 3]}, index=dates)
    training = pd.DataFrame(
        {"a": [1, 2, 3], "flat": [1, 1, 1], "b": [3, 1, 4]}, index=dates
    )
    later = training[["b", "a"]].assign(new=99, a=2)
    responses = iter([training, later, later.drop(columns="a"), None])
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: next(responses))
    transform = augmentation.AugmentSDMX(variance_threshold=0.1)
    train = transform.fit_transform(X)
    assert list(train.columns) == ["x", "a", "b"]
    result = transform.transform(X)
    assert list(result.columns) == list(train.columns)
    assert result.a.tolist() == [2, 2, 2]
    for _ in range(2):
        with pytest.raises(ValueError, match="Missing SDMX"):
            transform.transform(X)


def test_separate_fit_selects_on_training_data_only(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=3, name="TIME_PERIOD")
    X = pd.DataFrame({"x": [1, 2, 3]}, index=dates)
    later = X.set_axis(pd.date_range("2024-01-06", periods=3, name="TIME_PERIOD"))
    training = pd.DataFrame({"a": [1, 2, 3], "b": [1, 1, 1]}, index=dates)
    future = pd.DataFrame({"a": [5, 5, 5], "b": [4, 5, 6]}, index=later.index)
    calls = []

    def fetch(**query):
        start = query["params"]["startPeriod"]
        calls.append(start)
        return training if start == "2024-01-01" else future

    monkeypatch.setattr(augmentation, "load_SDMX_data", fetch)
    transform = augmentation.AugmentSDMX(variance_threshold=0.1)
    result = transform.fit(X).transform(later)
    assert list(result.columns) == ["x", "a"]
    assert result.a.tolist() == [5, 5, 5]
    assert calls == ["2024-01-01", "2024-01-06"]
    calls.clear()
    assert list(transform.fit_transform(X).columns) == ["x", "a"]
    assert calls == ["2024-01-01"]


def test_default_fit_also_freezes_remote_schema(monkeypatch):
    X = pd.DataFrame({"x": [1, 2, 3]}, index=pd.date_range("2020", periods=3))
    rows = iter([X.rename(columns={"x": "old"}), X.assign(old=4, new=5)])
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: next(rows))
    result = augmentation.AugmentSDMX().fit(X).transform(X)
    assert result.columns.tolist() == ["x", "old"]
    assert result.old.tolist() == [4, 4, 4]


def test_missing_training_response_is_visible(monkeypatch):
    X = pd.DataFrame({"x": [1, 2, 3]}, index=pd.date_range("2020", periods=3))
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: None)
    with pytest.raises(ValueError, match="Missing SDMX"):
        augmentation.AugmentSDMX(variance_threshold=0.1).fit(X)


@pytest.mark.parametrize("propagate, expected", [(True, 20.0), (False, -1.0)])
def test_rate_update_between_trading_dates(monkeypatch, propagate, expected):
    dates = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-09"])
    x = pd.DataFrame({"x": [1, 2, 3]}, index=dates)
    remote = pd.DataFrame(
        {"rate": [10.0, 20.0, None]},
        index=pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"]),
    )
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: remote.iloc[::-1])
    transformer = augmentation.AugmentSDMX(
        propagate_last_known_value=propagate, fillna=-1
    )
    result = transformer.fit_transform(x)
    assert result["rate"].tolist() == [-1.0, 10.0, expected]


def test_variance_is_measured_only_on_aligned_training_rows(monkeypatch):
    dates = pd.date_range("2024-02-01", periods=3)
    x = pd.DataFrame({"x": [1, 2, 3]}, index=dates)
    rates = pd.DataFrame(
        {"constant": [4, 4, 4, 99], "varying": [5, 6, 7, 8]},
        index=pd.date_range("2024-02-01", periods=4),
    )
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: rates)
    result = augmentation.AugmentSDMX(variance_threshold=0).fit_transform(x)
    assert result.columns.tolist() == ["x", "varying"]


def test_transform_rejects_daily_rows_in_a_fitted_monthly_period(monkeypatch):
    months = pd.date_range("2024-01-01", periods=3, freq="MS")
    x = pd.DataFrame({"x": [1, 2, 3]}, index=months)
    rates = pd.DataFrame({"rate": [10, 20, 30]}, index=months)
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: rates)
    model = augmentation.AugmentSDMX().fit(x)
    with pytest.raises(ValueError, match="period"):
        model.transform(x.set_axis(pd.date_range("2024-01-01", periods=3)))


def test_training_flag_cannot_select_new_features_on_later_dates(monkeypatch):
    x = pd.Series([1, 2, 3], name="x", index=pd.date_range("2024-01-01", periods=3))
    extra = x.to_frame("rate")
    monkeypatch.setattr(augmentation, "load_SDMX_data", lambda **kw: extra)
    model = augmentation.AugmentSDMX().fit(x)
    pd.testing.assert_frame_equal(
        model.transform(x, training=True), pd.concat([x, extra], axis=1)
    )
    with pytest.raises(ValueError, match="Training dates"):
        model.transform(x.shift(freq="D"), training=True)


def test_missing_month_is_not_guessed_to_be_daily():
    dates = pd.date_range("2023-01-31", periods=12, freq=pd.offsets.MonthEnd())
    frame = pd.DataFrame({"x": range(11)}, index=dates.delete(4))
    with pytest.raises(ValueError, match="frequency"):
        augmentation.AugmentSDMX(sources={}).fit(frame)
