"""Check interval diagnostics against small, hand-computable examples."""

import numpy as np
import pandas as pd
import pytest

from gingado.intervals import interval_report


@pytest.fixture
def cases():
    return pd.DataFrame(
        {
            "actual": [0, 2, -1, 4],
            "lower": [0] * 4,
            "upper": [2] * 4,
            "group": ["A", "A", "A", "B"],
            "period": [1, 1, 2, 2],
        },
        index=[2, 2, 1, 1],
    )


def test_score_penalises_tail_distance_and_width(cases):
    row = interval_report(cases, nominal=0.8).iloc[0]
    assert (row.n, row.covered, row.below, row.above) == (4, 2, 1, 1)
    assert row.coverage == 0.5
    assert row.coverage_gap == pytest.approx(-0.3)
    assert row.mean_width == 2
    # Width two, plus ten per unit missed. Scores are 2, 2, 12 and 22.
    assert row.mean_interval_score == pytest.approx(9.5)
    wide = interval_report(cases.assign(lower=-10, upper=10), nominal=0.8)
    assert wide.iloc[0].coverage == 1
    assert wide.iloc[0].mean_interval_score == 20


def test_unbalanced_and_intersectional_groups_keep_their_denominators(cases):
    cases["group"] = pd.Categorical(cases.group, categories=["A", "B", "absent"])
    by_group = interval_report(cases, nominal=0.8, by="group")
    assert by_group.n.to_dict() == {"A": 3, "B": 1}
    assert by_group.loc["A", "coverage"] == pytest.approx(2 / 3)
    assert by_group.loc["B", "coverage"] == 0
    slices = interval_report(cases, nominal=0.8, by=["group", "period"])
    assert slices.n.sum() == 4
    assert slices.loc[("A", 2), "below"] == 1
    assert slices.loc[("B", 2), "above"] == 1
    assert len(slices) == 3


@pytest.mark.parametrize("level", [0, 1, np.nan, np.inf, "0.9"])
def test_invalid_nominal(cases, level):
    with pytest.raises(ValueError, match="nominal"):
        interval_report(cases, nominal=level)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("actual", np.nan, "finite"),
        ("lower", -np.inf, "finite"),
        ("upper", -1, "lower bound"),
        ("group", None, "group labels"),
        ("actual", True, "numeric"),
    ],
)
def test_bad_rows_are_not_silently_dropped(cases, field, value, message):
    with pytest.raises(ValueError, match=message):
        interval_report(cases.assign(**{field: value}), nominal=0.8, by="group")


def test_missing_schema_and_empty_inputs(cases):
    with pytest.raises(ValueError, match="Missing columns"):
        interval_report(cases, nominal=0.9, by="country")
    with pytest.raises(ValueError, match="at least one"):
        interval_report(cases.iloc[:0], nominal=0.9)
    with pytest.raises(ValueError, match="unique"):
        interval_report(cases, nominal=0.9, by=["group", "group"])


def test_score_matches_two_quantile_losses_on_asymmetric_bounds():
    from sklearn.metrics import mean_pinball_loss

    values = pd.DataFrame(
        {"lower": [-1, 0, 1, 2], "upper": [2, 1, 1, 7], "actual": [-3, 0, 2, 5]}
    )
    report = interval_report(values, nominal=0.9)
    lower_loss = mean_pinball_loss(values.actual, values.lower, alpha=0.05)
    upper_loss = mean_pinball_loss(values.actual, values.upper, alpha=0.95)
    assert report.mean_interval_score.item() == pytest.approx(
        (lower_loss + upper_loss) / 0.05
    )


def test_extreme_values_cannot_produce_an_infinite_width(cases):
    with pytest.raises(ValueError, match="finite"):
        interval_report(cases.assign(lower=-1e308, upper=1e308), nominal=0.8)
