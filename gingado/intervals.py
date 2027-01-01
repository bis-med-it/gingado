"""Descriptive checks for already issued, central prediction intervals."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd

__all__ = ["interval_report"]


def interval_report(
    forecasts: pd.DataFrame,
    *,
    nominal: float,
    by: str | Sequence[str] = (),
) -> pd.DataFrame:
    """Measure coverage, width and tail errors, optionally by observed group.

    Each row must pair one actual with its original lower and upper bounds.
    Use the same units, horizon and nominal coverage throughout. Endpoints
    count as hits. Every row has equal weight. Missing observations and
    missing group labels are errors, so the denominator cannot silently shrink.

    Args:
        forecasts: Nonempty frame with finite numeric actual, lower and upper.
        nominal: Intended central coverage in (0, 1), e.g. 0.9.
        by: One or several grouping columns. An empty sequence pools all rows.

    Returns:
        One row per observed group, indexed by its labels. Coverage gap is
        observed minus nominal. Mean width and mean interval score use the
        unit of the outcome. Smaller scores reward narrow, accurate intervals.

    Notes:
        Descriptive differences alone do not establish unfairness. Inspect
        sample sizes, dependence, selection and the costs of each tail.
        Interval score follows Gneiting and Raftery (2007), section 6.2,
        https://doi.org/10.1198/016214506000001437.
    """
    if not isinstance(nominal, Real) or not 0 < nominal < 1:
        raise ValueError("nominal must be a number strictly between 0 and 1")
    keys = [by] if isinstance(by, str) else list(by)
    if not forecasts.columns.is_unique or len(set(keys)) != len(keys):
        raise ValueError("Column names and grouping keys must be unique")
    fields = ["actual", "lower", "upper"]
    missing = [field for field in fields + keys if field not in forecasts]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if forecasts.empty:
        raise ValueError("Supply at least one observation")
    if keys and forecasts[keys].isna().any().any():
        raise ValueError("Missing group labels would change the denominator")

    values = forecasts[fields]
    if any(dtype.kind not in "iuf" for dtype in values.dtypes):
        raise ValueError("Outcomes and bounds must be real numeric values")
    data = values.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(data).all():
        raise ValueError("Outcomes and bounds must be finite")
    actual, lower, upper = data.T
    if np.any(lower > upper):
        raise ValueError("A lower bound exceeds its upper bound")

    below = actual < lower
    above = actual > upper
    with np.errstate(over="raise", invalid="raise"):
        try:
            width = upper - lower
            penalty = np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0)
            score = width + 2 * penalty / (1 - nominal)
        except FloatingPointError as exc:
            raise ValueError("Interval widths and scores must be finite") from exc
    per_row = pd.DataFrame(
        {
            "covered": ~(below | above),
            "below": below,
            "above": above,
            "width": width,
            "score": score,
        },
        index=forecasts.index,
    )
    groups = (
        [forecasts[key] for key in keys] if keys else np.zeros(len(data), dtype=int)
    )
    result = per_row.groupby(groups, sort=False, observed=True).agg(
        n=("covered", "size"),
        covered=("covered", "sum"),
        below=("below", "sum"),
        above=("above", "sum"),
        mean_width=("width", "mean"),
        mean_interval_score=("score", "mean"),
    )
    if not np.isfinite(result[["mean_width", "mean_interval_score"]]).all().all():
        raise ValueError("Mean widths and scores must be finite")
    result["coverage"] = result["covered"] / result["n"]
    result["coverage_gap"] = result["coverage"] - nominal
    return result
