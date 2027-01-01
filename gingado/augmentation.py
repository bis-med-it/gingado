
from __future__ import annotations # allows multiple typing of arguments in Python versions prior to 3.10

import numpy as np
import pandas as pd

from .utils import load_SDMX_data
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

__all__ = ['AugmentSDMX']

class AugmentSDMX(BaseEstimator, TransformerMixin):
    """A transformer that augments a dataset using SDMX data.
    
    Attributes:
        sources (dict): A dictionary with sources as keys and dataflows as values.
        variance_threshold (float | None): Keep series whose population variance exceeds this threshold on the aligned training rows, before filling remaining gaps.
        propagate_last_known_value (bool): Whether to propagate the last known non-NA value to following dates.
        fillna (float | int | None): Fill remaining gaps after propagation. Set to None to keep them.
        verbose (bool): Whether to inform the user about the process progress.
    """
    
    @staticmethod
    def _frequency(index):
        """Map calendar cadence to SDMX without confusing resolution with frequency."""
        step = index.freq or index.inferred_freq
        if step is not None:
            step = pd.tseries.frequencies.to_offset(step)
            offsets = pd.offsets
            for code, types in (
                ("A", (offsets.YearBegin, offsets.YearEnd)),
                ("Q", (offsets.QuarterBegin, offsets.QuarterEnd)),
                ("M", (offsets.MonthBegin, offsets.MonthEnd)),
                ("W", (offsets.Week,)),
                ("D", (offsets.Day, offsets.BusinessDay)),
            ):
                if isinstance(step, types) and abs(step.n) == 1:
                    return code
        # Financial series can skip holidays and still contain consecutive days.
        if step is None and len(index) > 1:
            gaps = np.diff(index.tz_localize(None).normalize().to_numpy(dtype='datetime64[ns]'))
            if gaps.min() == np.timedelta64(1, 'D'):
                return "D"
        raise ValueError("Cannot infer a supported daily, weekly, monthly, quarterly or annual frequency")

    def _periods(self, index):
        if index.tz is not None:
            index = index.tz_localize(None)
        return index.to_period({"A": "Y", "W": "W-SUN"}.get(self.data_freq_, self.data_freq_))

    def _get_dates(self, index):
        def label(date):
            if self.data_freq_ == "Q":
                return f"{date.year}-Q{date.quarter}"
            if self.data_freq_ == "W":
                year, week, _ = date.isocalendar()
                return f"{year}-W{week:02d}"
            return date.strftime({"D": "%Y-%m-%d", "M": "%Y-%m", "A": "%Y"}[self.data_freq_])

        return {"startPeriod": label(index.min()), "endPeriod": label(index.max())}

    def _aligned_features(self, index):
        periods = self._periods(index)
        if not periods.is_unique:
            raise ValueError("Expected at most one input row per reporting period")
        self.params_ = self._get_dates(index)
        remote = load_SDMX_data(
            sources=self.sources, keys=self.keys_, params=self.params_, verbose=self.verbose
        )
        if remote is None or remote.empty:
            if self.sources:
                raise ValueError("Missing SDMX data for the requested window")
            return pd.DataFrame(index=index)
        if "TIME_PERIOD" in remote.columns:
            remote = remote.set_index("TIME_PERIOD")
        if not remote.columns.is_unique:
            raise ValueError("Duplicate SDMX feature names")
        remote = remote.set_axis(self._periods(remote.index))
        if not remote.index.is_unique:
            raise ValueError("Multiple SDMX rows match the same requested period")

        # A rate can change on a day missing from the input calendar. Propagate
        # before selecting the requested rows, without looking beyond this window.
        remote = remote.sort_index().loc[periods[0]:periods[-1]]
        if self.propagate_last_known_value:
            remote = remote.ffill().reindex(periods, method="ffill")
        else:
            remote = remote.reindex(periods)
        return remote.set_axis(index)

    def _prepare(self, X, *, fitting):
        if isinstance(X, pd.Series):
            X = X.to_frame()
        if not isinstance(X, pd.DataFrame) or not isinstance(X.index, pd.DatetimeIndex):
            raise ValueError("Expected a Series or DataFrame with a DatetimeIndex")
        if X.index.hasnans or not X.index.is_monotonic_increasing or not X.index.is_unique:
            raise ValueError("Expected unique dates in chronological order")
        validate_data(self, X, reset=fitting)
        return X

    def _fit(self, X):
        vars(self).pop("features_stay_", None)
        if self.variance_threshold is not None and self.variance_threshold < 0:
            raise ValueError("variance_threshold must be non-negative")
        X = self._prepare(X, fitting=True)
        self.data_freq_ = self._frequency(X.index)
        self.keys_ = {"FREQ": self.data_freq_}
        self.index_ = X.index
        self.n_samples_in_ = len(X)
        remote = self._aligned_features(X.index)
        keep = remote.notna().any()
        if self.variance_threshold is not None:
            keep &= remote.var(ddof=0) > self.variance_threshold
        if len(X.columns.intersection(remote.columns[keep])):
            raise ValueError("An SDMX feature has the same name as an input column")
        self.features_removed_ = remote.columns[~keep]
        self.features_stay_ = remote.columns[keep]
        return X, remote

    def _combine(self, X, remote):
        missing = self.features_stay_.difference(remote.columns)
        if len(missing):
            raise ValueError(f"Missing SDMX features: {missing.tolist()}")
        extra = remote.loc[:, self.features_stay_]
        if self.fillna is not None:
            extra = extra.fillna(self.fillna)
        return pd.concat([X, extra], axis=1)

    def __init__(
        self,
        sources:dict={'BIS': 'WS_CBPOL'},
        variance_threshold:float|None=None,
        propagate_last_known_value:bool=True,
        fillna:float|int|None = 0,
        verbose:bool=True
        ):
        self.sources = sources
        self.variance_threshold = variance_threshold
        self.propagate_last_known_value = propagate_last_known_value
        self.fillna = fillna
        self.verbose = verbose

    def fit(
            self,
            X:pd.Series|pd.DataFrame,
            y:None=None
        ):
        """Fits the instance of AugmentSDMX to `X`, learning its time series frequency.

        Fit requests training observations to fix feature names and order.
        Use fit_transform to reuse that request when augmenting the training set.

        Args:
            X (pd.Series | pd.DataFrame): Data having an index of `datetime` type.
            y (None): `y` is kept as an argument for API consistency only.

        Returns:
            AugmentSDMX: A fitted version of the same AugmentSDMX instance.
        """
        self._fit(X)
        return self

    def transform(
            self,
            X:pd.Series|pd.DataFrame,
            y:None=None,
            training:bool=False
        ) -> pd.DataFrame:
        """Transforms input dataset `X` by adding the requested data using SDMX.

        Args:
            X (pd.Series | pd.DataFrame): Data having an index of `datetime` type.
            y (None): `y` is kept as an argument for API consistency only.
            training (bool): Require the original training dates when True. Feature selection is fixed during fit.

        Returns:
            pd.DataFrame: `X` augmented with data from SDMX with the same number of samples but more columns.
        """
        check_is_fitted(self, "features_stay_")
        X = self._prepare(X, fitting=False)
        if training and not X.index.equals(self.index_):
            raise ValueError("Training dates differ from the input used during fit")
        return self._combine(X, self._aligned_features(X.index))

    def fit_transform(
            self, 
            X:pd.Series|pd.DataFrame,
            y:None=None
            ) -> pd.DataFrame:
        """Fit to data, then transform it.

        Args:
            X (pd.Series | pd.DataFrame): Data having an index of `datetime` type.
            y (None): `y` is kept as an argument for API consistency only.

        Returns:
            pd.DataFrame: `X` augmented with data from SDMX with the same number of samples but more columns.
        """
        
        X, remote = self._fit(X)
        return self._combine(X, remote)
