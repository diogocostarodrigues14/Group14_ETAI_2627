"""Expanding yearly cross-validation splits based on real calendar dates."""

import numpy as np
import pandas as pd


class YearlyExpandingWindowSplit:
    """Validate one calendar year at a time after an initial training period.

    The training set expands with each fold. Rows in the ``gap_days`` immediately
    before a validation year are excluded from training.
    """

    def __init__(
        self,
        date_column: str = "purchase_date",
        initial_train_years: int = 2,
        gap_days: int = 90,
    ):
        if initial_train_years < 1:
            raise ValueError("initial_train_years must be at least 1.")
        if gap_days < 0:
            raise ValueError("gap_days must be non-negative.")
        self.date_column = date_column
        self.initial_train_years = initial_train_years
        self.gap_days = gap_days

    def split(self, X, y=None, groups=None):
        dates = self._get_dates(X)
        validation_years = self._validation_years(dates)

        for year in validation_years:
            validation_start = pd.Timestamp(year=year, month=1, day=1)
            validation_end = pd.Timestamp(year=year + 1, month=1, day=1)
            training_cutoff = validation_start - pd.Timedelta(days=self.gap_days)

            train_indices = np.flatnonzero((dates < training_cutoff).to_numpy())
            validation_indices = np.flatnonzero(
                ((dates >= validation_start) & (dates < validation_end)).to_numpy()
            )
            if train_indices.size == 0 or validation_indices.size == 0:
                continue
            yield train_indices, validation_indices

        if not validation_years:
            raise ValueError(
                f"Not enough dated rows for an initial training period of "
                f"{self.initial_train_years} calendar years followed by validation."
            )

    def get_n_splits(self, X=None, y=None, groups=None):
        if X is None:
            raise ValueError("X is required to count calendar-year splits.")
        return len(self._validation_years(self._get_dates(X)))

    def validation_years(self, X):
        """Return the calendar years represented by this splitter's validation folds."""
        return self._validation_years(self._get_dates(X))

    def _validation_years(self, dates):
        first_year = int(dates.dt.year.min())
        last_year = int(dates.dt.year.max())
        return [
            year
            for year in range(first_year + self.initial_train_years, last_year + 1)
            if dates.dt.year.eq(year).any()
            and (dates < pd.Timestamp(year=year, month=1, day=1)
                 - pd.Timedelta(days=self.gap_days)).any()
        ]

    def _get_dates(self, X):
        if not hasattr(X, "columns") or self.date_column not in X.columns:
            raise ValueError(
                f"X must be a DataFrame containing date column "
                f"'{self.date_column}'."
            )
        dates = pd.to_datetime(X[self.date_column], errors="coerce")
        if dates.isna().any():
            raise ValueError(
                f"Column '{self.date_column}' has {int(dates.isna().sum())} "
                "missing or invalid dates; remove or resolve them before CV."
            )
        return dates.reset_index(drop=True)
