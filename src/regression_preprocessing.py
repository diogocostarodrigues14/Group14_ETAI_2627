"""Row-level cleaning for the 90-day spend regression."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.custom_transformers import ImputadorTemporalAvancado


BILLION_EURO_VALUE = 1_000_000_000
HISTORICAL_SPEND_COLUMNS = ("spend_365d", "prior_mean_purchase_value")
MONETARY_TOLERANCE = 0.01


def clean_spend_inputs(features: pd.DataFrame) -> pd.DataFrame:
    """Treat negative days since the previous purchase as missing."""
    recency = features["days_since_previous_purchase"]
    return features.assign(days_since_previous_purchase=recency.mask(recency.lt(0)))


def mask_billion_euro_values(features: pd.DataFrame) -> pd.DataFrame:
    """Treat the exact billion-euro entries in the historical fields as missing."""
    cleaned = features.copy()
    spend_columns = cleaned.columns.intersection(HISTORICAL_SPEND_COLUMNS)
    cleaned[spend_columns] = cleaned[spend_columns].mask(
        cleaned[spend_columns].eq(BILLION_EURO_VALUE)
    )
    return cleaned


def mask_inconsistent_annual_spend(features: pd.DataFrame) -> pd.DataFrame:
    """Mask inconsistent annual spend and drop the lifetime total used for the check."""
    annual_spend = features["spend_365d"]
    invalid = (
        annual_spend.lt(0)
        | annual_spend.lt(features["spend_180d"] - MONETARY_TOLERANCE)
        | annual_spend.gt(features["prior_total_spend"] + MONETARY_TOLERANCE)
    )
    return features.drop(columns="prior_total_spend").assign(
        spend_365d=annual_spend.mask(invalid)
    )


class AnnualSpendImputer(TransformerMixin, BaseEstimator):
    """Fill annual spend from prior customer history and keep its missingness indicator."""

    _history_columns = ["customer_id", "purchase_date", "spend_180d", "spend_365d"]

    def fit(self, X, y=None):
        cleaned = self._clean(X)
        self.imputer_ = ImputadorTemporalAvancado(
            {"spend_365d": "median_excess_over_spend_180d"}
        ).fit(cleaned[self._history_columns])
        return self

    def fit_transform(self, X, y=None):
        cleaned = self._clean(X)
        self.imputer_ = ImputadorTemporalAvancado(
            {"spend_365d": "median_excess_over_spend_180d"}
        )
        imputed = self.imputer_.fit_transform(cleaned[self._history_columns])
        return self._finish(X, cleaned, imputed)

    def transform(self, X):
        check_is_fitted(self, "imputer_")
        cleaned = self._clean(X)
        imputed = self.imputer_.transform(cleaned[self._history_columns])
        return self._finish(X, cleaned, imputed)

    @staticmethod
    def _clean(features):
        return mask_inconsistent_annual_spend(mask_billion_euro_values(features))

    @staticmethod
    def _finish(original, cleaned, imputed):
        annual = cleaned["spend_365d"]
        estimates = imputed["spend_365d"].clip(upper=original["prior_total_spend"])
        return cleaned.drop(columns=["customer_id", "purchase_date"]).assign(
            spend_365d=annual.fillna(estimates),
            annual_spend_was_missing=annual.isna().astype(float),
        )
