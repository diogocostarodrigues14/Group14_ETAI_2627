"""Row-level cleaning for the 90-day spend regression."""

import pandas as pd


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
