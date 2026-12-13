"""Regression-specific adapters around the group's shared preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.custom_transformers import ImputadorTemporalAvancado


class RegressionInputCleaner(BaseEstimator, TransformerMixin):
    """Apply regression-only validity checks before shared feature imputation.

    ``prior_total_spend`` is used only to validate ``spend_365d``. It is not
    passed to the regressor, matching Marin's selected feature set.
    """

    def __init__(self, monetary_tolerance: float = 0.01):
        self.monetary_tolerance = monetary_tolerance

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RegressionInputCleaner requires a pandas DataFrame.")
        required = {"days_since_previous_purchase", "spend_365d", "spend_180d", "prior_total_spend"}
        missing = sorted(required - set(X.columns))
        if missing:
            raise KeyError(f"Regression cleaning columns are missing: {missing}")
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RegressionInputCleaner requires a pandas DataFrame.")

        cleaned = X.copy()
        recency = pd.to_numeric(cleaned["days_since_previous_purchase"], errors="coerce")
        cleaned["days_since_previous_purchase"] = recency.mask(recency.lt(0))

        annual = pd.to_numeric(cleaned["spend_365d"], errors="coerce")
        half_year = pd.to_numeric(cleaned["spend_180d"], errors="coerce")
        lifetime = pd.to_numeric(cleaned["prior_total_spend"], errors="coerce")

        invalid_annual = (
            annual.eq(1_000_000_000)
            | annual.lt(0)
            | annual.lt(half_year - self.monetary_tolerance)
            | annual.gt(lifetime + self.monetary_tolerance)
        )
        cleaned["spend_365d"] = annual.mask(invalid_annual)

        if "prior_mean_purchase_value" in cleaned.columns:
            mean_value = pd.to_numeric(cleaned["prior_mean_purchase_value"], errors="coerce")
            cleaned["prior_mean_purchase_value"] = mean_value.mask(mean_value.eq(1_000_000_000))

        # Keep prior_total_spend available for the temporal annual-spend rule
        # and for the original feature-set comparison. The selected shared model
        # does not pass it to the final estimator.
        return cleaned


class AnnualSpendMissingIndicator(BaseEstimator, TransformerMixin):
    """Record annual-spend missingness before the shared imputer fills it."""

    def __init__(self, source_column="spend_365d", output_column="annual_spend_was_missing"):
        self.source_column = source_column
        self.output_column = output_column

    def fit(self, X, y=None):
        if self.source_column not in X.columns:
            raise KeyError(f"Missing indicator source '{self.source_column}'.")
        return self

    def transform(self, X):
        output = X.copy()
        output[self.output_column] = output[self.source_column].isna().astype(float)
        return output


class AnnualSpendCoherenceClipper(BaseEstimator, TransformerMixin):
    """Keep the imputed annual spend below the available prior lifetime spend."""

    def __init__(self, annual_column="spend_365d", lifetime_column="prior_total_spend"):
        self.annual_column = annual_column
        self.lifetime_column = lifetime_column

    def fit(self, X, y=None):
        missing = [
            column for column in (self.annual_column, self.lifetime_column)
            if column not in X.columns
        ]
        if missing:
            raise KeyError(f"Annual-spend coherence columns are missing: {missing}")
        return self

    def transform(self, X):
        output = X.copy()
        annual = pd.to_numeric(output[self.annual_column], errors="coerce")
        lifetime = pd.to_numeric(output[self.lifetime_column], errors="coerce")
        can_cap = annual.notna() & lifetime.notna()
        output.loc[can_cap, self.annual_column] = np.minimum(
            annual.loc[can_cap], lifetime.loc[can_cap]
        )
        return output


class SameDayTemporalImputer(ImputadorTemporalAvancado):
    """Use the group's temporal imputer but treat same-day rows as simultaneous.

    The shared implementation is retained for validation/inference transforms.
    This override only makes training ``fit_transform`` independent of row order
    when several purchases share a date and a value is imputed from past rows.
    """

    def fit_transform(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SameDayTemporalImputer requires a pandas DataFrame.")

        original_strategies = self.dicionario_estrategias
        expanding_columns = {
            name: strategy
            for name, strategy in original_strategies.items()
            if strategy in ("expanding_median", "expanding_mean")
        }

        # Let the shared transformer process every other strategy normally.
        self.dicionario_estrategias = {
            name: strategy
            for name, strategy in original_strategies.items()
            if name not in expanding_columns
        }
        try:
            output = super().fit_transform(X, y)
        finally:
            self.dicionario_estrategias = original_strategies

        # Restore the complete fitted state for subsequent validation/test transforms.
        self.fit(X, y)

        if not expanding_columns:
            return output

        if self.coluna_data not in X.columns:
            raise KeyError(f"Temporal imputation requires '{self.coluna_data}'.")

        dates = pd.to_datetime(X[self.coluna_data], errors="coerce").reset_index(drop=True)
        customers = (
            X[self.coluna_cliente].reset_index(drop=True)
            if self.coluna_cliente in X.columns
            else pd.Series([None] * len(X))
        )

        for column, strategy in expanding_columns.items():
            if column not in X.columns:
                continue

            original = pd.to_numeric(X[column], errors="coerce").reset_index(drop=True)
            result = original.copy()
            global_history = []
            customer_history = {}

            dated_values = sorted(dates.dropna().unique())
            for current_date in dated_values:
                positions = np.flatnonzero(dates.eq(current_date).to_numpy())

                # Impute every row in the date group using strictly earlier dates.
                for position in positions:
                    if pd.notna(original.iloc[position]):
                        continue

                    customer = customers.iloc[position]
                    key = self._customer_key(customer)
                    prior_customer_values = customer_history.get(key, [])
                    history = prior_customer_values or global_history

                    if history:
                        if strategy == "expanding_median":
                            estimate = float(np.median(history))
                        else:
                            estimate = float(np.mean(history))
                    else:
                        estimate = 0.0
                    result.iloc[position] = estimate

                # Only after the whole date has been imputed are its observed values added.
                for position in positions:
                    observed = original.iloc[position]
                    if pd.isna(observed):
                        continue
                    numeric_value = float(observed)
                    global_history.append(numeric_value)
                    customer = customers.iloc[position]
                    key = self._customer_key(customer)
                    customer_history.setdefault(key, []).append(numeric_value)

            # Dated rows are the only rows admitted to chronological regression CV.
            # Keep a deterministic fallback for any undated row passed during final fitting.
            missing_dates = dates.isna()
            if missing_dates.any():
                fallback = self.medianas_finais_treino_.get(column, 0.0)
                result.loc[missing_dates] = result.loc[missing_dates].fillna(fallback)

            output[column] = result.to_numpy()

        return self._apply_new_customer_conditional_imputation(X, output)


def build_regression_preprocessor(preprocessing_config: dict, feature_set: str):
    """Build the regression adapter around the group's shared preprocessing.

    Group components retained here are its temporal imputer, new-customer
    conditional rules, percentile capper and robust scaling. Classification-only
    target encoders and customer repurchase-rate features are intentionally not
    transferred to a continuous spend target.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, RobustScaler

    from src.custom_transformers import PercentileCapper

    feature_sets = preprocessing_config["feature_sets"]
    if feature_set not in feature_sets:
        raise ValueError(f"Unknown regression feature set: {feature_set}")

    feature_spec = feature_sets[feature_set]
    numeric_features = list(feature_spec["numeric"])
    categorical_features = list(feature_spec.get("categorical", []))
    indicators = list(feature_spec.get("indicators", []))

    cap_config = preprocessing_config.get("percentile_cap", {})
    cap_columns = list(cap_config.get("columns", []))
    imputation = dict(preprocessing_config.get("imputation_strategies", {}))
    conditional = preprocessing_config.get("conditional_imputation", {})

    transforms = [
        ("regression_input_cleaner", RegressionInputCleaner()),
        ("annual_missing_indicator", AnnualSpendMissingIndicator()),
    ]
    if cap_columns:
        transforms.append((
            "percentile_cap",
            PercentileCapper(
                columns=cap_columns,
                quantile=float(cap_config.get("quantile", 0.99)),
            ),
        ))

    transforms.append((
        "temporal_imputation",
        SameDayTemporalImputer(
            dicionario_estrategias=imputation,
            coluna_cliente=preprocessing_config.get("customer_column", "customer_id"),
            coluna_data=preprocessing_config.get("date_column", "purchase_date"),
            new_customer_flag_column=conditional.get("new_customer_flag_column"),
            zero_columns_when_new_customer=conditional.get("zero_when_new_customer", []),
            values_when_new_customer=conditional.get("values_when_new_customer", {}),
        ),
    ))
    transforms.append(("annual_spend_coherence", AnnualSpendCoherenceClipper()))

    columns = [
        ("numeric", RobustScaler(), numeric_features),
        ("indicators", "passthrough", indicators),
    ]
    if categorical_features:
        columns.append((
            "categorical_onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ))
    transforms.append((
        "columns",
        ColumnTransformer(columns, remainder="drop", verbose_feature_names_out=False),
    ))
    return Pipeline(transforms)
