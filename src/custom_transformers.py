import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PercentileCapper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None, quantile=0.99):
        self.columns = columns
        self.quantile = quantile

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PercentileCapper requires a pandas DataFrame.")
        if not 0 < self.quantile < 1:
            raise ValueError("quantile must be between 0 and 1.")

        columns = list(self.columns or [])
        missing_columns = [column for column in columns if column not in X.columns]
        if missing_columns:
            raise KeyError(f"Percentile cap columns not found: {missing_columns}")

        self.upper_bounds_ = {}
        for column in columns:
            values = pd.to_numeric(X[column], errors="coerce")
            non_numeric = X[column].notna() & values.isna()
            if non_numeric.any():
                raise TypeError(f"Percentile cap column must be numeric: {column}")
            if values.notna().sum() == 0:
                raise ValueError(
                    f"Cannot learn a percentile cap for '{column}': "
                    "the training fold has no observed values."
                )
            self.upper_bounds_[column] = float(values.quantile(self.quantile))
        return self

    def transform(self, X):
        if not hasattr(self, "upper_bounds_"):
            raise RuntimeError("PercentileCapper must be fitted before transform.")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PercentileCapper requires a pandas DataFrame.")

        missing_columns = [
            column for column in self.upper_bounds_ if column not in X.columns
        ]
        if missing_columns:
            raise KeyError(f"Percentile cap columns not found: {missing_columns}")

        X_out = X.copy()
        for column, upper_bound in self.upper_bounds_.items():
            values = pd.to_numeric(X_out[column], errors="coerce")
            non_numeric = X_out[column].notna() & values.isna()
            if non_numeric.any():
                raise TypeError(f"Percentile cap column must be numeric: {column}")
            X_out[column] = values.clip(upper=upper_bound)
        return X_out


class LogTransformer(BaseEstimator, TransformerMixin):
    """
    Aplica log1p (log(x+1)) às colunas especificadas, DEPOIS da imputação.
    - Seguro para zeros: log1p(0) = 0.
    - Ignora colunas ausentes no DataFrame.
    - Stateless: fit() não faz nada, por isso não há risco de leakage.
    """
    def __init__(self, columns: list = None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self  # stateless — nada a aprender

    def transform(self, X):
        X_out = X.copy()
        for col in self.columns:
            if col in X_out.columns:
                X_out[col] = np.log1p(X_out[col])
        return X_out

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class TemporalTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.category_means_ = None
        self.global_mean_ = None
        self.n_features_in_ = None

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("TemporalTargetEncoder requires y.")

        X_array = np.asarray(X)
        y_array = np.asarray(y, dtype=float)
        self.n_features_in_ = X_array.shape[1]
        self.category_means_ = [{} for _ in range(self.n_features_in_)]
        self.global_mean_ = float(y_array.mean())

        for column in range(self.n_features_in_):
            sums = {}
            counts = {}
            for category, target in zip(X_array[:, column], y_array):
                category_key = self._category_key(category)
                if category_key in sums:
                    sums[category_key] += float(target)
                    counts[category_key] += 1
                else:
                    sums[category_key] = float(target)
                    counts[category_key] = 1
            self.category_means_[column] = {
                category: value / counts[category]
                for category, value in sums.items()
            }
        return self

    def get_feature_names_out(self, input_features=None):
        if self.n_features_in_ is None:
            raise RuntimeError("TemporalTargetEncoder must be fitted first.")
        if input_features is None:
            input_features = [
                f"x{index}" for index in range(self.n_features_in_)
            ]
        feature_names = np.asarray(input_features, dtype=object)
        if len(feature_names) != self.n_features_in_:
            raise ValueError(
                "input_features length must match the number of fitted features."
            )
        return feature_names

    def fit_transform(self, X, y=None):
        if y is None:
            raise ValueError("TemporalTargetEncoder requires y.")

        X_array = np.asarray(X)
        y_array = np.asarray(y, dtype=float)
        self.n_features_in_ = X_array.shape[1]
        encoded = np.empty(X_array.shape, dtype=float)
        category_sums = [{} for _ in range(self.n_features_in_)]
        category_counts = [{} for _ in range(self.n_features_in_)]
        prior_target_sum = 0.0
        prior_target_count = 0

        for row in range(len(X_array)):
            global_mean = (
                prior_target_sum / prior_target_count
                if prior_target_count
                else 0.5
            )

            for column in range(self.n_features_in_):
                category = self._category_key(X_array[row, column])
                count = category_counts[column].get(category, 0)
                encoded[row, column] = (
                    category_sums[column][category] / count
                    if count
                    else global_mean
                )

                category_sums[column][category] = (
                    category_sums[column].get(category, 0.0) + y_array[row]
                )
                category_counts[column][category] = count + 1

            prior_target_sum += y_array[row]
            prior_target_count += 1

        self.global_mean_ = prior_target_sum / prior_target_count
        self.category_means_ = [
            {
                category: category_sums[column][category] / category_counts[column][category]
                for category in category_sums[column]
            }
            for column in range(self.n_features_in_)
        ]
        return encoded

    def transform(self, X):
        X_array = np.asarray(X)
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count changed after fit.")

        encoded = np.empty(X_array.shape, dtype=float)
        for row in range(len(X_array)):
            for column in range(self.n_features_in_):
                category = self._category_key(X_array[row, column])
                encoded[row, column] = self.category_means_[column].get(
                    category,
                    self.global_mean_,
                )
        return encoded

    @staticmethod
    def _category_key(category):
        if pd.isna(category):
            return "__missing__"
        return category

class ImputadorTemporalAvancado(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        dicionario_estrategias,
        coluna_cliente='customer_id',
        coluna_data='purchase_date',
        new_customer_flag_column=None,
        zero_columns_when_new_customer=None,
        values_when_new_customer=None,
        single_purchase_flag_column=None,
        values_when_single_purchase=None,
    ):
        self.dicionario_estrategias = dicionario_estrategias
        self.single_purchase_flag_column = single_purchase_flag_column
        self.values_when_single_purchase = values_when_single_purchase
        self.coluna_cliente = coluna_cliente
        self.coluna_data = coluna_data
        self.new_customer_flag_column = new_customer_flag_column
        self.zero_columns_when_new_customer = zero_columns_when_new_customer
        self.values_when_new_customer = values_when_new_customer
        self.medias_finais_treino_ = {}
        self.medias_cliente_treino_ = {}
        self.medianas_finais_treino_ = {}
        self.medianas_cliente_treino_ = {}
        self.mediana_excesso_treino_ = {}
        self.mediana_excesso_cliente_treino_ = {}
        self.valores_fallback_treino_ = {}

    def fit(self, X, y=None):
        conditional_columns = list(self.zero_columns_when_new_customer or [])
        conditional_values = dict(self.values_when_new_customer or {})
        conditional_columns.extend(conditional_values)
        if conditional_columns:
            required_columns = [
                self.new_customer_flag_column,
                *conditional_columns,
            ]
            missing_columns = [
                column for column in required_columns
                if column not in X.columns
            ]
            if missing_columns:
                raise KeyError(
                    "New-customer conditional-imputation columns not found: "
                    f"{missing_columns}"
                )

        # Memoriza apenas informações calculadas no treino.
        self.valores_fallback_treino_ = {}
        self.medias_finais_treino_ = {}
        self.medias_cliente_treino_ = {}
        self.medianas_finais_treino_ = {}
        self.medianas_cliente_treino_ = {}
        self.mediana_excesso_treino_ = {}
        self.mediana_excesso_cliente_treino_ = {}
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                fallback = X[col].median()
                self.valores_fallback_treino_[col] = (
                    float(fallback) if pd.notna(fallback) else 0.0
                )
            else:
                modes = X[col].dropna().mode()
                self.valores_fallback_treino_[col] = (
                    modes.iloc[0] if not modes.empty else "Desconhecido"
                )

        for col, estrategia in self.dicionario_estrategias.items():
            if estrategia == 'median_excess_over_spend_180d':
                required_columns = [col, "spend_180d", self.coluna_data]
                missing_columns = [
                    column for column in required_columns
                    if column not in X.columns
                ]
                if missing_columns:
                    raise KeyError(
                        "Annual-spend excess imputation requires columns: "
                        f"{missing_columns}"
                    )
                dates = self._parse_dates(X)
                annual_spend = pd.to_numeric(X[col], errors="coerce")
                half_year_spend = pd.to_numeric(
                    X["spend_180d"],
                    errors="coerce",
                )
                observed = (
                    annual_spend.notna()
                    & half_year_spend.notna()
                    & dates.notna()
                )
                excess = (annual_spend - half_year_spend).where(observed)
                excess = excess.clip(lower=0)
                median_excess = excess.median()
                self.mediana_excesso_treino_[col] = (
                    float(median_excess) if pd.notna(median_excess) else 0.0
                )
                customer_excesses = {}
                if self.coluna_cliente in X.columns:
                    for customer, value in zip(
                        X.loc[observed, self.coluna_cliente],
                        excess.loc[observed],
                    ):
                        if pd.isna(customer):
                            continue
                        key = self._customer_key(customer)
                        customer_excesses.setdefault(key, []).append(float(value))
                self.mediana_excesso_cliente_treino_[col] = {
                    customer: float(np.median(values))
                    for customer, values in customer_excesses.items()
                }
            elif estrategia == 'expanding_mean':
                self.medias_finais_treino_[col] = X[col].mean()
                if self.coluna_cliente in X.columns:
                    self.medias_cliente_treino_[col] = (
                        X.groupby(self.coluna_cliente)[col].mean()
                    )
            elif estrategia == 'expanding_median':
                self.medianas_finais_treino_[col] = X[col].median()
                if self.coluna_cliente in X.columns:
                    self.medianas_cliente_treino_[col] = (
                        X.groupby(self.coluna_cliente)[col].median()
                    )
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        X_out = X.copy()

        for col, estrategia in self.dicionario_estrategias.items():
            # --- FIX 1: ignorar colunas que não existem no DataFrame ---
            if col not in X_out.columns:
                continue

            if estrategia == 'median_excess_over_spend_180d':
                self._impute_annual_spend_expanding(
                    X,
                    X_out,
                    col,
                )
            elif estrategia == 'expanding_mean':
                global_sum = 0.0
                global_count = 0
                customer_sums = {}
                customer_counts = {}

                for row_idx in X_out.index:
                    value = X_out.at[row_idx, col]

                    if pd.isna(value):
                        # --- FIX 3: usar X_out (consistente) para o customer_key ---
                        customer = X_out.at[row_idx, self.coluna_cliente] if self.coluna_cliente in X_out.columns else None
                        customer_key = self._customer_key(customer)
                        customer_count = customer_counts.get(customer_key, 0)

                        if customer_count:
                            X_out.at[row_idx, col] = (
                                customer_sums[customer_key] / customer_count
                            )
                        elif global_count:
                            X_out.at[row_idx, col] = global_sum / global_count
                        else:
                            X_out.at[row_idx, col] = 0.0

                    # Acumula apenas o valor ORIGINAL (antes de imputar)
                    observed = X.at[row_idx, col]
                    if pd.isna(observed):
                        continue

                    numeric_value = float(observed)
                    global_sum += numeric_value
                    global_count += 1

                    if self.coluna_cliente in X_out.columns:
                        # --- FIX 3: usar X_out para consistência de índice ---
                        customer_key = self._customer_key(X_out.at[row_idx, self.coluna_cliente])
                        customer_sums[customer_key] = (
                            customer_sums.get(customer_key, 0.0) + numeric_value
                        )
                        customer_counts[customer_key] = customer_counts.get(customer_key, 0) + 1

            elif estrategia == 'expanding_median':
                values = pd.to_numeric(X[col], errors='coerce').reset_index(drop=True)
                global_prior_median = values.expanding().median().shift(1)
                if self.coluna_cliente in X.columns:
                    customers = X[self.coluna_cliente].reset_index(drop=True)
                    customer_prior_median = values.groupby(
                        customers, sort=False
                    ).transform(lambda group: group.expanding().median().shift(1))
                else:
                    customer_prior_median = pd.Series(np.nan, index=values.index)

                values = values.fillna(customer_prior_median)
                values = values.fillna(global_prior_median).fillna(0.0)
                X_out[col] = values.to_numpy()

            elif estrategia == 'zero':
                X_out[col] = X_out[col].fillna(0)
            elif estrategia in ('median', 'mode'):
                X_out[col] = X_out[col].fillna(
                    self.valores_fallback_treino_[col]
                )
            elif isinstance(estrategia, (int, float, str)):
                X_out[col] = X_out[col].fillna(estrategia)

        # --- FIX 2: fallback global só para colunas NÃO cobertas pelo dicionário ---
        for col, fallback in self.valores_fallback_treino_.items():
            if col not in self.dicionario_estrategias:
                X_out[col] = X_out[col].fillna(fallback)

        return self._apply_conditional_imputation(X, X_out)

    def transform(self, X):
        X_out = X.copy()
        
        for col, estrategia in self.dicionario_estrategias.items():
            # --- FIX 1: ignorar colunas que não existem no DataFrame ---
            if col not in X_out.columns:
                continue

            # Usa apenas informação aprendida no fit, nunca dados da validação/teste.
            if estrategia == 'median_excess_over_spend_180d':
                dates = self._parse_dates(X)
                half_year_spend = pd.to_numeric(
                    X_out["spend_180d"],
                    errors="coerce",
                )
                half_year_fallback = self.valores_fallback_treino_.get(
                    "spend_180d",
                    0.0,
                )
                half_year_spend = half_year_spend.fillna(half_year_fallback)
                undated = dates.isna()
                half_year_spend = half_year_spend.mask(
                    undated & pd.to_numeric(X["spend_180d"], errors="coerce").isna(),
                    0.0,
                )
                excess_medians = self.mediana_excesso_cliente_treino_[col]
                global_excess_median = self.mediana_excesso_treino_[col]
                if self.coluna_cliente in X.columns:
                    customer_excess_medians = X[self.coluna_cliente].map(
                        lambda customer: (
                            excess_medians.get(
                                self._customer_key(customer),
                                np.nan,
                            )
                            if pd.notna(customer)
                            else np.nan
                        )
                    )
                    excess_to_add = customer_excess_medians.fillna(
                        global_excess_median
                    )
                else:
                    excess_to_add = global_excess_median
                estimate = half_year_spend + excess_to_add
                estimate = estimate.mask(undated, half_year_spend)
                X_out["spend_180d"] = half_year_spend
                X_out[col] = pd.to_numeric(X_out[col], errors="coerce").fillna(
                    estimate
                )
            elif estrategia == 'expanding_mean':
                if self.coluna_cliente in X_out.columns:
                    medias_cliente = X_out[self.coluna_cliente].map(
                        self.medias_cliente_treino_.get(col, {})
                    )
                    X_out[col] = X_out[col].fillna(medias_cliente)
                X_out[col] = X_out[col].fillna(self.medias_finais_treino_[col])
            elif estrategia == 'expanding_median':
                if self.coluna_cliente in X_out.columns:
                    medianas_cliente = X_out[self.coluna_cliente].map(
                        self.medianas_cliente_treino_.get(col, {})
                    )
                    X_out[col] = X_out[col].fillna(medianas_cliente)
                X_out[col] = X_out[col].fillna(self.medianas_finais_treino_[col])
                
            elif estrategia == 'zero':
                X_out[col] = X_out[col].fillna(0)
            elif estrategia in ('median', 'mode'):
                X_out[col] = X_out[col].fillna(
                    self.valores_fallback_treino_[col]
                )
            elif isinstance(estrategia, (int, float, str)):
                X_out[col] = X_out[col].fillna(estrategia)

        # --- FIX 2: fallback global só para colunas NÃO cobertas pelo dicionário ---
        for col, fallback in self.valores_fallback_treino_.items():
            if col not in self.dicionario_estrategias:
                X_out[col] = X_out[col].fillna(fallback)

        return self._apply_conditional_imputation(X, X_out)

    def _impute_annual_spend_expanding(self, X, X_out, annual_column):
        dates = self._parse_dates(X).reset_index(drop=True)
        annual_spend = pd.to_numeric(
            X[annual_column],
            errors="coerce",
        ).reset_index(drop=True)
        half_year_spend = pd.to_numeric(
            X["spend_180d"],
            errors="coerce",
        ).reset_index(drop=True)
        observed_excess = (
            annual_spend - half_year_spend
        ).where(annual_spend.notna() & half_year_spend.notna()).clip(lower=0)

        imputed_annual = annual_spend.copy()
        imputed_half_year = half_year_spend.copy()
        prior_excesses = []
        prior_half_year_spends = []
        prior_customer_excesses = {}

        dated_positions = dates[dates.notna()]
        for current_date in dated_positions.sort_values(
            kind="stable"
        ).drop_duplicates():
            positions = np.flatnonzero(dates.eq(current_date).to_numpy())
            excess_fallback = (
                float(np.median(prior_excesses)) if prior_excesses else 0.0
            )
            half_year_fallback = (
                float(np.median(prior_half_year_spends))
                if prior_half_year_spends
                else 0.0
            )

            for position in positions:
                if pd.isna(imputed_half_year.iloc[position]):
                    imputed_half_year.iloc[position] = half_year_fallback
                if pd.isna(imputed_annual.iloc[position]):
                    row_excess_fallback = excess_fallback
                    customer = (
                        X[self.coluna_cliente].iloc[position]
                        if self.coluna_cliente in X.columns
                        else None
                    )
                    customer_excesses = (
                        prior_customer_excesses.get(
                            self._customer_key(customer),
                            [],
                        )
                        if pd.notna(customer)
                        else []
                    )
                    if customer_excesses:
                        row_excess_fallback = float(
                            np.median(customer_excesses)
                        )
                    imputed_annual.iloc[position] = (
                        imputed_half_year.iloc[position] + row_excess_fallback
                    )

            if self.coluna_cliente in X.columns:
                for position in positions:
                    value = observed_excess.iloc[position]
                    customer = X[self.coluna_cliente].iloc[position]
                    if pd.isna(value) or pd.isna(customer):
                        continue
                    key = self._customer_key(customer)
                    prior_customer_excesses.setdefault(key, []).append(float(value))

            prior_half_year_spends.extend(
                half_year_spend.iloc[positions]
                .dropna()
                .astype(float)
                .tolist()
            )
            prior_excesses.extend(
                observed_excess.iloc[positions]
                .dropna()
                .astype(float)
                .tolist()
            )

        undated_positions = np.flatnonzero(dates.isna().to_numpy())
        for position in undated_positions:
            if pd.isna(imputed_half_year.iloc[position]):
                imputed_half_year.iloc[position] = 0.0
            if pd.isna(imputed_annual.iloc[position]):
                imputed_annual.iloc[position] = imputed_half_year.iloc[position]

        X_out["spend_180d"] = imputed_half_year.to_numpy()
        X_out[annual_column] = imputed_annual.to_numpy()

    def _parse_dates(self, X):
        if self.coluna_data not in X.columns:
            raise KeyError(
                "Annual-spend excess imputation requires the date column "
                f"'{self.coluna_data}'."
            )
        return pd.to_datetime(X[self.coluna_data], errors="coerce")

    def _apply_conditional_imputation(self, X, X_out):
        """Valores fixos para quem tem pouco histórico (só onde o valor original está vazio):
        clientes novos (new_customer_flag) e clientes com 1 compra anterior (single_purchase_flag)."""
        # Clientes com 1 compra anterior: valores que não existem (ex.: sem intervalos
        # entre compras anteriores não há intervalo médio) -> valor fixo, como o -1.
        for column, value in (self.values_when_single_purchase or {}).items():
            has_one_purchase = X[self.single_purchase_flag_column].eq(1)
            X_out.loc[(has_one_purchase & X[column].isna()).to_numpy(), column] = value

        zero_columns = list(self.zero_columns_when_new_customer or [])
        conditional_values = dict(self.values_when_new_customer or {})
        columns = list(dict.fromkeys([*zero_columns, *conditional_values]))
        if not columns:
            return X_out

        is_new_customer = X[self.new_customer_flag_column].eq(1)
        for column in zero_columns:
            should_fill = is_new_customer & X[column].isna()
            X_out.loc[should_fill, column] = 0
        for column, value in conditional_values.items():
            should_fill = is_new_customer & X[column].isna()
            X_out.loc[should_fill, column] = value
        return X_out

    @staticmethod
    def _customer_key(customer):
        if pd.isna(customer):
            return "__missing_customer__"
        return customer

class DeducaoExata(BaseEstimator, TransformerMixin):
    """
    Antes de imputar, calcula os valores em falta que são dedutíveis da própria linha.

    Só preenche valores vazios e só usa colunas da mesma linha (sem outras linhas, sem target):
      prior_mean_purchase_value    = prior_total_spend / prior_purchase_count
      days_since_previous_purchase = customer_tenure_days                      (1 compra anterior)
      days_since_previous_purchase = tenure - prior_mean_gap_days * (n - 1)    (n >= 2 compras)
      prior_mean_gap_days          = (tenure - days_since_previous_purchase) / (n - 1)  (n >= 2)
    Nos dados de treino, estas igualdades batem certo em 99.7%-100% das linhas completas.
    O que não for dedutível segue para o ImputadorTemporalAvancado.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        n = X["prior_purchase_count"]
        tenure = X["customer_tenure_days"]
        total = X["prior_total_spend"]
        # Valores originais: cada fórmula usa só valores observados, nunca outro valor deduzido.
        days_since = X["days_since_previous_purchase"].copy()
        mean_gap = X["prior_mean_gap_days"].copy()

        fill = X["prior_mean_purchase_value"].isna() & (n > 0) & total.notna()
        X.loc[fill, "prior_mean_purchase_value"] = total[fill] / n[fill]

        fill = days_since.isna() & (n == 1) & tenure.notna()
        X.loc[fill, "days_since_previous_purchase"] = tenure[fill]
        fill = days_since.isna() & (n >= 2) & mean_gap.notna() & tenure.notna()
        X.loc[fill, "days_since_previous_purchase"] = (tenure - mean_gap * (n - 1))[fill].clip(lower=0)

        fill = mean_gap.isna() & (n >= 2) & days_since.notna() & tenure.notna()
        X.loc[fill, "prior_mean_gap_days"] = ((tenure - days_since) / (n - 1))[fill].clip(lower=0)
        return X


class CustomerRepurchaseRate(BaseEstimator, TransformerMixin):
    """
    Taxa histórica de recompra do cliente, só com o passado já conhecido.

    Para uma compra do cliente c no dia s:
        taxa = média do target das compras de c no treino com data t < s - lag_days
    (o target de uma compra em t só se conhece em t + 90 dias; por isso só entram
    compras cujo resultado já era observável no dia s). Sem compras assim -> NaN.

    - fit(X, y): guarda, por cliente, as datas e os targets das compras de TREINO.
    - transform(X): usa apenas esse histórico guardado. Na validação/test o histórico
      fica "congelado" no treino (nunca usa targets da validação/test).
    - A própria linha nunca entra (t = s não é < s - lag_days) e compras futuras também não.
    """

    def __init__(
        self,
        customer_column="customer_id",
        date_column="purchase_date",
        lag_days=90,
        output_column="customer_repurchase_rate_90d",
    ):
        self.customer_column = customer_column
        self.date_column = date_column
        self.lag_days = lag_days
        self.output_column = output_column

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("CustomerRepurchaseRate requires y.")
        self._check_columns(X)
        history = pd.DataFrame({
            "customer": X[self.customer_column].to_numpy(),
            "date": pd.to_datetime(X[self.date_column], errors="coerce").to_numpy(),
            "target": np.asarray(y, dtype=float),
        }).dropna()
        self.history_ = {}
        for customer, group in history.groupby("customer", sort=False):
            group = group.sort_values("date", kind="stable")
            self.history_[customer] = (
                group["date"].to_numpy(dtype="datetime64[ns]"),
                np.cumsum(group["target"].to_numpy()),
            )
        return self

    def transform(self, X):
        if not hasattr(self, "history_"):
            raise RuntimeError("CustomerRepurchaseRate must be fitted before transform.")
        self._check_columns(X)
        customers = X[self.customer_column].to_numpy()
        cutoffs = (
            pd.to_datetime(X[self.date_column], errors="coerce")
            - pd.Timedelta(days=self.lag_days)
        ).to_numpy(dtype="datetime64[ns]")
        rates = np.full(len(X), np.nan)
        for i, (customer, cutoff) in enumerate(zip(customers, cutoffs)):
            past = self.history_.get(customer)
            if past is None or np.isnat(cutoff):
                continue
            dates, target_cumsum = past
            n_known = np.searchsorted(dates, cutoff, side="left")  # datas < cutoff
            if n_known > 0:
                rates[i] = target_cumsum[n_known - 1] / n_known
        X_out = X.copy()
        X_out[self.output_column] = rates
        return X_out

    def _check_columns(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CustomerRepurchaseRate requires a pandas DataFrame.")
        missing = [c for c in (self.customer_column, self.date_column) if c not in X.columns]
        if missing:
            raise KeyError(f"CustomerRepurchaseRate columns not found: {missing}")
