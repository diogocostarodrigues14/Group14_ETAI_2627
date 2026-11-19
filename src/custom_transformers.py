import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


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
    def __init__(self, dicionario_estrategias, coluna_cliente='customer_id'):
        self.dicionario_estrategias = dicionario_estrategias
        self.coluna_cliente = coluna_cliente
        self.medias_finais_treino_ = {}
        self.medias_cliente_treino_ = {}
        self.valores_fallback_treino_ = {}

    def fit(self, X, y=None):
        # Memoriza apenas informações calculadas no treino.
        self.valores_fallback_treino_ = {}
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
            if estrategia == 'expanding_mean':
                self.medias_finais_treino_[col] = X[col].mean()
                if self.coluna_cliente in X.columns:
                    self.medias_cliente_treino_[col] = (
                        X.groupby(self.coluna_cliente)[col].mean()
                    )
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        X_out = X.copy()

        for col, estrategia in self.dicionario_estrategias.items():
            if estrategia == 'expanding_mean':
                global_sum = 0.0
                global_count = 0
                customer_sums = {}
                customer_counts = {}

                for row_idx in X_out.index:
                    value = X_out.at[row_idx, col]

                    if pd.isna(value):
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

                    observed = X.at[row_idx, col]
                    if pd.isna(observed):
                        continue

                    numeric_value = float(observed)
                    global_sum += numeric_value
                    global_count += 1

                    if self.coluna_cliente in X_out.columns:
                        customer_key = self._customer_key(X.at[row_idx, self.coluna_cliente])
                        customer_sums[customer_key] = (
                            customer_sums.get(customer_key, 0.0) + numeric_value
                        )
                        customer_counts[customer_key] = customer_counts.get(customer_key, 0) + 1

            elif estrategia == 'zero':
                X_out[col] = X_out[col].fillna(0)
            elif estrategia in ('median', 'mode'):
                X_out[col] = X_out[col].fillna(
                    self.valores_fallback_treino_[col]
                )
            elif isinstance(estrategia, (int, float, str)):
                X_out[col] = X_out[col].fillna(estrategia)

        for col, fallback in self.valores_fallback_treino_.items():
            X_out[col] = X_out[col].fillna(fallback)

        return X_out

    def transform(self, X):
        X_out = X.copy()
        
        for col, estrategia in self.dicionario_estrategias.items():
            
            # Usa apenas informação aprendida no fit, nunca dados da validação/teste.
            if estrategia == 'expanding_mean':
                if self.coluna_cliente in X_out.columns:
                    medias_cliente = X_out[self.coluna_cliente].map(
                        self.medias_cliente_treino_.get(col, {})
                    )
                    X_out[col] = X_out[col].fillna(medias_cliente)
                X_out[col] = X_out[col].fillna(self.medias_finais_treino_[col])
                
            elif estrategia == 'zero':
                X_out[col] = X_out[col].fillna(0)
            elif estrategia in ('median', 'mode'):
                X_out[col] = X_out[col].fillna(
                    self.valores_fallback_treino_[col]
                )
            elif isinstance(estrategia, (int, float, str)):
                X_out[col] = X_out[col].fillna(estrategia)

        for col, fallback in self.valores_fallback_treino_.items():
            X_out[col] = X_out[col].fillna(fallback)
                
        return X_out

    @staticmethod
    def _customer_key(customer):
        if pd.isna(customer):
            return "__missing_customer__"
        return customer