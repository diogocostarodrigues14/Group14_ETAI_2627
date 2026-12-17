"""Numeric subset of the shared purchase pipeline for conditional spend."""

from src.preprocessing import build_preprocessor


def build_regression_preprocessor(preprocessing_config: dict):
    """Exclude target encoders and extra indicators from the numeric spend inputs."""
    prep = build_preprocessor({
        **preprocessing_config,
        "mnar_indicator_sources": [],
        "categorical_features": [],
        "categorical_encoders": {},
    })
    prep.set_params(transformacoes__verbose_feature_names_out=False)
    return prep
