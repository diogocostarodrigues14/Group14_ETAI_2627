"""Global and local explanations of the fitted Ridge spend model."""

import pandas as pd


def explain_spend_ridge(pipeline, inputs, actual_spend, high_spend_cutoff):
    """Calculate interventional linear SHAP on the model inputs after preprocessing.

    StandardScaler centers each fitted input at its training mean. In that space,
    the linear SHAP value is the coefficient times the transformed input, and the
    expected raw prediction is the fitted intercept. Report clipping separately.
    """
    ridge_pipeline = pipeline[-1]
    ridge = ridge_pipeline[-1]
    cleaned = pipeline[:-1].transform(inputs)
    transformed = ridge_pipeline[:-1].transform(cleaned)
    feature_names = ridge_pipeline.named_steps["simpleimputer"].get_feature_names_out(
        cleaned.columns
    )
    contributions = pd.DataFrame(
        transformed * ridge.coef_, index=inputs.index, columns=feature_names
    ).rename(columns=lambda name: name.replace("missingindicator_", "Missing: ", 1)
             if name.startswith("missingindicator_") else name)

    base = float(ridge.intercept_)
    raw_predictions = pd.Series(pipeline.predict(inputs), index=inputs.index)
    predictions = raw_predictions.clip(lower=0)
    shortfalls = (actual_spend - predictions).loc[actual_spend.gt(high_spend_cutoff)]
    underestimated = shortfalls.loc[shortfalls.gt(0)]
    if underestimated.empty:
        return contributions, pd.Series(dtype=float)

    row = underestimated.idxmax()
    raw_prediction = raw_predictions.loc[row]
    return contributions, pd.Series(
        {
            "Training reference prediction (EUR)": base,
            "Sum of feature contributions (EUR)": contributions.loc[row].sum(),
            "Raw Ridge prediction (EUR)": raw_prediction,
            "Adjustment from clipping at zero (EUR)": predictions.loc[row] - raw_prediction,
            "Final prediction (EUR)": predictions.loc[row],
            "Observed spend (EUR)": actual_spend.loc[row],
            "Underestimate (EUR)": underestimated.loc[row],
        },
        name=row,
    )
