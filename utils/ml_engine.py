"""
utils/ml_engine.py — ML model loading, prediction, and uncertainty estimation.
"""
import os
import numpy as np
import pandas as pd
import streamlit as st

FEATURE_COLS = [
    "LST_Celsius", "NDVI", "NDBI",
    "Distance_to_Water_Meters", "Has_Building", "Has_Road",
]

_RISK_THRESHOLDS = [
    (35.0, "Low"),
    (42.0, "Moderate"),
    (48.0, "High"),
    (float("inf"), "Critical"),
]


def _lst_to_risk_label(lst: float) -> str:
    for thresh, label in _RISK_THRESHOLDS:
        if lst < thresh:
            return label
    return "Critical"


def _hvi_to_risk_label(hvi: float) -> str:
    if hvi < 0.33:  return "Low"
    if hvi < 0.55:  return "Medium"
    if hvi < 0.75:  return "High"
    return "Critical"


def load_model(model_path: str) -> tuple:
    """
    Load Random Forest model from pkl.
    Returns (model, True) on success, (None, False) on failure.
    """
    if not model_path or not os.path.exists(model_path):
        return None, False
    try:
        import joblib
        model = joblib.load(model_path)
        return model, True
    except Exception as e:
        st.warning(f"Could not load ML model: {e}. Using formula-based fallback.")
        return None, False


def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    """
    Run model.predict on the 6 feature columns.
    Returns df with 'Predicted_LST' and 'Heat_Risk_Label' columns added.
    """
    df = df.copy()
    feat_df = df[FEATURE_COLS].fillna(0)
    with st.spinner("Running live ML predictions…"):
        preds = model.predict(feat_df.values)
    df["Predicted_LST"] = preds
    df["Heat_Risk_Label"] = df["Predicted_LST"].apply(_lst_to_risk_label)
    return df


def predict_single(model, feature_dict: dict, params: dict | None = None) -> dict:
    """
    Single-row inference for Point Risk Calculator.
    Returns {Predicted_LST, Heat_Risk_Label}.
    """
    row = np.array([[feature_dict.get(f, 0.0) for f in FEATURE_COLS]])
    pred_lst = float(model.predict(row)[0])
    return {
        "Predicted_LST": round(pred_lst, 2),
        "Heat_Risk_Label": _lst_to_risk_label(pred_lst),
    }


def compute_ensemble_uncertainty(
    model,
    df: pd.DataFrame,
    sample_n: int = 2000,
) -> pd.Series:
    """
    Compute prediction uncertainty as std of individual tree predictions.
    Falls back to normalised residual |Predicted_LST - LST_Celsius| / std(LST)
    if individual estimators are not accessible.
    Returns a Series aligned to df.index (NaN for unsampled rows).
    """
    uncertainty = pd.Series(np.nan, index=df.index)

    # Sample for performance
    sample_idx = df.sample(min(sample_n, len(df)), random_state=42).index
    feat = df.loc[sample_idx, FEATURE_COLS].fillna(0).values

    try:
        # RF ensemble std (RandomForestRegressor)
        tree_preds = np.array([tree.predict(feat) for tree in model.estimators_])
        std_preds  = tree_preds.std(axis=0)
        # Normalise to [0, 1]
        if std_preds.max() > 0:
            std_preds = std_preds / std_preds.max()
        uncertainty.loc[sample_idx] = std_preds
    except AttributeError:
        # Fallback: use residual
        if "Predicted_LST" in df.columns and "LST_Celsius" in df.columns:
            lst_std = float(df["LST_Celsius"].std()) or 1.0
            residual = (df["Predicted_LST"] - df["LST_Celsius"]).abs() / lst_std
            uncertainty = residual.clip(0, 1)

    return uncertainty


def apply_uncertainty_to_df(model, df: pd.DataFrame) -> pd.DataFrame:
    """Add Prediction_Uncertainty column to df. Uses fallback if model absent."""
    df = df.copy()
    if model is not None:
        unc = compute_ensemble_uncertainty(model, df)
    elif "Predicted_LST" in df.columns and "LST_Celsius" in df.columns:
        lst_std = float(df["LST_Celsius"].std()) or 1.0
        unc = ((df["Predicted_LST"] - df["LST_Celsius"]).abs() / lst_std).clip(0, 1)
    else:
        unc = pd.Series(0.5, index=df.index)
    df["Prediction_Uncertainty"] = unc
    return df


def hvi_to_risk_label(hvi: float) -> str:
    """Threshold-based risk label from Final_HVI (no model required)."""
    return _hvi_to_risk_label(hvi)
