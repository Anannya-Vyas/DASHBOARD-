"""
utils/shap_engine.py — SHAP explainability engine.
All heavy imports (shap) are lazy to avoid startup overhead.
"""
import numpy as np
import pandas as pd
import streamlit as st

from utils.ml_engine import FEATURE_COLS

SAMPLE_N = 500


@st.cache_data(ttl=3600, show_spinner=False)
def compute_global_shap(_model, df_hash: str, df: pd.DataFrame) -> tuple:
    """
    Compute global SHAP feature importances.
    _model is unhashed (leading underscore); df_hash is the cache key.
    Returns (mean_abs_shap: np.ndarray, feature_names: list[str]).
    """
    import shap  # lazy import

    model = _model
    sample = df[FEATURE_COLS].fillna(0).sample(
        min(SAMPLE_N, len(df)), random_state=42
    )
    try:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample.values)
        mean_abs    = np.abs(shap_values).mean(axis=0)
        return mean_abs, FEATURE_COLS
    except Exception as e:
        # Return zero importances on failure
        return np.zeros(len(FEATURE_COLS)), FEATURE_COLS


def compute_point_shap(model, row: pd.Series) -> dict:
    """
    Compute SHAP waterfall decomposition for a single data point.
    Returns {feature: shap_value}.
    """
    import shap  # lazy import

    feat_vals = row[FEATURE_COLS].fillna(0).values.reshape(1, -1)
    try:
        explainer   = shap.TreeExplainer(model)
        shap_vals   = explainer.shap_values(feat_vals)[0]
        return dict(zip(FEATURE_COLS, shap_vals.tolist()))
    except Exception:
        return {f: 0.0 for f in FEATURE_COLS}


def get_top2_drivers(shap_row: dict) -> list:
    """
    Return the 2 features with largest |shap_value|.
    Returns list of (feature_name, shap_value) tuples.
    """
    sorted_items = sorted(shap_row.items(), key=lambda x: abs(x[1]), reverse=True)
    return sorted_items[:2]


def compute_beeswarm_data(model, df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute approximate beeswarm data for SHAP visualisation.
    Returns DataFrame with columns: feature, shap_value, feature_value_norm, sign.
    """
    import shap  # lazy import

    sample = df[FEATURE_COLS].fillna(0).sample(min(SAMPLE_N, len(df)), random_state=42)
    try:
        explainer   = shap.TreeExplainer(model)
        shap_vals   = explainer.shap_values(sample.values)   # shape (N, F)
    except Exception:
        shap_vals = np.zeros((len(sample), len(FEATURE_COLS)))

    records = []
    for f_idx, feat in enumerate(FEATURE_COLS):
        col_vals   = sample.iloc[:, f_idx].values
        col_min    = col_vals.min()
        col_max    = col_vals.max()
        col_normed = (col_vals - col_min) / (col_max - col_min + 1e-9)
        for i in range(len(sample)):
            sv = shap_vals[i, f_idx]
            records.append({
                "feature":           feat,
                "shap_value":        sv,
                "feature_value_norm": col_normed[i],
                "sign":              "positive" if sv >= 0 else "negative",
            })
    return pd.DataFrame(records)


def compute_correlation_matrix(df: pd.DataFrame) -> tuple:
    """
    Compute pairwise Pearson correlation between the 6 features.
    Returns (corr_matrix: np.ndarray, feature_names: list).
    """
    feat_df = df[FEATURE_COLS].fillna(0)
    corr    = np.corrcoef(feat_df.values.T)
    return corr, FEATURE_COLS
