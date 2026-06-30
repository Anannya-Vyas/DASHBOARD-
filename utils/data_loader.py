"""
utils/data_loader.py — Data loading, caching, and session state population.
"""
import os
import streamlit as st
import pandas as pd
import numpy as np

from utils.hvi_compute import (
    compute_all, assign_cities, add_health_risk,
    compute_normalization_params
)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_raw(raw_csv: str) -> pd.DataFrame:
    """Load raw CSV. Raises FileNotFoundError if missing."""
    if not os.path.exists(raw_csv):
        raise FileNotFoundError(
            f"Raw dataset not found at '{raw_csv}'. "
            "Please place Chandigarh_Final_ML_Dataset_V2.csv in the data/ directory."
        )
    return pd.read_csv(raw_csv)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_processed(processed_csv: str) -> pd.DataFrame | None:
    if os.path.exists(processed_csv):
        return pd.read_csv(processed_csv)
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def _load_uhi(uhi_csv: str) -> pd.DataFrame | None:
    if os.path.exists(uhi_csv):
        return pd.read_csv(uhi_csv)
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def _load_nsga2(nsga2_csv: str) -> pd.DataFrame | None:
    if os.path.exists(nsga2_csv):
        df = pd.read_csv(nsga2_csv)
        # Compute cost-effectiveness ratio if columns exist
        cost_col = next((c for c in df.columns if "cost" in c.lower()), None)
        temp_col = next((c for c in df.columns if "temp" in c.lower() or "reduction" in c.lower()), None)
        if cost_col and temp_col:
            df = df.rename(columns={cost_col: "Estimated_Cost", temp_col: "Estimated_Temp_Reduction"})
            df["Estimated_Cost"] = pd.to_numeric(df["Estimated_Cost"], errors="coerce").fillna(1e6)
            df["Estimated_Temp_Reduction"] = pd.to_numeric(df["Estimated_Temp_Reduction"], errors="coerce").fillna(0)
            max_eff = (df["Estimated_Temp_Reduction"] / df["Estimated_Cost"].replace(0, np.nan)).max()
            if max_eff and max_eff > 0:
                df["cost_effectiveness"] = (
                    df["Estimated_Temp_Reduction"] / df["Estimated_Cost"].replace(0, np.nan)
                ) / max_eff
            else:
                df["cost_effectiveness"] = 0.0
        return df
    return None


def _merge_uhi(df: pd.DataFrame, uhi_df: pd.DataFrame) -> pd.DataFrame:
    """Merge UHI results into main df on rounded Lon/Lat."""
    df = df.copy()
    uhi = uhi_df.copy()
    df["_lon5"]  = df["Longitude"].round(5)
    df["_lat5"]  = df["Latitude"].round(5)
    uhi["_lon5"] = uhi["Longitude"].round(5) if "Longitude" in uhi.columns else uhi.iloc[:, 0].round(5)
    uhi["_lat5"] = uhi["Latitude"].round(5)  if "Latitude"  in uhi.columns else uhi.iloc[:, 1].round(5)

    merge_cols = ["_lon5", "_lat5"]
    extra = [c for c in ["Predicted_LST", "Heat_Risk_Label", "Recommendations", "Priority_Score"]
             if c in uhi.columns]
    if extra:
        df = df.merge(uhi[merge_cols + extra], on=merge_cols, how="left")
    df.drop(columns=["_lon5", "_lat5"], inplace=True)
    return df


def load_all_data(config: dict) -> None:
    """
    Full load pipeline with progress bar. Populates st.session_state:
      df_main, df_nsga2, normalization_params, model_loaded
    Idempotent — skips if df_main already populated.
    """
    if st.session_state.get("df_main") is not None:
        _apply_city_filter()
        return

    progress = st.progress(0, text="Initialising…")

    try:
        # Step 1 — Raw data
        progress.progress(5, text="Loading 166,205 data points…")
        raw_df = _load_raw(config["raw_csv"])

        # Step 2 — HVI computation
        progress.progress(25, text="Computing HVI sub-indices…")
        proc_df = _load_processed(config["processed_csv"])
        if proc_df is not None:
            df = proc_df
            params = compute_normalization_params(raw_df)
        else:
            df, params = compute_all(raw_df)

        # Step 3 — Merge UHI
        progress.progress(50, text="Merging ML predictions…")
        uhi_df = _load_uhi(config["uhi_csv"])
        if uhi_df is not None:
            df = _merge_uhi(df, uhi_df)

        # Step 4 — City clustering
        progress.progress(75, text="Assigning city clusters…")
        if "City" not in df.columns:
            df = assign_cities(df)

        # Step 5 — Health risk columns
        df = add_health_risk(df)

        # Step 6 — Load NSGA2
        df_nsga2 = _load_nsga2(config["nsga2_csv"])

        progress.progress(100, text="Ready.")
        progress.empty()

        st.session_state["df_main"]               = df
        st.session_state["normalization_params"]   = params
        st.session_state["df_nsga2"]               = df_nsga2
        st.session_state["raw_df"]                 = raw_df

        # Try loading RF model
        from utils.ml_engine import load_model
        model, loaded = load_model(config["model_pkl"])
        st.session_state["rf_model"]    = model
        st.session_state["model_loaded"] = loaded

    except FileNotFoundError as e:
        progress.empty()
        st.error(str(e))
        st.stop()
    except Exception as e:
        progress.empty()
        st.error(f"{type(e).__name__}: {e}. Try refreshing or check data file integrity.")
        st.stop()

    _apply_city_filter()


def _apply_city_filter() -> None:
    """Update df_city in session state based on selected_city."""
    df_main = st.session_state.get("df_main")
    if df_main is None:
        return

    city = st.session_state.get("selected_city", "All Cities")
    if city == "All Cities":
        df_city = df_main
    else:
        df_city = df_main[df_main["City"] == city].reset_index(drop=True)

    if len(df_city) < 10:
        st.warning(
            f"Fewer than 10 data points found for '{city}'. "
            "Visualisations may be incomplete."
        )

    st.session_state["df_city"] = df_city


def get_city_stats(df: pd.DataFrame) -> dict:
    """Return summary statistics for the provided city dataframe."""
    if df is None or len(df) == 0:
        return {}

    stats = {
        "n_cells":     len(df),
        "mean_hvi":    round(float(df["Final_HVI"].mean()), 3),
        "mean_lst":    round(float(df["LST_Celsius"].mean()), 1),
        "mean_exp":    round(float(df["Exposure_Score"].mean()), 3),
        "mean_sen":    round(float(df["Sensitivity_Score"].mean()), 3),
        "mean_ac":     round(float(df["Adaptive_Capacity_Score"].mean()), 3),
    }
    risk_driver_scores = {
        "Exposure":          stats["mean_exp"],
        "Sensitivity":       stats["mean_sen"],
        "Adaptive Capacity": 1 - stats["mean_ac"],
    }
    stats["risk_driver"] = max(risk_driver_scores, key=risk_driver_scores.get)

    if "Heat_Risk_Label" in df.columns:
        stats["n_critical"]  = int((df["Heat_Risk_Label"] == "Critical").sum())
        stats["pct_critical"] = round(stats["n_critical"] / max(len(df), 1) * 100, 1)
    if "Predicted_LST" in df.columns:
        stats["mean_pred_lst"] = round(float(df["Predicted_LST"].mean()), 1)
    if "Priority_Score" in df.columns:
        top10 = (
            df.nlargest(10, "Priority_Score")
            [["Longitude", "Latitude", "Priority_Score",
              "Heat_Risk_Label", "Final_HVI"] +
             (["Predicted_LST"] if "Predicted_LST" in df.columns else []) +
             (["Recommendations"] if "Recommendations" in df.columns else [])]
            .reset_index(drop=True)
        )
        stats["top10_leaderboard"] = top10
    return stats
