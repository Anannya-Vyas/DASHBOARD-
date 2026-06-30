"""
utils/hvi_compute.py — HVI computation engine.

Formulas:
    Exposure_Score     = 0.5*norm(LST) + 0.3*norm(NDBI) + 0.2*norm(Has_Road)
    Sensitivity_Score  = 0.6*norm(Has_Building) + 0.4*norm(Has_Road)
    AC_Score           = 0.6*norm(NDVI) + 0.4*(1 - norm(Distance_to_Water_Meters))
    Final_HVI          = (Exposure + Sensitivity + (1 - AC)) / 3
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

RAW_FEATURES = [
    "LST_Celsius", "NDVI", "NDBI",
    "Distance_to_Water_Meters", "Has_Building", "Has_Road",
]
CITY_NAMES = ["Kolkata", "Angul", "Ongole", "Karimnagar"]


# ── Normalisation ─────────────────────────────────────────────────────────────

def compute_normalization_params(df: pd.DataFrame) -> dict:
    """Return {feature: (min, max)} for the 6 raw features."""
    params = {}
    for feat in RAW_FEATURES:
        if feat in df.columns:
            params[feat] = (float(df[feat].min()), float(df[feat].max()))
        else:
            params[feat] = (0.0, 1.0)
    return params


def normalize_feature(series: pd.Series, min_val: float, max_val: float) -> pd.Series:
    """Min-max normalise to [0,1], clamping out-of-range values. Returns 0.0 if flat."""
    if max_val == min_val:
        return pd.Series(np.zeros(len(series)), index=series.index)
    clipped = series.clip(lower=min_val, upper=max_val)
    return (clipped - min_val) / (max_val - min_val)


# ── Sub-index computation ─────────────────────────────────────────────────────

def compute_sub_indices(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Add Exposure_Score, Sensitivity_Score, Adaptive_Capacity_Score columns."""
    df = df.copy()

    n_lst  = normalize_feature(df["LST_Celsius"],              *params["LST_Celsius"])
    n_ndbi = normalize_feature(df["NDBI"],                     *params["NDBI"])
    n_road = normalize_feature(df["Has_Road"],                 *params["Has_Road"])
    n_bld  = normalize_feature(df["Has_Building"],             *params["Has_Building"])
    n_ndvi = normalize_feature(df["NDVI"],                     *params["NDVI"])
    n_dist = normalize_feature(df["Distance_to_Water_Meters"], *params["Distance_to_Water_Meters"])

    df["Exposure_Score"]          = 0.5 * n_lst + 0.3 * n_ndbi + 0.2 * n_road
    df["Sensitivity_Score"]       = 0.6 * n_bld + 0.4 * n_road
    df["Adaptive_Capacity_Score"] = 0.6 * n_ndvi + 0.4 * (1 - n_dist)

    # Clip to [0, 1] to guard against floating-point drift
    for col in ["Exposure_Score", "Sensitivity_Score", "Adaptive_Capacity_Score"]:
        df[col] = df[col].clip(0.0, 1.0)

    return df


def compute_final_hvi(df: pd.DataFrame) -> pd.DataFrame:
    """Add Final_HVI = (Exposure + Sensitivity + (1 - AC)) / 3, clipped to [0,1]."""
    df = df.copy()
    df["Final_HVI"] = (
        df["Exposure_Score"] +
        df["Sensitivity_Score"] +
        (1 - df["Adaptive_Capacity_Score"])
    ) / 3.0
    df["Final_HVI"] = df["Final_HVI"].clip(0.0, 1.0)
    return df


def compute_all(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run full HVI pipeline: normalise → sub-indices → Final_HVI. Return (df, params)."""
    params = compute_normalization_params(df)
    df = compute_sub_indices(df, params)
    df = compute_final_hvi(df)
    return df, params


# ── City assignment ───────────────────────────────────────────────────────────

def assign_cities(df: pd.DataFrame) -> pd.DataFrame:
    """
    KMeans k=4 on (Longitude, Latitude), map clusters → city names
    by descending mean LST_Celsius. Merge clusters < 1000 pts with nearest centroid.
    """
    df = df.copy()
    coords = df[["Longitude", "Latitude"]].values

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["_cluster"] = kmeans.fit_predict(coords)

    # Merge tiny clusters
    for _ in range(4):
        counts = df["_cluster"].value_counts()
        small  = counts[counts < 1000].index.tolist()
        if not small:
            break
        centroids = kmeans.cluster_centers_
        for sc in small:
            sc_center = centroids[sc].reshape(1, -1)
            dists = pairwise_distances(sc_center, centroids)[0]
            dists[sc] = np.inf
            nearest = int(np.argmin(dists))
            df.loc[df["_cluster"] == sc, "_cluster"] = nearest

    # Map cluster id → city name by descending mean LST
    cluster_lst = (
        df.groupby("_cluster")["LST_Celsius"].mean()
        .sort_values(ascending=False)
    )
    cluster_to_city = dict(zip(cluster_lst.index, CITY_NAMES))
    df["City"] = df["_cluster"].map(cluster_to_city)
    df.drop(columns=["_cluster"], inplace=True)
    return df


# ── Health risk columns ───────────────────────────────────────────────────────

def add_health_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Add Health_Risk, Health_Risk_Numeric, Pop_Weighted_Risk columns."""
    df = df.copy()
    lst_col = "Predicted_LST" if "Predicted_LST" in df.columns else "LST_Celsius"

    def _classify(lst):
        if lst < 35:  return "Low"
        if lst < 42:  return "Moderate"
        if lst < 48:  return "High"
        return "Critical"

    num_map = {"Low": 1, "Moderate": 2, "High": 3, "Critical": 4}
    df["Health_Risk"]         = df[lst_col].apply(_classify)
    df["Health_Risk_Numeric"] = df["Health_Risk"].map(num_map)
    df["Pop_Weighted_Risk"]   = df["Health_Risk_Numeric"] * df["Has_Building"]
    return df


# ── Scenario / delta recompute ────────────────────────────────────────────────

def recompute_hvi_with_deltas(
    df: pd.DataFrame,
    params: dict,
    deltas: dict,
    row_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Apply feature deltas to a copy of df (optionally only to rows in row_mask),
    re-normalise, and recompute sub-indices + Final_HVI.

    deltas keys:
        ndvi_increase       → NDVI     += delta
        cool_roof_rate      → LST_Celsius -= delta * 4   (0-100 % → 0-4 °C)
        dist_water_reduce   → Distance_to_Water_Meters -= delta
        road_albedo         → NDBI     -= delta
        building_density    → Has_Building (density proxy) -= delta
    """
    df_out = df.copy()
    if row_mask is None:
        row_mask = pd.Series(True, index=df.index)

    mapping = {
        "ndvi_increase":    ("NDVI",                    +1.0),
        "cool_roof_rate":   ("LST_Celsius",             -4.0 / 100.0),
        "dist_water_reduce":("Distance_to_Water_Meters",-1.0),
        "road_albedo":      ("NDBI",                    -1.0),
        "building_density": ("Has_Building",            -1.0),
    }
    for key, (feat, scale) in mapping.items():
        delta = deltas.get(key, 0.0)
        if delta != 0.0 and feat in df_out.columns:
            min_v, max_v = params.get(feat, (0.0, 1.0))
            df_out.loc[row_mask, feat] = (
                df_out.loc[row_mask, feat] + delta * scale
            ).clip(min_v, max_v)

    df_out = compute_sub_indices(df_out, params)
    df_out = compute_final_hvi(df_out)
    return df_out


# ── Single-row HVI for Point Risk Calculator ─────────────────────────────────

def compute_single_hvi(feature_dict: dict, params: dict) -> dict:
    """
    Compute HVI for a single row given raw feature values.
    Returns dict with sub-index scores and Final_HVI.
    """
    row = pd.DataFrame([feature_dict])
    for feat in RAW_FEATURES:
        if feat not in row.columns:
            row[feat] = 0.0

    row = compute_sub_indices(row, params)
    row = compute_final_hvi(row)
    return {
        "Exposure_Score":          float(row["Exposure_Score"].iloc[0]),
        "Sensitivity_Score":       float(row["Sensitivity_Score"].iloc[0]),
        "Adaptive_Capacity_Score": float(row["Adaptive_Capacity_Score"].iloc[0]),
        "Final_HVI":               float(row["Final_HVI"].iloc[0]),
    }
