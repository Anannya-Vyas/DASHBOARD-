"""
utils/scenario_engine.py — Scenario simulation and Digital Twin engine.
"""
import numpy as np
import pandas as pd

from utils.hvi_compute import recompute_hvi_with_deltas

# ─── Slider definitions ───────────────────────────────────────────────────────
SLIDER_DEFS = {
    "ndvi_increase": {
        "label":    "🌿 Canopy Cover Increase (NDVI Δ)",
        "feature":  "NDVI",
        "direction": +1,
        "range":    (0.0, 0.5),
        "step":     0.01,
        "unit":     "",
        "sub_index": "Adaptive Capacity",
    },
    "cool_roof_rate": {
        "label":    "🏠 Cool-Roof Adoption Rate (%)",
        "feature":  "LST_Celsius",
        "direction": -1,
        "range":    (0.0, 100.0),
        "step":     1.0,
        "unit":     "%",
        "sub_index": "Exposure",
    },
    "dist_water_reduce": {
        "label":    "💧 Water Body Proximity (m closer)",
        "feature":  "Distance_to_Water_Meters",
        "direction": -1,
        "range":    (0.0, 500.0),
        "step":     10.0,
        "unit":     "m",
        "sub_index": "Adaptive Capacity",
    },
    "road_albedo": {
        "label":    "🛣 Road Surface Albedo Increase (NDBI Δ)",
        "feature":  "NDBI",
        "direction": -1,
        "range":    (0.0, 0.3),
        "step":     0.01,
        "unit":     "",
        "sub_index": "Exposure",
    },
    "building_density": {
        "label":    "🏢 Building Density Reduction",
        "feature":  "Has_Building",
        "direction": -1,
        "range":    (0.0, 0.3),
        "step":     0.01,
        "unit":     "",
        "sub_index": "Sensitivity",
    },
}

CHALLENGE_INTERVENTIONS = [
    {"name": "🌳 Tree Planting",            "key": "ndvi_increase",    "delta": 0.05, "cost": 500_000,   "label": "NDVI +0.05"},
    {"name": "🏠 Cool Roofs",              "key": "cool_roof_rate",   "delta": 20.0, "cost": 800_000,   "label": "LST −0.8°C"},
    {"name": "💧 Water Body Restoration",  "key": "dist_water_reduce","delta": 100.0,"cost": 1_200_000, "label": "Dist −100m"},
    {"name": "🛣 Road Albedo",             "key": "road_albedo",      "delta": 0.05, "cost": 400_000,   "label": "NDBI −0.05"},
    {"name": "🏥 Community Cooling Centers","key": "building_density","delta": 0.07, "cost": 900_000,   "label": "Sensitivity −0.07"},
    {"name": "☀ Solar Reflective Pavements","key": "road_albedo",     "delta": 0.06, "cost": 600_000,   "label": "NDBI −0.06"},
]


# ─── Scenario application ─────────────────────────────────────────────────────

def apply_scenario(
    df: pd.DataFrame,
    params: dict,
    deltas: dict,
    row_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply scenario deltas and recompute HVI."""
    return recompute_hvi_with_deltas(df, params, deltas, row_mask)


# ─── Digital Twin propagation effect ─────────────────────────────────────────

def compute_propagation_effect(
    df: pd.DataFrame,
    zone_idx: int,
    params: dict,
    overrides: dict,
) -> pd.DataFrame:
    """
    Find 8 nearest-neighbour cells to zone_idx by Euclidean Lon/Lat distance.
    Apply inverse-distance-weighted fraction of the override deltas.
    Returns a ≤9-row DataFrame (selected zone + 8 neighbours) with simulated HVI.
    """
    if zone_idx not in df.index:
        return df.head(9).copy()

    zone = df.loc[zone_idx]
    lons = df["Longitude"].values
    lats = df["Latitude"].values
    dists = np.sqrt((lons - zone["Longitude"])**2 + (lats - zone["Latitude"])**2)
    # Exclude the zone itself
    dists[zone_idx if isinstance(zone_idx, int) else df.index.get_loc(zone_idx)] = np.inf
    nearest_8 = np.argsort(dists)[:8]
    neighbour_idx = df.index[nearest_8]
    selected_idx  = list(neighbour_idx) + [zone_idx]

    sub_df = df.loc[selected_idx].copy()
    row_mask = pd.Series(False, index=df.index)
    row_mask[selected_idx] = True

    # Weight deltas by inverse distance (zone itself gets full weight)
    result_rows = []
    for idx in selected_idx:
        d = dists[df.index.get_loc(idx)] if idx != zone_idx else 0.0
        weight = 1.0 / (1.0 + d * 1000)  # scale degrees to approx metres
        weighted_deltas = {k: v * weight for k, v in overrides.items()}
        single_df = df.loc[[idx]].copy()
        sim = apply_scenario(single_df, params, weighted_deltas)
        result_rows.append(sim)

    return pd.concat(result_rows)


# ─── NSGA2 closest solution matching ─────────────────────────────────────────

def find_closest_nsga2(df_nsga2: pd.DataFrame | None, deltas: dict) -> dict | None:
    """
    Return the NSGA2 solution whose intervention vector is closest (Euclidean)
    to the current scenario deltas.
    """
    if df_nsga2 is None or len(df_nsga2) == 0:
        return None

    delta_vec = np.array([
        deltas.get("ndvi_increase", 0),
        deltas.get("cool_roof_rate", 0) / 100,
        deltas.get("dist_water_reduce", 0) / 500,
    ])

    # Try to extract matching columns from NSGA2 df
    cols = [c for c in ["ndvi_increase", "cool_roof_rate", "dist_water_reduce"]
            if c in df_nsga2.columns]
    if not cols:
        return df_nsga2.nlargest(1, "cost_effectiveness").iloc[0].to_dict() if "cost_effectiveness" in df_nsga2.columns else None

    nsga2_vecs = df_nsga2[cols].fillna(0).values
    dists = np.linalg.norm(nsga2_vecs - delta_vec[:len(cols)], axis=1)
    best_idx = int(np.argmin(dists))
    return df_nsga2.iloc[best_idx].to_dict()


# ─── Greedy knapsack for Budget Optimizer ────────────────────────────────────

def greedy_knapsack(
    solutions: pd.DataFrame,
    budget: float,
) -> pd.DataFrame:
    """
    Greedy knapsack: select solutions by descending cost_effectiveness until budget exhausted.
    Returns DataFrame of selected solutions.
    """
    if solutions is None or len(solutions) == 0:
        return pd.DataFrame()
    if "cost_effectiveness" not in solutions.columns:
        solutions = solutions.copy()
        solutions["cost_effectiveness"] = 1.0

    df = solutions.sort_values("cost_effectiveness", ascending=False).copy()
    selected    = []
    cumulative  = 0.0
    for _, row in df.iterrows():
        cost = float(row.get("Estimated_Cost", 0))
        if cumulative + cost <= budget:
            selected.append(row)
            cumulative += cost
    if not selected:
        return pd.DataFrame(columns=solutions.columns)
    return pd.DataFrame(selected)


# ─── Scenario impact summary ─────────────────────────────────────────────────

def scenario_impact_table(df_baseline: pd.DataFrame, df_sim: pd.DataFrame, deltas: dict) -> pd.DataFrame:
    """
    Build a table showing per-slider impact:
    Slider | Current Value | Sub-Index | Mean Score Change
    """
    rows = []
    for key, defn in SLIDER_DEFS.items():
        val = deltas.get(key, 0.0)
        sub_idx = defn["sub_index"]
        col_map = {
            "Exposure":          "Exposure_Score",
            "Sensitivity":       "Sensitivity_Score",
            "Adaptive Capacity": "Adaptive_Capacity_Score",
        }
        col = col_map.get(sub_idx, "Final_HVI")
        if col in df_baseline.columns and col in df_sim.columns:
            delta_score = round(df_sim[col].mean() - df_baseline[col].mean(), 4)
        else:
            delta_score = 0.0
        rows.append({
            "Slider":        defn["label"],
            "Value":         f"{val:.2f}{defn['unit']}",
            "Sub-Index":     sub_idx,
            "Δ Score":       delta_score,
        })
    return pd.DataFrame(rows)
