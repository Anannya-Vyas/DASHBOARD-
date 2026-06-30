"""
utils/equity_engine.py — Heat equity analysis engine.
"""
import numpy as np
import pandas as pd


# ─── Cohort split ─────────────────────────────────────────────────────────────

def split_cohorts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split df into two cohorts by median Has_Building density.
    Returns (high_density_df, low_density_df).
    """
    median_bld = df["Has_Building"].median()
    high = df[df["Has_Building"] >= median_bld].copy()
    low  = df[df["Has_Building"] <  median_bld].copy()
    return high, low


# ─── Gini coefficient ─────────────────────────────────────────────────────────

def compute_gini(values: np.ndarray) -> float:
    """
    Compute Gini coefficient on an array of non-negative values.
    Returns float in [0, 1].
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return 0.0
    values = np.sort(values)
    n = len(values)
    cumsum = np.cumsum(values)
    total  = cumsum[-1]
    if total == 0:
        return 0.0
    gini = (2 * np.sum((np.arange(1, n + 1)) * values) / (n * total)) - (n + 1) / n
    return float(np.clip(gini, 0.0, 1.0))


# ─── Full equity metrics ──────────────────────────────────────────────────────

def compute_equity_metrics(df: pd.DataFrame) -> dict:
    """
    Compute full equity metrics for a city DataFrame.
    Returns dict with equity_gap_ratio, cooling_access_equity_score,
    gini_index, and cohort_stats.
    """
    high, low = split_cohorts(df)

    def _safe_mean(frame, col):
        if col in frame.columns and len(frame) > 0:
            return float(frame[col].mean())
        return 0.0

    hd_hvi  = _safe_mean(high, "Final_HVI")
    ld_hvi  = _safe_mean(low,  "Final_HVI")
    hd_ac   = _safe_mean(high, "Adaptive_Capacity_Score")
    ld_ac   = _safe_mean(low,  "Adaptive_Capacity_Score")
    hd_lst  = _safe_mean(high, "LST_Celsius")
    ld_lst  = _safe_mean(low,  "LST_Celsius")
    hd_dist = _safe_mean(high, "Distance_to_Water_Meters")
    ld_dist = _safe_mean(low,  "Distance_to_Water_Meters")

    equity_gap_ratio = (hd_hvi / ld_hvi) if ld_hvi > 0 else float("nan")
    cooling_access_equity_score = (hd_dist / ld_dist) if ld_dist > 0 else float("nan")

    gini_vals = df.groupby(
        pd.cut(df["Longitude"], bins=3, labels=False)
    )["Final_HVI"].mean().dropna().values
    gini_index = compute_gini(gini_vals)

    cohort_stats = {
        "high_density": {
            "n": len(high), "mean_hvi": round(hd_hvi, 3),
            "mean_ac": round(hd_ac, 3), "mean_lst": round(hd_lst, 1),
            "mean_dist_water": round(hd_dist, 0),
        },
        "low_density": {
            "n": len(low), "mean_hvi": round(ld_hvi, 3),
            "mean_ac": round(ld_ac, 3), "mean_lst": round(ld_lst, 1),
            "mean_dist_water": round(ld_dist, 0),
        },
    }

    return {
        "equity_gap_ratio":             round(equity_gap_ratio, 2) if not np.isnan(equity_gap_ratio) else None,
        "cooling_access_equity_score":  round(cooling_access_equity_score, 2) if not np.isnan(cooling_access_equity_score) else None,
        "gini_index":                   round(gini_index, 3),
        "cohort_stats":                 cohort_stats,
    }


# ─── 3×3 quadrant equity grid ────────────────────────────────────────────────

def compute_quadrant_equity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Divide the city bounding box into a 3×3 grid.
    Returns 9-row DataFrame with quadrant_id, lon_range, lat_range,
    mean_hvi, mean_ac, equity_score, label.
    """
    lon_min, lon_max = df["Longitude"].min(), df["Longitude"].max()
    lat_min, lat_max = df["Latitude"].min(),  df["Latitude"].max()

    lon_bins = np.linspace(lon_min, lon_max, 4)
    lat_bins = np.linspace(lat_min, lat_max, 4)

    DIRECTION_LABELS = {
        (0, 0): "SW", (0, 1): "S",  (0, 2): "SE",
        (1, 0): "W",  (1, 1): "C",  (1, 2): "E",
        (2, 0): "NW", (2, 1): "N",  (2, 2): "NE",
    }

    rows = []
    for i in range(3):
        for j in range(3):
            mask = (
                (df["Longitude"] >= lon_bins[j]) & (df["Longitude"] < lon_bins[j + 1]) &
                (df["Latitude"]  >= lat_bins[i]) & (df["Latitude"]  < lat_bins[i + 1])
            )
            sub = df[mask]
            if len(sub) == 0:
                mean_hvi = 0.0; mean_ac = 0.0
            else:
                mean_hvi = float(sub["Final_HVI"].mean())
                mean_ac  = float(sub["Adaptive_Capacity_Score"].mean()) if "Adaptive_Capacity_Score" in sub.columns else 0.0
            equity_score = mean_hvi - mean_ac

            rows.append({
                "quadrant_id":  DIRECTION_LABELS[(i, j)],
                "row":          i,
                "col":          j,
                "lon_range":    f"{lon_bins[j]:.4f}–{lon_bins[j+1]:.4f}",
                "lat_range":    f"{lat_bins[i]:.4f}–{lat_bins[i+1]:.4f}",
                "mean_hvi":     round(mean_hvi, 3),
                "mean_ac":      round(mean_ac, 3),
                "equity_score": round(equity_score, 3),
                "n_cells":      int(len(sub)),
            })

    return pd.DataFrame(rows)


# ─── Equity summary sentence ─────────────────────────────────────────────────

def equity_summary_sentence(city: str, metrics: dict) -> str:
    """Generate an equity summary sentence for the selected city."""
    ratio = metrics.get("equity_gap_ratio")
    access = metrics.get("cooling_access_equity_score")
    if ratio is None or access is None:
        return f"Equity data unavailable for {city}."
    return (
        f"In **{city}**, residents in high-density zones are **{ratio:.1f}×** more heat-vulnerable "
        f"and have **{access:.1f}×** less cooling access than those in low-density areas — "
        f"a structural equity gap requiring policy intervention."
    )
