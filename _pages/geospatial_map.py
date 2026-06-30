"""
pages/geospatial_map.py — Geospatial Map page for the HVI Dashboard.

Provides an interactive map with:
- Layer switching (HVI, LST, NDVI, NDBI, Building/Road Density, etc.)
- Region selection via bounding box
- Density heatmap overlay
- Cooling Access layer with ConvexHull desert detection
- Heat Pulse diurnal animation
- Split View with Pearson correlation
- pydeck HexagonLayer toggle
- 3D Heat Surface via scipy/plotly
- Click-to-select zone with Persona Generator
- Model Confidence opacity mapping
- Mini stats panel
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.theme import get_plotly_template, RISK_COLORS
from utils.persona_engine import generate_persona, classify_zone

# ─── Constants ────────────────────────────────────────────────────────────────

LAYER_OPTIONS = [
    "HVI Layer",
    "LST Layer",
    "NDVI Layer",
    "NDBI Layer",
    "Building Density Layer",
    "Road Density Layer",
    "Heat Risk Layer",
    "Priority Score Layer",
    "Density Heatmap Overlay",
    "Cooling Access Layer",
    "Model Confidence Layer",
]

LAYER_COL_MAP = {
    "HVI Layer":              "Final_HVI",
    "LST Layer":              "LST_Celsius",
    "NDVI Layer":             "NDVI",
    "NDBI Layer":             "NDBI",
    "Building Density Layer": "Has_Building",
    "Road Density Layer":     "Has_Road",
    "Heat Risk Layer":        "Heat_Risk_Label",
    "Priority Score Layer":   "Priority_Score",
    "Density Heatmap Overlay": "Final_HVI",
    "Cooling Access Layer":   "Distance_to_Water_Meters",
    "Model Confidence Layer": "Prediction_Uncertainty",
}

MAX_PLOT_PTS = 5000


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _downsample(df: pd.DataFrame, n: int = MAX_PLOT_PTS) -> pd.DataFrame:
    """Random downsample for rendering; preserve full df for statistics."""
    if len(df) <= n:
        return df
    return df.sample(n, random_state=42)


def _auto_center_zoom(df: pd.DataFrame) -> tuple[dict, float]:
    """Compute map center and zoom level from lat/lon bounds with 10 % padding."""
    lon_min, lon_max = df["Longitude"].min(), df["Longitude"].max()
    lat_min, lat_max = df["Latitude"].min(), df["Latitude"].max()
    pad_lon = (lon_max - lon_min) * 0.10
    pad_lat = (lat_max - lat_min) * 0.10
    center = {
        "lat": (lat_min + lat_max) / 2,
        "lon": (lon_min + lon_max) / 2,
    }
    # Approx zoom: wider bbox → lower zoom
    span = max(lon_max - lon_min + 2 * pad_lon,
               lat_max - lat_min + 2 * pad_lat)
    zoom = float(np.clip(np.log2(360 / span) - 1, 8, 16))
    return center, zoom


def _get_color_col(df: pd.DataFrame, layer: str) -> str | None:
    """Return the color column for the given layer if present in df."""
    col = LAYER_COL_MAP.get(layer)
    if col and col in df.columns:
        return col
    # Fall back to Final_HVI
    return "Final_HVI" if "Final_HVI" in df.columns else None


def _apply_bbox_filter(df: pd.DataFrame,
                       lon_min: float, lon_max: float,
                       lat_min: float, lat_max: float) -> pd.DataFrame:
    """Filter dataframe to the bounding box."""
    mask = (
        (df["Longitude"] >= lon_min) & (df["Longitude"] <= lon_max) &
        (df["Latitude"]  >= lat_min) & (df["Latitude"]  <= lat_max)
    )
    return df[mask]


def _bbox_area_km2(lon_min: float, lon_max: float,
                   lat_min: float, lat_max: float) -> float:
    """Approximate bounding-box area in km²."""
    lat_c = (lat_min + lat_max) / 2
    km_per_deg_lon = 111.32 * np.cos(np.radians(lat_c))
    km_per_deg_lat = 110.574
    return (lon_max - lon_min) * km_per_deg_lon * (lat_max - lat_min) * km_per_deg_lat


def _classify_cooling_access(dist: float) -> str:
    if dist < 200:
        return "Well-Served"
    elif dist <= 800:
        return "Underserved"
    else:
        return "Isolated"


# ─── Sidebar controls ────────────────────────────────────────────────────────

def _render_sidebar(df: pd.DataFrame) -> tuple[str, float, float, float, float,
                                               bool, bool, bool, bool, bool]:
    """
    Render sidebar controls. Returns:
    (layer, lon_min, lon_max, lat_min, lat_max,
     show_heat_pulse, show_split, show_pydeck, show_3d, show_heatmap_overlay)
    """
    # ── Map Layers expander ──────────────────────────────────────────────────
    with st.sidebar.expander("🗺 Map Layers", expanded=True):
        current_layer = st.session_state.get("map_layer", "HVI Layer")
        idx = LAYER_OPTIONS.index(current_layer) if current_layer in LAYER_OPTIONS else 0
        layer = st.selectbox(
            "Active Layer",
            LAYER_OPTIONS,
            index=idx,
            key="sidebar_layer_select",
        )
        st.session_state["map_layer"] = layer

    # ── Region Selection expander ────────────────────────────────────────────
    lon_full_min = float(df["Longitude"].min())
    lon_full_max = float(df["Longitude"].max())
    lat_full_min = float(df["Latitude"].min())
    lat_full_max = float(df["Latitude"].max())

    with st.sidebar.expander("📐 Region Selection", expanded=False):
        lon_min = st.number_input("Min Longitude", value=lon_full_min,
                                  min_value=lon_full_min, max_value=lon_full_max,
                                  format="%.5f", key="bbox_lon_min")
        lon_max = st.number_input("Max Longitude", value=lon_full_max,
                                  min_value=lon_full_min, max_value=lon_full_max,
                                  format="%.5f", key="bbox_lon_max")
        lat_min = st.number_input("Min Latitude", value=lat_full_min,
                                  min_value=lat_full_min, max_value=lat_full_max,
                                  format="%.5f", key="bbox_lat_min")
        lat_max = st.number_input("Max Latitude", value=lat_full_max,
                                  min_value=lat_full_min, max_value=lat_full_max,
                                  format="%.5f", key="bbox_lat_max")

    # ── Advanced toggles ─────────────────────────────────────────────────────
    with st.sidebar.expander("⚙ Advanced Views", expanded=False):
        show_heat_pulse = st.toggle("🔥 Heat Pulse Animation", value=False,
                                    key="toggle_heat_pulse")
        show_split      = st.toggle("↔ Split View",           value=False,
                                    key="toggle_split_view")
        show_pydeck     = st.toggle("🗼 pydeck GIS (HexLayer)", value=False,
                                    key="toggle_pydeck")
        show_3d         = st.toggle("🌐 3D Heat Surface",      value=False,
                                    key="toggle_3d_surface")

    show_heatmap_overlay = (layer == "Density Heatmap Overlay")

    return (layer, lon_min, lon_max, lat_min, lat_max,
            show_heat_pulse, show_split, show_pydeck, show_3d,
            show_heatmap_overlay)


# ─── Primary scatter_mapbox ───────────────────────────────────────────────────

def _build_scatter_mapbox(df_plot: pd.DataFrame, color_col: str,
                          center: dict, zoom: float, tpl: str) -> go.Figure:
    """Build the primary scatter_mapbox figure."""
    hover_cols = []
    for c in ["Final_HVI", "Exposure_Score", "Sensitivity_Score",
               "Adaptive_Capacity_Score", "Predicted_LST", "Heat_Risk_Label"]:
        if c in df_plot.columns:
            hover_cols.append(c)

    fig = px.scatter_mapbox(
        df_plot,
        lat="Latitude",
        lon="Longitude",
        color=color_col,
        color_continuous_scale="RdYlGn_r",
        hover_data=hover_cols if hover_cols else None,
        zoom=zoom,
        center=center,
        mapbox_style="carto-positron",
        opacity=0.75,
        template=tpl,
        title=f"Layer: {st.session_state.get('map_layer', 'HVI Layer')}",
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=36, b=0),
        height=550,
        coloraxis_colorbar=dict(title=color_col.replace("_", " ")),
    )
    return fig


def _add_point_calc_pin(fig: go.Figure) -> None:
    """Add a distinct pin marker for point_calc_coords."""
    coords = st.session_state.get("point_calc_coords")
    if coords is None:
        return
    lon, lat = coords
    fig.add_trace(go.Scattermapbox(
        lat=[lat],
        lon=[lon],
        mode="markers+text",
        marker=dict(size=18, color="gold", symbol="star"),
        text=["📍 Calc Point"],
        textposition="top right",
        name="Point Calculator",
        hovertemplate=f"<b>Point Calculator</b><br>Lon: {lon:.5f}<br>Lat: {lat:.5f}<extra></extra>",
    ))


# ─── Density heatmap overlay ──────────────────────────────────────────────────

def _render_density_heatmap(df_plot: pd.DataFrame,
                             center: dict, zoom: float, tpl: str) -> None:
    """Render density_mapbox overlay (Final_HVI, Hot colorscale, radius=15)."""
    if "Final_HVI" not in df_plot.columns:
        st.info("Final_HVI column not available for density overlay.")
        return

    fig = px.density_mapbox(
        df_plot,
        lat="Latitude",
        lon="Longitude",
        z="Final_HVI",
        radius=15,
        zoom=zoom,
        center=center,
        mapbox_style="carto-positron",
        color_continuous_scale="Hot",
        template=tpl,
        title="Density Heatmap — Final HVI",
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=36, b=0),
        height=550,
    )
    st.plotly_chart(fig, use_container_width=True)


# ─── Cooling Access layer ─────────────────────────────────────────────────────

def _render_cooling_access(df: pd.DataFrame, df_plot: pd.DataFrame,
                            center: dict, zoom: float, tpl: str) -> None:
    """
    Classify Distance_to_Water into Well-Served/Underserved/Isolated.
    Show stacked bar KPI, detect Cooling Deserts with ConvexHull,
    and render Scattermapbox polygon + gold star for recommended new cooling point.
    """
    dist_col = "Distance_to_Water_Meters"
    if dist_col not in df.columns:
        st.warning("Distance_to_Water_Meters column not found.")
        return

    # ── Classify all points ──────────────────────────────────────────────────
    df_full = df.copy()
    df_full["Cooling_Category"] = df_full[dist_col].apply(_classify_cooling_access)

    cat_counts = df_full["Cooling_Category"].value_counts().reindex(
        ["Well-Served", "Underserved", "Isolated"], fill_value=0
    )

    # ── Stacked bar KPI ──────────────────────────────────────────────────────
    st.markdown("#### 🌊 Cooling Access Classification")
    kpi_cols = st.columns(3)
    colors = {"Well-Served": "#27ae60", "Underserved": "#f39c12", "Isolated": "#e74c3c"}
    for col_ui, cat in zip(kpi_cols, ["Well-Served", "Underserved", "Isolated"]):
        pct = cat_counts[cat] / max(len(df_full), 1) * 100
        with col_ui:
            st.metric(cat, f"{cat_counts[cat]:,}", f"{pct:.1f}%")

    # Stacked bar chart
    fig_bar = go.Figure(data=[
        go.Bar(name=cat, x=["City"], y=[cat_counts[cat]], marker_color=colors[cat])
        for cat in ["Well-Served", "Underserved", "Isolated"]
    ])
    fig_bar.update_layout(
        barmode="stack", height=200,
        margin=dict(l=0, r=0, t=20, b=20),
        legend=dict(orientation="h"),
        template=tpl,
        title="Cooling Access Distribution",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Cooling Desert detection ──────────────────────────────────────────────
    # Cooling Desert: Has_Building == 1 AND Distance_to_Water_Meters > 800
    if "Has_Building" in df_full.columns:
        desert_mask = (df_full["Has_Building"] == 1) & (df_full[dist_col] > 800)
        desert_df = df_full[desert_mask]
        desert_count = int(desert_mask.sum())

        st.metric("🏚 Cooling Deserts", f"{desert_count:,}",
                  help="Zones with buildings but no cooling access within 800 m")

        # ── Build scatter map with cooling access coloring ───────────────────
        df_plot_ca = _downsample(df_full, MAX_PLOT_PTS)

        # Map category to numeric for colorscale
        cat_num_map = {"Well-Served": 0, "Underserved": 1, "Isolated": 2}
        df_plot_ca = df_plot_ca.copy()
        df_plot_ca["_cat_num"] = df_plot_ca["Cooling_Category"].map(cat_num_map)

        fig_ca = px.scatter_mapbox(
            df_plot_ca,
            lat="Latitude", lon="Longitude",
            color="Cooling_Category",
            color_discrete_map=colors,
            zoom=zoom, center=center,
            mapbox_style="carto-positron",
            opacity=0.7,
            template=tpl,
            title="Cooling Access Layer",
            hover_data=[dist_col] if dist_col in df_plot_ca.columns else None,
        )
        fig_ca.update_layout(margin=dict(l=0, r=0, t=36, b=0), height=500)

        # ConvexHull polygon around Cooling Deserts
        if desert_count >= 4:
            try:
                from scipy.spatial import ConvexHull
                pts = desert_df[["Longitude", "Latitude"]].values
                hull = ConvexHull(pts)
                hull_lons = pts[hull.vertices, 0].tolist()
                hull_lats = pts[hull.vertices, 1].tolist()
                # Close polygon
                hull_lons.append(hull_lons[0])
                hull_lats.append(hull_lats[0])
                fig_ca.add_trace(go.Scattermapbox(
                    lat=hull_lats,
                    lon=hull_lons,
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(231, 76, 60, 0.15)",
                    line=dict(color="#e74c3c", width=2),
                    name="Cooling Desert Zone",
                    hovertemplate="<b>Cooling Desert</b><extra></extra>",
                ))

                # Gold star: recommended new cooling point = centroid of hull
                rec_lon = float(np.mean(pts[hull.vertices, 0]))
                rec_lat = float(np.mean(pts[hull.vertices, 1]))
                fig_ca.add_trace(go.Scattermapbox(
                    lat=[rec_lat],
                    lon=[rec_lon],
                    mode="markers+text",
                    marker=dict(size=20, color="gold", symbol="star"),
                    text=["⭐ Recommended"],
                    textposition="top right",
                    name="Recommended Cooling Point",
                    hovertemplate=(
                        f"<b>Recommended New Cooling Point</b><br>"
                        f"Lon: {rec_lon:.5f}<br>Lat: {rec_lat:.5f}<extra></extra>"
                    ),
                ))
            except Exception:
                pass  # < 4 desert points or degenerate hull

        st.plotly_chart(fig_ca, use_container_width=True)


# ─── Heat Pulse diurnal animation ────────────────────────────────────────────

def _render_heat_pulse(df: pd.DataFrame, center: dict, zoom: float, tpl: str) -> None:
    """
    Pre-compute 24 diurnal frames using:
        LST_t = LST_base + amplitude * sin(π * (hour - 4) / 12)
    Render px.scatter_mapbox with animation_frame="hour".
    Show clock badge, peak danger hour callout, speed control.
    """
    if "LST_Celsius" not in df.columns:
        st.warning("LST_Celsius column required for Heat Pulse.")
        return

    st.markdown("#### 🔥 Heat Pulse — 24-Hour Diurnal Animation")

    # Speed control
    speed_ms = st.select_slider(
        "Animation Speed (ms/frame)",
        options=[200, 400, 600, 1000, 1500],
        value=600,
        key="heat_pulse_speed",
    )

    df_base = _downsample(df, 2000)  # fewer pts for animation performance
    amplitude = 4.0  # °C diurnal amplitude

    # Pre-compute frames
    frames_list = []
    for hour in range(24):
        df_h = df_base.copy()
        df_h["LST_t"] = df_h["LST_Celsius"] + amplitude * np.sin(
            np.pi * (hour - 4) / 12
        )
        df_h["hour"] = hour
        df_h["hour_label"] = f"{hour:02d}:00"
        frames_list.append(df_h)

    df_anim = pd.concat(frames_list, ignore_index=True)

    # Peak danger hour: hour with max mean LST_t
    hourly_mean = (
        df_anim.groupby("hour")["LST_t"].mean()
    )
    peak_hour = int(hourly_mean.idxmax())

    col_map, col_info = st.columns([3, 1])
    with col_info:
        st.markdown(
            f"""
            <div style="background:#1a1a2e;color:white;padding:12px;
                        border-radius:8px;text-align:center;margin-bottom:8px;">
                <div style="font-size:2rem;">🕐</div>
                <div style="font-size:1.1rem;font-weight:700;">Clock</div>
                <div style="font-size:0.85rem;opacity:0.8;">Animate ↓</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style="background:#7f1d1d;color:white;padding:10px;
                        border-radius:8px;text-align:center;">
                <div style="font-size:0.8rem;font-weight:600;text-transform:uppercase;">
                    Peak Danger</div>
                <div style="font-size:1.5rem;font-weight:700;">
                    {peak_hour:02d}:00</div>
                <div style="font-size:0.75rem;opacity:0.8;">
                    {hourly_mean[peak_hour]:.1f}°C avg</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_map:
        fig_pulse = px.scatter_mapbox(
            df_anim,
            lat="Latitude",
            lon="Longitude",
            color="LST_t",
            animation_frame="hour_label",
            color_continuous_scale="Hot",
            zoom=zoom,
            center=center,
            mapbox_style="carto-positron",
            opacity=0.7,
            template=tpl,
            title="Heat Pulse — Diurnal LST (°C)",
            hover_data=["LST_t", "hour_label"],
            range_color=[
                float(df_anim["LST_t"].min()),
                float(df_anim["LST_t"].max()),
            ],
        )
        fig_pulse.update_layout(
            margin=dict(l=0, r=0, t=36, b=0),
            height=480,
            coloraxis_colorbar=dict(title="LST (°C)"),
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "y": 1.05, "x": 0.5,
                "xanchor": "center",
                "buttons": [
                    {"label": "▶ Play",  "method": "animate",
                     "args": [None, {"frame": {"duration": speed_ms}, "fromcurrent": True}]},
                    {"label": "⏸ Pause", "method": "animate",
                     "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}]},
                ],
            }],
        )
        st.plotly_chart(fig_pulse, use_container_width=True)


# ─── Split View ───────────────────────────────────────────────────────────────

def _render_split_view(df: pd.DataFrame, center: dict, zoom: float, tpl: str) -> None:
    """Two-column layout with independent layer selects, Pearson correlation."""
    st.markdown("#### ↔ Split View — Layer Comparison")

    left_layer  = st.session_state.get("split_left_layer",  "HVI Layer")
    right_layer = st.session_state.get("split_right_layer", "LST Layer")

    col_left_sel, col_right_sel = st.columns(2)
    with col_left_sel:
        left_layer = st.selectbox(
            "Left Layer", LAYER_OPTIONS,
            index=LAYER_OPTIONS.index(left_layer) if left_layer in LAYER_OPTIONS else 0,
            key="split_left_select",
        )
        st.session_state["split_left_layer"] = left_layer
    with col_right_sel:
        right_layer = st.selectbox(
            "Right Layer", LAYER_OPTIONS,
            index=LAYER_OPTIONS.index(right_layer) if right_layer in LAYER_OPTIONS else 1,
            key="split_right_select",
        )
        st.session_state["split_right_layer"] = right_layer

    df_plot = _downsample(df, MAX_PLOT_PTS)

    left_col  = _get_color_col(df_plot, left_layer)
    right_col = _get_color_col(df_plot, right_layer)

    col_map_l, col_map_r = st.columns(2)

    for col_ui, layer, color_col in [
        (col_map_l, left_layer,  left_col),
        (col_map_r, right_layer, right_col),
    ]:
        with col_ui:
            if color_col:
                fig = px.scatter_mapbox(
                    df_plot,
                    lat="Latitude", lon="Longitude",
                    color=color_col,
                    color_continuous_scale="RdYlGn_r",
                    zoom=zoom, center=center,
                    mapbox_style="carto-positron",
                    opacity=0.75,
                    template=tpl,
                    title=layer,
                )
                fig.update_layout(
                    margin=dict(l=0, r=0, t=36, b=0),
                    height=420,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(f"Column not available for {layer}.")

    # Pearson correlation between the two selected columns
    if left_col and right_col and left_col in df.columns and right_col in df.columns:
        sub = df[[left_col, right_col]].dropna()
        if len(sub) > 10:
            corr = float(sub[left_col].corr(sub[right_col]))
            corr_color = "#27ae60" if abs(corr) > 0.7 else (
                "#f39c12" if abs(corr) > 0.4 else "#e74c3c"
            )
            st.markdown(
                f'<div style="text-align:center;padding:10px;background:{corr_color};'
                f'color:white;border-radius:8px;font-weight:700;font-size:1.1rem;">'
                f'Pearson r = {corr:.3f} &nbsp;|&nbsp; '
                f'{left_col.replace("_"," ")} vs {right_col.replace("_"," ")}'
                f'</div>',
                unsafe_allow_html=True,
            )


# ─── pydeck GIS — HexagonLayer ────────────────────────────────────────────────

def _render_pydeck(df: pd.DataFrame) -> None:
    """Render pydeck HexagonLayer (radius=50, elevation_scale=500)."""
    try:
        import pydeck as pdk  # lazy import — pydeck is optional
    except ImportError:
        st.warning("pydeck is not installed. Run: pip install pydeck")
        return

    st.markdown("#### 🗼 pydeck — HexagonLayer GIS")

    df_pdk = _downsample(df, MAX_PLOT_PTS)[["Longitude", "Latitude"]].dropna()
    df_pdk = df_pdk.rename(columns={"Longitude": "lon", "Latitude": "lat"})

    layer = pdk.Layer(
        "HexagonLayer",
        data=df_pdk,
        get_position=["lon", "lat"],
        radius=50,
        elevation_scale=500,
        elevation_range=[0, 1000],
        pickable=True,
        extruded=True,
        coverage=1,
    )

    center = st.session_state.get("map_center", {"lat": 30.72, "lon": 76.77})
    view_state = pdk.ViewState(
        longitude=center["lon"],
        latitude=center["lat"],
        zoom=12,
        pitch=50,
        bearing=0,
    )

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={"text": "Count: {elevationValue}"},
        map_style="light",
    )
    st.pydeck_chart(deck)


# ─── 3D Heat Surface ──────────────────────────────────────────────────────────

def _render_3d_surface(df: pd.DataFrame, tpl: str) -> None:
    """
    scipy.interpolate.griddata cubic on 200×200 grid → go.Surface (Hot colorscale).
    Mean-LST baseline plane. Falls back to linear on QhullError.
    """
    try:
        from scipy.interpolate import griddata
        from scipy.spatial import QhullError  # type: ignore
    except ImportError:
        st.warning("scipy is not installed. Run: pip install scipy")
        return

    if "LST_Celsius" not in df.columns:
        st.warning("LST_Celsius column required for 3D surface.")
        return

    st.markdown("#### 🌐 3D Heat Surface")

    df_s = df[["Longitude", "Latitude", "LST_Celsius"]].dropna()
    df_s = _downsample(df_s, 8000)  # griddata memory budget

    lon_arr = df_s["Longitude"].values
    lat_arr = df_s["Latitude"].values
    lst_arr = df_s["LST_Celsius"].values

    grid_lon = np.linspace(lon_arr.min(), lon_arr.max(), 200)
    grid_lat = np.linspace(lat_arr.min(), lat_arr.max(), 200)
    grid_lon2d, grid_lat2d = np.meshgrid(grid_lon, grid_lat)

    try:
        grid_z = griddata(
            (lon_arr, lat_arr), lst_arr,
            (grid_lon2d, grid_lat2d),
            method="cubic",
        )
    except Exception:
        # QhullError or numerical issue — fall back to linear
        try:
            grid_z = griddata(
                (lon_arr, lat_arr), lst_arr,
                (grid_lon2d, grid_lat2d),
                method="linear",
            )
        except Exception as e:
            st.error(f"3D surface interpolation failed: {e}")
            return

    mean_lst = float(np.nanmean(lst_arr))
    grid_z_filled = np.where(np.isnan(grid_z), mean_lst, grid_z)

    # Baseline plane at mean LST
    baseline = np.full_like(grid_z_filled, mean_lst)

    fig3d = go.Figure()
    fig3d.add_trace(go.Surface(
        z=grid_z_filled,
        x=grid_lon2d,
        y=grid_lat2d,
        colorscale="Hot",
        name="LST Surface",
        showscale=True,
        colorbar=dict(title="LST (°C)"),
        opacity=0.9,
    ))
    fig3d.add_trace(go.Surface(
        z=baseline,
        x=grid_lon2d,
        y=grid_lat2d,
        colorscale=[[0, "rgba(100,100,200,0.3)"], [1, "rgba(100,100,200,0.3)"]],
        name=f"Mean LST ({mean_lst:.1f}°C)",
        showscale=False,
        opacity=0.25,
    ))

    fig3d.update_layout(
        scene=dict(
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            zaxis_title="LST (°C)",
        ),
        title=f"3D Land Surface Temperature — Mean {mean_lst:.1f}°C",
        height=580,
        margin=dict(l=0, r=0, t=40, b=0),
        template=tpl,
    )
    st.plotly_chart(fig3d, use_container_width=True)


# ─── Model Confidence layer ───────────────────────────────────────────────────

def _apply_model_confidence(df_plot: pd.DataFrame,
                             center: dict, zoom: float, tpl: str) -> go.Figure:
    """
    Map Prediction_Uncertainty to marker opacity:
      top tercile    (highest uncertainty) → opacity 0.25
      middle tercile                       → opacity 0.60
      bottom tercile (lowest uncertainty)  → opacity 1.00
    """
    unc_col = "Prediction_Uncertainty"
    if unc_col not in df_plot.columns:
        st.info("Prediction_Uncertainty column not found; showing standard HVI map.")
        color_col = _get_color_col(df_plot, "HVI Layer") or "Final_HVI"
        return _build_scatter_mapbox(df_plot, color_col, center, zoom, tpl)

    df_mc = df_plot.copy()
    p33 = df_mc[unc_col].quantile(0.33)
    p66 = df_mc[unc_col].quantile(0.66)

    def _opacity(u: float) -> float:
        if u <= p33:
            return 1.00
        elif u <= p66:
            return 0.60
        else:
            return 0.25

    df_mc["_opacity"] = df_mc[unc_col].apply(_opacity)

    # Build three separate traces per opacity tier
    fig = go.Figure()
    tiers = [(1.00, "High Confidence"), (0.60, "Medium Confidence"), (0.25, "Low Confidence")]
    for opacity, label in tiers:
        sub = df_mc[df_mc["_opacity"] == opacity]
        if len(sub) == 0:
            continue
        hvi_norm = sub["Final_HVI"] if "Final_HVI" in sub.columns else None
        fig.add_trace(go.Scattermapbox(
            lat=sub["Latitude"],
            lon=sub["Longitude"],
            mode="markers",
            marker=dict(
                size=6,
                opacity=opacity,
                color=hvi_norm,
                colorscale="RdYlGn_r",
                cmin=0, cmax=1,
                showscale=(opacity == 1.00),
                colorbar=dict(title="Final HVI") if opacity == 1.00 else None,
            ),
            name=label,
            hovertemplate=(
                f"<b>{label}</b><br>"
                "Lat: %{lat:.4f}<br>Lon: %{lon:.4f}<extra></extra>"
            ),
        ))

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            center=center,
            zoom=zoom,
        ),
        margin=dict(l=0, r=0, t=36, b=0),
        height=550,
        title="Model Confidence Layer (opacity = certainty)",
        template=tpl,
    )
    return fig


# ─── Click detection + Persona Generator ─────────────────────────────────────

def _handle_click_selection(event_data: dict, df: pd.DataFrame) -> None:
    """
    Parse plotly on_select event, store zone coords, trigger Persona Generator.
    """
    try:
        pts = event_data.get("points", [])
        if not pts:
            return
        pt = pts[0]
        lon = float(pt.get("lon", 0))
        lat = float(pt.get("lat", 0))
        st.session_state["selected_zone_coords"] = (lon, lat)

        # Find nearest row in df
        dists = np.sqrt(
            (df["Longitude"].values - lon) ** 2 +
            (df["Latitude"].values  - lat) ** 2
        )
        nearest_idx = int(np.argmin(dists))
        row = df.iloc[nearest_idx]

        city_stats = {
            "mean_lst": float(df["LST_Celsius"].mean()) if "LST_Celsius" in df.columns else 0.0,
        }
        persona = generate_persona(row, city_stats)
        _render_persona_card(persona)
    except Exception:
        pass


def _render_persona_card(persona: dict) -> None:
    """Display the Persona Generator card."""
    if not persona:
        return
    scores = persona.get("scores", {})
    st.markdown("---")
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,#1a1a2e,#16213e);
                    color:white;padding:20px;border-radius:12px;margin-top:8px;">
            <div style="font-size:1.3rem;font-weight:700;margin-bottom:4px;">
                {persona.get("urgency_icon","")} {persona.get("title","")}
            </div>
            <div style="font-size:0.9rem;opacity:0.75;margin-bottom:12px;">
                {persona.get("urgency_label","")}
            </div>
            <p style="font-size:0.85rem;line-height:1.6;opacity:0.9;">
                {persona.get("narrative","")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if scores:
        s_cols = st.columns(len(scores))
        for col_ui, (k, v) in zip(s_cols, scores.items()):
            with col_ui:
                st.metric(k.replace("_", " "), f"{v:.3f}")

    if "ml_recommendation" in persona:
        st.info(f"💡 {persona['ml_recommendation']}")


# ─── Mini stats panel ─────────────────────────────────────────────────────────

def _render_mini_stats(df: pd.DataFrame, df_region: pd.DataFrame,
                        lon_min: float, lon_max: float,
                        lat_min: float, lat_max: float) -> None:
    """Bounding box area (km²), grid cell count, mean HVI for region."""
    area_km2 = _bbox_area_km2(lon_min, lon_max, lat_min, lat_max)
    n_cells  = len(df_region)
    mean_hvi = float(df_region["Final_HVI"].mean()) if "Final_HVI" in df_region.columns and n_cells > 0 else 0.0

    st.markdown("---")
    st.markdown("#### 📊 Region Stats")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Bounding Box Area", f"{area_km2:.2f} km²")
    with c2:
        st.metric("Grid Cells in Region", f"{n_cells:,}")
    with c3:
        st.metric("Mean HVI (Region)", f"{mean_hvi:.3f}")


# ─── Main render() entry point ────────────────────────────────────────────────

def render() -> None:
    """Main entry point for the Geospatial Map page."""
    df_city = st.session_state.get("df_city")
    dark    = st.session_state.get("dark_mode", False)
    tpl     = get_plotly_template(dark)

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    # ── Sidebar ──────────────────────────────────────────────────────────────
    (
        layer,
        lon_min, lon_max, lat_min, lat_max,
        show_heat_pulse, show_split, show_pydeck, show_3d,
        show_heatmap_overlay,
    ) = _render_sidebar(df_city)

    # ── Page header ──────────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        '<h1>🗺 Geospatial Heat Vulnerability Map</h1>'
        '<p>Spatial distribution of Heat Vulnerability Index across the city grid</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Apply bounding-box filter ─────────────────────────────────────────────
    df_region = _apply_bbox_filter(df_city, lon_min, lon_max, lat_min, lat_max)
    if len(df_region) == 0:
        st.warning("No data points in the selected region. Adjust the bounding box.")
        return

    # ── Auto-center / zoom ───────────────────────────────────────────────────
    center, zoom = _auto_center_zoom(df_region)
    st.session_state["map_center"] = center
    st.session_state["map_zoom"]   = zoom

    # ── Downsample for rendering (preserve df_region for stats) ──────────────
    df_plot = _downsample(df_region, MAX_PLOT_PTS)

    # ── Primary map or special layers ────────────────────────────────────────
    if layer == "Cooling Access Layer":
        _render_cooling_access(df_region, df_plot, center, zoom, tpl)

    elif layer == "Density Heatmap Overlay":
        _render_density_heatmap(df_plot, center, zoom, tpl)

    elif layer == "Model Confidence Layer":
        fig = _apply_model_confidence(df_plot, center, zoom, tpl)
        _add_point_calc_pin(fig)
        event = st.plotly_chart(fig, use_container_width=True, on_select="rerun",
                                 key="main_map_confidence")
        if event and hasattr(event, "selection") and event.selection:
            _handle_click_selection(event.selection, df_region)

    else:
        # Standard scatter_mapbox
        color_col = _get_color_col(df_plot, layer)
        if color_col is None:
            st.warning(f"Column for layer '{layer}' not found in dataset. Showing Final_HVI.")
            color_col = "Final_HVI"

        fig = _build_scatter_mapbox(df_plot, color_col, center, zoom, tpl)
        _add_point_calc_pin(fig)

        # Click detection with on_select="rerun"
        event = st.plotly_chart(fig, use_container_width=True, on_select="rerun",
                                 key="main_map_primary")
        if event and hasattr(event, "selection") and event.selection:
            _handle_click_selection(event.selection, df_region)

    # ── Show selected zone persona ────────────────────────────────────────────
    sel_coords = st.session_state.get("selected_zone_coords")
    if sel_coords and layer not in ("Cooling Access Layer",
                                    "Density Heatmap Overlay",
                                    "Model Confidence Layer"):
        lon_s, lat_s = sel_coords
        dists = np.sqrt(
            (df_region["Longitude"].values - lon_s) ** 2 +
            (df_region["Latitude"].values  - lat_s) ** 2
        )
        row = df_region.iloc[int(np.argmin(dists))]
        city_stats = {
            "mean_lst": float(df_region["LST_Celsius"].mean())
            if "LST_Celsius" in df_region.columns else 0.0,
        }
        persona = generate_persona(row, city_stats)
        _render_persona_card(persona)

    # ── Advanced views ────────────────────────────────────────────────────────
    if show_heat_pulse:
        _render_heat_pulse(df_region, center, zoom, tpl)

    if show_split:
        _render_split_view(df_region, center, zoom, tpl)

    if show_pydeck:
        _render_pydeck(df_region)

    if show_3d:
        _render_3d_surface(df_region, tpl)

    # ── Mini stats panel ──────────────────────────────────────────────────────
    _render_mini_stats(df_city, df_region, lon_min, lon_max, lat_min, lat_max)
