"""
pages/digital_twin.py — Digital Twin Intervention Sandbox page for the HVI Dashboard.

Provides:
- Full-width clickable scatter_mapbox
- Side panel with zone metrics and mitigation lever sliders
- Before/after HVI comparison with propagation heatmap
- Multi-zone aggregate analysis
- "Apply to City Simulation" integration
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.scenario_engine import (
    SLIDER_DEFS,
    apply_scenario,
    compute_propagation_effect,
)
from utils.theme import get_plotly_template, RISK_COLORS


# ── Risk label helper ────────────────────────────────────────────────────────

def _hvi_to_risk_label(hvi: float) -> str:
    if hvi < 0.4:
        return "Low"
    elif hvi < 0.55:
        return "Moderate"
    elif hvi < 0.7:
        return "High"
    else:
        return "Critical"


# ── Zone display name ────────────────────────────────────────────────────────

def _zone_display(row: pd.Series) -> str:
    return f"({row['Longitude']:.4f}°E, {row['Latitude']:.4f}°N) — HVI {row['Final_HVI']:.3f}"


def render():
    df_city = st.session_state.get("df_city")
    dark = st.session_state.get("dark_mode", False)
    tpl = get_plotly_template(dark)
    params = st.session_state.get("normalization_params", {})

    # ── Branded header ───────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        "<h1>🤖 Digital Twin — Intervention Sandbox</h1>"
        "<p>Click a zone on the map to apply targeted mitigation levers and observe propagation effects.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    # ── Session state init ────────────────────────────────────────────────────
    if "digital_twin_overrides" not in st.session_state:
        st.session_state["digital_twin_overrides"] = {}
    if "selected_zone_coords" not in st.session_state:
        st.session_state["selected_zone_coords"] = None

    overrides: dict = st.session_state["digital_twin_overrides"]
    selected_coords = st.session_state.get("selected_zone_coords")

    # ── Build map ─────────────────────────────────────────────────────────────
    map_sample = df_city.sample(min(5000, len(df_city)), random_state=42)

    lon_c = float(df_city["Longitude"].mean())
    lat_c = float(df_city["Latitude"].mean())

    hover_cols = [
        c for c in ["Final_HVI", "LST_Celsius", "Heat_Risk_Label", "Priority_Score"]
        if c in map_sample.columns
    ]

    fig_map = px.scatter_mapbox(
        map_sample,
        lat="Latitude",
        lon="Longitude",
        color="Final_HVI",
        color_continuous_scale="RdYlGn_r",
        zoom=11,
        center={"lat": lat_c, "lon": lon_c},
        mapbox_style="carto-positron",
        opacity=0.75,
        template=tpl,
        title="Digital Twin — Click a zone to select it",
        hover_data=hover_cols if hover_cols else None,
        range_color=[0.0, 1.0],
    )
    fig_map.update_layout(
        margin=dict(l=0, r=0, t=40, b=0),
        height=500,
        coloraxis_colorbar=dict(title="Final HVI"),
    )

    # Highlight selected zone
    if selected_coords:
        s_lon, s_lat = selected_coords
        fig_map.add_trace(
            go.Scattermapbox(
                lat=[s_lat],
                lon=[s_lon],
                mode="markers",
                marker=dict(size=20, color="yellow", opacity=1.0),
                name="Selected Zone",
                hovertemplate="<b>Selected Zone</b><br>"
                f"Lon: {s_lon:.5f}<br>Lat: {s_lat:.5f}<extra></extra>",
            )
        )

    # Render map with click selection
    event = st.plotly_chart(
        fig_map,
        use_container_width=True,
        on_select="rerun",
        key="dt_map",
    )

    # Handle click event
    if event and hasattr(event, "selection") and event.selection:
        pts = event.selection.get("points", [])
        if pts:
            pt = pts[0]
            clicked_lon = float(pt.get("lon", 0))
            clicked_lat = float(pt.get("lat", 0))
            st.session_state["selected_zone_coords"] = (clicked_lon, clicked_lat)
            selected_coords = (clicked_lon, clicked_lat)

    # ── Side panel when zone is selected ─────────────────────────────────────
    if selected_coords:
        s_lon, s_lat = selected_coords

        # Find nearest point in df_city
        dists = np.sqrt(
            (df_city["Longitude"].values - s_lon) ** 2
            + (df_city["Latitude"].values - s_lat) ** 2
        )
        nearest_idx = int(np.argmin(dists))
        zone_row = df_city.iloc[nearest_idx]
        zone_key = str(nearest_idx)

        st.markdown("---")
        st.subheader(f"📍 Selected Zone: ({s_lon:.4f}°E, {s_lat:.4f}°N)")

        panel_col, lever_col = st.columns([4, 6])

        # ── Zone metrics ─────────────────────────────────────────────────────
        with panel_col:
            st.markdown("**Current Zone Metrics**")
            metric_fields = [
                ("LST_Celsius", "LST (°C)"),
                ("NDVI", "NDVI"),
                ("NDBI", "NDBI"),
                ("Distance_to_Water_Meters", "Dist. to Water (m)"),
                ("Has_Building", "Has Building"),
                ("Has_Road", "Has Road"),
                ("Final_HVI", "Final HVI"),
                ("Heat_Risk_Label", "Heat Risk Label"),
                ("Priority_Score", "Priority Score"),
            ]
            for col_name, label in metric_fields:
                if col_name in zone_row.index:
                    val = zone_row[col_name]
                    if isinstance(val, float):
                        st.metric(label, f"{val:.4f}")
                    else:
                        st.metric(label, str(val))

        # ── Mitigation levers ─────────────────────────────────────────────────
        with lever_col:
            st.markdown("**🎚 Zone Mitigation Levers**")
            zone_overrides = overrides.get(zone_key, {})
            lever_changed = False

            new_zone_overrides = {}
            lever_defs = [
                ("ndvi_increase",     "🌿 Canopy Cover Increase (NDVI Δ)",   0.0, 0.5,   0.01),
                ("cool_roof_rate",    "🏠 Cool-Roof Adoption (%)",            0.0, 100.0, 1.0),
                ("healthcare_access", "🏥 Healthcare Access (Δ)",             0.0, 0.3,   0.01),
                ("dist_water_reduce", "💧 Water Body Proximity (m closer)",   0.0, 500.0, 10.0),
                ("road_albedo",       "🛣 Road Albedo Increase",              0.0, 0.3,   0.01),
                ("building_density",  "🏢 Building Density Reduction",        0.0, 0.3,   0.01),
            ]

            for key, label, lo, hi, step in lever_defs:
                current_val = float(zone_overrides.get(key, lo))
                new_val = st.slider(
                    label,
                    min_value=lo,
                    max_value=hi,
                    value=current_val,
                    step=step,
                    key=f"dt_lever_{zone_key}_{key}",
                )
                new_zone_overrides[key] = new_val
                if new_val != current_val:
                    lever_changed = True

            if lever_changed:
                overrides[zone_key] = new_zone_overrides
                st.session_state["digital_twin_overrides"] = overrides

            # ── Before / After comparison card ───────────────────────────────
            st.markdown("**📊 Before / After Comparison**")

            # Filter to engine-recognised delta keys, mapping healthcare_access → building_density
            engine_keys = set(SLIDER_DEFS.keys())
            filtered_overrides = {}
            for k, v in new_zone_overrides.items():
                if k in engine_keys:
                    filtered_overrides[k] = v
                elif k == "healthcare_access":
                    # healthcare access improvement reduces sensitivity (proxy via building_density)
                    filtered_overrides["building_density"] = filtered_overrides.get("building_density", 0.0) + v

            zone_df = df_city.iloc[[nearest_idx]].copy()
            sim_zone_df = apply_scenario(zone_df, params, filtered_overrides)

            before_hvi = float(zone_row.get("Final_HVI", 0.0))
            after_hvi = float(sim_zone_df["Final_HVI"].iloc[0]) if len(sim_zone_df) > 0 else before_hvi
            hvi_delta = after_hvi - before_hvi

            before_label = _hvi_to_risk_label(before_hvi)
            after_label = _hvi_to_risk_label(after_hvi)

            delta_color = "#27ae60" if hvi_delta <= 0 else "#e74c3c"
            delta_arrow = "▼" if hvi_delta < 0 else ("▲" if hvi_delta > 0 else "→")

            st.markdown(
                f"""
                <div style="background:#1e293b;border-radius:10px;padding:14px;margin-top:8px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div style="text-align:center;">
                            <div style="font-size:0.75rem;color:#94a3b8;text-transform:uppercase;">Before</div>
                            <div style="font-size:1.6rem;font-weight:700;color:#f1f5f9;">{before_hvi:.4f}</div>
                            <div style="font-size:0.8rem;color:{RISK_COLORS.get(before_label,'#94a3b8')};">
                                {before_label}
                            </div>
                        </div>
                        <div style="text-align:center;">
                            <div style="font-size:2rem;font-weight:700;color:{delta_color};">
                                {delta_arrow} {abs(hvi_delta):.4f}
                            </div>
                        </div>
                        <div style="text-align:center;">
                            <div style="font-size:0.75rem;color:#94a3b8;text-transform:uppercase;">After</div>
                            <div style="font-size:1.6rem;font-weight:700;color:#f1f5f9;">{after_hvi:.4f}</div>
                            <div style="font-size:0.8rem;color:{RISK_COLORS.get(after_label,'#94a3b8')};">
                                {after_label}
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ── Propagation effect 3×3 mini heatmap ──────────────────────────
            st.markdown("**🌐 Propagation Effect (3×3 Neighbourhood)**")
            try:
                prop_df = compute_propagation_effect(
                    df_city, nearest_idx, params, filtered_overrides
                )
                if len(prop_df) > 0 and "Final_HVI" in prop_df.columns:
                    # Build a 3×3 grid approximation
                    hvi_vals = prop_df["Final_HVI"].values[:9]
                    grid_size = int(np.ceil(np.sqrt(len(hvi_vals))))
                    # Pad to square
                    pad_len = grid_size * grid_size - len(hvi_vals)
                    hvi_grid = np.append(hvi_vals, [np.nan] * pad_len).reshape(
                        grid_size, grid_size
                    )

                    fig_prop = px.imshow(
                        hvi_grid,
                        color_continuous_scale="RdYlGn_r",
                        zmin=0.0,
                        zmax=1.0,
                        title="Neighbourhood HVI",
                        template=tpl,
                    )
                    fig_prop.update_layout(
                        height=220,
                        margin=dict(t=36, b=10, l=10, r=10),
                        coloraxis_colorbar=dict(title="HVI"),
                    )
                    fig_prop.update_xaxes(showticklabels=False)
                    fig_prop.update_yaxes(showticklabels=False)
                    st.plotly_chart(fig_prop, use_container_width=True)
            except Exception as e:
                st.caption(f"Propagation unavailable: {e}")

            # ── Action buttons ────────────────────────────────────────────────
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button("🌆 Apply to City Simulation", key="dt_apply_city"):
                    # Merge zone overrides into global scenario_deltas
                    global_deltas = st.session_state.get(
                        "scenario_deltas", {k: 0.0 for k in SLIDER_DEFS}
                    )
                    for k, v in filtered_overrides.items():
                        if k in global_deltas:
                            global_deltas[k] = max(global_deltas[k], v)
                    st.session_state["scenario_deltas"] = global_deltas
                    st.session_state["current_page"] = "⚙ Scenario Simulator"
                    st.toast("Zone overrides applied to City Simulation!")
                    st.rerun()

            with btn_col2:
                if st.button("🔄 Reset Zone", key="dt_reset_zone"):
                    if zone_key in overrides:
                        del overrides[zone_key]
                    st.session_state["digital_twin_overrides"] = overrides
                    st.toast("Zone overrides cleared.")
                    st.rerun()

    else:
        st.info("👆 Click on the map to select a zone and apply mitigation levers.")

    # ── Multi-zone analysis ───────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🗂 Multi-Zone Analysis (Top-50 High-HVI Zones)")

    if "Final_HVI" in df_city.columns:
        top50 = df_city.nlargest(50, "Final_HVI").copy().reset_index()
        top50["_display"] = top50.apply(_zone_display, axis=1)
        zone_options = top50["_display"].tolist()

        selected_zones = st.multiselect(
            "Select up to 10 high-HVI zones for aggregate analysis",
            options=zone_options,
            max_selections=10,
            key="dt_multizone_select",
        )

        if selected_zones:
            selected_rows = top50[top50["_display"].isin(selected_zones)]
            selected_indices = selected_rows["index"].tolist()

            # Collect all overrides for selected zones and compute aggregate delta
            agg_hvi_before = []
            agg_hvi_after = []

            for idx in selected_indices:
                z_key = str(idx)
                z_overrides = overrides.get(z_key, {})
                z_filtered = {k: v for k, v in z_overrides.items() if k in SLIDER_DEFS}
                zone_df_single = df_city.iloc[[idx]].copy()
                before_val = float(zone_df_single["Final_HVI"].iloc[0])
                agg_hvi_before.append(before_val)

                if z_filtered:
                    sim_single = apply_scenario(zone_df_single, params, z_filtered)
                    after_val = float(sim_single["Final_HVI"].iloc[0]) if len(sim_single) > 0 else before_val
                else:
                    after_val = before_val
                agg_hvi_after.append(after_val)

            mean_before = float(np.mean(agg_hvi_before)) if agg_hvi_before else 0.0
            mean_after = float(np.mean(agg_hvi_after)) if agg_hvi_after else 0.0
            aggregate_delta = mean_before - mean_after

            mz_col1, mz_col2, mz_col3 = st.columns(3)
            with mz_col1:
                st.metric("Zones Selected", len(selected_zones))
            with mz_col2:
                st.metric("Mean HVI (Before)", f"{mean_before:.4f}")
            with mz_col3:
                delta_sign = "▼" if aggregate_delta >= 0 else "▲"
                st.metric(
                    "Aggregate Mean HVI Reduction",
                    f"{delta_sign} {abs(aggregate_delta):.4f}",
                )
    else:
        st.info("Final_HVI column not available for multi-zone analysis.")
