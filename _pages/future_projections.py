"""
pages/future_projections.py — Future Projections: 30-Year Urbanization Scenario Simulator.
"""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.hvi_compute import compute_sub_indices, compute_final_hvi, compute_normalization_params
from utils.theme import get_plotly_template, kpi_card_html


def render():
    df_city = st.session_state.get("df_city")
    dark = st.session_state.get("dark_mode", False)
    tpl = get_plotly_template(dark)
    params = st.session_state.get("normalization_params", {})

    # ── Branded header ───────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        "<h1>🔮 Future Projections — 30-Year Urbanization Scenarios</h1>"
        "<p>Simulate NDBI growth, NDVI decay, and water encroachment trajectories from 2024 to 2054.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    if not params:
        params = compute_normalization_params(df_city)

    # ── Sidebar sliders ──────────────────────────────────────────────────────
    st.sidebar.subheader("🔮 Projection Parameters")
    ndbi_growth = st.sidebar.slider(
        "NDBI Growth Rate (per year)",
        min_value=0.001, max_value=0.015, value=0.005, step=0.001,
        help="Annual increase in built-up index (BAU baseline)",
    )
    ndvi_decay = st.sidebar.slider(
        "NDVI Decay Rate (per year)",
        min_value=0.001, max_value=0.010, value=0.003, step=0.001,
        help="Annual decrease in vegetation index (BAU baseline)",
    )
    water_encroach = st.sidebar.slider(
        "Water Encroachment (m/year)",
        min_value=0, max_value=10, value=2, step=1,
        help="Annual increase in distance-to-water due to urban encroachment",
    )

    # ── Build 30-year projections ────────────────────────────────────────────
    years = list(range(2024, 2055))  # 2024–2054 inclusive
    n_years = len(years)

    # Pre-compute baseline mean feature values
    base_ndbi = float(df_city["NDBI"].mean())
    base_ndvi = float(df_city["NDVI"].mean())
    base_dist = float(df_city["Distance_to_Water_Meters"].mean())
    hvi_std = float(df_city["Final_HVI"].std()) if "Final_HVI" in df_city.columns else 0.05

    def _mean_hvi_for_features(ndbi, ndvi, dist_water):
        """Compute mean HVI from mean-level feature values using a synthetic 1-row df."""
        row = df_city.iloc[:1].copy()
        row["NDBI"] = np.clip(ndbi, params["NDBI"][0], params["NDBI"][1])
        row["NDVI"] = np.clip(ndvi, params["NDVI"][0], params["NDVI"][1])
        row["Distance_to_Water_Meters"] = np.clip(
            dist_water,
            params["Distance_to_Water_Meters"][0],
            params["Distance_to_Water_Meters"][1],
        )
        row = compute_sub_indices(row, params)
        row = compute_final_hvi(row)
        return float(row["Final_HVI"].iloc[0])

    bau_hvi_series = []
    green_hvi_series = []
    worst_hvi_series = []

    for offset in range(n_years):
        # BAU (Business As Usual)
        bau_ndbi = base_ndbi + ndbi_growth * offset
        bau_ndvi = base_ndvi - ndvi_decay * offset
        bau_dist = base_dist + water_encroach * offset
        bau_hvi_series.append(_mean_hvi_for_features(bau_ndbi, bau_ndvi, bau_dist))

        # Green City Policy: NDVI grows +0.005/yr, NDBI capped at 50% BAU rate
        green_ndbi = base_ndbi + (ndbi_growth * 0.5) * offset
        green_ndvi = base_ndvi + 0.005 * offset
        green_dist = base_dist + (water_encroach * 0.5) * offset
        green_hvi_series.append(_mean_hvi_for_features(green_ndbi, green_ndvi, green_dist))

        # Worst Case: 2× BAU rates
        worst_ndbi = base_ndbi + (ndbi_growth * 2.0) * offset
        worst_ndvi = base_ndvi - (ndvi_decay * 2.0) * offset
        worst_dist = base_dist + (water_encroach * 2.0) * offset
        worst_hvi_series.append(_mean_hvi_for_features(worst_ndbi, worst_ndvi, worst_dist))

    proj_df = pd.DataFrame({
        "Year":      years,
        "BAU_HVI":   bau_hvi_series,
        "Green_HVI": green_hvi_series,
        "Worst_HVI": worst_hvi_series,
    })

    # ── Tipping point ────────────────────────────────────────────────────────
    tipping_year = None
    for _, row in proj_df.iterrows():
        if row["BAU_HVI"] > 0.6 or row["Green_HVI"] > 0.6 or row["Worst_HVI"] > 0.6:
            tipping_year = int(row["Year"])
            break

    # ── KPI Cards: Critical zones proxy ─────────────────────────────────────
    n_total = len(df_city)
    hvi_2034 = float(proj_df.loc[proj_df["Year"] == 2034, "BAU_HVI"].iloc[0]) if 2034 in proj_df["Year"].values else bau_hvi_series[10]
    hvi_2054 = float(proj_df.loc[proj_df["Year"] == 2054, "BAU_HVI"].iloc[0]) if 2054 in proj_df["Year"].values else bau_hvi_series[-1]
    critical_2034 = int(hvi_2034 * n_total)
    critical_2054 = int(hvi_2054 * n_total)

    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    with kpi_col1:
        st.markdown(
            kpi_card_html("Critical Zones in 2034", f"{critical_2034:,}", f"BAU mean HVI: {hvi_2034:.3f}", "#e67e22"),
            unsafe_allow_html=True,
        )
    with kpi_col2:
        st.markdown(
            kpi_card_html("Critical Zones in 2054", f"{critical_2054:,}", f"BAU mean HVI: {hvi_2054:.3f}", "#e74c3c"),
            unsafe_allow_html=True,
        )
    with kpi_col3:
        tp_label = str(tipping_year) if tipping_year else "Not reached"
        tp_color = "#e74c3c" if tipping_year else "#27ae60"
        st.markdown(
            kpi_card_html("Tipping Point Year", tp_label, "First scenario to cross HVI 0.6", tp_color),
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Projection line chart with confidence bands ──────────────────────────
    st.subheader("📈 30-Year HVI Trajectory")

    fig = go.Figure()

    scenario_cfg = [
        ("BAU_HVI",   "Business As Usual",  "#f39c12"),
        ("Green_HVI", "Green City Policy",   "#27ae60"),
        ("Worst_HVI", "Worst Case",          "#e74c3c"),
    ]

    for col, name, color in scenario_cfg:
        y_vals = proj_df[col].values
        y_upper = np.clip(y_vals + hvi_std, 0, 1)
        y_lower = np.clip(y_vals - hvi_std, 0, 1)

        # Shaded confidence band — convert #rrggbb to rgba(r,g,b,0.12)
        def _hex_to_rgba(hex_color: str, alpha: float = 0.12) -> str:
            h = hex_color.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"

        band_color = _hex_to_rgba(color) if color.startswith("#") else color
        fig.add_trace(go.Scatter(
            x=np.concatenate([proj_df["Year"].values, proj_df["Year"].values[::-1]]).tolist(),
            y=np.concatenate([y_upper, y_lower[::-1]]).tolist(),
            fill="toself",
            fillcolor=band_color,
            line=dict(color="rgba(255,255,255,0)"),
            showlegend=False,
            hoverinfo="skip",
            name=f"{name} CI",
        ))

        # Main line
        fig.add_trace(go.Scatter(
            x=proj_df["Year"].tolist(),
            y=y_vals.tolist(),
            mode="lines",
            name=name,
            line=dict(color=color, width=2.5),
        ))

    # Tipping-point vertical line
    if tipping_year:
        fig.add_vline(
            x=tipping_year,
            line_dash="dash",
            line_color="red",
            annotation_text=f"⚠ Tipping Point {tipping_year}",
            annotation_position="top right",
        )

    # Tipping threshold horizontal line
    fig.add_hline(y=0.6, line_dash="dot", line_color="grey", annotation_text="0.6 threshold")

    fig.update_layout(
        template=tpl,
        height=420,
        xaxis_title="Year",
        yaxis_title="Mean HVI",
        yaxis_range=[0, 1],
        legend=dict(orientation="h", y=-0.15),
        margin=dict(t=20, b=60, l=10, r=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Animated scatter mapbox ──────────────────────────────────────────────
    st.subheader("🗺 Animated HVI Heatmap (2024–2054)")
    key_years = [2024, 2029, 2034, 2039, 2044, 2049, 2054]

    sample_size = min(2000, len(df_city))
    df_sample = df_city.sample(sample_size, random_state=42).copy()

    anim_frames = []
    for yr in key_years:
        offset = yr - 2024
        frame_df = df_sample.copy()
        frame_df["NDBI"] = np.clip(
            df_sample["NDBI"] + ndbi_growth * offset,
            params["NDBI"][0], params["NDBI"][1],
        )
        frame_df["NDVI"] = np.clip(
            df_sample["NDVI"] - ndvi_decay * offset,
            params["NDVI"][0], params["NDVI"][1],
        )
        frame_df["Distance_to_Water_Meters"] = np.clip(
            df_sample["Distance_to_Water_Meters"] + water_encroach * offset,
            params["Distance_to_Water_Meters"][0],
            params["Distance_to_Water_Meters"][1],
        )
        frame_df = compute_sub_indices(frame_df, params)
        frame_df = compute_final_hvi(frame_df)
        frame_df["year"] = str(yr)
        anim_frames.append(frame_df)

    df_anim = pd.concat(anim_frames, ignore_index=True)

    if "Latitude" in df_anim.columns and "Longitude" in df_anim.columns:
        fig_anim = px.scatter_mapbox(
            df_anim,
            lat="Latitude",
            lon="Longitude",
            color="Final_HVI",
            animation_frame="year",
            color_continuous_scale="RdYlGn_r",
            range_color=[0, 1],
            size_max=6,
            zoom=10,
            mapbox_style="carto-positron",
            title="HVI Evolution — BAU Scenario",
            template=tpl,
            labels={"Final_HVI": "HVI"},
        )
        fig_anim.update_layout(height=480, margin=dict(t=40, b=20, l=0, r=0))
        st.plotly_chart(fig_anim, use_container_width=True)
    else:
        st.info("Latitude/Longitude columns not available for map animation.")

    st.divider()

    # ── Download CSV ─────────────────────────────────────────────────────────
    st.subheader("⬇ Download Projection Data")
    csv_bytes = proj_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download HVI Projection Time Series (CSV)",
        data=csv_bytes,
        file_name="hvi_30yr_projection.csv",
        mime="text/csv",
    )
