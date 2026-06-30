"""
pages/health_impact.py — Health Impact Dashboard page.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.equity_engine import (
    compute_equity_metrics,
    compute_quadrant_equity,
    compute_gini,
    equity_summary_sentence,
)
from utils.theme import get_plotly_template, kpi_card_html, RISK_COLORS


def render():
    df_city  = st.session_state.get("df_city")
    df_main  = st.session_state.get("df_main")
    dark     = st.session_state.get("dark_mode", False)
    city     = st.session_state.get("selected_city", "All Cities")
    tpl      = get_plotly_template(dark)

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        '<h1>🏥 Health Impact Dashboard</h1>'
        '<p>Population-weighted heat vulnerability and spatial equity analysis</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    # ── Heat Emergency Alert ──────────────────────────────────────────────────
    _render_alert_banner(df_city, city)

    # ── KPI Row ──────────────────────────────────────────────────────────────
    _render_kpi_row(df_city)

    st.divider()

    # ── Density Map ──────────────────────────────────────────────────────────
    _render_density_map(df_city, tpl)

    st.divider()

    # ── Donut Chart ───────────────────────────────────────────────────────────
    col_donut, col_cross = st.columns([4, 6])
    with col_donut:
        _render_donut_chart(df_city, tpl)
    with col_cross:
        _render_cross_city_bar(df_city, df_main, city, tpl)

    st.divider()

    # ── Equity Analysis ───────────────────────────────────────────────────────
    st.subheader("⚖ Equity Analysis")
    _render_equity_analysis(df_city, city, tpl)


# ── Sub-renderers ─────────────────────────────────────────────────────────────

def _render_alert_banner(df_city: pd.DataFrame, city: str):
    if "Heat_Risk_Label" not in df_city.columns:
        return
    pct_critical = (df_city["Heat_Risk_Label"] == "Critical").mean() * 100
    if pct_critical > 20:
        st.markdown(
            f'<div class="alert-critical">⚠ HEAT EMERGENCY: Over 20% of {city} is in Critical LST '
            f'range (&gt;48°C). Immediate intervention required. ({pct_critical:.1f}% critical)</div>',
            unsafe_allow_html=True,
        )


def _render_kpi_row(df_city: pd.DataFrame):
    n_total = len(df_city)

    # Risk category percentages
    risk_col = "Heat_Risk_Label" if "Heat_Risk_Label" in df_city.columns else None
    pct = {}
    if risk_col:
        for label in ["Low", "Moderate", "High", "Critical"]:
            pct[label] = (df_city[risk_col] == label).mean() * 100
    else:
        for label in ["Low", "Moderate", "High", "Critical"]:
            pct[label] = 0.0

    # Population-weighted risk
    if "Pop_Weighted_Risk" in df_city.columns:
        pw_risk = float(df_city["Pop_Weighted_Risk"].mean())
    else:
        pw_risk = float(df_city["Final_HVI"].mean()) if "Final_HVI" in df_city.columns else 0.0

    cols = st.columns(6)
    cards = [
        ("Total Grid Cells",        f"{n_total:,}",              "data points analysed",        "#2563eb"),
        ("% Low Risk",              f"{pct['Low']:.1f}%",        "HVI < 0.4",                   RISK_COLORS["Low"]),
        ("% Moderate Risk",         f"{pct['Moderate']:.1f}%",   "HVI 0.4–0.5",                 RISK_COLORS["Moderate"]),
        ("% High Risk",             f"{pct['High']:.1f}%",       "HVI 0.5–0.6",                 RISK_COLORS["High"]),
        ("% Critical Risk",         f"{pct['Critical']:.1f}%",   "HVI > 0.6",                   RISK_COLORS["Critical"]),
        ("Pop-Weighted Risk",       f"{pw_risk:.3f}",             "population-adjusted mean HVI", "#7c3aed"),
    ]
    for col, (title, value, sub, accent) in zip(cols, cards):
        with col:
            st.markdown(kpi_card_html(title, value, sub, accent), unsafe_allow_html=True)


def _render_density_map(df_city: pd.DataFrame, tpl: str):
    st.subheader("🗺 Population-Weighted Risk Map")

    map_col = "Pop_Weighted_Risk" if "Pop_Weighted_Risk" in df_city.columns else "Final_HVI"
    if "Latitude" not in df_city.columns or "Longitude" not in df_city.columns:
        st.info("Geospatial columns (Latitude, Longitude) not available for map rendering.")
        return

    sample = df_city.dropna(subset=["Latitude", "Longitude", map_col]).sample(
        min(10_000, len(df_city)), random_state=42
    )

    fig = px.density_mapbox(
        sample,
        lat="Latitude",
        lon="Longitude",
        z=map_col,
        radius=12,
        center={"lat": float(sample["Latitude"].mean()), "lon": float(sample["Longitude"].mean())},
        zoom=11,
        mapbox_style="carto-positron",
        color_continuous_scale=["white", "#fde8e8", "#f39c12", "#e74c3c", "#7b0d0d"],
        title=f"Population-Weighted Risk Density — {map_col}",
        labels={map_col: "Risk Score"},
    )
    fig.update_layout(height=460, margin=dict(t=50, b=36))
    st.plotly_chart(fig, use_container_width=True)


def _render_donut_chart(df_city: pd.DataFrame, tpl: str):
    st.subheader("Risk Category Breakdown")

    if "Heat_Risk_Label" not in df_city.columns:
        st.info("Heat_Risk_Label column not available.")
        return

    counts = df_city["Heat_Risk_Label"].value_counts().reset_index()
    counts.columns = ["Risk Level", "Count"]

    color_map = {
        "Low":      RISK_COLORS["Low"],
        "Moderate": RISK_COLORS["Moderate"],
        "High":     RISK_COLORS["High"],
        "Critical": RISK_COLORS["Critical"],
    }

    fig = px.pie(
        counts,
        values="Count",
        names="Risk Level",
        hole=0.4,
        color="Risk Level",
        color_discrete_map=color_map,
        template=tpl,
        title="Risk Category Distribution",
    )
    fig.update_layout(height=360, margin=dict(t=50, b=36))
    st.plotly_chart(fig, use_container_width=True)


def _render_cross_city_bar(df_city: pd.DataFrame, df_main, city: str, tpl: str):
    st.subheader("Cross-City Comparison")

    if df_main is None or len(df_main) == 0:
        # Fall back to df_city only
        if "Pop_Weighted_Risk" in df_city.columns:
            mean_val = float(df_city["Pop_Weighted_Risk"].mean())
            cross_df = pd.DataFrame([{"City": city, "Mean Pop-Weighted Risk": mean_val}])
        else:
            st.info("Cross-city comparison requires df_main to be loaded.")
            return
    else:
        city_col = "City" if "City" in df_main.columns else None
        risk_col = "Pop_Weighted_Risk" if "Pop_Weighted_Risk" in df_main.columns else (
            "Final_HVI" if "Final_HVI" in df_main.columns else None
        )
        if city_col and risk_col:
            cross_df = (
                df_main.groupby(city_col)[risk_col]
                .mean()
                .reset_index()
                .rename(columns={risk_col: "Mean Pop-Weighted Risk"})
            )
        else:
            st.info("City or risk columns not found in main dataset.")
            return

    fig = px.bar(
        cross_df,
        x="City" if "City" in cross_df.columns else cross_df.columns[0],
        y="Mean Pop-Weighted Risk",
        color="Mean Pop-Weighted Risk",
        color_continuous_scale="Reds",
        template=tpl,
        title="Mean Population-Weighted Risk by City",
        labels={"Mean Pop-Weighted Risk": "Mean Pop-Weighted Risk"},
    )
    fig.update_layout(height=360, margin=dict(t=50, b=36), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


def _render_equity_analysis(df_city: pd.DataFrame, city: str, tpl: str):
    # ── 3×3 Quadrant Equity Heatmap ──────────────────────────────────────────
    try:
        quad_df = compute_quadrant_equity(df_city)
        _render_quadrant_heatmap(quad_df, tpl)
    except Exception as e:
        st.warning(f"Quadrant equity computation failed: {e}")
        quad_df = pd.DataFrame()

    # ── Gini Index KPI ────────────────────────────────────────────────────────
    if "Final_HVI" in df_city.columns:
        gini_val = compute_gini(df_city["Final_HVI"].dropna().values)
        st.markdown(
            kpi_card_html(
                title="Spatial Heat Inequality Index (Gini)",
                value=f"{gini_val:.3f}",
                sub="0 = perfect equality, 1 = maximum inequality",
                color="#7c3aed" if gini_val < 0.3 else ("#f39c12" if gini_val < 0.5 else "#e74c3c"),
            ),
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Cohort Comparison ─────────────────────────────────────────────────────
    try:
        metrics = compute_equity_metrics(df_city)
        _render_cohort_comparison(df_city, city, metrics, tpl)
    except Exception as e:
        st.warning(f"Equity metrics computation failed: {e}")


def _render_quadrant_heatmap(quad_df: pd.DataFrame, tpl: str):
    st.subheader("3×3 Quadrant Equity Grid")

    if quad_df.empty:
        st.info("Quadrant data not available.")
        return

    # Pivot equity_score to 3×3 grid
    pivot = quad_df.pivot(index="row", columns="col", values="equity_score")
    labels = quad_df.pivot(index="row", columns="col", values="quadrant_id")

    fig = px.imshow(
        pivot,
        text_auto=".3f",
        color_continuous_scale="RdYlGn_r",
        aspect="equal",
        template=tpl,
        title="Equity Score by Quadrant (HVI − Adaptive Capacity)",
        labels={"color": "Equity Score"},
    )
    fig.update_xaxes(ticktext=["West", "Centre", "East"],   tickvals=[0, 1, 2])
    fig.update_yaxes(ticktext=["South", "Centre", "North"], tickvals=[0, 1, 2])
    fig.update_layout(height=380, margin=dict(t=50, b=36))
    st.plotly_chart(fig, use_container_width=True)

    # Equity hotspot callout
    worst_quad = quad_df.loc[quad_df["equity_score"].idxmax()]
    st.markdown(
        f'<div class="alert-equity">'
        f'🔥 Equity Hotspot: <strong>{worst_quad["quadrant_id"]} quadrant</strong> — '
        f'Equity Score {worst_quad["equity_score"]:.3f} '
        f'(HVI {worst_quad["mean_hvi"]:.3f} vs AC {worst_quad["mean_ac"]:.3f}). '
        f'This area requires priority equity-targeted cooling interventions.'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Equity scatter per quadrant
    if "equity_score" in quad_df.columns:
        fig_scatter = px.scatter(
            quad_df,
            x="mean_ac",
            y="mean_hvi",
            color="equity_score",
            color_continuous_scale="RdYlGn_r",
            text="quadrant_id",
            size_max=20,
            template=tpl,
            labels={
                "mean_ac":      "Mean Adaptive Capacity",
                "mean_hvi":     "Mean Final HVI",
                "equity_score": "Equity Score",
            },
            title="Final HVI vs Adaptive Capacity by Quadrant",
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=360, margin=dict(t=50, b=36))
        st.plotly_chart(fig_scatter, use_container_width=True)


def _render_cohort_comparison(df_city: pd.DataFrame, city: str, metrics: dict, tpl: str):
    st.subheader("👥 Cohort Comparison — High vs Low Density")

    ratio = metrics.get("equity_gap_ratio")
    cohort_stats = metrics.get("cohort_stats", {})
    hd = cohort_stats.get("high_density", {})
    ld = cohort_stats.get("low_density",  {})

    # Equity banners
    if ratio is not None:
        if ratio >= 1.5:
            st.markdown(
                f'<div class="alert-critical">🚨 CRITICAL EQUITY GAP: High-density zones are '
                f'{ratio:.1f}× more vulnerable than low-density areas '
                f'(HVI {hd.get("mean_hvi", 0):.3f} vs {ld.get("mean_hvi", 0):.3f})</div>',
                unsafe_allow_html=True,
            )
        elif ratio >= 1.2:
            st.markdown(
                f'<div class="alert-warning">⚠ EQUITY WARNING: Disproportionate heat burden. '
                f'High-density HVI {hd.get("mean_hvi", 0):.3f} vs '
                f'Low-density HVI {ld.get("mean_hvi", 0):.3f} (ratio {ratio:.2f})</div>',
                unsafe_allow_html=True,
            )

    # Grouped bar chart
    if hd and ld:
        bar_df = pd.DataFrame([
            {"Cohort": "High Density", "Metric": "Mean HVI",  "Value": hd.get("mean_hvi", 0)},
            {"Cohort": "High Density", "Metric": "Mean AC",   "Value": hd.get("mean_ac", 0)},
            {"Cohort": "High Density", "Metric": "Mean LST",  "Value": hd.get("mean_lst", 0)},
            {"Cohort": "Low Density",  "Metric": "Mean HVI",  "Value": ld.get("mean_hvi", 0)},
            {"Cohort": "Low Density",  "Metric": "Mean AC",   "Value": ld.get("mean_ac", 0)},
            {"Cohort": "Low Density",  "Metric": "Mean LST",  "Value": ld.get("mean_lst", 0)},
        ])
        fig_bar = px.bar(
            bar_df,
            x="Metric",
            y="Value",
            color="Cohort",
            barmode="group",
            color_discrete_map={"High Density": "#e74c3c", "Low Density": "#2980b9"},
            template=tpl,
            title="Cohort Comparison: Mean HVI, Adaptive Capacity, and LST",
        )
        fig_bar.update_layout(height=360, margin=dict(t=50, b=36))
        st.plotly_chart(fig_bar, use_container_width=True)

    # Cooling Access Disparity KPI
    ca_score = metrics.get("cooling_access_equity_score")
    if ca_score is not None:
        ca_color = "#e74c3c" if ca_score > 1.5 else ("#f39c12" if ca_score > 1.0 else "#27ae60")
        st.markdown(
            kpi_card_html(
                title="Cooling Access Disparity",
                value=f"{ca_score:.2f}×",
                sub="Ratio of water distance: high-density vs low-density",
                color=ca_color,
            ),
            unsafe_allow_html=True,
        )

    # Regression scatter: Has_Building vs Final_HVI colored by AC, with trendlines
    _render_regression_scatter(df_city, tpl)

    # Equity summary sentence
    summary = equity_summary_sentence(city, metrics)
    st.markdown(f"> {summary}")


def _render_regression_scatter(df_city: pd.DataFrame, tpl: str):
    st.subheader("🏗 Building Density vs Heat Vulnerability")

    req_cols = ["Has_Building", "Final_HVI"]
    if not all(c in df_city.columns for c in req_cols):
        st.info("Has_Building or Final_HVI columns not available.")
        return

    ac_col = "Adaptive_Capacity_Score" if "Adaptive_Capacity_Score" in df_city.columns else None
    sample = df_city[req_cols + ([ac_col] if ac_col else [])].dropna().sample(
        min(5_000, len(df_city)), random_state=42
    )

    # Cohort label
    median_bld = float(sample["Has_Building"].median())
    sample = sample.copy()
    sample["Cohort"] = sample["Has_Building"].apply(
        lambda v: "High Density" if v >= median_bld else "Low Density"
    )

    scatter_kwargs = dict(
        x="Has_Building",
        y="Final_HVI",
        color=ac_col if ac_col else "Cohort",
        opacity=0.45,
        template=tpl,
        labels={
            "Has_Building": "Building Presence (0/1)",
            "Final_HVI":    "Final HVI",
        },
        title="Building Density vs Final HVI (coloured by Adaptive Capacity)",
    )

    # Try OLS trendline; fall back to manual np.polyfit if unavailable
    try:
        fig = px.scatter(sample, trendline="ols", **scatter_kwargs)
    except Exception:
        fig = px.scatter(sample, **scatter_kwargs)
        for cohort in ["High Density", "Low Density"]:
            sub = sample[sample["Cohort"] == cohort]
            if len(sub) < 2:
                continue
            x_vals = sub["Has_Building"].values.astype(float)
            y_vals = sub["Final_HVI"].values.astype(float)
            try:
                m, b = np.polyfit(x_vals, y_vals, 1)
                x_range = np.array([x_vals.min(), x_vals.max()])
                fig.add_trace(go.Scatter(
                    x=x_range,
                    y=m * x_range + b,
                    mode="lines",
                    name=f"Trend ({cohort})",
                    line=dict(dash="dash", width=2),
                ))
            except Exception:
                pass

    fig.update_layout(height=400, margin=dict(t=50, b=36))
    st.plotly_chart(fig, use_container_width=True)
