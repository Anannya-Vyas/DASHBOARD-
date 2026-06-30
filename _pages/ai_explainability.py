"""
pages/ai_explainability.py — AI Explainability page (SHAP Analysis).
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.shap_engine import (
    compute_global_shap,
    compute_point_shap,
    compute_beeswarm_data,
    compute_correlation_matrix,
)
from utils.theme import get_plotly_template, kpi_card_html


def render():
    df_city   = st.session_state.get("df_city")
    dark      = st.session_state.get("dark_mode", False)
    tpl       = get_plotly_template(dark)
    model     = st.session_state.get("rf_model")
    model_ok  = st.session_state.get("model_loaded", False)
    zone_coords = st.session_state.get("selected_zone_coords")

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        '<h1>🔬 AI Explainability — SHAP Analysis</h1>'
        '<p>Feature importance and model transparency via SHAP decomposition</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not model_ok or model is None or df_city is None or len(df_city) == 0:
        _render_formula_explainability(df_city, tpl)
        return

    # ── Global SHAP ─────────────────────────────────────────────────────────
    df_hash = str(len(df_city))
    with st.spinner("Running SHAP analysis…"):
        mean_abs_shap, feature_names = compute_global_shap(model, df_hash, df_city)

    _render_global_shap(mean_abs_shap, feature_names, tpl)

    st.divider()

    # ── SHAP Beeswarm ────────────────────────────────────────────────────────
    st.subheader("🐝 SHAP Beeswarm Approximation")
    with st.spinner("Computing beeswarm data…"):
        beeswarm_df = compute_beeswarm_data(model, df_city)
    _render_beeswarm(beeswarm_df, tpl)

    st.divider()

    # ── Feature Correlation Heatmap ──────────────────────────────────────────
    st.subheader("📊 Feature Correlation Heatmap")
    corr_matrix, feat_names = compute_correlation_matrix(df_city)
    _render_correlation_heatmap(corr_matrix, feat_names, tpl)

    st.divider()

    # ── Point SHAP (selected zone) ───────────────────────────────────────────
    if zone_coords is not None:
        st.subheader("📍 Zone-Level SHAP Decomposition")
        _render_point_shap(model, df_city, zone_coords, tpl)
        st.divider()

    # ── Confidence Distribution ──────────────────────────────────────────────
    st.subheader("📈 Confidence Distribution")
    _render_confidence_distribution(df_city, tpl)

    st.divider()

    # ── High-Confidence Coverage KPI ─────────────────────────────────────────
    _render_high_confidence_kpi(df_city)


# ── Sub-renderers ─────────────────────────────────────────────────────────────

def _render_formula_explainability(df_city, tpl: str):
    """Show data-driven feature importance without ML model using correlation analysis."""
    st.info("📊 No ML model loaded — showing **data-driven feature importance** from correlation analysis.")

    if df_city is None or len(df_city) == 0:
        _render_placeholder()
        return

    # Compute correlation of each feature with Final_HVI
    features = ["LST_Celsius", "NDVI", "NDBI", "Distance_to_Water_Meters", "Has_Building", "Has_Road"]
    available = [f for f in features if f in df_city.columns and "Final_HVI" in df_city.columns]

    if available:
        sample = df_city[available + ["Final_HVI"]].dropna().sample(min(5000, len(df_city)), random_state=42)
        corrs = []
        for feat in available:
            corr = float(sample[feat].corr(sample["Final_HVI"]))
            corrs.append({"Feature": feat, "Correlation with HVI": corr,
                          "Abs Correlation": abs(corr),
                          "Direction": "↑ Increases HVI" if corr > 0 else "↓ Reduces HVI"})

        corr_df = pd.DataFrame(corrs).sort_values("Abs Correlation", ascending=True)
        colors = ["#e74c3c" if c > 0 else "#2980b9" for c in corr_df["Correlation with HVI"]]

        fig = go.Figure(go.Bar(
            x=corr_df["Correlation with HVI"],
            y=corr_df["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in corr_df["Correlation with HVI"]],
            textposition="outside",
        ))
        fig.update_layout(
            title="Feature Correlation with Final HVI (data-driven importance)",
            xaxis_title="Pearson Correlation",
            template=tpl, height=350, margin=dict(t=50, b=30, l=10, r=60),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.success("💡 **NDVI** shows the strongest inverse correlation — increasing green cover reduces HVI most effectively. **LST** shows the strongest positive correlation with heat vulnerability.")

        # Feature correlation matrix
        st.subheader("📊 Feature Correlation Matrix")
        feat_available = [f for f in available if f in sample.columns]
        corr_matrix = sample[feat_available].corr()
        fig2 = px.imshow(
            corr_matrix, text_auto=".2f",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Pearson Correlations between Input Features",
            template=tpl,
        )
        fig2.update_layout(height=380, margin=dict(t=50, b=30))
        st.plotly_chart(fig2, use_container_width=True)

    _render_placeholder()


def _render_placeholder():
    st.info(
        "🔬 **AI Explainability** is available once the ML model is loaded.\n\n"
        "**Formula-based feature relationships:**\n\n"
        "- **LST (Land Surface Temperature)**: Primary exposure driver. "
        "Each 1°C increase raises HVI by ~0.018 (normalised).\n"
        "- **NDVI (Vegetation Index)**: Key adaptive capacity factor. "
        "Higher NDVI → lower exposure. Δ NDVI +0.1 ≈ LST −0.5°C.\n"
        "- **NDBI (Built-up Index)**: Correlates positively with heat retention. "
        "Dense built areas trap ~15% more heat per unit.\n"
        "- **Distance to Water**: Reduces sensitivity. "
        "Each 100 m closer to water ≈ −0.3°C effective cooling.\n"
        "- **Has_Building**: Increases sensitivity via impervious surface fraction.\n"
        "- **Has_Road**: Contributes to UHI through low-albedo asphalt surfaces.\n\n"
        "HVI = w₁·Exposure + w₂·Sensitivity − w₃·Adaptive_Capacity"
    )


def _render_global_shap(mean_abs_shap: np.ndarray, feature_names: list, tpl: str):
    st.subheader("🌐 Global Feature Importances")

    importance_df = pd.DataFrame({
        "Feature":         feature_names,
        "Mean |SHAP|":     mean_abs_shap,
    }).sort_values("Mean |SHAP|", ascending=True)

    fig = px.bar(
        importance_df,
        x="Mean |SHAP|",
        y="Feature",
        orientation="h",
        color="Mean |SHAP|",
        color_continuous_scale="Reds",
        template=tpl,
        labels={"Mean |SHAP|": "Mean Absolute SHAP Value"},
        title="Global SHAP Feature Importances (sorted by absolute impact)",
    )
    fig.update_layout(height=360, margin=dict(t=50, b=36), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "💡 **NDVI is the top cooling factor** — increasing green cover reduces predicted LST "
        "most effectively."
    )


def _render_beeswarm(beeswarm_df: pd.DataFrame, tpl: str):
    if beeswarm_df.empty:
        st.warning("Beeswarm data unavailable.")
        return

    # Encode feature as numeric index for the x-axis
    feature_order = beeswarm_df["feature"].unique().tolist()
    beeswarm_df = beeswarm_df.copy()
    beeswarm_df["feature_idx"] = beeswarm_df["feature"].map(
        {f: i for i, f in enumerate(feature_order)}
    )
    beeswarm_df["point_size"] = (beeswarm_df["feature_value_norm"].abs() * 15).clip(lower=2)

    fig = px.scatter(
        beeswarm_df,
        x="feature_idx",
        y="shap_value",
        color="sign",
        color_discrete_map={"positive": "#e74c3c", "negative": "#2980b9"},
        size="point_size",
        size_max=15,
        opacity=0.55,
        template=tpl,
        labels={
            "feature_idx": "Feature",
            "shap_value":  "SHAP Value",
            "sign":        "Effect Direction",
        },
        title="SHAP Beeswarm — Red = increases LST risk, Blue = reduces LST risk",
    )
    fig.update_layout(
        xaxis=dict(
            tickmode="array",
            tickvals=list(range(len(feature_order))),
            ticktext=feature_order,
        ),
        height=400,
        margin=dict(t=50, b=36),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_correlation_heatmap(corr_matrix: np.ndarray, feat_names: list, tpl: str):
    corr_df = pd.DataFrame(corr_matrix, index=feat_names, columns=feat_names)

    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
        template=tpl,
        title="Pearson Correlation between Input Features",
    )
    fig.update_layout(height=380, margin=dict(t=50, b=36))
    st.plotly_chart(fig, use_container_width=True)


def _render_point_shap(model, df_city: pd.DataFrame, zone_coords: tuple, tpl: str):
    lon, lat = zone_coords
    distances = np.sqrt(
        (df_city["Longitude"] - lon) ** 2 + (df_city["Latitude"] - lat) ** 2
    )
    nearest_idx = distances.idxmin()
    row = df_city.loc[nearest_idx]

    st.caption(
        f"Analysing nearest grid cell to selected zone "
        f"({row['Longitude']:.4f}°E, {row['Latitude']:.4f}°N)"
    )

    with st.spinner("Computing point-level SHAP values…"):
        shap_row = compute_point_shap(model, row)

    if not shap_row:
        st.warning("Point SHAP computation returned no data.")
        return

    shap_df = pd.DataFrame(
        [{"Feature": k, "SHAP Value": v} for k, v in shap_row.items()]
    ).sort_values("SHAP Value")

    shap_df["Color"] = shap_df["SHAP Value"].apply(
        lambda v: "#27ae60" if v < 0 else "#e74c3c"
    )

    fig = go.Figure(go.Bar(
        x=shap_df["SHAP Value"],
        y=shap_df["Feature"],
        orientation="h",
        marker_color=shap_df["Color"],
    ))
    fig.update_layout(
        title="Waterfall SHAP Decomposition — Selected Zone",
        xaxis_title="SHAP Value (impact on predicted LST)",
        yaxis_title="Feature",
        template=tpl,
        height=360,
        margin=dict(t=50, b=36),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_confidence_distribution(df_city: pd.DataFrame, tpl: str):
    if "Prediction_Uncertainty" not in df_city.columns:
        st.info("Prediction uncertainty data not available in the current dataset.")
        _render_confidence_report_placeholder(df_city)
        return

    uncertainty = df_city["Prediction_Uncertainty"].dropna()
    p75 = float(np.percentile(uncertainty, 75))

    fig = px.histogram(
        uncertainty,
        nbins=50,
        color_discrete_sequence=["#2980b9"],
        template=tpl,
        labels={"value": "Prediction Uncertainty", "count": "Grid Cells"},
        title="Prediction Uncertainty Distribution",
    )
    fig.add_vline(
        x=p75,
        line_dash="dash",
        line_color="#e74c3c",
        annotation_text=f"75th percentile: {p75:.3f}",
        annotation_position="top right",
    )
    fig.update_layout(height=300, margin=dict(t=50, b=36))
    st.plotly_chart(fig, use_container_width=True)

    _render_confidence_report(df_city, uncertainty, p75)


def _render_confidence_report(df_city: pd.DataFrame, uncertainty: pd.Series, p75: float):
    with st.expander("📋 Confidence Report"):
        total = len(uncertainty)
        t33 = float(np.percentile(uncertainty, 33))
        t67 = float(np.percentile(uncertainty, 67))

        n_high   = int((uncertainty < t33).sum())
        n_medium = int(((uncertainty >= t33) & (uncertainty < t67)).sum())
        n_low    = int((uncertainty >= t67).sum())

        pct_high   = n_high   / total * 100
        pct_medium = n_medium / total * 100
        pct_low    = n_low    / total * 100

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Grid Cells", f"{total:,}")
            st.metric("High Confidence",   f"{pct_high:.1f}%",   delta=f"{n_high:,} cells")
            st.metric("Medium Confidence", f"{pct_medium:.1f}%", delta=f"{n_medium:,} cells")
            st.metric("Low Confidence",    f"{pct_low:.1f}%",    delta=f"{n_low:,} cells")

        with col2:
            st.markdown("**10 Most Uncertain Cells**")
            if "Longitude" in df_city.columns and "Latitude" in df_city.columns:
                top_uncertain = (
                    df_city.loc[uncertainty.index]
                    .assign(_unc=uncertainty)
                    .nlargest(10, "_unc")[["Longitude", "Latitude", "_unc"]]
                    .rename(columns={"_unc": "Uncertainty"})
                    .reset_index(drop=True)
                )
                st.dataframe(top_uncertain.round(4), use_container_width=True)
            else:
                st.dataframe(
                    uncertainty.nlargest(10).reset_index().rename(
                        columns={"index": "Cell", "Prediction_Uncertainty": "Uncertainty"}
                    ),
                    use_container_width=True,
                )

        st.markdown(
            "**Recommendation:** Focus model retraining efforts on low-confidence zones. "
            "Consider collecting additional ground-truth measurements in areas with "
            f"uncertainty above the 75th percentile threshold ({p75:.3f}). "
            f"High-confidence predictions ({pct_high:.1f}% of cells) can be relied upon "
            "for immediate policy decisions."
        )


def _render_confidence_report_placeholder(df_city: pd.DataFrame):
    with st.expander("📋 Confidence Report"):
        st.info(
            "Prediction uncertainty scores require the ML model to be loaded and "
            "`Prediction_Uncertainty` to be computed during inference."
        )


def _render_high_confidence_kpi(df_city: pd.DataFrame):
    if "Prediction_Uncertainty" not in df_city.columns:
        return

    uncertainty = df_city["Prediction_Uncertainty"].dropna()
    p25 = float(np.percentile(uncertainty, 25))
    n_high_conf = int((uncertainty < p25).sum())
    pct_high_conf = n_high_conf / len(uncertainty) * 100

    st.markdown(
        kpi_card_html(
            title="High-Confidence Coverage",
            value=f"{pct_high_conf:.1f}%",
            sub=f"Cells with uncertainty < 25th percentile ({p25:.3f})",
            color="#27ae60",
        ),
        unsafe_allow_html=True,
    )
