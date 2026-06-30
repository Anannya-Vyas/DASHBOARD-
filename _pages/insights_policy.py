"""
pages/insights_policy.py — Insights & Policy page for HVI Dashboard.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

from utils.export_engine import generate_html_report, generate_csv_download
from utils.theme import get_plotly_template, kpi_card_html


# ── Constants ────────────────────────────────────────────────────────────────
_RADAR_FEATURES = [
    "LST_Celsius",
    "NDVI",
    "NDBI",
    "Distance_to_Water_Meters",
    "Has_Building",
    "Has_Road",
]

_CHANDIGARH_BASELINE = {
    "LST_Celsius": 0.45,
    "NDVI": 0.55,
    "NDBI": 0.30,
    "Distance_to_Water_Meters": 0.40,
    "Has_Building": 0.50,
    "Has_Road": 0.50,
}


def render():
    df_city = st.session_state.get("df_city")
    df_main = st.session_state.get("df_main", df_city)
    dark = st.session_state.get("dark_mode", False)
    tpl = get_plotly_template(dark)
    selected_city = st.session_state.get("selected_city", "All Cities")
    params = st.session_state.get("normalization_params", {})
    df_nsga2 = st.session_state.get("df_nsga2")
    persona_collection = st.session_state.get("persona_collection", [])

    # ── Branded header ───────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        "<h1>📋 Insights & Policy</h1>"
        "<p>Cross-city comparisons, similarity analysis, and automated policy brief generation.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    # Fall back to df_city if df_main not set
    if df_main is None or len(df_main) == 0:
        df_main = df_city

    # ── Build city mean vectors ──────────────────────────────────────────────
    city_col = "City" if "City" in df_main.columns else None
    if city_col and df_main[city_col].nunique() > 1:
        city_groups = df_main.groupby(city_col)
        all_cities = df_main[city_col].unique().tolist()
    else:
        city_groups = {selected_city: df_city}
        all_cities = [selected_city]

    # ── Sub-index grouped bar chart ──────────────────────────────────────────
    st.subheader("📊 Sub-Index Comparison Across Cities")
    subindex_rows = []
    for cname, grp in (city_groups if hasattr(city_groups, "items") else city_groups):
        if isinstance(city_groups, dict):
            cname, grp = cname, grp
        for si, col in [
            ("Exposure", "Exposure_Score"),
            ("Sensitivity", "Sensitivity_Score"),
            ("Adaptive Capacity", "Adaptive_Capacity_Score"),
        ]:
            if col in grp.columns:
                subindex_rows.append({
                    "City": cname,
                    "Sub-Index": si,
                    "Mean Score": float(grp[col].mean()),
                })

    if subindex_rows:
        df_sub = pd.DataFrame(subindex_rows)
        fig_bar = px.bar(
            df_sub,
            x="Sub-Index",
            y="Mean Score",
            color="City",
            barmode="group",
            template=tpl,
            title="Mean Sub-Index Scores by City",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        # Highlight selected city with annotation
        if selected_city in df_sub["City"].values:
            si_vals = df_sub[df_sub["City"] == selected_city]["Sub-Index"].tolist()
            for si_val in si_vals:
                fig_bar.add_annotation(
                    x=si_val,
                    y=float(df_sub[(df_sub["City"] == selected_city) & (df_sub["Sub-Index"] == si_val)]["Mean Score"].iloc[0]),
                    text=f"◀ {selected_city}",
                    showarrow=False,
                    font=dict(size=10, color="#e74c3c"),
                    yshift=12,
                )
        fig_bar.update_layout(height=380, margin=dict(t=40, b=40))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Radar / spider chart ─────────────────────────────────────────────────
    st.subheader("🕸 Radar Chart — Normalized Feature Profiles")
    radar_rows = {}
    for feat in _RADAR_FEATURES:
        col_min = df_main[feat].min() if feat in df_main.columns else 0.0
        col_max = df_main[feat].max() if feat in df_main.columns else 1.0
        col_range = col_max - col_min if col_max != col_min else 1.0

        for cname, grp in (city_groups if hasattr(city_groups, "items") else city_groups):
            if isinstance(city_groups, dict):
                cname, grp = cname, grp
            if cname not in radar_rows:
                radar_rows[cname] = {}
            if feat in grp.columns:
                radar_rows[cname][feat] = float((grp[feat].mean() - col_min) / col_range)
            else:
                radar_rows[cname][feat] = 0.0

    feat_labels = _RADAR_FEATURES + [_RADAR_FEATURES[0]]  # close the polygon

    fig_radar = go.Figure()
    colors = ["#e74c3c", "#3498db", "#f39c12", "#27ae60"]
    for i, (cname, feat_vals) in enumerate(radar_rows.items()):
        r_vals = [feat_vals.get(f, 0.0) for f in _RADAR_FEATURES]
        r_vals = r_vals + [r_vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=r_vals,
            theta=feat_labels,
            fill="toself",
            name=cname,
            opacity=0.65,
            line=dict(color=colors[i % len(colors)]),
        ))

    # Chandigarh baseline reference line
    chd_vals = [_CHANDIGARH_BASELINE.get(f, 0.5) for f in _RADAR_FEATURES]
    chd_vals = chd_vals + [chd_vals[0]]
    fig_radar.add_trace(go.Scatterpolar(
        r=chd_vals,
        theta=feat_labels,
        fill="none",
        name="Chandigarh Baseline",
        line=dict(color="gold", dash="dash", width=2),
        opacity=0.9,
    ))

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="City Feature Profiles (0–1 normalized)",
        template=tpl,
        height=420,
        margin=dict(t=50, b=30),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    st.divider()

    # ── Cosine similarity matrix ─────────────────────────────────────────────
    st.subheader("🔬 Cosine Similarity Matrix")
    city_feat_vectors = {}
    for cname, feat_vals in radar_rows.items():
        vec = np.array([feat_vals.get(f, 0.0) for f in _RADAR_FEATURES])
        city_feat_vectors[cname] = vec

    city_names_list = list(city_feat_vectors.keys())
    n_cities = len(city_names_list)
    sim_matrix = np.zeros((n_cities, n_cities))

    for i, ci in enumerate(city_names_list):
        for j, cj in enumerate(city_names_list):
            vi = city_feat_vectors[ci]
            vj = city_feat_vectors[cj]
            denom = np.linalg.norm(vi) * np.linalg.norm(vj)
            sim_matrix[i, j] = float(np.dot(vi, vj) / denom) if denom > 0 else 0.0

    sim_df = pd.DataFrame(sim_matrix, index=city_names_list, columns=city_names_list)
    fig_sim = px.imshow(
        sim_df,
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        text_auto=".2f",
        title="Cosine Similarity Between City Feature Vectors",
        template=tpl,
    )
    fig_sim.update_layout(height=380, margin=dict(t=50, b=30))

    # Gold star annotation for most similar to Chandigarh
    chd_col = "Chandigarh" if "Chandigarh" in sim_df.columns else (city_names_list[0] if city_names_list else None)
    if chd_col and chd_col in sim_df.columns:
        sim_to_chd = sim_df[chd_col].drop(index=chd_col, errors="ignore")
        if len(sim_to_chd) > 0:
            most_similar = sim_to_chd.idxmax()
            fig_sim.add_annotation(
                x=most_similar,
                y=most_similar,
                text="⭐",
                showarrow=False,
                font=dict(size=18),
            )

    st.plotly_chart(fig_sim, use_container_width=True)

    st.divider()

    # ── Feature distribution box plots ───────────────────────────────────────
    st.subheader("📦 Feature Distribution by City")
    feat_tabs = st.tabs(_RADAR_FEATURES)
    for tab, feat in zip(feat_tabs, _RADAR_FEATURES):
        with tab:
            if feat in df_main.columns:
                plot_df = df_main.copy()
                if city_col is None:
                    plot_df["City"] = selected_city
                    c_col = "City"
                else:
                    c_col = city_col

                fig_box = px.box(
                    plot_df.sample(min(30_000, len(plot_df)), random_state=42),
                    x=c_col, y=feat,
                    color=c_col,
                    template=tpl,
                    title=f"{feat} Distribution by City",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    points=False,
                )
                fig_box.update_layout(height=350, margin=dict(t=40, b=30), showlegend=False)
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info(f"Feature '{feat}' not found in the dataset.")

    st.divider()

    # ── Generate Policy Brief ────────────────────────────────────────────────
    st.subheader("📝 Policy Brief Generator")

    def _build_policy_brief() -> str:
        """Build a Markdown policy brief for the selected city."""
        # Identify risk driver
        exp_mean = float(df_city.get("Exposure_Score", pd.Series([0])).mean()) if "Exposure_Score" in df_city.columns else 0.0
        sen_mean = float(df_city["Sensitivity_Score"].mean()) if "Sensitivity_Score" in df_city.columns else 0.0
        ac_mean = float(df_city["Adaptive_Capacity_Score"].mean()) if "Adaptive_Capacity_Score" in df_city.columns else 0.5

        driver_map = {
            "Exposure": exp_mean,
            "Sensitivity": sen_mean,
            "Low Adaptive Capacity": 1.0 - ac_mean,
        }
        risk_driver = max(driver_map, key=driver_map.get)
        mean_hvi = float(df_city["Final_HVI"].mean()) if "Final_HVI" in df_city.columns else 0.0

        # Top-3 high-risk coordinates
        top3 = (
            df_city.nlargest(3, "Final_HVI")[["Longitude", "Latitude", "Final_HVI"]]
            if "Final_HVI" in df_city.columns
            else pd.DataFrame()
        )
        coord_lines = ""
        for _, r in top3.iterrows():
            coord_lines += f"  - ({r['Longitude']:.4f}°E, {r['Latitude']:.4f}°N) — HVI {r['Final_HVI']:.3f}\n"

        brief = f"""# 🏙 Urban Heat Vulnerability Policy Brief
**City:** {selected_city}
**Mean HVI:** {mean_hvi:.3f}  |  **Primary Risk Driver:** {risk_driver}

---

## Executive Summary
{selected_city} exhibits a mean Heat Vulnerability Index (HVI) of **{mean_hvi:.3f}**, with
**{risk_driver}** identified as the dominant risk driver (score: {driver_map[risk_driver]:.3f}).
Immediate targeted interventions are recommended to prevent compounding heat-health impacts.

## Key Metrics
| Metric | Value |
|--------|-------|
| Mean Exposure Score | {exp_mean:.3f} |
| Mean Sensitivity Score | {sen_mean:.3f} |
| Mean Adaptive Capacity | {ac_mean:.3f} |
| Mean Final HVI | {mean_hvi:.3f} |

## Highest-Risk Zones
{coord_lines if coord_lines else "No high-risk zone coordinates available."}

## Recommended Interventions
Based on the identified risk driver (**{risk_driver}**):

"""
        if risk_driver == "Exposure":
            brief += (
                "- **Cool-Roof Mandate**: Increase albedo in high-density zones (target: 40% adoption).\n"
                "- **Urban Heat Mapping**: Deploy IoT sensors at identified critical coordinates.\n"
                "- **Shade Infrastructure**: Install shade structures along high-LST corridors.\n"
            )
        elif risk_driver == "Sensitivity":
            brief += (
                "- **Density Zoning Review**: Review building density permits in high-risk zones.\n"
                "- **Community Cooling Centers**: Establish at least 3 cooling centers in critical zones.\n"
                "- **Road Network Audit**: Assess heat absorption at identified high-risk road segments.\n"
            )
        else:
            brief += (
                "- **Green Infrastructure**: Plant ≥5,000 trees annually targeting low-NDVI corridors.\n"
                "- **Water Body Restoration**: Restore urban wetlands and water bodies within 500 m of critical zones.\n"
                "- **Solar Reflective Pavements**: Pilot in 2 critical zones by 2025.\n"
            )

        # Append NSGA-II top solution if available
        if df_nsga2 is not None and len(df_nsga2) > 0:
            top_sol = df_nsga2.iloc[0]
            brief += f"\n## AI-Optimal Solution (NSGA-II)\n"
            for k, v in top_sol.items():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    brief += f"- **{k}**: {float(v):.4f}\n"
                else:
                    brief += f"- **{k}**: {v}\n"

        brief += "\n---\n*Generated by HVI Dashboard. Data source: Chandigarh_Final_ML_Dataset_V2.csv*"
        return brief

    if st.button("📋 Generate Policy Brief", type="primary"):
        with st.spinner("Generating policy brief…"):
            brief_text = _build_policy_brief()
        st.session_state["policy_brief"] = brief_text
        st.toast("Policy brief generated")

    if "policy_brief" in st.session_state and st.session_state["policy_brief"]:
        brief_text = st.session_state["policy_brief"]
        st.markdown(brief_text)

        # Use st.code for easy copy — works on HTTP/localhost without clipboard API
        st.code(brief_text, language="markdown")
        st.caption("Click the copy icon in the top-right of the code block above to copy the policy brief.")

    st.divider()

    # ── Download HTML Report ─────────────────────────────────────────────────
    st.subheader("📄 Export Report")
    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        if st.button("📊 Generate HTML Report"):
            with st.spinner("Compiling report…"):
                kpis = {
                    "Mean HVI": f"{df_city['Final_HVI'].mean():.3f}" if "Final_HVI" in df_city.columns else "N/A",
                    "Mean LST (°C)": f"{df_city['LST_Celsius'].mean():.1f}" if "LST_Celsius" in df_city.columns else "N/A",
                    "Grid Cells": f"{len(df_city):,}",
                    "Selected City": selected_city,
                }
                brief_for_report = st.session_state.get("policy_brief", "")
                top10 = df_city.nlargest(10, "Final_HVI") if "Final_HVI" in df_city.columns else df_city.head(10)
                html_report = generate_html_report(
                    city=selected_city,
                    kpis=kpis,
                    policy_brief=brief_for_report,
                    top10=top10[["Longitude", "Latitude", "Final_HVI", "LST_Celsius"]].reset_index(drop=True)
                    if all(c in top10.columns for c in ["Longitude", "Latitude", "Final_HVI", "LST_Celsius"])
                    else top10.head(10),
                    figs=[],
                    persona_collection=persona_collection if persona_collection else None,
                )
                st.session_state["_html_report"] = html_report

            st.toast("Report compiled successfully")

        if "_html_report" in st.session_state:
            st.download_button(
                label="⬇ Download HTML Report",
                data=st.session_state["_html_report"].encode("utf-8"),
                file_name=f"hvi_report_{selected_city.lower().replace(' ', '_')}.html",
                mime="text/html",
            )
            st.toast("Report downloaded successfully")

    with col_dl2:
        # Share Dashboard Link — use a visible URL text field (clipboard API needs HTTPS)
        share_url = f"http://localhost:8502/?city={selected_city}"
        st.text_input("🔗 Dashboard URL (copy manually)", value=share_url, key="share_url_field")
        st.caption("Copy this URL and share it. Deploy to Streamlit Cloud for a public link.")

    st.divider()

    # ── Satellite validation panel ───────────────────────────────────────────
    with st.expander("🛰 Satellite Validation — Live LST Cross-Check"):
        col_sv1, col_sv2, col_sv3 = st.columns([4, 4, 2])
        with col_sv3:
            if st.button("🔄 Refresh Satellite Data"):
                st.session_state["insights_sat_cache"] = None
                st.rerun()

        cache = st.session_state.get("insights_sat_cache")
        if cache is None:
            with st.spinner("Fetching live atmospheric data…"):
                try:
                    url = (
                        "https://api.open-meteo.com/v1/forecast"
                        "?latitude=30.74&longitude=76.78"
                        "&hourly=apparent_temperature&forecast_days=1&timezone=Asia/Kolkata"
                    )
                    resp = requests.get(url, timeout=5)
                    resp.raise_for_status()
                    data = resp.json()
                    temps = data.get("hourly", {}).get("apparent_temperature", [])
                    proxy = float(np.mean(temps)) if temps else None
                    from datetime import datetime
                    cache = {"proxy": proxy, "timestamp": datetime.now().strftime("%H:%M:%S")}
                    st.session_state["insights_sat_cache"] = cache
                except Exception:
                    cache = {"proxy": None, "timestamp": None}
                    st.session_state["insights_sat_cache"] = cache

        proxy = cache.get("proxy")
        ts = cache.get("timestamp")
        ds_mean = float(df_city["LST_Celsius"].mean()) if "LST_Celsius" in df_city.columns else 0.0

        if proxy is not None:
            with col_sv1:
                st.metric("Dataset Mean LST", f"{ds_mean:.1f}°C")
            with col_sv2:
                st.metric("Live Proxy (Open-Meteo)", f"{proxy:.1f}°C", delta=f"{proxy - ds_mean:+.1f}°C")
            if ts:
                st.caption(f"Last validated: {ts}")
        else:
            st.info("Live satellite data unavailable — showing dataset baseline values only.")
            with col_sv1:
                st.metric("Dataset Mean LST", f"{ds_mean:.1f}°C")
