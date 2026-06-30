"""
pages/scenario_simulator.py — Scenario Simulator page for the HVI Dashboard.

Provides an interactive scenario simulation with:
- Five mitigation lever sliders (NDVI, Cool Roof, Water Proximity, Road Albedo, Building Density)
- Side-by-side baseline vs simulated HVI histograms
- KPI cards for projected HVI reduction and critical zone resolution
- Scenario Impact Summary table
- Closest NSGA2 solution matching card
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.scenario_engine import (
    SLIDER_DEFS,
    apply_scenario,
    find_closest_nsga2,
    scenario_impact_table,
)
from utils.theme import get_plotly_template, kpi_card_html


def render():
    df_city = st.session_state.get("df_city")
    dark = st.session_state.get("dark_mode", False)
    tpl = get_plotly_template(dark)
    params = st.session_state.get("normalization_params", {})
    df_nsga2 = st.session_state.get("df_nsga2")

    # ── Branded header ───────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        "<h1>⚙ Scenario Simulator</h1>"
        "<p>Adjust mitigation levers to simulate urban heat vulnerability outcomes.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    # ── Initialize scenario deltas in session state ──────────────────────────
    if "scenario_deltas" not in st.session_state:
        st.session_state["scenario_deltas"] = {k: 0.0 for k in SLIDER_DEFS}

    deltas = st.session_state["scenario_deltas"].copy()

    # ── Two-column layout: 30% sliders | 70% outputs ────────────────────────
    col_sliders, col_outputs = st.columns([3, 7])

    # ── Sliders (left column) ────────────────────────────────────────────────
    with col_sliders:
        st.subheader("🎚 Mitigation Levers")
        slider_changed = False

        new_deltas = {}
        for key, defn in SLIDER_DEFS.items():
            lo, hi = defn["range"]
            step = defn["step"]
            current_val = deltas.get(key, lo)
            new_val = st.slider(
                defn["label"],
                min_value=float(lo),
                max_value=float(hi),
                value=float(current_val),
                step=float(step),
                key=f"slider_{key}",
            )
            new_deltas[key] = new_val
            if new_val != current_val:
                slider_changed = True

        # Persist updated deltas
        st.session_state["scenario_deltas"] = new_deltas

        if slider_changed:
            st.toast("Scenario recalculated")

    # ── Outputs (right column) ───────────────────────────────────────────────
    with col_outputs:
        # Compute simulated dataframe
        df_sim = apply_scenario(df_city, params, new_deltas)

        baseline_hvi = df_city["Final_HVI"].dropna()
        sim_hvi = df_sim["Final_HVI"].dropna()

        mean_baseline = float(baseline_hvi.mean())
        mean_sim = float(sim_hvi.mean())
        hvi_reduction = mean_baseline - mean_sim

        crit_baseline = int((baseline_hvi > 0.75).sum())
        crit_sim = int((sim_hvi > 0.75).sum())
        critical_resolved = crit_baseline - crit_sim

        # ── KPI cards ────────────────────────────────────────────────────────
        kpi_col1, kpi_col2 = st.columns(2)
        with kpi_col1:
            reduction_color = "#27ae60" if hvi_reduction >= 0 else "#e74c3c"
            sign = "▼" if hvi_reduction >= 0 else "▲"
            st.markdown(
                kpi_card_html(
                    "Projected HVI Reduction",
                    f"{sign} {abs(hvi_reduction):.4f}",
                    f"Baseline: {mean_baseline:.4f} → Simulated: {mean_sim:.4f}",
                    reduction_color,
                ),
                unsafe_allow_html=True,
            )
        with kpi_col2:
            resolve_color = "#27ae60" if critical_resolved >= 0 else "#e74c3c"
            st.markdown(
                kpi_card_html(
                    "Critical Zones Resolved",
                    f"{critical_resolved:+d}",
                    f"Baseline: {crit_baseline} critical zones (HVI > 0.75)",
                    resolve_color,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("")  # spacer

        # ── Side-by-side histograms ───────────────────────────────────────────
        st.subheader("HVI Distribution: Baseline vs Simulated")
        hist_col1, hist_col2 = st.columns(2)

        sample_size = min(20_000, len(df_city))

        with hist_col1:
            fig_base = px.histogram(
                df_city.sample(sample_size, random_state=42),
                x="Final_HVI",
                nbins=50,
                color_discrete_sequence=["#e74c3c"],
                labels={"Final_HVI": "HVI Score", "count": "Grid Cells"},
                title="Baseline HVI",
                template=tpl,
            )
            fig_base.update_layout(
                height=300,
                margin=dict(t=40, b=30, l=10, r=10),
                xaxis_title="HVI Score",
                yaxis_title="Grid Cells",
            )
            st.plotly_chart(fig_base, use_container_width=True)

        with hist_col2:
            sim_sample_size = min(20_000, len(df_sim))
            fig_sim = px.histogram(
                df_sim.sample(sim_sample_size, random_state=42),
                x="Final_HVI",
                nbins=50,
                color_discrete_sequence=["#27ae60"],
                labels={"Final_HVI": "HVI Score", "count": "Grid Cells"},
                title="Simulated HVI",
                template=tpl,
            )
            fig_sim.update_layout(
                height=300,
                margin=dict(t=40, b=30, l=10, r=10),
                xaxis_title="HVI Score",
                yaxis_title="Grid Cells",
            )
            st.plotly_chart(fig_sim, use_container_width=True)

        # ── Scenario Impact Summary table ────────────────────────────────────
        st.subheader("📊 Scenario Impact Summary")
        impact_df = scenario_impact_table(df_city, df_sim, new_deltas)

        def _color_delta(val):
            if isinstance(val, float):
                color = "#27ae60" if val < 0 else ("#e74c3c" if val > 0 else "inherit")
                return f"color: {color}; font-weight: 600"
            return ""

        styled = impact_df.style.applymap(_color_delta, subset=["Δ Score"])
        st.dataframe(styled, use_container_width=True, hide_index=True)

        # ── Closest NSGA2 solution card ───────────────────────────────────────
        st.subheader("🧬 Closest NSGA-II Solution")
        best = find_closest_nsga2(df_nsga2, new_deltas)
        if best:
            nsga2_col1, nsga2_col2 = st.columns(2)
            cost = best.get("Estimated_Cost", best.get("cost", "N/A"))
            temp_red = best.get(
                "Estimated_Temp_Reduction", best.get("temp_reduction", "N/A")
            )
            with nsga2_col1:
                cost_str = f"₹{cost:,.0f}" if isinstance(cost, (int, float)) else str(cost)
                st.markdown(
                    kpi_card_html(
                        "Estimated Cost",
                        cost_str,
                        "NSGA-II optimal solution",
                        "#7c3aed",
                    ),
                    unsafe_allow_html=True,
                )
            with nsga2_col2:
                temp_str = (
                    f"{temp_red:.2f}°C" if isinstance(temp_red, (int, float)) else str(temp_red)
                )
                st.markdown(
                    kpi_card_html(
                        "Estimated Temp Reduction",
                        temp_str,
                        "Matched from NSGA-II Pareto front",
                        "#0891b2",
                    ),
                    unsafe_allow_html=True,
                )

            with st.expander("View Full NSGA-II Solution Details"):
                st.json(
                    {
                        k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                        for k, v in best.items()
                    }
                )
        else:
            st.info(
                "No NSGA-II solutions available. Load an optimization results file to enable matching."
            )
