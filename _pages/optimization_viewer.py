"""
pages/optimization_viewer.py — Optimization Viewer page (NSGA-II Pareto Analysis).
"""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.scenario_engine import greedy_knapsack, find_closest_nsga2
from utils.theme import get_plotly_template, kpi_card_html


def _make_synthetic_nsga2() -> pd.DataFrame:
    """Generate synthetic NSGA-II solutions for demo when no CSV is loaded."""
    np.random.seed(42)
    n = 30
    interventions = [
        "Tree Planting + Cool Roofs",
        "Water Body Restoration",
        "Road Albedo Increase",
        "Community Cooling Centers",
        "Solar Reflective Pavements",
        "Green Corridors + NDVI",
        "Mixed: Canopy + Water",
        "High-Density Shade Infrastructure",
        "Urban Heat Monitoring Network",
        "Peri-Urban Green Buffer",
    ]
    costs = np.sort(np.random.uniform(200_000, 20_000_000, n))
    temp_red = 0.5 + (costs / 20_000_000) * 3.5 + np.random.normal(0, 0.3, n)
    temp_red = np.clip(temp_red, 0.1, 5.0)
    df = pd.DataFrame({
        "Estimated_Cost": costs,
        "Estimated_Temp_Reduction": temp_red,
        "Intervention_Plan": [interventions[i % len(interventions)] for i in range(n)],
    })
    max_eff = (df["Estimated_Temp_Reduction"] / df["Estimated_Cost"]).max()
    df["cost_effectiveness"] = (df["Estimated_Temp_Reduction"] / df["Estimated_Cost"]) / max_eff
    return df


def render():
    df_nsga2_raw   = st.session_state.get("df_nsga2")
    df_city        = st.session_state.get("df_city")
    scenario_deltas = st.session_state.get("scenario_deltas", {})
    dark           = st.session_state.get("dark_mode", False)
    tpl            = get_plotly_template(dark)

    # Use synthetic data if no real NSGA2 CSV loaded
    using_synthetic = (df_nsga2_raw is None or len(df_nsga2_raw) == 0)
    df_nsga2 = _make_synthetic_nsga2() if using_synthetic else df_nsga2_raw

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        '<h1>📊 Optimization Viewer — NSGA-II Pareto Analysis</h1>'
        '<p>Multi-objective Pareto-optimal intervention portfolio analysis</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if using_synthetic:
        st.info(
            "📊 No NSGA-II optimization CSV found — showing **synthetic illustrative data**. "
            "Add `data/NSGA2_Optimized_Solutions.csv` from your teammate's pipeline for real results."
        )

    # ── KPI Row ──────────────────────────────────────────────────────────────
    _render_kpi_row(df_nsga2)

    st.divider()

    # ── Pareto Front ─────────────────────────────────────────────────────────
    _render_pareto_front(df_nsga2, scenario_deltas, tpl)

    st.divider()

    # ── Top-5 Table ──────────────────────────────────────────────────────────
    _render_top5_table(df_nsga2)

    st.divider()

    # ── Budget Optimizer ─────────────────────────────────────────────────────
    _render_budget_optimizer(df_nsga2, df_city, tpl)

# ── Sub-renderers ─────────────────────────────────────────────────────────────

def _render_kpi_row(df: pd.DataFrame):
    total_solutions = len(df)

    best_temp_reduction = (
        df["Estimated_Temp_Reduction"].max()
        if "Estimated_Temp_Reduction" in df.columns
        else float("nan")
    )

    lowest_cost = (
        df["Estimated_Cost"].min()
        if "Estimated_Cost" in df.columns
        else float("nan")
    )

    if "cost_effectiveness" in df.columns:
        best_ce_row = df.loc[df["cost_effectiveness"].idxmax()]
        most_cost_effective = f"{best_ce_row['cost_effectiveness']:.3f}"
        ce_sub = (
            f"Temp −{best_ce_row.get('Estimated_Temp_Reduction', 0):.2f}°C "
            f"@ ₹{best_ce_row.get('Estimated_Cost', 0):,.0f}"
        )
    else:
        most_cost_effective = "N/A"
        ce_sub = "cost_effectiveness column missing"

    cols = st.columns(4)
    cards = [
        ("Pareto Solutions",     str(total_solutions),
         "on the Pareto front",                        "#2563eb"),
        ("Best Temp Reduction",  f"{best_temp_reduction:.2f}°C" if not np.isnan(best_temp_reduction) else "N/A",
         "maximum cooling achievable",                  "#e74c3c"),
        ("Lowest Cost Solution", f"₹{lowest_cost:,.0f}" if not np.isnan(lowest_cost) else "N/A",
         "minimum budget intervention",                 "#27ae60"),
        ("Most Cost-Effective",  most_cost_effective,
         ce_sub,                                        "#f39c12"),
    ]
    for col, (title, value, sub, accent) in zip(cols, cards):
        with col:
            st.markdown(kpi_card_html(title, value, sub, accent), unsafe_allow_html=True)


def _render_pareto_front(df: pd.DataFrame, scenario_deltas: dict, tpl: str):
    st.subheader("🌐 Pareto Front — Cost vs Temperature Reduction")

    if "Estimated_Cost" not in df.columns or "Estimated_Temp_Reduction" not in df.columns:
        st.warning("Required columns (Estimated_Cost, Estimated_Temp_Reduction) not found.")
        return

    plot_df = df.copy()
    if "cost_effectiveness" not in plot_df.columns:
        plot_df["cost_effectiveness"] = 0.5

    fig = px.scatter(
        plot_df,
        x="Estimated_Cost",
        y="Estimated_Temp_Reduction",
        color="cost_effectiveness",
        color_continuous_scale="Viridis",
        range_color=[0, 1],
        template=tpl,
        labels={
            "Estimated_Cost":          "Estimated Cost (INR)",
            "Estimated_Temp_Reduction": "Temperature Reduction (°C)",
            "cost_effectiveness":       "Cost Effectiveness",
        },
        title="NSGA-II Pareto Front",
        hover_data={c: True for c in plot_df.columns if c not in ["geometry"]},
        on_select="rerun",
    )

    # Star marker for closest NSGA2 solution to current scenario
    closest = find_closest_nsga2(df, scenario_deltas)
    if closest:
        fig.add_trace(go.Scatter(
            x=[closest.get("Estimated_Cost", 0)],
            y=[closest.get("Estimated_Temp_Reduction", 0)],
            mode="markers",
            marker=dict(symbol="star", size=18, color="#f1c40f", line=dict(width=2, color="#333")),
            name="Current Scenario Match",
            showlegend=True,
        ))

    fig.update_layout(height=450, margin=dict(t=50, b=36))
    selected = st.plotly_chart(fig, use_container_width=True, on_select="rerun")

    # Click detection → expandable intervention plan
    if selected and hasattr(selected, "selection") and selected.selection.get("points"):
        point = selected.selection["points"][0]
        pt_idx = point.get("point_index", 0)
        solution_row = plot_df.iloc[pt_idx]
        with st.expander("📋 Intervention Plan for Selected Solution", expanded=True):
            _render_intervention_plan(solution_row)


def _render_intervention_plan(row: pd.Series):
    """Display an expandable card with intervention details."""
    cols = [c for c in row.index if c not in ["geometry"]]
    details = row[cols].to_frame(name="Value").reset_index()
    details.columns = ["Parameter", "Value"]
    st.dataframe(details, use_container_width=True)


def _render_top5_table(df: pd.DataFrame):
    st.subheader("🏆 Top-5 Solutions by Cost Effectiveness")

    if "cost_effectiveness" not in df.columns:
        st.info("cost_effectiveness column not available.")
        return

    display_cols = [c for c in [
        "Estimated_Cost", "Estimated_Temp_Reduction", "cost_effectiveness",
        "ndvi_increase", "cool_roof_rate", "dist_water_reduce",
    ] if c in df.columns]

    top5 = (
        df.sort_values("cost_effectiveness", ascending=False)
        .head(5)[display_cols]
        .reset_index(drop=True)
    )
    top5.index = top5.index + 1
    st.dataframe(top5.round(4), use_container_width=True)

    # CSV export for top-10
    top10 = df.sort_values("cost_effectiveness", ascending=False).head(10)
    csv_bytes = top10.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Export Top-10 Solutions (CSV)",
        data=csv_bytes,
        file_name="nsga2_top10_solutions.csv",
        mime="text/csv",
    )


def _render_budget_optimizer(df_nsga2, df_city, tpl: str):
    st.subheader("💰 Budget Optimizer")

    budget = st.number_input(
        "Available Budget (INR)",
        min_value=100_000,
        max_value=500_000_000,
        value=5_000_000,
        step=100_000,
        format="%d",
    )

    if df_nsga2 is None or len(df_nsga2) == 0:
        st.info("No NSGA-II solutions available for budget allocation.")
        return

    # Greedy knapsack portfolio (re-runs on every budget change — fast)
    portfolio = greedy_knapsack(df_nsga2, float(budget))

    if portfolio.empty:
        st.warning("No solutions fit within the specified budget.")
        return

    st.subheader("Selected Portfolio")
    display_cols = [c for c in [
        "Estimated_Cost", "Estimated_Temp_Reduction", "cost_effectiveness",
        "ndvi_increase", "cool_roof_rate", "dist_water_reduce",
    ] if c in portfolio.columns]
    st.dataframe(portfolio[display_cols].reset_index(drop=True).round(4), use_container_width=True)

    # Waterfall chart of cumulative temperature reduction
    if "Estimated_Temp_Reduction" in portfolio.columns:
        _render_waterfall(portfolio, tpl)

    # KPI cards
    total_cost = float(portfolio["Estimated_Cost"].sum()) if "Estimated_Cost" in portfolio.columns else 0.0
    total_temp = float(portfolio["Estimated_Temp_Reduction"].sum()) if "Estimated_Temp_Reduction" in portfolio.columns else 0.0

    # Estimated households protected
    est_households = 0
    if df_city is not None and len(df_city) > 0 and "Has_Building" in df_city.columns:
        zone_count = len(portfolio)
        mean_building = float(df_city["Has_Building"].mean())
        # Rough proxy: households ≈ zones × mean_building × population_density_factor
        est_households = int(zone_count * mean_building * 500)  # ~500 residents per cell

    kpi_cols = st.columns(3)
    kpi_data = [
        ("Total Budget Allocated", f"₹{total_cost:,.0f}", f"of ₹{budget:,.0f} available", "#2563eb"),
        ("Expected Temp Reduction", f"{total_temp:.2f}°C", "cumulative across portfolio", "#e74c3c"),
        ("Households Protected",   f"{est_households:,}", "estimated beneficiaries",     "#27ae60"),
    ]
    for col, (title, value, sub, accent) in zip(kpi_cols, kpi_data):
        with col:
            st.markdown(kpi_card_html(title, value, sub, accent), unsafe_allow_html=True)

    # Download budget plan
    csv_bytes = portfolio.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download Budget Plan (CSV)",
        data=csv_bytes,
        file_name="budget_plan.csv",
        mime="text/csv",
    )


def _render_waterfall(portfolio: pd.DataFrame, tpl: str):
    """Plotly waterfall chart of cumulative temperature reduction per intervention."""
    temp_vals  = portfolio["Estimated_Temp_Reduction"].fillna(0).tolist()
    n          = len(temp_vals)
    labels     = [f"Intervention {i+1}" for i in range(n)] + ["Total"]
    measures   = ["relative"] * n + ["total"]
    values     = temp_vals + [sum(temp_vals)]

    fig = go.Figure(go.Waterfall(
        name="Cumulative Temp Reduction",
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        increasing={"marker": {"color": "#27ae60"}},
        decreasing={"marker": {"color": "#e74c3c"}},
        totals={"marker": {"color": "#2563eb"}},
    ))
    fig.update_layout(
        title="Cumulative Temperature Reduction per Intervention",
        yaxis_title="Temperature Reduction (°C)",
        template=tpl,
        height=360,
        margin=dict(t=50, b=36),
    )
    st.plotly_chart(fig, use_container_width=True)
