"""
pages/challenge_mode.py — Challenge Mode: gamified HVI reduction simulator.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from utils.scenario_engine import apply_scenario, greedy_knapsack, CHALLENGE_INTERVENTIONS
from utils.theme import get_plotly_template, kpi_card_html

_TOTAL_BUDGET = 10_000_000  # ₹10,000,000 virtual budget


def render():
    df_city = st.session_state.get("df_city")
    dark = st.session_state.get("dark_mode", False)
    tpl = get_plotly_template(dark)
    params = st.session_state.get("normalization_params", {})

    # ── Branded header ───────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        "<h1>🎮 Challenge Mode — HVI Reduction Challenge</h1>"
        "<p>Spend your virtual ₹10,000,000 budget to reduce urban heat vulnerability. Beat the AI!</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    # ── Session state initialization ─────────────────────────────────────────
    baseline_hvi = float(df_city["Final_HVI"].mean()) if "Final_HVI" in df_city.columns else 0.5

    if st.session_state.get("challenge_budget_remaining") is None:
        st.session_state["challenge_budget_remaining"] = float(_TOTAL_BUDGET)
    if st.session_state.get("challenge_current_hvi") is None:
        st.session_state["challenge_current_hvi"] = baseline_hvi
    if "challenge_leaderboard" not in st.session_state:
        st.session_state["challenge_leaderboard"] = []
    if "challenge_purchases" not in st.session_state:
        st.session_state["challenge_purchases"] = []
    if "challenge_leaderboard" not in st.session_state:
        st.session_state["challenge_leaderboard"] = []
    if "challenge_purchases" not in st.session_state:
        st.session_state["challenge_purchases"] = []

    budget_remaining = st.session_state["challenge_budget_remaining"]
    current_hvi = st.session_state["challenge_current_hvi"]
    scenario_deltas = st.session_state["scenario_deltas"]

    # ── Starting stats ───────────────────────────────────────────────────────
    col_start1, col_start2, col_start3 = st.columns(3)
    with col_start1:
        st.markdown(
            kpi_card_html("Starting HVI", f"{baseline_hvi:.3f}", "City baseline", "#e74c3c"),
            unsafe_allow_html=True,
        )
    with col_start2:
        hvi_reduction = baseline_hvi - current_hvi
        reduction_color = "#27ae60" if hvi_reduction >= 0 else "#e74c3c"
        st.markdown(
            kpi_card_html(
                "Current HVI",
                f"{current_hvi:.3f}",
                f"Reduction: {hvi_reduction:+.4f}",
                reduction_color,
            ),
            unsafe_allow_html=True,
        )
    with col_start3:
        budget_pct = (budget_remaining / _TOTAL_BUDGET) * 100
        st.markdown(
            kpi_card_html(
                "Budget Remaining",
                f"₹{budget_remaining:,.0f}",
                f"{budget_pct:.1f}% of ₹{_TOTAL_BUDGET:,}",
                "#2563eb",
            ),
            unsafe_allow_html=True,
        )

    # Budget progress bar
    st.progress(max(0.0, budget_remaining / _TOTAL_BUDGET), text=f"Budget: ₹{budget_remaining:,.0f} / ₹{_TOTAL_BUDGET:,}")

    # Reset button
    if st.button("🔄 Reset Challenge"):
        st.session_state["challenge_budget_remaining"] = float(_TOTAL_BUDGET)
        st.session_state["challenge_current_hvi"] = baseline_hvi
        st.session_state["scenario_deltas"] = {}
        st.session_state["challenge_purchases"] = []
        st.rerun()

    st.divider()

    # ── HVI Gauge ────────────────────────────────────────────────────────────
    st.subheader("📊 Live HVI Gauge")
    gauge_color = (
        "#27ae60" if current_hvi < 0.4 else ("#f39c12" if current_hvi < 0.6 else "#e74c3c")
    )
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=current_hvi,
        delta={"reference": baseline_hvi, "valueformat": ".3f"},
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Current Mean HVI", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 1], "tickformat": ".1f"},
            "steps": [
                {"range": [0, 0.4],  "color": "#d1fae5"},
                {"range": [0.4, 0.6], "color": "#fef3c7"},
                {"range": [0.6, 1.0], "color": "#fee2e2"},
            ],
            "threshold": {"line": {"color": "red", "width": 4}, "value": 0.6},
            "bar": {"color": gauge_color},
        },
    ))
    fig_gauge.update_layout(height=260, margin=dict(t=40, b=10), template=tpl)
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.divider()

    # ── Intervention cards in 2×3 grid ───────────────────────────────────────
    st.subheader("🏗 Available Interventions")

    interventions = CHALLENGE_INTERVENTIONS  # list of dicts
    n_interventions = len(interventions)

    # Render 2 rows of 3 columns
    for row_start in range(0, n_interventions, 3):
        cols = st.columns(3)
        for col_idx, interv_idx in enumerate(range(row_start, min(row_start + 3, n_interventions))):
            inv = interventions[interv_idx]
            with cols[col_idx]:
                can_afford = budget_remaining >= inv["cost"]
                card_border = "#27ae60" if can_afford else "#9ca3af"
                st.markdown(
                    f"""
                    <div style="border:2px solid {card_border};border-radius:10px;padding:14px;
                                margin-bottom:8px;background:{'#f0fdf4' if can_afford else '#f9fafb'}">
                        <div style="font-size:1.4rem;margin-bottom:4px">{inv['name'].split()[0]}</div>
                        <div style="font-weight:700;font-size:0.95rem">{' '.join(inv['name'].split()[1:])}</div>
                        <div style="color:#6b7280;font-size:0.8rem;margin:4px 0">Effect: {inv['label']}</div>
                        <div style="font-weight:600;color:#1a5276">₹{inv['cost']:,}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                buy_key = f"buy_{interv_idx}_{inv['key']}"
                if st.button(
                    f"🛒 Buy" if can_afford else "❌ Insufficient Budget",
                    key=buy_key,
                    disabled=not can_afford,
                    use_container_width=True,
                ):
                    # Deduct cost
                    st.session_state["challenge_budget_remaining"] -= inv["cost"]

                    # Apply delta
                    current_deltas = st.session_state.get("scenario_deltas", {})
                    current_deltas[inv["key"]] = current_deltas.get(inv["key"], 0.0) + inv["delta"]
                    st.session_state["scenario_deltas"] = current_deltas

                    # Recompute HVI
                    df_sim = apply_scenario(df_city, params, current_deltas)
                    new_hvi = float(df_sim["Final_HVI"].mean()) if "Final_HVI" in df_sim.columns else current_hvi
                    st.session_state["challenge_current_hvi"] = new_hvi

                    # Record purchase
                    purchases = st.session_state.get("challenge_purchases", [])
                    purchases.append(inv["name"])
                    st.session_state["challenge_purchases"] = purchases

                    st.toast(f"✅ {inv['name']} purchased! HVI → {new_hvi:.4f}")
                    st.rerun()

    # ── Purchases list ────────────────────────────────────────────────────────
    purchases = st.session_state.get("challenge_purchases", [])
    if purchases:
        st.caption(f"**Purchased:** {', '.join(purchases)}")

    st.divider()

    # ── Submit Solution ──────────────────────────────────────────────────────
    st.subheader("🏆 Submit Your Solution")
    player_name = st.text_input("Your Name / Team Name", value="Player 1", max_chars=32)

    if st.button("🎯 Submit Solution", type="primary"):
        if baseline_hvi > 0:
            challenge_score = (baseline_hvi - current_hvi) / baseline_hvi * 100
        else:
            challenge_score = 0.0

        # AI-optimal benchmark using greedy knapsack
        inv_df = pd.DataFrame([
            {
                "name": inv["name"],
                "key": inv["key"],
                "delta": inv["delta"],
                "Estimated_Cost": float(inv["cost"]),
                "cost_effectiveness": inv["delta"] / inv["cost"] * 1e6,
            }
            for inv in CHALLENGE_INTERVENTIONS
        ])
        ai_selected = greedy_knapsack(inv_df, float(_TOTAL_BUDGET))

        # Compute AI HVI reduction
        ai_deltas = {}
        for _, r in ai_selected.iterrows():
            ai_deltas[r["key"]] = ai_deltas.get(r["key"], 0.0) + float(r["delta"])

        if ai_deltas and params:
            df_ai_sim = apply_scenario(df_city, params, ai_deltas)
            ai_hvi = float(df_ai_sim["Final_HVI"].mean()) if "Final_HVI" in df_ai_sim.columns else baseline_hvi
        else:
            ai_hvi = baseline_hvi

        ai_score = (baseline_hvi - ai_hvi) / baseline_hvi * 100 if baseline_hvi > 0 else 0.0
        delta_vs_ai = challenge_score - ai_score

        # Medal
        if challenge_score >= ai_score * 0.95:
            medal = "🥇 Gold"
            medal_color = "#f59e0b"
        elif challenge_score >= ai_score * 0.90:
            medal = "🥈 Silver"
            medal_color = "#94a3b8"
        elif challenge_score >= ai_score * 0.85:
            medal = "🥉 Bronze"
            medal_color = "#b45309"
        else:
            medal = "🎖 Participant"
            medal_color = "#6b7280"

        # Result card
        st.markdown(
            f"""
            <div style="border:3px solid {medal_color};border-radius:14px;padding:20px;
                        background:{'#fffbeb' if 'Gold' in medal else '#f8fafc'};margin:12px 0">
                <h2 style="color:{medal_color};margin:0">{medal}</h2>
                <p style="font-size:1.1rem;margin:8px 0">
                    <strong>{player_name}</strong> reduced HVI by
                    <strong>{challenge_score:.2f}%</strong>
                </p>
                <table style="font-size:0.9rem">
                    <tr><td><strong>Your Score</strong></td><td>{challenge_score:.2f}%</td></tr>
                    <tr><td><strong>AI-Optimal Score</strong></td><td>{ai_score:.2f}%</td></tr>
                    <tr><td><strong>Delta vs AI</strong></td>
                        <td style="color:{'#27ae60' if delta_vs_ai >= 0 else '#e74c3c'}">
                            {delta_vs_ai:+.2f}%
                        </td>
                    </tr>
                    <tr><td><strong>Budget Spent</strong></td>
                        <td>₹{(_TOTAL_BUDGET - st.session_state['challenge_budget_remaining']):,.0f}</td>
                    </tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Confetti on Gold
        if "Gold" in medal:
            components.html(
                """
                <script src="https://cdn.jsdelivr.net/npm/canvas-confetti@1.6.0/dist/confetti.browser.min.js"></script>
                <script>
                  confetti({
                    particleCount: 180,
                    spread: 90,
                    origin: { y: 0.4 },
                    colors: ['#f59e0b','#fbbf24','#fcd34d','#ef4444','#22c55e']
                  });
                </script>
                """,
                height=0,
            )

        # Save to leaderboard
        leaderboard = st.session_state.get("challenge_leaderboard", [])
        leaderboard.append({
            "Name": player_name,
            "Score (%)": round(challenge_score, 2),
            "HVI Reduction": round(baseline_hvi - current_hvi, 4),
            "Budget Used (₹)": int(_TOTAL_BUDGET - st.session_state["challenge_budget_remaining"]),
            "Medal": medal,
        })
        # Keep only top 5 by score
        leaderboard = sorted(leaderboard, key=lambda x: x["Score (%)"], reverse=True)[:5]
        st.session_state["challenge_leaderboard"] = leaderboard

        st.toast(f"Solution submitted! {medal} — {challenge_score:.2f}% HVI reduction")

    # ── Session Leaderboard ──────────────────────────────────────────────────
    leaderboard = st.session_state.get("challenge_leaderboard", [])
    if leaderboard:
        st.subheader("🏅 Session Leaderboard")
        lb_df = pd.DataFrame(leaderboard)

        # Style the leaderboard
        def _medal_style(val):
            if "Gold" in str(val):
                return "background-color:#fffbeb;color:#92400e;font-weight:700"
            elif "Silver" in str(val):
                return "background-color:#f1f5f9;color:#475569;font-weight:700"
            elif "Bronze" in str(val):
                return "background-color:#fef3c7;color:#78350f;font-weight:700"
            return ""

        styled_lb = lb_df.style.applymap(_medal_style, subset=["Medal"])
        st.dataframe(styled_lb, use_container_width=True, hide_index=True)
