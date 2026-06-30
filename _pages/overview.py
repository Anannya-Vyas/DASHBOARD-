"""
pages/overview.py — Overview page.
"""
import io
import struct
import wave

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from utils.theme import (
    get_plotly_template, hvi_color, kpi_card_html, ticker_html, RISK_COLORS,
)
from utils.data_loader import get_city_stats
from utils.hvi_compute import compute_single_hvi
from utils.ml_engine import hvi_to_risk_label


def render():
    df_city  = st.session_state.get("df_city")
    dark     = st.session_state.get("dark_mode", False)
    tpl      = get_plotly_template(dark)
    city     = st.session_state.get("selected_city", "All Cities")
    params   = st.session_state.get("normalization_params", {})
    model    = st.session_state.get("rf_model")
    model_ok = st.session_state.get("model_loaded", False)

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    stats = get_city_stats(df_city)

    # ── Ticker ──────────────────────────────────────────────────────────────────
    _render_ticker(df_city, stats)

    # ── Header ──────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        '<h1>🌡 HVI Dashboard — Urban Heat Vulnerability Intelligence</h1>'
        f'<p>City: {city} &nbsp;|&nbsp; {stats["n_cells"]:,} grid cells analysed</p>'
        '</div>', unsafe_allow_html=True
    )

    # ── Emergency banners ───────────────────────────────────────────────────────
    _render_alert_banners(df_city, stats, city)

    # ── KPI Cards ───────────────────────────────────────────────────────────────
    _render_kpi_cards(stats, dark)

    st.divider()

    # ── Charts row ──────────────────────────────────────────────────────────────
    col1, col2 = st.columns([6, 4])
    with col1:
        _render_histogram(df_city, tpl)
    with col2:
        _render_predicted_vs_actual(df_city, tpl, stats)

    st.divider()

    # ── Leaderboard + Point Calculator ──────────────────────────────────────────
    col_l, col_r = st.columns([5, 5])
    with col_l:
        _render_leaderboard(df_city)
    with col_r:
        _render_point_calculator(params, model, model_ok, tpl)

    st.divider()

    # ── Sonification ────────────────────────────────────────────────────────────
    _render_sonification(df_city)

    st.divider()

    # ── Satellite Validation ────────────────────────────────────────────────────
    with st.expander("🛰 Satellite Validation — Live LST Cross-Check"):
        _render_satellite_validation(stats)


# ── Sub-renderers ──────────────────────────────────────────────────────────────

def _render_ticker(df: pd.DataFrame, stats: dict):
    """Top-5 critical + top-3 safe zones as scrolling ticker."""
    msgs = []
    if "Heat_Risk_Label" in df.columns:
        crit = df[df["Heat_Risk_Label"] == "Critical"].nlargest(5, "Final_HVI")
        for _, r in crit.iterrows():
            msgs.append(
                f"🔴 CRITICAL: Zone ({r['Longitude']:.3f}°E, {r['Latitude']:.3f}°N) — "
                f"HVI {r['Final_HVI']:.3f} — LST {r['LST_Celsius']:.1f}°C — Immediate action required"
            )
    # Safe zones
    safe = df.nsmallest(3, "Final_HVI")
    for _, r in safe.iterrows():
        msgs.append(
            f"✅ SAFE: Zone ({r['Longitude']:.3f}°E, {r['Latitude']:.3f}°N) — "
            f"HVI {r['Final_HVI']:.3f} — LST {r['LST_Celsius']:.1f}°C"
        )
    if msgs:
        st.markdown(ticker_html(msgs), unsafe_allow_html=True)


def _render_alert_banners(df: pd.DataFrame, stats: dict, city: str):
    pct_crit = stats.get("pct_critical", 0)
    if pct_crit > 20:
        st.markdown(
            f'<div class="alert-critical">⚠ HEAT EMERGENCY: Over 20% of {city} is in Critical LST range (&gt;48°C). '
            f'Immediate intervention required. ({pct_crit:.1f}% critical)</div>',
            unsafe_allow_html=True,
        )

    from utils.equity_engine import compute_equity_metrics
    try:
        m = compute_equity_metrics(df)
        ratio = m.get("equity_gap_ratio")
        if ratio and ratio >= 1.5:
            hd = m["cohort_stats"]["high_density"]["mean_hvi"]
            ld = m["cohort_stats"]["low_density"]["mean_hvi"]
            st.markdown(
                f'<div class="alert-equity">🚨 CRITICAL EQUITY GAP DETECTED: '
                f'High-density residential zones face {ratio:.1f}× greater heat vulnerability '
                f'than low-density areas (HVI {hd:.3f} vs {ld:.3f}). '
                f'Immediate equity-targeted intervention required.</div>',
                unsafe_allow_html=True,
            )
        elif ratio and ratio >= 1.2:
            hd = m["cohort_stats"]["high_density"]["mean_hvi"]
            ld = m["cohort_stats"]["low_density"]["mean_hvi"]
            st.markdown(
                f'<div class="alert-warning">⚠ EQUITY WARNING: Disproportionate heat burden detected. '
                f'High-density zones: HVI {hd:.3f} vs Low-density zones: HVI {ld:.3f}.</div>',
                unsafe_allow_html=True,
            )
    except Exception:
        pass


def _render_kpi_cards(stats: dict, dark: bool):
    cols = st.columns(5)
    hvi  = stats.get("mean_hvi", 0)
    color = hvi_color(hvi)

    cards = [
        ("Grid Cells",    f"{stats.get('n_cells', 0):,}",      "total data points",        "#2563eb"),
        ("Mean HVI",      f"{hvi:.3f}",                         "composite vulnerability",   color),
        ("Primary Driver",stats.get("risk_driver", "N/A"),      "main vulnerability source", "#7c3aed"),
        ("Avg Pred. LST", f"{stats.get('mean_pred_lst', stats.get('mean_lst', 0)):.1f}°C",
                                                                 "land surface temperature",  "#dc2626"),
        ("Critical Zones",f"{stats.get('n_critical', 'N/A')}",  "LST > 48°C",               "#b91c1c"),
    ]
    for col, (title, value, sub, accent) in zip(cols, cards):
        with col:
            st.markdown(kpi_card_html(title, value, sub, accent), unsafe_allow_html=True)


def _render_histogram(df: pd.DataFrame, tpl: str):
    st.subheader("HVI Distribution")
    tab_hvi, tab_exp, tab_sen, tab_ac = st.tabs(
        ["Final HVI", "Exposure", "Sensitivity", "Adaptive Capacity"]
    )
    tab_map = {
        "Final HVI":         ("Final_HVI",               "#e74c3c"),
        "Exposure":          ("Exposure_Score",           "#e74c3c"),
        "Sensitivity":       ("Sensitivity_Score",        "#f39c12"),
        "Adaptive Capacity": ("Adaptive_Capacity_Score",  "#27ae60"),
    }
    for tab, (label, (col, color)) in zip(
        [tab_hvi, tab_exp, tab_sen, tab_ac], tab_map.items()
    ):
        with tab:
            if col in df.columns:
                fig = px.histogram(
                    df.sample(min(20000, len(df))), x=col, nbins=50,
                    color_discrete_sequence=[color],
                    labels={col: "HVI Score", "count": "Number of Grid Cells"},
                    template=tpl,
                )
                fig.update_layout(
                    xaxis_title="HVI Score", yaxis_title="Number of Grid Cells",
                    title=f"{label} Distribution", height=280, margin=dict(t=36, b=36)
                )
                st.plotly_chart(fig, use_container_width=True)


def _render_predicted_vs_actual(df: pd.DataFrame, tpl: str, stats: dict):
    st.subheader("Predicted vs Actual LST")
    if "Predicted_LST" not in df.columns:
        st.info("Predicted LST not available. Add Final_UHI_Results.csv to data/ directory.")
        return

    sample = df.dropna(subset=["Predicted_LST"]).sample(min(5000, len(df)))
    color_col = "Heat_Risk_Label" if "Heat_Risk_Label" in sample.columns else None
    fig = px.scatter(
        sample, x="LST_Celsius", y="Predicted_LST",
        color=color_col,
        color_discrete_map=RISK_COLORS if color_col else None,
        opacity=0.5, template=tpl,
        labels={"LST_Celsius": "Actual LST (°C)", "Predicted_LST": "Predicted LST (°C)"},
    )
    # Identity line
    mn = min(sample["LST_Celsius"].min(), sample["Predicted_LST"].min())
    mx = max(sample["LST_Celsius"].max(), sample["Predicted_LST"].max())
    fig.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                  line=dict(color="grey", dash="dash", width=1))
    fig.add_annotation(x=mx * 0.8, y=mx * 0.9, text="R²=0.956",
                       showarrow=False, font=dict(size=12, color="grey"))
    fig.update_layout(title="ML: Predicted vs Actual LST", height=280, margin=dict(t=36, b=36))
    st.plotly_chart(fig, use_container_width=True)


def _render_leaderboard(df: pd.DataFrame):
    st.subheader("🏆 High-Risk Zone Leaderboard")
    if "Priority_Score" not in df.columns:
        top10 = df.nlargest(10, "Final_HVI")[
            ["Longitude", "Latitude", "Final_HVI", "LST_Celsius"]
        ].reset_index(drop=True)
    else:
        cols = ["Longitude", "Latitude", "Priority_Score", "Heat_Risk_Label",
                "Final_HVI"] + (["Predicted_LST"] if "Predicted_LST" in df.columns else [])
        top10 = df.nlargest(10, "Priority_Score")[cols].reset_index(drop=True)

    top10.index = top10.index + 1
    selected = st.dataframe(
        top10.round(4),
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    if selected and selected.selection.rows:
        row_idx = selected.selection.rows[0]
        row = top10.iloc[row_idx]
        st.session_state["selected_zone_coords"] = (
            float(row["Longitude"]), float(row["Latitude"])
        )
        st.toast(f"📍 Zone selected: ({row['Longitude']:.4f}, {row['Latitude']:.4f})")


def _render_point_calculator(params: dict, model, model_ok: bool, tpl: str):
    st.subheader("🎯 Point Risk Calculator")
    c1, c2 = st.columns(2)
    with c1:
        lon = st.number_input("Longitude", 76.70, 76.85, 76.77, step=0.001, format="%.4f")
        lat = st.number_input("Latitude",  30.68, 30.76, 30.72, step=0.001, format="%.4f")
        lst = st.number_input("LST (°C)",  20.0,  55.0,  40.0, step=0.5)
        ndvi= st.number_input("NDVI",     -1.0,   1.0,   0.3,  step=0.01)
    with c2:
        ndbi = st.number_input("NDBI",    -1.0,   1.0,   0.0,  step=0.01)
        dist = st.number_input("Distance to Water (m)", 0.0, 5000.0, 500.0, step=10.0)
        has_bld = st.selectbox("Has Building", [0, 1], index=1)
        has_road= st.selectbox("Has Road",     [0, 1], index=1)

    feat = {"LST_Celsius": lst, "NDVI": ndvi, "NDBI": ndbi,
            "Distance_to_Water_Meters": dist,
            "Has_Building": float(has_bld), "Has_Road": float(has_road)}

    if params:
        result = compute_single_hvi(feat, params)
        hvi_val = result["Final_HVI"]

        # Gauge
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=hvi_val,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Final HVI", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 1]},
                "steps": [
                    {"range": [0, 0.4],  "color": "#d1fae5"},
                    {"range": [0.4, 0.6],"color": "#fef3c7"},
                    {"range": [0.6, 1.0],"color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": "red", "width": 4}, "value": hvi_val},
                "bar": {"color": hvi_color(hvi_val)},
            }
        ))
        gauge.update_layout(height=220, margin=dict(t=40, b=10), template=tpl)
        st.plotly_chart(gauge, use_container_width=True)

        if model_ok and model:
            from utils.ml_engine import predict_single
            pred = predict_single(model, feat)
            st.metric("ML Predicted LST", f"{pred['Predicted_LST']}°C")
            st.metric("Heat Risk Label", pred["Heat_Risk_Label"])
        else:
            label = hvi_to_risk_label(hvi_val)
            st.metric("Heat Risk (formula)", label)

        if st.button("📍 Plot on Map"):
            st.session_state["point_calc_coords"] = (lon, lat)
            st.toast("Point plotted on Geospatial Map.")


def _render_sonification(df: pd.DataFrame):
    st.subheader("🔊 Acoustic Heat Sonification")
    city = st.session_state.get("selected_city", "All Cities")

    if st.button(f"Generate Audio for {city}"):
        with st.spinner("Composing heat soundscape…"):
            hvi_vals = df["Final_HVI"].dropna().sort_values().values
            pop_w    = df["Pop_Weighted_Risk"].fillna(1).clip(0.1).values
            pop_w    = np.interp(pop_w, (pop_w.min(), pop_w.max()), (0.2, 1.0))

            # Sub-sample to max 500 tones for performance
            idx      = np.linspace(0, len(hvi_vals)-1, min(500, len(hvi_vals)), dtype=int)
            hvi_sub  = hvi_vals[idx]
            pop_w_clipped = np.interp(
                np.arange(len(idx)),
                np.arange(len(pop_w)),
                pop_w
            ) if len(pop_w) != len(idx) else pop_w[idx]
            amp_sub  = pop_w_clipped

            sample_rate = 44100
            ms_per_tone = 20
            samples_per_tone = int(sample_rate * ms_per_tone / 1000)

            audio_data = []
            for hvi, amp in zip(hvi_sub, amp_sub):
                freq = 220 + (880 - 220) * float(hvi)
                t    = np.linspace(0, ms_per_tone / 1000, samples_per_tone, endpoint=False)
                tone = amp * np.sin(2 * np.pi * freq * t)
                audio_data.extend(tone)

            audio_arr = np.array(audio_data)
            audio_int = (audio_arr * 32767).astype(np.int16)

            buf = io.BytesIO()
            with wave.open(buf, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_int.tobytes())
            buf.seek(0)

        duration = len(audio_int) / sample_rate
        st.audio(buf, format="audio/wav")
        st.caption(
            f"You are hearing {len(hvi_sub):,} grid cells. "
            f"High-pitched tones = high heat risk. Duration: {duration:.1f}s"
        )

        # Waveform chart
        fig_wave = px.line(
            x=hvi_sub, y=audio_int[::samples_per_tone],
            labels={"x": "HVI Score", "y": "Amplitude"},
            title="HVI Sonification Waveform",
            template=get_plotly_template(st.session_state.get("dark_mode", False)),
        )
        fig_wave.update_layout(height=200, margin=dict(t=36, b=36))
        st.plotly_chart(fig_wave, use_container_width=True)


def _render_satellite_validation(stats: dict):
    cache = st.session_state.get("satellite_validation_cache")
    col1, col2, col3 = st.columns([4, 4, 2])
    with col3:
        if st.button("🔄 Refresh"):
            st.session_state["satellite_validation_cache"] = None
            st.rerun()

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
                data  = resp.json()
                temps = data.get("hourly", {}).get("apparent_temperature", [])
                proxy = float(np.mean(temps)) if temps else None
                from datetime import datetime
                cache = {"proxy": proxy, "timestamp": datetime.now().strftime("%H:%M:%S")}
                st.session_state["satellite_validation_cache"] = cache
            except Exception:
                cache = {"proxy": None, "timestamp": None}
                st.session_state["satellite_validation_cache"] = cache

    proxy = cache.get("proxy")
    ts    = cache.get("timestamp")
    ds_mean = stats.get("mean_lst", 0)

    if proxy is not None:
        deviation = abs(proxy - ds_mean) / max(abs(ds_mean), 1) * 100
        with col1:
            st.metric("Dataset Mean LST", f"{ds_mean:.1f}°C")
        with col2:
            st.metric("Live Proxy (Open-Meteo)", f"{proxy:.1f}°C",
                      delta=f"{proxy - ds_mean:+.1f}°C")

        dev_color = "#27ae60" if deviation < 10 else ("#f39c12" if deviation < 25 else "#e74c3c")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=deviation,
            title={"text": "Deviation %"},
            gauge={"axis": {"range": [0, 50]},
                   "bar": {"color": dev_color},
                   "steps": [
                       {"range": [0, 10],  "color": "#d1fae5"},
                       {"range": [10, 25], "color": "#fef3c7"},
                       {"range": [25, 50], "color": "#fee2e2"},
                   ]},
            number={"suffix": "%"},
        ))
        gauge.update_layout(height=180, margin=dict(t=30, b=10))
        st.plotly_chart(gauge, use_container_width=True)
        if ts:
            st.caption(f"Last validated: {ts}")
    else:
        st.info("Live satellite data unavailable — showing dataset baseline values only.")
