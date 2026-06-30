"""
pages/temporal_heatmap.py — Temporal Heatmap & Heat Pulse page for the HVI Dashboard.

Provides:
- 24-hour diurnal animation of LST using scatter_mapbox
- Play/Pause controls and frame speed selector
- Hour scrub slider and clock overlay badge
- Heat Index Zone comfort band annotations
- Real-time stats side panel
- Mean LST vs hour line chart with shaded Heat Index Zone regions
- Peak Danger Hour callout
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.theme import get_plotly_template


# ── Heat Index Zone classification ───────────────────────────────────────────

_HEAT_ZONES = [
    (35.0,  "Safe",           "#27ae60"),
    (40.0,  "Caution",        "#f1c40f"),
    (46.0,  "Danger",         "#e67e22"),
    (9999.0,"Extreme Danger", "#e74c3c"),
]


def _heat_index_zone(lst: float) -> tuple[str, str]:
    """Return (zone_label, color) for a given LST value."""
    for threshold, label, color in _HEAT_ZONES:
        if lst < threshold:
            return label, color
    return "Extreme Danger", "#e74c3c"


# ── Cache the 24-frame diurnal stack ─────────────────────────────────────────

@st.cache_data(show_spinner="Pre-computing 24 diurnal frames…")
def _build_diurnal_frames(
    lons: np.ndarray,
    lats: np.ndarray,
    lst_base: np.ndarray,
    hvi: np.ndarray,
    n_points: int = 3000,
) -> pd.DataFrame:
    """
    Pre-compute 24 diurnal frames.

    For each hour h (0–23):
        amplitude = (LST_max - LST_min) / 2   (per-city scalar)
        LST_t = LST_base + amplitude * sin(π * (h - 4) / 12)

    Returns a stacked N*24 DataFrame with columns:
        Longitude, Latitude, LST_base, LST_t, Final_HVI, hour
    """
    total = len(lons)
    # Downsample to n_points
    if total > n_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(total, size=n_points, replace=False)
    else:
        idx = np.arange(total)

    s_lons = lons[idx]
    s_lats = lats[idx]
    s_lst  = lst_base[idx]
    s_hvi  = hvi[idx]

    lst_min = float(s_lst.min())
    lst_max = float(s_lst.max())
    amplitude = (lst_max - lst_min) / 2.0

    frames = []
    for hour in range(24):
        lst_t = s_lst + amplitude * np.sin(np.pi * (hour - 4) / 12)
        df_h = pd.DataFrame(
            {
                "Longitude": s_lons,
                "Latitude":  s_lats,
                "LST_base":  s_lst,
                "LST_t":     lst_t,
                "Final_HVI": s_hvi,
                "hour":      hour,
            }
        )
        frames.append(df_h)

    return pd.concat(frames, ignore_index=True)


def render():
    df_city = st.session_state.get("df_city")
    dark = st.session_state.get("dark_mode", False)
    tpl = get_plotly_template(dark)
    selected_city = st.session_state.get("selected_city", "")

    # ── Branded header ────────────────────────────────────────────────────────
    st.markdown(
        '<div class="branded-header">'
        "<h1>⏱ Temporal Heatmap — 24-Hour Heat Pulse</h1>"
        "<p>Diurnal animation of Land Surface Temperature across all grid cells.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if df_city is None or len(df_city) == 0:
        st.warning("Data not loaded yet. Please wait for the loading sequence to complete.")
        return

    if "LST_Celsius" not in df_city.columns:
        st.error("LST_Celsius column is required for the temporal heatmap.")
        return

    # Reset anim_hour on city change
    prev_city = st.session_state.get("_th_prev_city", "")
    if selected_city != prev_city:
        st.session_state["anim_hour"] = 0
        st.session_state["_th_prev_city"] = selected_city

    if "anim_hour" not in st.session_state:
        st.session_state["anim_hour"] = 0

    # ── Pre-compute diurnal frames ────────────────────────────────────────────
    df_anim = _build_diurnal_frames(
        lons=df_city["Longitude"].values,
        lats=df_city["Latitude"].values,
        lst_base=df_city["LST_Celsius"].values,
        hvi=df_city["Final_HVI"].values if "Final_HVI" in df_city.columns
            else np.zeros(len(df_city)),
        n_points=3000,
    )

    # ── Derived per-hour statistics ───────────────────────────────────────────
    hourly_stats = (
        df_anim.groupby("hour")
        .agg(
            mean_lst=("LST_t", "mean"),
            count_high_hvi=("Final_HVI", lambda x: int((x > 0.6).sum())),
        )
        .reset_index()
    )

    peak_hour = int(hourly_stats.loc[hourly_stats["mean_lst"].idxmax(), "hour"])
    peak_lst  = float(hourly_stats.loc[hourly_stats["hour"] == peak_hour, "mean_lst"].iloc[0])

    # % of city in Danger or Extreme Danger at peak
    peak_frame = df_anim[df_anim["hour"] == peak_hour]
    danger_mask = peak_frame["LST_t"] >= 40.0
    pct_danger = float(danger_mask.sum()) / max(len(peak_frame), 1) * 100.0

    # ── Controls row ──────────────────────────────────────────────────────────
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 3, 3])

    with ctrl_col1:
        st.markdown("**▶ Playback**")
        play_col, pause_col = st.columns(2)
        with play_col:
            st.button("▶ Play", key="th_play", disabled=True,
                      help="Use the animation controls inside the map")
        with pause_col:
            st.button("⏸ Pause", key="th_pause", disabled=True,
                      help="Use the animation controls inside the map")

    with ctrl_col2:
        speed_label = st.select_slider(
            "⏩ Frame Speed",
            options=["0.5x", "1x", "2x"],
            value="1x",
            key="th_speed",
        )
        speed_map = {"0.5x": 1200, "1x": 600, "2x": 300}
        frame_ms = speed_map[speed_label]

    with ctrl_col3:
        current_hour = st.slider(
            "🕐 Hour Scrub",
            min_value=0,
            max_value=23,
            value=st.session_state["anim_hour"],
            step=1,
            key="th_hour_scrub",
            format="%02d:00",
        )
        st.session_state["anim_hour"] = current_hour

    # ── Map + stats side panel ────────────────────────────────────────────────
    map_col, stats_col = st.columns([7, 3])

    with map_col:
        # Clock overlay badge
        zone_label_now, zone_color_now = _heat_index_zone(
            float(
                hourly_stats.loc[hourly_stats["hour"] == current_hour, "mean_lst"].iloc[0]
            )
        )
        st.markdown(
            f"""
            <div style="
                display:inline-flex;align-items:center;gap:8px;
                background:#1a1a2e;color:white;
                padding:8px 16px;border-radius:20px;
                font-weight:600;font-size:0.9rem;margin-bottom:8px;
                border:2px solid {zone_color_now};
            ">
                🕐 <span style="font-size:1.1rem;">{current_hour:02d}:00</span>
                &nbsp;|&nbsp;
                <span style="color:{zone_color_now};">{zone_label_now}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Build animation figure
        lst_min_all = float(df_anim["LST_t"].min())
        lst_max_all = float(df_anim["LST_t"].max())

        fig_anim = px.scatter_mapbox(
            df_anim,
            lat="Latitude",
            lon="Longitude",
            color="LST_t",
            animation_frame="hour",
            color_continuous_scale="Hot",
            zoom=11,
            center={
                "lat": float(df_city["Latitude"].mean()),
                "lon": float(df_city["Longitude"].mean()),
            },
            mapbox_style="carto-positron",
            opacity=0.75,
            template=tpl,
            title="24-Hour Diurnal LST Animation",
            hover_data=["LST_t", "Final_HVI", "hour"],
            range_color=[lst_min_all, lst_max_all],
        )

        fig_anim.update_layout(
            margin=dict(l=0, r=0, t=40, b=0),
            height=500,
            coloraxis_colorbar=dict(title="LST (°C)"),
            updatemenus=[
                {
                    "type": "buttons",
                    "showactive": False,
                    "y": 1.06,
                    "x": 0.5,
                    "xanchor": "center",
                    "buttons": [
                        {
                            "label": "▶ Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": frame_ms, "redraw": True},
                                    "fromcurrent": True,
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                        {
                            "label": "⏸ Pause",
                            "method": "animate",
                            "args": [
                                [None],
                                {
                                    "frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate",
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                    ],
                }
            ],
        )

        st.plotly_chart(fig_anim, use_container_width=True)

        # Heat Index Zone annotation
        st.markdown(
            f"""
            <div style="
                background:{zone_color_now}22;
                border-left:4px solid {zone_color_now};
                border-radius:6px;padding:10px 14px;margin-top:4px;
                font-size:0.85rem;
            ">
                <b>Current Heat Index Zone at {current_hour:02d}:00:</b>
                &nbsp;<span style="color:{zone_color_now};font-weight:700;">{zone_label_now}</span>
                &nbsp;|&nbsp;
                <b>LST &lt; 35°C</b> → Safe (green) &nbsp;
                <b>35–40°C</b> → Caution (yellow) &nbsp;
                <b>40–46°C</b> → Danger (orange) &nbsp;
                <b>&gt;46°C</b> → Extreme Danger (red)
            </div>
            """,
            unsafe_allow_html=True,
        )

    with stats_col:
        st.markdown("**📊 Real-Time Stats**")

        current_mean_lst = float(
            hourly_stats.loc[hourly_stats["hour"] == current_hour, "mean_lst"].iloc[0]
        )
        current_high_hvi = int(
            hourly_stats.loc[hourly_stats["hour"] == current_hour, "count_high_hvi"].iloc[0]
        )
        current_zone_label, current_zone_color = _heat_index_zone(current_mean_lst)

        st.metric("🕐 Current Hour", f"{current_hour:02d}:00")
        st.metric("🌡 Mean LST", f"{current_mean_lst:.2f}°C")
        st.metric("🔴 High-HVI Cells (>0.6)", f"{current_high_hvi:,}")
        st.markdown(
            f"""
            <div style="
                background:{current_zone_color};color:white;
                padding:8px 12px;border-radius:8px;
                font-weight:700;text-align:center;margin-top:8px;
            ">
                {current_zone_label}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown("**⏰ Hourly Overview**")
        st.dataframe(
            hourly_stats.rename(
                columns={"hour": "Hour", "mean_lst": "Mean LST (°C)", "count_high_hvi": "High-HVI Cells"}
            )
            .assign(**{"Hour": lambda d: d["Hour"].apply(lambda h: f"{int(h):02d}:00")})
            .round({"Mean LST (°C)": 2})
            .reset_index(drop=True),
            use_container_width=True,
            height=320,
            hide_index=True,
        )

    # ── Peak Danger Hour callout ───────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="
            background:linear-gradient(90deg,#7f1d1d,#e74c3c);
            color:white;padding:14px 20px;border-radius:10px;
            font-weight:700;font-size:1rem;margin:16px 0 8px;
        ">
            ⚠ Peak Danger: {peak_hour:02d}:00 — {pct_danger:.1f}% of city in Danger or Extreme Danger zone
            &nbsp;(mean LST {peak_lst:.2f}°C)
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Mean LST vs hour line chart with shaded zones ─────────────────────────
    st.subheader("📈 Mean LST vs Hour (0–23)")

    fig_line = go.Figure()

    # Shaded Heat Index Zone bands
    zone_bands = [
        (0.0,  35.0, "#27ae60", "Safe"),
        (35.0, 40.0, "#f1c40f", "Caution"),
        (40.0, 46.0, "#e67e22", "Danger"),
        (46.0, float(hourly_stats["mean_lst"].max()) + 5, "#e74c3c", "Extreme Danger"),
    ]

    for y0, y1, color, label in zone_bands:
        if y1 > float(hourly_stats["mean_lst"].min()):
            fig_line.add_hrect(
                y0=y0,
                y1=min(y1, float(hourly_stats["mean_lst"].max()) + 2),
                fillcolor=color,
                opacity=0.12,
                line_width=0,
                annotation_text=label,
                annotation_position="right",
                annotation_font=dict(size=10, color=color),
            )

    # Mean LST line
    fig_line.add_trace(
        go.Scatter(
            x=hourly_stats["hour"],
            y=hourly_stats["mean_lst"],
            mode="lines+markers",
            name="Mean LST",
            line=dict(color="#e74c3c", width=2.5),
            marker=dict(size=6),
            hovertemplate="<b>%{x:02d}:00</b><br>Mean LST: %{y:.2f}°C<extra></extra>",
        )
    )

    # Peak danger hour vertical line
    fig_line.add_vline(
        x=peak_hour,
        line_dash="dash",
        line_color="#e74c3c",
        annotation_text=f"Peak: {peak_hour:02d}:00",
        annotation_position="top right",
        annotation_font=dict(color="#e74c3c", size=12),
    )

    # Current hour vertical line
    if current_hour != peak_hour:
        fig_line.add_vline(
            x=current_hour,
            line_dash="dot",
            line_color="#94a3b8",
            annotation_text=f"Now: {current_hour:02d}:00",
            annotation_position="top left",
            annotation_font=dict(color="#94a3b8", size=10),
        )

    fig_line.update_layout(
        xaxis=dict(
            title="Hour of Day",
            tickmode="linear",
            dtick=2,
            tickformat="%H:00",
            tickvals=list(range(0, 24, 2)),
            ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)],
        ),
        yaxis=dict(title="Mean LST (°C)"),
        height=360,
        margin=dict(t=20, b=40, l=10, r=80),
        template=tpl,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        showlegend=True,
    )

    st.plotly_chart(fig_line, use_container_width=True)
