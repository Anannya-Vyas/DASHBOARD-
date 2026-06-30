"""
utils/theme.py — CSS injection and Plotly theming for HVI Dashboard.
"""
import streamlit as st

# ─── COLOR CONSTANTS ──────────────────────────────────────────────────────────
RISK_COLORS = {
    "Low":      "#27ae60",
    "Moderate": "#f1c40f",
    "Medium":   "#f39c12",
    "High":     "#e67e22",
    "Critical": "#e74c3c",
}

SUBINDEX_COLORS = {
    "Exposure":          "#e74c3c",
    "Sensitivity":       "#f39c12",
    "Adaptive Capacity": "#27ae60",
}

HEAT_COLOR_RANGE = [
    [0,   45, 105, 38,  255],   # dark green
    [64,  166, 217, 106, 255],  # light green
    [128, 253, 231, 37,  255],  # yellow
    [192, 244, 109, 67,  255],  # orange
    [255, 215, 25,  28,  255],  # dark red
]

# ─── CSS STRINGS ──────────────────────────────────────────────────────────────
_BASE_CSS = """
<style>
/* ── Cards ── */
.kpi-card {{
    background: {card_bg};
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 16px rgba(0,0,0,{shadow_alpha});
    transition: transform 0.2s, box-shadow 0.2s;
    border-left: 4px solid {accent};
    margin-bottom: 8px;
}}
.kpi-card:hover {{
    transform: scale(1.03);
    box-shadow: 0 8px 24px rgba(0,0,0,{hover_shadow});
}}
.kpi-title {{
    font-size: 0.75rem; font-weight: 600;
    color: {muted}; text-transform: uppercase; letter-spacing: 0.08em;
}}
.kpi-value {{
    font-size: 1.8rem; font-weight: 700; color: {text}; line-height: 1.2;
}}
.kpi-sub {{
    font-size: 0.7rem; color: {muted};
}}

/* ── Header ── */
.branded-header {{
    background: linear-gradient(135deg, {h1}, {h2});
    color: white;
    padding: 16px 24px;
    border-radius: 12px;
    margin-bottom: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}}
.branded-header h1 {{
    margin: 0; font-size: 1.6rem; font-weight: 700;
}}
.branded-header p {{
    margin: 4px 0 0; font-size: 0.85rem; opacity: 0.85;
}}

/* ── Ticker ── */
.ticker-bar {{
    background: {ticker_bg};
    color: {ticker_text};
    padding: 8px 0;
    overflow: hidden;
    border-radius: 6px;
    margin-bottom: 12px;
    font-size: 0.82rem;
    font-weight: 500;
}}
.ticker-inner {{
    display: inline-block;
    white-space: nowrap;
    animation: ticker-scroll 40s linear infinite;
}}
.ticker-inner:hover {{ animation-play-state: paused; }}
@keyframes ticker-scroll {{
    0%   {{ transform: translateX(100vw); }}
    100% {{ transform: translateX(-100%); }}
}}

/* ── Chat bubbles ── */
.chat-bubble-user {{
    background: #2563eb; color: white;
    padding: 8px 14px; border-radius: 18px 18px 4px 18px;
    margin: 4px 0 4px auto; max-width: 80%;
    font-size: 0.85rem; display: inline-block; float: right; clear: both;
}}
.chat-bubble-bot {{
    background: {bot_bubble}; color: {text};
    padding: 8px 14px; border-radius: 18px 18px 18px 4px;
    margin: 4px auto 4px 0; max-width: 80%;
    font-size: 0.85rem; display: inline-block; float: left; clear: both;
}}

/* ── Alert banners ── */
.alert-critical {{
    background: linear-gradient(90deg, #7f1d1d, #e74c3c);
    color: white; padding: 12px 20px; border-radius: 8px;
    font-weight: 700; margin-bottom: 12px;
    animation: pulse-red 2s infinite;
}}
.alert-equity {{
    background: linear-gradient(90deg, #7c2d12, #ea580c);
    color: white; padding: 12px 20px; border-radius: 8px;
    font-weight: 700; margin-bottom: 12px;
}}
.alert-warning {{
    background: linear-gradient(90deg, #78350f, #d97706);
    color: white; padding: 12px 20px; border-radius: 8px;
    font-weight: 600; margin-bottom: 12px;
}}
@keyframes pulse-red {{
    0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.85; }}
}}

/* ── Chart containers ── */
.chart-card {{
    background: {card_bg};
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 12px rgba(0,0,0,{shadow_alpha});
    margin-bottom: 16px;
}}

/* ── Responsive ── */
@media (max-width: 768px) {{
    .kpi-card {{ width: 100% !important; }}
    .branded-header h1 {{ font-size: 1.2rem; }}
}}

/* ── Pulsing circle for Heat Pulse ── */
.heat-pulse-dot {{
    position: absolute;
    border-radius: 50%;
    background: rgba(231, 76, 60, 0.6);
    animation: heat-pulse 1.5s ease-in-out infinite;
}}
@keyframes heat-pulse {{
    0%, 100% {{ transform: scale(1); opacity: 0.8; }}
    50%       {{ transform: scale(1.6); opacity: 0.3; }}
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-thumb {{ background: {accent}; border-radius: 3px; }}
</style>
"""

_LIGHT_VARS = dict(
    card_bg="#ffffff", shadow_alpha="0.08", hover_shadow="0.16",
    accent="#e74c3c", text="#1f2937", muted="#6b7280",
    h1="#1a5276", h2="#2980b9",
    ticker_bg="#1a5276", ticker_text="#ffffff",
    bot_bubble="#f3f4f6",
)

_DARK_VARS = dict(
    card_bg="#1e293b", shadow_alpha="0.3", hover_shadow="0.5",
    accent="#e74c3c", text="#f1f5f9", muted="#94a3b8",
    h1="#1a1a2e", h2="#16213e",
    ticker_bg="#0f172a", ticker_text="#f1f5f9",
    bot_bubble="#334155",
)

LIGHT_CSS = _BASE_CSS.format(**_LIGHT_VARS)
DARK_CSS  = _BASE_CSS.format(**_DARK_VARS)


def inject_css(dark_mode: bool = False) -> None:
    """Inject theme CSS into the Streamlit app."""
    css = DARK_CSS if dark_mode else LIGHT_CSS
    st.markdown(css, unsafe_allow_html=True)


def get_plotly_template(dark_mode: bool = False) -> str:
    """Return the appropriate Plotly theme template name."""
    return "plotly_dark" if dark_mode else "plotly_white"


def kpi_card_html(title: str, value: str, sub: str = "", color: str = "") -> str:
    """Return styled KPI card HTML."""
    border = f"border-left-color:{color};" if color else ""
    return (
        f'<div class="kpi-card" style="{border}">'
        f'<div class="kpi-title">{title}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


def hvi_color(hvi: float) -> str:
    """Return color string for an HVI value."""
    if hvi < 0.4:
        return RISK_COLORS["Low"]
    elif hvi <= 0.6:
        return RISK_COLORS["High"]
    else:
        return RISK_COLORS["Critical"]


def ticker_html(messages: list[str]) -> str:
    """Return HTML for the scrolling ticker bar."""
    separator = " &nbsp;•&nbsp; "
    content = separator.join(messages)
    return (
        f'<div class="ticker-bar">'
        f'<span class="ticker-inner">{content}</span>'
        f'</div>'
    )
