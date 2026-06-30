"""
HVI Dashboard — Urban Heat Vulnerability Intelligence
Entry point: streamlit run app.py
"""
import streamlit as st
import streamlit.components.v1 as components

from utils.theme import inject_css
from utils.data_loader import load_all_data

# ─── CONFIG BLOCK ─────────────────────────────────────────────────────────────
CONFIG = {
    "raw_csv":       "data/Chandigarh_Final_ML_Dataset_V2.csv",
    "uhi_csv":       "data/Final_UHI_Results.csv",
    "nsga2_csv":     "data/NSGA2_Optimized_Solutions.csv",
    "model_pkl":     "data/rf_model.pkl",
    "processed_csv": "data/Processed_HVI.csv",
}
APP_VERSION = "1.0.0"
CITIES = ["All Cities", "Kolkata", "Angul", "Ongole", "Karimnagar"]
PAGES = [
    "🏠 Overview",
    "🗺 Geospatial Map",
    "⚙ Scenario Simulator",
    "🤖 Digital Twin",
    "⏱ Temporal Heatmap",
    "🔬 AI Explainability",
    "📊 Optimization Viewer",
    "🏥 Health Impact",
    "🔮 Future Projections",
    "📋 Insights & Policy",
    "🎮 Challenge Mode",
]

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HVI Dashboard — Urban Heat Vulnerability Intelligence",
    page_icon="🌡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── SESSION STATE DEFAULTS ───────────────────────────────────────────────────
defaults = {
    "dark_mode": False,
    "selected_city": "All Cities",
    "current_page": "🏠 Overview",
    "demo_mode_active": False,
    "demo_page_index": 0,
    "scenario_deltas": {
        "ndvi_increase": 0.0, "cool_roof_rate": 0.0,
        "dist_water_reduce": 0.0, "road_albedo": 0.0, "building_density": 0.0,
    },
    "digital_twin_overrides": {},
    "selected_zone_coords": None,
    "persona_collection": [],
    "heatbot_history": [],
    "heatbot_open": False,
    "map_layer": "HVI Layer",
    "map_zoom": 12.0,
    "map_center": {"lat": 30.72, "lon": 76.77},
    "split_view_active": False,
    "split_left_layer": "HVI Layer",
    "split_right_layer": "LST Layer",
    "model_loaded": False,
    "rf_model": None,
    "satellite_validation_cache": None,
    "point_calc_coords": None,
    "challenge_leaderboard": [],
    "shap_values_cache": None,
    "challenge_budget_remaining": 10_000_000.0,
    "challenge_current_hvi": 0.5,
    "challenge_purchases": [],
    "anim_hour": 0,
    "policy_brief": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── CSS + THEME ──────────────────────────────────────────────────────────────
inject_css(st.session_state["dark_mode"])

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
try:
    load_all_data(CONFIG)
except Exception as e:
    st.error(f"Data load error: {e}")


# ─── PAGE ROUTER ──────────────────────────────────────────────────────────────
def _route_page(page: str):
    try:
        if page == "🏠 Overview":
            from _pages import overview; overview.render()
        elif page == "🗺 Geospatial Map":
            from _pages import geospatial_map; geospatial_map.render()
        elif page == "⚙ Scenario Simulator":
            from _pages import scenario_simulator; scenario_simulator.render()
        elif page == "🤖 Digital Twin":
            from _pages import digital_twin; digital_twin.render()
        elif page == "⏱ Temporal Heatmap":
            from _pages import temporal_heatmap; temporal_heatmap.render()
        elif page == "🔬 AI Explainability":
            from _pages import ai_explainability; ai_explainability.render()
        elif page == "📊 Optimization Viewer":
            from _pages import optimization_viewer; optimization_viewer.render()
        elif page == "🏥 Health Impact":
            from _pages import health_impact; health_impact.render()
        elif page == "🔮 Future Projections":
            from _pages import future_projections; future_projections.render()
        elif page == "📋 Insights & Policy":
            from _pages import insights_policy; insights_policy.render()
        elif page == "🎮 Challenge Mode":
            from _pages import challenge_mode; challenge_mode.render()
    except Exception as e:
        import traceback
        st.error(f"Page error on '{page}': {type(e).__name__}: {e}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="font-size:1.4rem;font-weight:700;margin-bottom:4px;">🌡 HVI Dashboard</div>'
        '<div style="font-size:0.75rem;color:#94a3b8;margin-bottom:12px;">Urban Heat Vulnerability Intelligence</div>',
        unsafe_allow_html=True
    )

    # City selector
    city_idx = CITIES.index(st.session_state["selected_city"]) \
        if st.session_state["selected_city"] in CITIES else 0
    new_city = st.selectbox("🏙 City", CITIES, index=city_idx)
    if new_city != st.session_state["selected_city"]:
        st.session_state["selected_city"] = new_city
        df_main = st.session_state.get("df_main")
        if df_main is not None:
            if new_city == "All Cities":
                st.session_state["df_city"] = df_main
            else:
                st.session_state["df_city"] = df_main[df_main["City"] == new_city].reset_index(drop=True)
        # Reset challenge HVI when city changes
        df_city = st.session_state.get("df_city")
        if df_city is not None and len(df_city) > 0 and "Final_HVI" in df_city.columns:
            st.session_state["challenge_current_hvi"] = float(df_city["Final_HVI"].mean())
        st.rerun()

    st.divider()

    # Page navigation
    page_idx = PAGES.index(st.session_state["current_page"]) \
        if st.session_state["current_page"] in PAGES else 0
    new_page = st.radio("📑 Navigate", PAGES, index=page_idx)
    if new_page != st.session_state["current_page"]:
        st.session_state["current_page"] = new_page
        st.rerun()

    st.divider()

    # Dark mode toggle
    dark_label = "☀ Light Mode" if st.session_state["dark_mode"] else "🌙 Dark Mode"
    if st.button(dark_label, use_container_width=True):
        st.session_state["dark_mode"] = not st.session_state["dark_mode"]
        st.rerun()

    # Demo mode
    demo_label = "⏸ Pause Demo" if st.session_state["demo_mode_active"] else "▶ Start Demo Tour"
    if st.button(demo_label, use_container_width=True):
        st.session_state["demo_mode_active"] = not st.session_state["demo_mode_active"]
        st.session_state["demo_page_index"] = 0
        st.rerun()

    st.divider()
    st.caption(f"v{APP_VERSION} | Chandigarh_Final_ML_Dataset_V2.csv")
    st.caption("Random Forest R²=0.956")

# ─── DEMO MODE BANNER ─────────────────────────────────────────────────────────
if st.session_state["demo_mode_active"]:
    idx = st.session_state["demo_page_index"]
    page = PAGES[idx % len(PAGES)]
    df_city = st.session_state.get("df_city")
    mean_hvi = round(float(df_city["Final_HVI"].mean()), 3) if df_city is not None and "Final_HVI" in df_city.columns else 0.0
    st.info(f"🎬 **Demo Tour** — {page} | Mean HVI: {mean_hvi} | Page {idx+1}/{len(PAGES)}")

# ─── PAGE ROUTER ──────────────────────────────────────────────────────────────
_route_page(st.session_state["current_page"])

# ─── FLOATING BACK TO TOP ─────────────────────────────────────────────────────
components.html("""
<style>
.fab-btn {
    position: fixed; z-index: 9999;
    width: 46px; height: 46px; border-radius: 50%;
    border: none; cursor: pointer; font-size: 18px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.35);
    display: flex; align-items: center; justify-content: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.fab-btn:hover { transform: scale(1.1); box-shadow: 0 6px 20px rgba(0,0,0,0.45); }
#btn-top  { bottom: 24px; right: 24px; background: #e74c3c; color: white; }
#btn-chat { bottom: 80px; right: 24px; background: #2563eb; color: white; }
</style>
<button id="btn-top" class="fab-btn" title="Back to top"
  onclick="window.parent.document.querySelector('.main').scrollTo({top:0,behavior:'smooth'})">↑</button>
""", height=0)

# ─── FLOATING HEATBOT CHAT ────────────────────────────────────────────────────
components.html("""
<style>
#heatbot-fab {
    position: fixed; bottom: 80px; right: 24px;
    width: 46px; height: 46px; border-radius: 50%;
    background: #2563eb; color: white; border: none; cursor: pointer;
    font-size: 20px; box-shadow: 0 4px 16px rgba(37,99,235,0.5);
    z-index: 9998; display: flex; align-items: center; justify-content: center;
    transition: transform 0.2s;
}
#heatbot-fab:hover { transform: scale(1.1); }
#heatbot-panel {
    position: fixed; bottom: 136px; right: 16px; width: 320px;
    background: #1e293b; border-radius: 16px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
    z-index: 9997; display: none; flex-direction: column;
    overflow: hidden; border: 1px solid #334155;
}
#heatbot-panel.open { display: flex; }
.hb-header {
    background: #2563eb; color: white; padding: 12px 16px;
    font-weight: 700; font-size: 0.9rem;
    display: flex; align-items: center; gap: 8px;
}
.hb-msgs {
    max-height: 240px; overflow-y: auto; padding: 12px;
    display: flex; flex-direction: column; gap: 6px;
}
.hb-msg-user {
    background: #2563eb; color: white; border-radius: 12px 12px 4px 12px;
    padding: 8px 12px; font-size: 0.82rem; align-self: flex-end; max-width: 85%;
}
.hb-msg-bot {
    background: #334155; color: #e2e8f0; border-radius: 12px 12px 12px 4px;
    padding: 8px 12px; font-size: 0.82rem; align-self: flex-start; max-width: 85%;
}
.hb-input-row {
    display: flex; gap: 6px; padding: 10px 12px;
    border-top: 1px solid #334155; background: #1e293b;
}
.hb-input {
    flex: 1; background: #0f172a; color: #e2e8f0; border: 1px solid #475569;
    border-radius: 8px; padding: 8px 10px; font-size: 0.82rem; outline: none;
}
.hb-send {
    background: #2563eb; color: white; border: none;
    border-radius: 8px; padding: 8px 12px; cursor: pointer; font-weight: 700;
    font-size: 0.85rem;
}
.hb-send:hover { background: #1d4ed8; }
.hb-commands {
    padding: 4px 12px 8px; display: flex; flex-wrap: wrap; gap: 4px;
}
.hb-cmd {
    background: #334155; color: #94a3b8; border: none; border-radius: 6px;
    padding: 3px 8px; font-size: 0.72rem; cursor: pointer;
}
.hb-cmd:hover { background: #475569; color: white; }
</style>

<button id="heatbot-fab" onclick="toggleHeatbot()" title="Ask HeatBot">💬</button>

<div id="heatbot-panel">
  <div class="hb-header">💬 HeatBot — Ask me anything</div>
  <div class="hb-msgs" id="hb-msgs">
    <div class="hb-msg-bot">Hi! Ask me about HVI, NDVI, risk zones, or type a slash command.</div>
  </div>
  <div class="hb-commands">
    <button class="hb-cmd" onclick="sendCmd('/top5risks')">/top5risks</button>
    <button class="hb-cmd" onclick="sendCmd('/citysummary')">/citysummary</button>
    <button class="hb-cmd" onclick="sendCmd('/bestintervention')">/bestintervention</button>
    <button class="hb-cmd" onclick="sendCmd('What is HVI?')">What is HVI?</button>
    <button class="hb-cmd" onclick="sendCmd('Which zone is most at risk?')">Most at risk?</button>
  </div>
  <div class="hb-input-row">
    <input class="hb-input" id="hb-input" placeholder="Ask HeatBot..." 
           onkeydown="if(event.key==='Enter') sendMessage()"/>
    <button class="hb-send" onclick="sendMessage()">Send</button>
  </div>
</div>

<script>
function toggleHeatbot() {
    var panel = document.getElementById('heatbot-panel');
    panel.classList.toggle('open');
}

function addMessage(text, role) {
    var msgs = document.getElementById('hb-msgs');
    var div = document.createElement('div');
    div.className = role === 'user' ? 'hb-msg-user' : 'hb-msg-bot';
    div.textContent = text;
    msgs.appendChild(div);
    msgs.scrollTop = msgs.scrollHeight;
}

function sendCmd(cmd) {
    document.getElementById('hb-input').value = cmd;
    sendMessage();
}

// Simple client-side intent matching for instant responses
var intents = [
    {p: /hvi|heat vulnerability/i, r: "HVI = (Exposure + Sensitivity + (1-Adaptive Capacity)) / 3. Range: 0 (safe) to 1 (critical)."},
    {p: /ndvi/i, r: "NDVI measures vegetation density. Higher NDVI = more green cover = lower heat vulnerability."},
    {p: /ndbi/i, r: "NDBI measures built-up density. Higher NDBI = more concrete = more heat retention."},
    {p: /most.?at.?risk|worst.?zone|highest.?hvi/i, r: "Check the High-Risk Zone Leaderboard on the Overview page for top-10 critical zones."},
    {p: /average.?hvi|mean.?hvi/i, r: "Check the Mean HVI KPI card at the top of the Overview page for your selected city."},
    {p: /critical.?zone|how.?many.?critical/i, r: "Critical zones (HVI > 0.75 or LST > 48°C) are shown in the KPI cards on the Overview page."},
    {p: /interven|recommend|fix/i, r: "Top interventions: 🌿 Canopy Cover, 🏠 Cool Roofs, 💧 Water Bodies, 🛣 Road Albedo. See Scenario Simulator!"},
    {p: /satellite|live.?data|open.?meteo/i, r: "The Satellite Validation panel pings Open-Meteo API for live apparent temperature at Chandigarh (30.74°N, 76.78°E)."},
    {p: /map|geospatial/i, r: "Go to 🗺 Geospatial Map. You can switch 11 layers, toggle 3D surface, Heat Pulse animation, and Split View."},
    {p: /scenario|what.?if|slider/i, r: "Go to ⚙ Scenario Simulator to adjust mitigation levers and watch HVI distribution shift in real time."},
    {p: /digital.?twin/i, r: "Click any zone on 🤖 Digital Twin to apply per-zone interventions and see the propagation effect."},
    {p: /challenge|game|medal/i, r: "Go to 🎮 Challenge Mode! Spend ₹10M on interventions and try to beat the AI-optimal score."},
    {p: /export|report|download/i, r: "Go to 📋 Insights & Policy → Generate HTML Report to download a full report with charts."},
    {p: /equity|fair|disparity/i, r: "Go to 🏥 Health Impact → Equity Analysis. Displays equity gap ratio and automated alerts."},
    {p: /3d|terrain|surface/i, r: "On 🗺 Geospatial Map, toggle '3D Heat Surface' to see LST extruded as a mountain landscape."},
    {p: /future|project|2034|2054/i, r: "Go to 🔮 Future Projections for 30-year BAU, Green City, and Worst Case scenarios with tipping-point alerts."},
    {p: /shap|explain|feature.?import/i, r: "Go to 🔬 AI Explainability for SHAP feature importances and data-driven correlation analysis."},
    {p: /budget|cost|₹|inr/i, r: "Go to 📊 Optimization Viewer → Budget Optimizer. Enter your budget and get the best intervention portfolio."},
    {p: /top5risks/i, r: "Top-5 risk zones shown on Overview page Leaderboard. Navigate there and sort by HVI or Priority Score."},
    {p: /citysummary/i, r: "City Summary: Check the KPI cards row at top of Overview page for total cells, mean HVI, LST, and risk driver."},
    {p: /bestintervention/i, r: "Best single intervention by ROI: Tree Planting (NDVI +0.05, 500k). Highest cooling per rupee invested."},
    {p: /help|commands|what.?can/i, r: "Commands: /top5risks /citysummary /bestintervention. Ask about: HVI, NDVI, NDBI, maps, scenarios, equity, export, challenge mode!"},
];

function getResponse(query) {
    for (var i = 0; i < intents.length; i++) {
        if (intents[i].p.test(query)) return intents[i].r;
    }
    return "I didn't catch that. Try asking about HVI, NDVI, LST, maps, scenario simulator, or equity analysis. Type 'help' for commands.";
}

function sendMessage() {
    var input = document.getElementById('hb-input');
    var query = input.value.trim();
    if (!query) return;
    addMessage(query, 'user');
    input.value = '';
    setTimeout(function() {
        addMessage(getResponse(query), 'bot');
    }, 200);
}
</script>
""", height=0)
