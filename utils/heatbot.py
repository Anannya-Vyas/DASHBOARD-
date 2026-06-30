"""
utils/heatbot.py — HeatBot rule-based NLP assistant (no external API required).
Supports 30+ intent patterns and 4 slash commands.
"""
import re
import pandas as pd


# ─── Intent definitions ───────────────────────────────────────────────────────

def _handler_top_risk(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    top = df.nlargest(1, "Final_HVI").iloc[0]
    return (f"**Most at-risk zone:** ({top['Longitude']:.4f}°E, {top['Latitude']:.4f}°N)\n"
            f"- Final HVI: `{top['Final_HVI']:.3f}`\n"
            f"- Exposure: `{top.get('Exposure_Score', 'N/A')}`\n"
            f"- Risk Label: `{top.get('Heat_Risk_Label', 'N/A')}`")


def _handler_avg_hvi(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    return f"**Average HVI:** `{df['Final_HVI'].mean():.3f}` across {len(df):,} grid cells."


def _handler_ndvi_def(df=None, match=None) -> str:
    return ("**NDVI** (Normalised Difference Vegetation Index) measures vegetation density. "
            "Values close to 1 indicate dense vegetation; values near 0 indicate bare soil or built-up areas. "
            "Higher NDVI → lower heat vulnerability (better adaptive capacity).")


def _handler_ndbi_def(df=None, match=None) -> str:
    return ("**NDBI** (Normalised Difference Built-up Index) measures the concentration of built-up areas. "
            "Higher NDBI → more concrete/asphalt → higher heat retention → higher Exposure Score.")


def _handler_critical_zones(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    if "Heat_Risk_Label" in df.columns:
        n = int((df["Heat_Risk_Label"] == "Critical").sum())
        pct = round(n / len(df) * 100, 1)
        return f"**Critical risk zones:** `{n:,}` ({pct}% of total) with LST > 48°C."
    n = int((df["Final_HVI"] > 0.75).sum())
    return f"**Estimated critical zones** (HVI > 0.75): `{n:,}`"


def _handler_interventions(df=None, match=None) -> str:
    return ("**Recommended interventions:**\n"
            "1. 🌿 Increase canopy cover (NDVI)\n"
            "2. 🏠 Cool-roof policy adoption\n"
            "3. 💧 Restore/create water bodies\n"
            "4. 🛣 Road surface albedo increase\n"
            "5. 🏥 Community cooling centres")


def _handler_worst_area(df: pd.DataFrame, match=None) -> str:
    return _handler_top_risk(df)


def _handler_hvi_def(df=None, match=None) -> str:
    return ("**HVI** (Heat Vulnerability Index) = (Exposure + Sensitivity + (1 − Adaptive Capacity)) / 3\n"
            "- Range: 0 (safe) to 1 (critical)\n"
            "- Exposure: LST, NDBI, road proximity\n"
            "- Sensitivity: building density, road density\n"
            "- Adaptive Capacity: NDVI, distance to water")


def _handler_lst_def(df=None, match=None) -> str:
    return ("**LST** (Land Surface Temperature) is the radiative skin temperature measured by satellite. "
            f"Dataset range: 27.3°C – 51.0°C. High LST drives high Exposure Score.")


def _handler_mean_lst(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    return f"**Mean LST:** `{df['LST_Celsius'].mean():.1f}°C` | Max: `{df['LST_Celsius'].max():.1f}°C`"


def _handler_exposure(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    return (f"**Exposure Score** mean: `{df['Exposure_Score'].mean():.3f}`\n"
            f"Top driver: LST Celsius (weight 0.5)")


def _handler_sensitivity(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    return (f"**Sensitivity Score** mean: `{df['Sensitivity_Score'].mean():.3f}`\n"
            f"Derived from building density (0.6) and road density (0.4).")


def _handler_ac(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    return (f"**Adaptive Capacity Score** mean: `{df['Adaptive_Capacity_Score'].mean():.3f}`\n"
            f"Higher = more resilient. Driven by NDVI (0.6) and water proximity (0.4).")


def _handler_n_cells(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded yet."
    return f"**Total grid cells** in current view: `{len(df):,}`"


def _handler_city_compare(df=None, match=None) -> str:
    return "Use the **Insights & Policy** page to compare all four cities with radar and bar charts."


def _handler_policy_brief(df=None, match=None) -> str:
    return "Go to **Insights & Policy** and click **Generate Policy Brief** for AI-generated recommendations."


def _handler_map_help(df=None, match=None) -> str:
    return ("On the **Geospatial Map** page you can:\n"
            "- Switch between 8 data layers\n"
            "- Toggle the pydeck 3D HexagonLayer\n"
            "- Activate **Heat Pulse** animation\n"
            "- Use **Split View** for side-by-side comparison\n"
            "- Enable **Cooling Access** layer to find cooling deserts")


def _handler_scenario_help(df=None, match=None) -> str:
    return ("On the **Scenario Simulator** page, adjust sliders to simulate:\n"
            "- NDVI increase (canopy cover)\n"
            "- Cool-roof adoption rate\n"
            "- Distance-to-water reduction\n"
            "- Road albedo increase\n"
            "- Building density reduction")


def _handler_equity(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data loaded."
    from utils.equity_engine import compute_equity_metrics
    m = compute_equity_metrics(df)
    ratio = m.get("equity_gap_ratio")
    if ratio:
        return (f"**Equity Gap Ratio:** `{ratio:.2f}`\n"
                f"High-density zones are `{ratio:.1f}×` more vulnerable.\n"
                f"See **Health Impact** page for full analysis.")
    return "Equity data computing. Visit the **Health Impact** page."


def _handler_challenge(df=None, match=None) -> str:
    return "Head to **🎮 Challenge Mode** to spend ₹10M on interventions and compete against the AI-optimal solution!"


def _handler_shap(df=None, match=None) -> str:
    return ("On the **AI Explainability** page you'll find:\n"
            "- Global SHAP feature importances\n"
            "- NDVI identified as the top cooling factor\n"
            "- Per-zone waterfall SHAP decompositions\n"
            "- Model confidence intervals")


def _handler_demo(df=None, match=None) -> str:
    return "Click **▶ Start Demo Tour** in the sidebar to activate hands-free demo mode with TTS narration."


def _handler_download(df=None, match=None) -> str:
    return "Visit **Insights & Policy** and click **Download HTML Report** to get a full report with embedded charts."


def _handler_budget(df=None, match=None) -> str:
    return "The **Budget Optimizer** on the Optimization Viewer page lets you enter a real budget and finds the best intervention portfolio."


def _handler_pareto(df=None, match=None) -> str:
    return "The **Optimization Viewer** page shows the NSGA-II Pareto front: cost vs temperature reduction for all optimal solutions."


def _handler_distance_water(df: pd.DataFrame, match=None) -> str:
    if df is None or len(df) == 0: return "No data."
    return (f"**Mean distance to water:** `{df['Distance_to_Water_Meters'].mean():.0f}m`\n"
            f"Max: `{df['Distance_to_Water_Meters'].max():.0f}m` | Min: `{df['Distance_to_Water_Meters'].min():.0f}m`")


def _handler_cooling_desert(df=None, match=None) -> str:
    return "**Cooling Deserts** are zones with Has_Building=1 and Distance_to_Water > 800m. Activate the **Cooling Access** layer on the map to see them."


def _handler_3d(df=None, match=None) -> str:
    return "Toggle **3D Heat Surface** on the Geospatial Map page to see LST extruded as a 3D mountain landscape."


def _handler_future(df=None, match=None) -> str:
    return "The **Future Projections** page shows 30-year HVI trends under Business-As-Usual, Green City, and Worst-Case scenarios."


def _handler_temporal(df=None, match=None) -> str:
    return "The **Temporal Heatmap** page animates LST variation across all 24 hours. Peak danger occurs around 14:00."


def _handler_confidence(df=None, match=None) -> str:
    return "Enable **🎯 Show Model Confidence** on the map to see uncertain zones fade out. Full confidence report on the AI Explainability page."


def _handler_persona(df=None, match=None) -> str:
    return "Click any point on the **Geospatial Map** or **Digital Twin** page to generate a Vulnerability Persona narrative for that zone."


def _handler_help(df=None, match=None) -> str:
    return ("**HeatBot commands:**\n"
            "- `/top5risks` — top 5 high-risk zones\n"
            "- `/citysummary` — city statistics\n"
            "- `/bestintervention` — best intervention\n"
            "- `/exportbrief` — how to export\n\n"
            "Ask me anything about HVI, NDVI, LST, equity, maps, or interventions!")


INTENTS = [
    {"id": "top_risk",      "patterns": [r"most.?at.?risk", r"worst.?zone", r"highest.?hvi", r"most.?vulnerable", r"riskiest"], "handler": _handler_top_risk},
    {"id": "avg_hvi",       "patterns": [r"average.?hvi", r"mean.?hvi", r"what.?is.?hvi", r"hvi.?score"], "handler": _handler_avg_hvi},
    {"id": "ndvi_def",      "patterns": [r"what.?is.?ndvi", r"ndvi.?mean", r"explain.?ndvi", r"ndvi.?stand"], "handler": _handler_ndvi_def},
    {"id": "ndbi_def",      "patterns": [r"what.?is.?ndbi", r"ndbi.?mean", r"explain.?ndbi"], "handler": _handler_ndbi_def},
    {"id": "hvi_def",       "patterns": [r"what.?is.?hvi", r"explain.?hvi", r"hvi.?formula", r"hvi.?calcul"], "handler": _handler_hvi_def},
    {"id": "lst_def",       "patterns": [r"what.?is.?lst", r"land.?surface.?temp", r"surface.?temperature"], "handler": _handler_lst_def},
    {"id": "critical_zones","patterns": [r"critical.?zone", r"how.?many.?critical", r"danger.?zone", r"emergency"], "handler": _handler_critical_zones},
    {"id": "interventions", "patterns": [r"interven", r"recommendation", r"what.?should", r"how.?to.?fix", r"mitigat"], "handler": _handler_interventions},
    {"id": "worst_area",    "patterns": [r"show.?me.?worst", r"worst.?area", r"hottest", r"maximum.?hvi"], "handler": _handler_worst_area},
    {"id": "mean_lst",      "patterns": [r"mean.?lst", r"average.?temp", r"avg.?temp", r"mean.?temperature"], "handler": _handler_mean_lst},
    {"id": "exposure",      "patterns": [r"exposure.?score", r"exposure.?index", r"physical.?heat"], "handler": _handler_exposure},
    {"id": "sensitivity",   "patterns": [r"sensitivity.?score", r"sensitivity.?index", r"socio"], "handler": _handler_sensitivity},
    {"id": "adaptive",      "patterns": [r"adaptive.?capacity", r"cooling.?capacity", r"resilience"], "handler": _handler_ac},
    {"id": "n_cells",       "patterns": [r"how.?many.?(cells|points|rows|data)", r"total.?grid", r"dataset.?size"], "handler": _handler_n_cells},
    {"id": "city_compare",  "patterns": [r"compar.?cit", r"cities.?differ", r"which.?city"], "handler": _handler_city_compare},
    {"id": "policy_brief",  "patterns": [r"policy.?brief", r"policy.?report", r"recommendation.?report"], "handler": _handler_policy_brief},
    {"id": "map_help",      "patterns": [r"map.?layer", r"how.?use.?map", r"switch.?layer", r"heat.?pulse"], "handler": _handler_map_help},
    {"id": "scenario_help", "patterns": [r"scenario.?sim", r"what.?if", r"slider", r"simulation"], "handler": _handler_scenario_help},
    {"id": "equity",        "patterns": [r"equity", r"inequality", r"fair", r"disparity", r"justice"], "handler": _handler_equity},
    {"id": "challenge",     "patterns": [r"game", r"challenge", r"gamif", r"play", r"medal"], "handler": _handler_challenge},
    {"id": "shap",          "patterns": [r"shap", r"explain.?ai", r"feature.?import", r"why.?risk"], "handler": _handler_shap},
    {"id": "demo",          "patterns": [r"demo.?mode", r"auto.?tour", r"presentation.?mode"], "handler": _handler_demo},
    {"id": "download",      "patterns": [r"download", r"export.?report", r"html.?report", r"pdf"], "handler": _handler_download},
    {"id": "budget",        "patterns": [r"budget", r"cost", r"spend", r"invest", r"₹", r"inr"], "handler": _handler_budget},
    {"id": "pareto",        "patterns": [r"pareto", r"optim", r"nsga", r"front"], "handler": _handler_pareto},
    {"id": "distance_water","patterns": [r"water.?distanc", r"distanc.?water", r"near.?water", r"water.?body"], "handler": _handler_distance_water},
    {"id": "cooling_desert","patterns": [r"cooling.?desert", r"no.?water.?access", r"isolated.?zone"], "handler": _handler_cooling_desert},
    {"id": "3d_map",        "patterns": [r"3d", r"three.?d", r"surface.?plot", r"terrain"], "handler": _handler_3d},
    {"id": "future",        "patterns": [r"future", r"project", r"forecast", r"2034", r"2054", r"30.?year"], "handler": _handler_future},
    {"id": "temporal",      "patterns": [r"temporal", r"time.?of.?day", r"diurnal", r"hour", r"24.?hour"], "handler": _handler_temporal},
    {"id": "confidence",    "patterns": [r"confidence", r"uncertain", r"model.?accuracy", r"reliability"], "handler": _handler_confidence},
    {"id": "persona",       "patterns": [r"persona", r"neighborhood.?profile", r"click.?zone", r"zone.?story"], "handler": _handler_persona},
    {"id": "help",          "patterns": [r"help", r"commands", r"what.?can.?you", r"heatbot"], "handler": _handler_help},
]

# ─── Slash commands ───────────────────────────────────────────────────────────

def _cmd_top5_risks(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0: return "No data available."
    top5 = df.nlargest(5, "Final_HVI")[["Longitude", "Latitude", "Final_HVI"]].reset_index(drop=True)
    rows = "\n".join(
        f"{i+1}. ({r['Longitude']:.4f}, {r['Latitude']:.4f}) — HVI: `{r['Final_HVI']:.3f}`"
        for i, r in top5.iterrows()
    )
    return f"**Top 5 Risk Zones:**\n{rows}"


def _cmd_city_summary(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0: return "No data available."
    return (f"**City Summary:**\n"
            f"- Cells: `{len(df):,}`\n"
            f"- Mean HVI: `{df['Final_HVI'].mean():.3f}`\n"
            f"- Mean LST: `{df['LST_Celsius'].mean():.1f}°C`\n"
            f"- Mean NDVI: `{df['NDVI'].mean():.3f}`")


def _cmd_best_intervention(df=None) -> str:
    return ("**Best single intervention (by impact/cost):**\n"
            "🌿 **Tree Planting** — NDVI +0.05, ₹500k\n"
            "Highest cooling ROI per rupee invested.")


def _cmd_export_brief(df=None) -> str:
    return "Go to **Insights & Policy** → click **Generate Policy Brief** → then **Download HTML Report**."


SLASH_COMMANDS = {
    "/top5risks":        _cmd_top5_risks,
    "/citysummary":      _cmd_city_summary,
    "/bestintervention": lambda df: _cmd_best_intervention(df),
    "/exportbrief":      lambda df: _cmd_export_brief(df),
}


# ─── Query parser ─────────────────────────────────────────────────────────────

def parse_query(query: str, df: pd.DataFrame | None) -> str:
    """
    Match query against slash commands first, then intent patterns.
    Returns a Markdown-formatted response string.
    """
    q = query.strip()

    # Slash commands
    for cmd, handler in SLASH_COMMANDS.items():
        if q.lower().startswith(cmd):
            return handler(df)

    # Intent matching
    q_lower = q.lower()
    for intent in INTENTS:
        for pattern in intent["patterns"]:
            if re.search(pattern, q_lower):
                return intent["handler"](df)

    # Graceful fallback
    keywords = re.findall(r"\b\w{4,}\b", q_lower)
    if keywords:
        keyword = keywords[0]
        if df is not None and len(df) > 0:
            fallback_stats = (f"Mean HVI: {df['Final_HVI'].mean():.3f}, "
                              f"Mean LST: {df['LST_Celsius'].mean():.1f}°C, "
                              f"Cells: {len(df):,}")
            return (f"I couldn't find a specific answer, but here's what I know about "
                    f"**{keyword}** in the current dataset: {fallback_stats}.")
    return ("I'm not sure about that. Try asking about HVI, NDVI, LST, critical zones, "
            "interventions, or type `/help` for a command list.")
