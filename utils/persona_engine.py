"""
utils/persona_engine.py — Hyper-local Vulnerability Persona Generator.
"""
import pandas as pd


# ─── Zone type classification ─────────────────────────────────────────────────

ZONE_TYPES = {
    "dense_residential": lambda r: r["Has_Building"] == 1 and r["Has_Road"] == 1,
    "industrial":        lambda r: r["NDBI"] > 0.1,
    "green_buffer":      lambda r: r["NDVI"] > 0.4,
    "sparse_peri":       lambda r: r["Has_Building"] == 0 and r["NDVI"] <= 0.2,
    "transit_corridor":  lambda r: r["Has_Road"] == 1 and r["Has_Building"] == 0,
}

ZONE_LABELS = {
    "dense_residential": "Dense Residential Area",
    "industrial":        "Industrial Corridor",
    "green_buffer":      "Green Buffer Zone",
    "sparse_peri":       "Sparse Peri-Urban Zone",
    "transit_corridor":  "Transit Corridor",
}

URGENCY_TAGS = {
    (0.0, 0.35): ("🟢", "Low Concern"),
    (0.35, 0.5): ("🟡", "Monitor"),
    (0.5, 0.65): ("🟠", "Needs Attention"),
    (0.65, 1.1): ("🔴", "Urgent Intervention Required"),
}

# ─── Narrative templates (5 variants per zone type) ──────────────────────────

TEMPLATES = {
    "dense_residential": [
        "A tightly-packed residential neighbourhood where buildings and roads dominate the landscape. "
        "At {lst:.1f}°C — {delta:+.1f}°C relative to the city average — residents face sustained thermal stress "
        "with limited relief. NDVI of {ndvi:.2f} indicates sparse vegetation cover.",

        "This densely-built zone sits at the intersection of roads and residences. "
        "Surface temperatures of {lst:.1f}°C reflect heat trapped by impervious surfaces. "
        "With only {dist:.0f}m to the nearest water body, cooling options are constrained.",

        "High building density and road coverage create a persistent urban heat pocket here. "
        "The recorded LST of {lst:.1f}°C is {delta:+.1f}°C above the city mean, "
        "while NDVI of {ndvi:.2f} signals critically low green cover.",

        "Residents in this built-up area experience compounded heat stress: "
        "dense structures retain solar radiation long after sunset. "
        "At {lst:.1f}°C and with water access {dist:.0f}m away, passive cooling is difficult.",

        "An urban residential cluster with high thermal inertia. "
        "LST of {lst:.1f}°C ({delta:+.1f}°C above average) combined with NDBI of {ndbi:.2f} "
        "indicates significant built-up heat accumulation.",
    ],
    "industrial": [
        "An industrial corridor characterised by high NDBI ({ndbi:.2f}) and elevated surface temperatures. "
        "At {lst:.1f}°C — {delta:+.1f}°C above average — industrial heat output compounds solar radiation.",

        "Dominant built-up surfaces (NDBI {ndbi:.2f}) absorb and re-emit heat throughout the day. "
        "LST of {lst:.1f}°C signals active industrial thermal loading in this zone.",

        "This zone's high NDBI of {ndbi:.2f} reflects intensive impervious surface coverage. "
        "Temperatures reach {lst:.1f}°C, posing heat exposure risk to any workers or residents nearby.",

        "Industrial land use drives NDBI to {ndbi:.2f} and LST to {lst:.1f}°C. "
        "The thermal footprint extends {dist:.0f}m from the nearest natural cooling source.",

        "Concrete and metal infrastructure push NDBI to {ndbi:.2f}, "
        "creating a localised heat dome. Surface temperatures of {lst:.1f}°C exceed safe exposure thresholds.",
    ],
    "green_buffer": [
        "A vegetated green buffer with NDVI of {ndvi:.2f}, providing natural cooling to surrounding zones. "
        "LST here is {lst:.1f}°C — {delta:+.1f}°C compared to the city average, reflecting evapotranspiration benefits.",

        "High NDVI ({ndvi:.2f}) signals dense vegetation that actively moderates temperatures. "
        "This zone records {lst:.1f}°C — one of the cooler areas in the city.",

        "Green cover (NDVI {ndvi:.2f}) and proximity to water ({dist:.0f}m) combine to keep this zone "
        "at {lst:.1f}°C. Preserving this buffer is critical for city-wide cooling.",

        "This zone acts as a natural air conditioner: NDVI {ndvi:.2f} drives evapotranspiration "
        "and keeps LST at {lst:.1f}°C. Urbanisation here would significantly raise regional HVI.",

        "Vegetation index of {ndvi:.2f} marks this as a key cooling resource. "
        "Temperature of {lst:.1f}°C ({delta:+.1f}°C vs average) underscores the protective value of green infrastructure.",
    ],
    "sparse_peri": [
        "A sparse peri-urban fringe with minimal vegetation (NDVI {ndvi:.2f}) and low building density. "
        "Despite low sensitivity, LST of {lst:.1f}°C reflects unshaded ground surface heating.",

        "Low-density peri-urban land with sparse cover (NDVI {ndvi:.2f}). "
        "Surface temperatures of {lst:.1f}°C suggest bare soil heat absorption without vegetative buffering.",

        "This zone sits on the urban periphery: no buildings, minimal vegetation (NDVI {ndvi:.2f}), "
        "and {dist:.0f}m from the nearest water. LST of {lst:.1f}°C reflects unmitigated solar gain.",

        "Sparse peri-urban coverage leaves soils exposed to direct solar radiation. "
        "NDVI of {ndvi:.2f} and LST of {lst:.1f}°C indicate moderate heat with limited adaptive capacity.",

        "The low NDVI ({ndvi:.2f}) here suggests degraded or bare land. "
        "At {lst:.1f}°C, this zone risks becoming a heat source as urbanisation expands inward.",
    ],
    "transit_corridor": [
        "A road-dominated corridor with Has_Road=1 but minimal buildings. "
        "Road surface temperatures contribute to LST of {lst:.1f}°C, "
        "while NDVI of {ndvi:.2f} indicates limited vegetative cooling.",

        "Transit infrastructure dominates this zone. Asphalt and concrete surfaces drive LST to {lst:.1f}°C "
        "({delta:+.1f}°C vs city mean) with no building shade to reduce pedestrian exposure.",

        "A linear heat corridor: road surfaces absorb and re-radiate heat, "
        "pushing LST to {lst:.1f}°C. NDVI of {ndvi:.2f} means minimal roadside vegetation buffering.",

        "This transport zone records LST of {lst:.1f}°C. "
        "Without buildings or vegetation, the road surface acts as an unmitigated heat absorber "
        "through peak hours.",

        "High road density and NDVI of {ndvi:.2f} characterise this transit strip. "
        "At {lst:.1f}°C, surface heat poses risk to commuters and nearby residents.",
    ],
}


def classify_zone(row: dict | pd.Series) -> str:
    """Return zone type key based on feature values."""
    for zone_type, condition in ZONE_TYPES.items():
        try:
            if condition(row):
                return zone_type
        except Exception:
            continue
    return "sparse_peri"  # default


def _urgency_tag(hvi: float) -> tuple[str, str]:
    for (lo, hi), (icon, label) in URGENCY_TAGS.items():
        if lo <= hvi < hi:
            return icon, label
    return "🔴", "Urgent Intervention Required"


def generate_persona(
    row: pd.Series,
    city_stats: dict,
    variant_seed: int | None = None,
) -> dict:
    """
    Generate a Vulnerability Persona for a grid cell row.
    Returns dict with keys: title, urgency_icon, urgency_label, narrative, scores, recommendations.
    """
    zone_type  = classify_zone(row)
    zone_label = ZONE_LABELS.get(zone_type, "Unknown Zone")

    # Template variant selection (deterministic per cell)
    if variant_seed is None:
        variant_seed = abs(hash(str(row.get("Longitude", 0)) + str(row.get("Latitude", 0)))) % 5
    template = TEMPLATES[zone_type][variant_seed % 5]

    lst  = float(row.get("LST_Celsius", 0))
    ndvi = float(row.get("NDVI", 0))
    ndbi = float(row.get("NDBI", 0))
    dist = float(row.get("Distance_to_Water_Meters", 0))
    delta = lst - city_stats.get("mean_lst", lst)

    try:
        narrative = template.format(
            lst=lst, ndvi=ndvi, ndbi=ndbi, dist=dist, delta=delta
        )
    except KeyError:
        narrative = template

    # Human impact addendum
    hvi = float(row.get("Final_HVI", 0))
    if row.get("Has_Building", 0) == 1 and hvi > 0.6:
        narrative += (
            f" Residents here face elevated risk of heat exhaustion. "
            f"With limited vegetation (NDVI: {ndvi:.2f}) and {dist:.0f}m from the nearest "
            f"water body, cooling options are critically scarce."
        )

    # Risk driver
    exp  = float(row.get("Exposure_Score", 0))
    sen  = float(row.get("Sensitivity_Score", 0))
    ac   = float(row.get("Adaptive_Capacity_Score", 0.5))
    drivers = {"physical exposure": exp, "socio-demographic sensitivity": sen,
               "lack of adaptive capacity": 1 - ac}
    top_driver = max(drivers, key=drivers.get)
    narrative += f" The primary hazard is **{top_driver}**."

    urgency_icon, urgency_label = _urgency_tag(hvi)

    result = {
        "title":         zone_label,
        "urgency_icon":  urgency_icon,
        "urgency_label": urgency_label,
        "narrative":     narrative,
        "scores": {
            "Final_HVI":               round(hvi, 3),
            "Exposure_Score":          round(exp, 3),
            "Sensitivity_Score":       round(sen, 3),
            "Adaptive_Capacity_Score": round(ac, 3),
        },
        "lon": float(row.get("Longitude", 0)),
        "lat": float(row.get("Latitude", 0)),
    }

    if "Recommendations" in row and pd.notna(row.get("Recommendations")):
        result["ml_recommendation"] = str(row["Recommendations"])

    return result
