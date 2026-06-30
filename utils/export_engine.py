"""
utils/export_engine.py — HTML report generation and CSV export.
"""
import base64
import io
from datetime import datetime

import pandas as pd


def fig_to_base64(fig) -> str | None:
    """Convert a Plotly figure to a base64-encoded PNG string."""
    try:
        img_bytes = fig.to_image(format="png", width=800, height=400)
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception:
        return None


def generate_html_report(
    city: str,
    kpis: dict,
    policy_brief: str,
    top10: pd.DataFrame,
    figs: list,
    equity_data: dict | None = None,
    persona_collection: list | None = None,
) -> str:
    """
    Assemble a self-contained HTML report.
    Returns HTML string suitable for st.download_button.
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # KPI table rows
    kpi_rows = "".join(
        f"<tr><td style='padding:6px 12px;border-bottom:1px solid #e5e7eb;font-weight:600'>{k}</td>"
        f"<td style='padding:6px 12px;border-bottom:1px solid #e5e7eb'>{v}</td></tr>"
        for k, v in kpis.items()
    )

    # Top-10 table
    top10_html = ""
    if top10 is not None and len(top10) > 0:
        headers = "".join(f"<th style='padding:8px;background:#1a5276;color:white'>{c}</th>" for c in top10.columns)
        body_rows = ""
        for _, row in top10.iterrows():
            cells = "".join(f"<td style='padding:6px 10px;border-bottom:1px solid #e5e7eb'>{v}</td>"
                            for v in row.values)
            body_rows += f"<tr>{cells}</tr>"
        top10_html = f"""
        <h2 style='color:#1a5276'>High-Risk Zone Leaderboard</h2>
        <table style='border-collapse:collapse;width:100%;font-size:0.85rem'>
            <thead><tr>{headers}</tr></thead>
            <tbody>{body_rows}</tbody>
        </table>"""

    # Chart images
    chart_imgs = ""
    if figs:
        for i, fig in enumerate(figs[:3]):
            b64 = fig_to_base64(fig)
            if b64:
                chart_imgs += (f'<img src="data:image/png;base64,{b64}" '
                               f'style="width:100%;border-radius:8px;margin:12px 0" '
                               f'alt="Chart {i+1}"/>')
            else:
                chart_imgs += f"<p style='color:#6b7280;font-style:italic'>Chart {i+1} unavailable (install kaleido).</p>"

    # Equity section
    equity_html = ""
    if equity_data:
        ratio   = equity_data.get("equity_gap_ratio", "N/A")
        access  = equity_data.get("cooling_access_equity_score", "N/A")
        gini    = equity_data.get("gini_index", "N/A")
        equity_html = f"""
        <h2 style='color:#1a5276'>Equity Analysis</h2>
        <table style='border-collapse:collapse;width:100%;font-size:0.85rem'>
            <tr><td style='padding:6px 12px;font-weight:600'>Equity Gap Ratio</td><td style='padding:6px 12px'>{ratio}</td></tr>
            <tr><td style='padding:6px 12px;font-weight:600'>Cooling Access Disparity</td><td style='padding:6px 12px'>{access}</td></tr>
            <tr><td style='padding:6px 12px;font-weight:600'>Spatial Heat Inequality (Gini)</td><td style='padding:6px 12px'>{gini}</td></tr>
        </table>"""

    # Persona section
    persona_html = ""
    if persona_collection:
        cards = ""
        for p in persona_collection[:5]:
            cards += f"""
            <div style='background:#f8fafc;border-left:4px solid #e74c3c;padding:12px;margin:8px 0;border-radius:6px'>
                <strong>{p.get('urgency_icon','')} {p.get('title','')}</strong> — {p.get('urgency_label','')}<br>
                <small>({p.get('lon',0):.4f}°E, {p.get('lat',0):.4f}°N)</small><br>
                <p style='font-size:0.85rem;margin:6px 0'>{p.get('narrative','')}</p>
            </div>"""
        persona_html = f"<h2 style='color:#1a5276'>Saved Vulnerability Personas</h2>{cards}"

    # Policy brief
    brief_html = ""
    if policy_brief:
        brief_html = f"""
        <h2 style='color:#1a5276'>Policy Brief</h2>
        <div style='background:#f0f9ff;border-left:4px solid #0284c7;padding:16px;border-radius:6px;
                    white-space:pre-wrap;font-size:0.88rem;line-height:1.6'>{policy_brief}</div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HVI Dashboard Report — {city}</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #1f2937; }}
  h1 {{ color: #1a5276; border-bottom: 3px solid #e74c3c; padding-bottom: 8px; }}
  h2 {{ color: #1a5276; margin-top: 28px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 8px 0; }}
  .badge {{ display:inline-block;padding:4px 10px;border-radius:12px;font-size:0.8rem;font-weight:700; }}
  .badge-red   {{ background:#fee2e2;color:#991b1b; }}
  .badge-amber {{ background:#fef3c7;color:#92400e; }}
  .badge-green {{ background:#d1fae5;color:#065f46; }}
  footer {{ margin-top:40px;color:#9ca3af;font-size:0.75rem;border-top:1px solid #e5e7eb;padding-top:12px; }}
</style>
</head>
<body>
<h1>🌡 HVI Dashboard — Urban Heat Vulnerability Report</h1>
<p><strong>City:</strong> {city} &nbsp;|&nbsp; <strong>Generated:</strong> {now_str}</p>

<h2>Key Performance Indicators</h2>
<table>{kpi_rows}</table>

{chart_imgs}
{top10_html}
{equity_html}
{brief_html}
{persona_html}

<footer>
  HVI Dashboard v1.0.0 &nbsp;|&nbsp; Data: Chandigarh_Final_ML_Dataset_V2.csv &nbsp;|&nbsp;
  Model: Random Forest R²=0.956 &nbsp;|&nbsp; Generated by HVI Dashboard
</footer>
</body>
</html>"""
    return html


def generate_csv_download(df: pd.DataFrame) -> bytes:
    """Return CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")
