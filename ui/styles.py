"""Medical dashboard theme and CSS for OncoLens AI."""

THEME = {
    "primary": "#0d47a1",
    "primary_light": "#1565c0",
    "accent": "#00838f",
    "bg": "#f0f4f8",
    "card": "#ffffff",
    "border": "#dce3eb",
    "text": "#1a2332",
    "text_muted": "#5c6b7a",
    "benign": "#2e7d32",
    "benign_bg": "#e8f5e9",
    "malignant": "#c62828",
    "malignant_bg": "#ffebee",
    "warning_bg": "#fff8e1",
    "warning_border": "#ffc107",
}


def inject_styles() -> str:
    t = THEME
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .block-container {{
        padding-top: 1.5rem;
        max-width: 1400px;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0a3d6b 0%, #0d47a1 100%);
    }}
    [data-testid="stSidebar"] * {{
        color: #e8eef5 !important;
    }}
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stTextInput label,
    [data-testid="stSidebar"] .stCheckbox label,
    [data-testid="stSidebar"] .stNumberInput label,
    [data-testid="stSidebar"] .stTextArea label {{
        color: #b8cce0 !important;
        font-size: 0.82rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [data-baseweb="select"] {{
        background: rgba(255,255,255,0.12) !important;
        border-color: rgba(255,255,255,0.25) !important;
        color: white !important;
    }}

    .ol-header {{
        background: linear-gradient(135deg, {t["primary"]} 0%, {t["accent"]} 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 20px rgba(13,71,161,0.25);
    }}
    .ol-header h1 {{
        color: white;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }}
    .ol-header p {{
        color: rgba(255,255,255,0.88);
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
    }}
    .ol-badge {{
        display: inline-block;
        background: rgba(255,255,255,0.2);
        color: white;
        padding: 0.2rem 0.65rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.6rem;
    }}

    .ol-card {{
        background: {t["card"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    }}
    .ol-card-title {{
        color: {t["primary"]};
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.75rem;
        border-bottom: 2px solid {t["accent"]};
        padding-bottom: 0.5rem;
    }}

    .ol-disclaimer {{
        background: {t["warning_bg"]};
        border: 1px solid {t["warning_border"]};
        border-left: 4px solid #f9a825;
        padding: 0.85rem 1.1rem;
        border-radius: 8px;
        font-size: 0.84rem;
        color: #5d4037;
        line-height: 1.5;
    }}

    .ol-prediction-benign {{
        background: {t["benign_bg"]};
        border-left: 5px solid {t["benign"]};
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
    }}
    .ol-prediction-malignant {{
        background: {t["malignant_bg"]};
        border-left: 5px solid {t["malignant"]};
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
    }}
    .ol-pred-label {{
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0;
    }}
    .ol-pred-conf {{
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0 0 0;
    }}
    .ol-pred-sub {{
        font-size: 0.85rem;
        color: {t["text_muted"]};
        margin-top: 0.4rem;
    }}

    .ol-prob-row {{
        margin-bottom: 0.85rem;
    }}
    .ol-prob-label {{
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        font-weight: 600;
        color: {t["text"]};
        margin-bottom: 0.3rem;
    }}
    .ol-prob-track {{
        background: #e8edf2;
        border-radius: 6px;
        height: 12px;
        overflow: hidden;
    }}
    .ol-prob-fill-benign {{
        background: linear-gradient(90deg, #43a047, #2e7d32);
        height: 100%;
        border-radius: 6px;
        transition: width 0.4s ease;
    }}
    .ol-prob-fill-malignant {{
        background: linear-gradient(90deg, #ef5350, #c62828);
        height: 100%;
        border-radius: 6px;
        transition: width 0.4s ease;
    }}

    .ol-metric-strip {{
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
    }}
    .ol-metric-box {{
        flex: 1;
        min-width: 120px;
        background: {t["bg"]};
        border: 1px solid {t["border"]};
        border-radius: 8px;
        padding: 0.75rem 1rem;
        text-align: center;
    }}
    .ol-metric-val {{
        font-size: 1.1rem;
        font-weight: 700;
        color: {t["primary"]};
    }}
    .ol-metric-lbl {{
        font-size: 0.72rem;
        color: {t["text_muted"]};
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}

    div[data-testid="stMetric"] {{
        background: {t["bg"]};
        border: 1px solid {t["border"]};
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
    }}
    </style>
    """
