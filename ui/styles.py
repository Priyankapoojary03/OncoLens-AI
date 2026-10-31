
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

    /* GLOBAL */
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .block-container {{
        padding-top: 1.5rem;
        max-width: 1400px;
    }}

    /* SIDEBAR */
    [data-testid="stSidebar"] {{
        background: linear-gradient(
            180deg,
            #071d35 0%,
            #0b3764 55%,
            #0d47a1 100%
        );
    }}

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {{
        color: #e8eef5 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        color: #e8eef5 !important;
    }}

    /* SIDEBAR LABELS */
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stTextInput label,
    [data-testid="stSidebar"] .stCheckbox label,
    [data-testid="stSidebar"] .stNumberInput label,
    [data-testid="stSidebar"] .stTextArea label {{
        color: #c6d8eb !important;
        font-size: 0.80rem;
        font-weight: 600;
        letter-spacing: 0.035em;
    }}

    /* CHECKBOX VISIBILITY */
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label p,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label span {{
        color: #ffffff !important;
        opacity: 1 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stCheckbox"] {{
        padding: 0.25rem 0;
    }}

    /* SIDEBAR INPUTS */
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea {{
        background: rgba(255,255,255,0.10) !important;
        border-color: rgba(255,255,255,0.25) !important;
        color: #ffffff !important;
    }}

    /* ARCHITECTURE DROPDOWN */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {{
        background: rgba(255,255,255,0.10) !important;
        border: 1px solid rgba(145,190,235,0.45) !important;
        border-radius: 9px !important;
        min-height: 44px;
        transition: border 0.2s ease, box-shadow 0.2s ease;
    }}

    [data-testid="stSidebar"] [data-baseweb="select"] > div:hover {{
        border-color: #60a5fa !important;
        box-shadow: 0 0 0 2px rgba(59,130,246,0.15);
    }}

    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-baseweb="select"] input {{
        color: #ffffff !important;
        opacity: 1 !important;
    }}

    /* DROPDOWN MENU */
    [data-baseweb="popover"] {{
        background: #ffffff !important;
        border: 1px solid #dce3eb !important;
        border-radius: 10px !important;
        box-shadow: 0 8px 24px rgba(0,0,0,0.15) !important;
    }}

    [data-baseweb="popover"] [role="listbox"] {{
        background: #ffffff !important;
        padding: 5px !important;
        border-radius: 10px !important;
    }}

    [data-baseweb="popover"] [role="option"] {{
        background: #ffffff !important;
        color: #1a2332 !important;
        opacity: 1 !important;
        border-radius: 7px !important;
        padding: 10px 12px !important;
        font-size: 0.88rem !important;
    }}

    [data-baseweb="popover"] [role="option"] * {{
        color: #1a2332 !important;
        opacity: 1 !important;
    }}

    [data-baseweb="popover"] [role="option"]:hover {{
        background: #eaf2fb !important;
        color: #0d47a1 !important;
    }}

    [data-baseweb="popover"] [aria-selected="true"] {{
        background: #e3efff !important;
        color: #0d47a1 !important;
        font-weight: 600 !important;
    }}

    /* HEADER */
    .ol-header {{
        background: linear-gradient(
            135deg,
            {t["primary"]} 0%,
            {t["accent"]} 100%
        );
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 20px rgba(13,71,161,0.25);
    }}

    .ol-header h1 {{
        color: #ffffff;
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
        color: #ffffff;
        padding: 0.2rem 0.65rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.6rem;
    }}

    /* CARDS */
    .ol-card {{
        background: {t["card"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15,35,60,0.045);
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

    /* DISCLAIMER */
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

    /* PREDICTION CARDS */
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

    /* PROBABILITY BARS */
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

    /* METRICS */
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
