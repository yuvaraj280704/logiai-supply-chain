"""
LogiAI - UI Styling & CSS injection for Streamlit
"""
import streamlit as st
from utils.config import THEME

def apply_custom_styles():
    """Inject modern enterprise supply chain dashboard styling."""
    custom_css = f"""
    <style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global settings */
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    
    .stApp {{
        background-color: {THEME['main_bg']};
        color: {THEME['text_dark']};
    }}

    /* Main Container Padding */
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 98% !important;
    }}

    /* Sidebar Styling - Dark Navy */
    [data-testid="stSidebar"] {{
        background-color: {THEME['sidebar_bg']} !important;
        color: #F8FAFC !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }}

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
    [data-testid="stSidebar"] label {{
        color: #E2E8F0 !important;
    }}

    /* Sidebar Nav Buttons/Radio */
    [data-testid="stSidebar"] .stRadio > div {{
        gap: 6px;
    }}

    [data-testid="stSidebar"] .stRadio label {{
        background-color: transparent;
        padding: 10px 14px;
        border-radius: 8px;
        color: #94A3B8 !important;
        font-weight: 500;
        font-size: 0.92rem;
        transition: all 0.2s ease;
        display: flex;
        align-items: center;
        border: 1px solid transparent;
        cursor: pointer;
    }}

    [data-testid="stSidebar"] .stRadio label:hover {{
        background-color: rgba(255, 255, 255, 0.06);
        color: #FFFFFF !important;
    }}

    /* Active navigation highlight */
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label[data-checked="true"],
    [data-testid="stSidebar"] .stRadio label:has(input:checked) {{
        background-color: {THEME['primary']} !important;
        color: #FFFFFF !important;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
    }}

    /* Hide default radio circle inside sidebar */
    [data-testid="stSidebar"] .stRadio input[type="radio"] {{
        display: none;
    }}

    /* Dashboard Header */
    .dashboard-header-container {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #FFFFFF;
        padding: 18px 24px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        margin-bottom: 20px;
    }}

    .header-title-section h1 {{
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.02em;
    }}

    .header-title-section p {{
        font-size: 0.88rem;
        color: #64748B;
        margin: 3px 0 0 0;
    }}

    .header-meta-section {{
        display: flex;
        align-items: center;
        gap: 16px;
    }}

    .status-badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        background: #F1F5F9;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        color: #475569;
    }}

    .pulse-dot {{
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse-ring 1.8s infinite;
    }}

    @keyframes pulse-ring {{
        0% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
        70% {{ transform: scale(1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
        100% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
    }}

    .user-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #EFF6FF;
        color: #1E40AF;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid #DBEAFE;
    }}

    /* Card Box Design */
    .metric-card {{
        background: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
        position: relative;
        overflow: hidden;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }}

    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
    }}

    .metric-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }}

    .metric-label {{
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}

    .metric-icon-box {{
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
    }}

    .metric-val {{
        font-size: 2rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
        margin-bottom: 6px;
    }}

    .metric-sub {{
        font-size: 0.78rem;
        display: flex;
        align-items: center;
        gap: 6px;
        font-weight: 500;
    }}

    /* White Panel Containers */
    .white-card {{
        background: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        padding: 20px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        margin-bottom: 20px;
    }}

    .card-title {{
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}

    /* Risk Badges */
    .badge {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.76rem;
        font-weight: 600;
        text-align: center;
    }}

    .badge-low {{
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }}

    .badge-medium {{
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
    }}

    .badge-high {{
        background-color: #FFF7ED;
        color: #9A3412;
        border: 1px solid #FFEDD5;
    }}

    .badge-critical {{
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }}

    .badge-breach {{
        background-color: #FEF2F2;
        color: #DC2626;
        font-weight: 700;
        border: 1px solid #FCA5A5;
    }}

    .badge-ontrack {{
        background-color: #ECFDF5;
        color: #059669;
        font-weight: 600;
        border: 1px solid #A7F3D0;
    }}

    /* Detail Card Specific */
    .detail-card {{
        background: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        padding: 20px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
    }}

    .detail-item {{
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px dashed #E2E8F0;
        font-size: 0.88rem;
    }}

    .detail-item:last-child {{
        border-bottom: none;
    }}

    .detail-label {{
        color: #64748B;
        font-weight: 500;
    }}

    .detail-value {{
        color: #0F172A;
        font-weight: 600;
    }}

    /* AI Recommendation Box */
    .ai-rec-box {{
        background: #F0FDF4;
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 14px 16px;
        margin-top: 16px;
    }}

    .ai-rec-box.high-risk {{
        background: #FFF7ED;
        border-left-color: #F97316;
    }}

    .ai-rec-box.critical-risk {{
        background: #FEF2F2;
        border-left-color: #EF4444;
    }}

    .ai-rec-title {{
        font-size: 0.92rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 8px;
    }}

    .ai-rec-list {{
        margin: 0;
        padding-left: 18px;
        font-size: 0.84rem;
        color: #334155;
    }}

    .ai-rec-list li {{
        margin-bottom: 4px;
    }}

    /* Button Enhancements - Global Primary Blue Styling */
    .stButton > button,
    .stFormSubmitButton > button,
    div[data-testid="stFormSubmitButton"] > button,
    button[data-testid="baseButton-primary"],
    button[kind="primary"] {{
        background-color: {THEME['primary']} !important;
        background: {THEME['primary']} !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 0.55rem 1.4rem !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 3px 12px rgba(37, 99, 235, 0.3) !important;
    }}

    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover,
    button[data-testid="baseButton-primary"]:hover,
    button[kind="primary"]:hover {{
        background-color: {THEME['primary_dark']} !important;
        background: {THEME['primary_dark']} !important;
        box-shadow: 0 5px 16px rgba(37, 99, 235, 0.45) !important;
        color: #FFFFFF !important;
    }}

    .stButton > button p,
    .stFormSubmitButton > button p,
    div[data-testid="stFormSubmitButton"] > button p,
    button[data-testid="baseButton-primary"] p,
    button[kind="primary"] p {{
        color: #FFFFFF !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }}

    /* Form and Input styles */
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {{
        border-radius: 8px !important;
        border-color: #CBD5E1 !important;
        background-color: #FFFFFF !important;
    }}

    /* Custom Table Style */
    .shipment-table-container {{
        background: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        overflow-x: auto;
    }}

    .custom-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
    }}

    .custom-table th {{
        background-color: #F8FAFC;
        color: #475569;
        font-weight: 600;
        text-align: left;
        padding: 12px 14px;
        border-bottom: 1px solid #E2E8F0;
    }}

    .custom-table td {{
        padding: 12px 14px;
        border-bottom: 1px solid #F1F5F9;
        color: #1E293B;
    }}

    .custom-table tr:hover td {{
        background-color: #F8FAFC;
    }}

    /* Streamlit tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        border-bottom: 1px solid #E2E8F0;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #64748B;
        background: transparent;
    }}

    .stTabs [aria-selected="true"] {{
        background-color: #FFFFFF !important;
        color: {THEME['primary']} !important;
        border-bottom: 2px solid {THEME['primary']} !important;
    }}

    /* Journey progress bar */
    .journey-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 14px 0 18px 0;
        position: relative;
    }}
    .journey-step {{
        text-align: center;
        z-index: 2;
    }}
    .journey-dot {{
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: #2563EB;
        margin: 0 auto 4px auto;
        border: 3px solid #DBEAFE;
    }}
    .journey-line {{
        position: absolute;
        top: 8px;
        left: 20px;
        right: 20px;
        height: 3px;
        background: #E2E8F0;
        z-index: 1;
    }}
    .journey-line-fill {{
        position: absolute;
        top: 8px;
        left: 20px;
        width: 65%;
        height: 3px;
        background: #2563EB;
        z-index: 1;
    }}
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def render_top_header(title="Shipment Delivery Risk Prediction", subtitle="AI-powered platform to predict delivery delays, SLA breaches and recommend actions.", user_info=None):
    """Renders the top application header matching the design."""
    import datetime
    import textwrap
    now_str = datetime.datetime.now().strftime("%b %d, %Y | %H:%M")
    
    if user_info and isinstance(user_info, dict):
        user_display = f"👤 {user_info.get('full_name', 'Operator')} ({user_info.get('role', 'Ops')})"
    else:
        user_display = "👤 Supply Chain Ops (Admin)"

    html = textwrap.dedent(f"""
    <div class="dashboard-header-container">
        <div class="header-title-section">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        <div class="header-meta-section">
            <div class="status-badge">
                <span class="pulse-dot"></span>
                <span>Live System • {now_str}</span>
            </div>
            <div class="user-pill">
                <span>{user_display}</span>
            </div>
        </div>
    </div>
    """).strip()
    st.markdown(html, unsafe_allow_html=True)


def render_metric_card(title, value, subtext, icon, color_type="primary"):
    """
    Renders an individual KPI card.
    color_type options: primary, low, medium, high, critical
    """
    import textwrap
    color_map = {
        "primary": {"bg": "#EFF6FF", "text": "#2563EB", "border": "#DBEAFE"},
        "low": {"bg": "#ECFDF5", "text": "#059669", "border": "#A7F3D0"},
        "medium": {"bg": "#FFFBEB", "text": "#D97706", "border": "#FDE68A"},
        "high": {"bg": "#FFF7ED", "text": "#EA580C", "border": "#FFEDD5"},
        "critical": {"bg": "#FEF2F2", "text": "#DC2626", "border": "#FECACA"},
    }
    style = color_map.get(color_type, color_map["primary"])

    html = textwrap.dedent(f"""
    <div class="metric-card" style="border-top: 4px solid {style['text']};">
        <div class="metric-header">
            <span class="metric-label">{title}</span>
            <div class="metric-icon-box" style="background: {style['bg']}; color: {style['text']};">
                {icon}
            </div>
        </div>
        <div class="metric-val" style="color: {style['text']};">{value}</div>
        <div class="metric-sub" style="color: #64748B;">
            {subtext}
        </div>
    </div>
    """).strip()
    return html
