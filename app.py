"""
LogiAI – AI-Powered Shipment Delivery Risk Prediction and Management System
Main Streamlit Application Entrypoint
"""
import streamlit as st
import os
import pandas as pd
from PIL import Image

# 1. Page Configuration
st.set_page_config(
    page_title="LogiAI – Supply Chain Delivery Risk Prediction",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Imports from custom modules
from utils.config import THEME, LOGO_PATH
from utils.styling import apply_custom_styles
from modules.auth import init_users_file
from modules.login_page import render_login_page
from modules.data_loader import load_shipment_data
from modules.model_training import check_or_train_models
from modules.dashboard import render_dashboard_page
from modules.shipment_page import render_shipment_page
from modules.alerts_page import render_risk_analysis_page, render_alerts_page
from modules.analytics import render_analytics_page
from modules.reports_page import render_reports_page
from modules.data_sources_page import render_data_sources_page
from modules.model_page import render_model_page
from modules.settings_page import render_settings_page

# SQLite Multi-Modal Subsystems
from database.database_manager import init_database_ecosystem
from modules.fleet_management import render_fleet_management_page
from modules.driver_management import render_driver_management_page
from modules.smart_assignment import render_smart_assignment_page
from modules.vehicle_breakdown_prediction import render_vehicle_breakdown_page
from modules.shipment_tracking import render_shipment_tracking_page
from modules.ai_training_management import render_ai_training_management_page
from modules.database_management_page import render_database_management_page

# 3. Apply custom CSS styling for Dark Navy Sidebar & Modern Light UI
apply_custom_styles()

# 4. Initialize User Accounts CSV & Primary SQLite Ecosystem
init_users_file()
init_database_ecosystem()

# 5. Session State Authentication Guard
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    # Display Login Portal
    render_login_page()
    st.stop()

# 6. Initialize Data and Ensure Trained AI Models (Authenticated User)
df = load_shipment_data()
check_or_train_models()

current_user = st.session_state.get("user", {})

# 7. Sidebar Navigation (Authenticated Mode)
with st.sidebar:
    # App Brand & Logo
    if os.path.exists(LOGO_PATH):
        try:
            logo_img = Image.open(LOGO_PATH)
            st.image(logo_img, use_container_width=True)
        except Exception:
            st.markdown("""
            <div style="padding: 10px 0 15px 0;">  
                <h2 style="color: #FFFFFF; margin: 0; font-size: 1.6rem; font-weight: 800;">Logi<span style="color: #38BDF8;">AI</span></h2>
                <p style="color: #94A3B8; font-size: 0.78rem; margin: 0;">SUPPLY CHAIN RISK INTELLIGENCE</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="padding: 10px 0 15px 0;">
            <h2 style="color: #FFFFFF; margin: 0; font-size: 1.6rem; font-weight: 800;">Logi<span style="color: #38BDF8;">AI</span></h2>
            <p style="color: #94A3B8; font-size: 0.78rem; margin: 0;">SUPPLY CHAIN RISK INTELLIGENCE</p>
        </div>
        """, unsafe_allow_html=True)

    # Active User Profile Card in Sidebar
    user_name = current_user.get("full_name", "Yuvaraj")
    user_role = current_user.get("role", "Supply Chain Ops Director")
    initials = "".join([part[0] for part in user_name.split()[:2]]).upper() or "SC"

    user_card_html = (
        f'<div style="background: rgba(255, 255, 255, 0.07); border-radius: 10px; padding: 12px 14px; margin-bottom: 15px; border: 1px solid rgba(255, 255, 255, 0.12); display: flex; align-items: center; gap: 12px;">'
        f'<div style="width: 38px; height: 38px; border-radius: 50%; background: #2563EB; color: #FFFFFF; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.95rem; border: 2px solid #60A5FA;">{initials}</div>'
        f'<div style="overflow: hidden;">'
        f'<div style="color: #FFFFFF; font-weight: 700; font-size: 0.88rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{user_name}</div>'
        f'<div style="color: #94A3B8; font-size: 0.72rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{user_role}</div>'
        f'</div></div>'
    )
    st.markdown(user_card_html, unsafe_allow_html=True)

    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state["user"] = None
        st.session_state["login_user_input"] = ""
        st.session_state["login_pwd_input"] = ""
        st.rerun()

    st.divider()
    st.caption("NAVIGATION")

    # Comprehensive Navigation Menu matching all operational modules
    nav_options = [
        "📊 Dashboard",
        "📦 Shipments",
        "🔍 Transportation Tracking",
        "🚚 Fleet Management",
        "👨‍✈️ Driver Performance",
        "🎯 Smart Assignment",
        "⚙️ Breakdown Diagnostics",
        "⚠️ Risk Analysis",
        "📈 Analytics",
        "📑 Reports",
        "🧠 AI Model Training & Management",
        "🗄️ Database Management",
        "⚙️ Settings"
    ]

    selected_nav = st.radio(
        label="Navigation Menu",
        options=nav_options,
        index=0,
        label_visibility="collapsed"
    )

    st.write("")
    st.divider()

    # System Status Badge in Sidebar Footer
    footer_html = (
        f'<div style="background: rgba(255,255,255,0.05); padding: 12px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08);">'
        f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;"><span style="color: #94A3B8; font-size: 0.76rem; font-weight: 600;">AI & SQLITE</span><span style="color: #10B981; font-size: 0.74rem; font-weight: 700;">● ONLINE</span></div>'
        f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px;"><span style="color: #94A3B8; font-size: 0.76rem;">Database:</span><span style="color: #FFFFFF; font-size: 0.76rem; font-weight: 600;">logiai.db</span></div>'
        f'<div style="display: flex; align-items: center; justify-content: space-between;"><span style="color: #94A3B8; font-size: 0.76rem;">Models:</span><span style="color: #60A5FA; font-size: 0.76rem; font-weight: 600;">5 Active RF</span></div>'
        f'</div>'
        f'<div style="text-align: center; margin-top: 15px; color: #64748B; font-size: 0.72rem;">LogiAI Enterprise v2.5.0<br>SQLite Autonomous Supply Chain AI</div>'
    )
    st.markdown(footer_html, unsafe_allow_html=True)

# 8. Main Routing
if selected_nav == "📊 Dashboard":
    render_dashboard_page(df)
elif selected_nav == "📦 Shipments":
    render_shipment_page(df)
elif selected_nav in ["🔍 Transportation Tracking", "🔍 Shipment Transportation Tracking"]:
    render_shipment_tracking_page()
elif selected_nav == "🚚 Fleet Management":
    render_fleet_management_page()
elif selected_nav == "👨‍✈️ Driver Performance":
    render_driver_management_page()
elif selected_nav == "🎯 Smart Assignment":
    render_smart_assignment_page()
elif selected_nav == "⚙️ Breakdown Diagnostics":
    render_vehicle_breakdown_page()
elif selected_nav in ["⚠️ Risk Analysis", "⚠️ Risk Alerts"]:
    render_risk_analysis_page(df)
elif selected_nav == "📈 Analytics":
    render_analytics_page(df)
elif selected_nav == "📑 Reports":
    render_reports_page(df)
elif selected_nav in ["🧠 AI Model Training & Management", "🧠 Model Performance"]:
    render_ai_training_management_page()
elif selected_nav in ["🗄️ Database Management", "🗄️ Data Sources"]:
    render_database_management_page()
elif selected_nav == "⚙️ Settings":
    render_settings_page()
