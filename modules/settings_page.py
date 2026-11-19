"""
LogiAI - Settings & Application Configuration Module
"""
import streamlit as st
import pandas as pd
import os
from utils.config import (
    THEME, SAMPLE_DATA_PATH, PREDICTION_HISTORY_PATH,
    RISK_CLASSIFIER_PATH, RISK_REGRESSOR_PATH, SLA_PREDICTOR_PATH,
    FEATURE_COLUMNS
)
from modules.data_loader import clear_prediction_history

def render_settings_page():
    """Renders System Settings and Configuration."""
    st.title("⚙️ System Configuration & Operational Parameters")
    st.caption("Application metadata, risk score thresholds, and audit cache maintenance")
    st.write("")

    s_tab1, s_tab2, s_tab3 = st.tabs([
        "ℹ️ Application & Architecture",
        "🎯 Risk Classification Matrix",
        "🧹 Maintenance & Audit Reset"
    ])

    # --- TAB 1: APPLICATION INFO ---
    with s_tab1:
        st.markdown("##### 📦 LogiAI Supply Chain Platform Specification")
        st.markdown("""
        - **Platform Name:** LogiAI – AI-Powered Shipment Delivery Risk Prediction and Management System
        - **Version:** Enterprise Release 2.4.0 (Autonomous Local Execution)
        - **Architecture:** Zero-Cloud-Dependency / Pure Local Stack
        - **Frontend Framework:** Streamlit Custom Enterprise Theme + Plotly Interactive Visuals
        - **Machine Learning Engine:** Scikit-learn Random Forest (Multi-output Ensemble)
        - **Storage Subsystem:** Local CSV Flat-File Persistence (`data/*.csv`)
        - **Model Serializer:** Joblib (`models/*.pkl`)
        - **API & External Cloud Requirement:** None (100% self-contained offline architecture)
        """)

        st.markdown("##### 📁 System File Paths")
        st.code(f"""
Sample Dataset:      {SAMPLE_DATA_PATH}
Prediction History:  {PREDICTION_HISTORY_PATH}
Risk Classifier:     {RISK_CLASSIFIER_PATH}
Risk Regressor:      {RISK_REGRESSOR_PATH}
SLA Predictor:       {SLA_PREDICTOR_PATH}
        """, language="text")

    # --- TAB 2: RISK MATRIX ---
    with s_tab2:
        st.markdown("##### 🎯 Multi-Tier Risk Classification Standards")
        st.markdown("""
        The system employs a standardized 1-10 numerical scoring rubric mapped to operational response levels:
        """)
        matrix_df = pd.DataFrame([
            {"Score Range": "1 – 3", "Risk Category": "Low Risk", "Operational Action": "Standard automated telematics monitoring", "Status": "🟢 Nominal"},
            {"Score Range": "4 – 7", "Risk Category": "Medium Risk", "Operational Action": "Dispatch team alert, monitor weather & traffic bottlenecks", "Status": "🟡 Advisory"},
            {"Score Range": "8 – 10", "Risk Category": "High Risk", "Operational Action": "Priority dispatch re-routing, proactive customer alert", "Status": "🟠 Priority"},
            {"Score Range": "9 – 10", "Risk Category": "Critical Risk", "Operational Action": "Immediate manager intervention, emergency freight re-routing", "Status": "🔴 Critical"}
        ])
        st.dataframe(matrix_df, use_container_width=True, hide_index=True)

        st.write("")
        st.markdown("##### 🧬 Active Feature Space")
        st.write(", ".join([f"`{col}`" for col in FEATURE_COLUMNS]))

    # --- TAB 3: MAINTENANCE & CACHE RESET ---
    with s_tab3:
        st.markdown("##### 🧹 Audit Log & History Maintenance")
        st.markdown("""
        You can purge historical interactive prediction logs recorded in `data/prediction_history.csv`.
        *(This does not affect the core training sample dataset).*
        """)

        if os.path.exists(PREDICTION_HISTORY_PATH):
            file_size_kb = round(os.path.getsize(PREDICTION_HISTORY_PATH) / 1024, 2)
            st.write(f"Current `prediction_history.csv` size: **{file_size_kb} KB**")
        else:
            st.write("Prediction history file does not exist yet or is empty.")

        if st.button("🗑️ Clear Prediction History CSV", type="primary"):
            clear_prediction_history()
            st.success("✓ Prediction history has been safely cleared.")
            st.rerun()
