"""
LogiAI - Reports & Export Generation Module
"""
import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from utils.config import THEME, SAMPLE_DATA_PATH, PREDICTION_HISTORY_PATH
from modules.data_loader import load_prediction_history
from utils.helper import get_risk_category

def render_reports_page(df: pd.DataFrame):
    """Renders the Reports and Data Export Module."""
    st.title("📑 Supply Chain Risk & Operational Compliance Reports")
    st.caption("Generate audit-ready CSV reports and predictive intelligence exports")
    st.write("")

    tab1, tab2, tab3 = st.tabs([
        "📥 Custom Shipment Risk Report",
        "🚨 SLA Breach Audit Report",
        "📜 Historical Predictions Log"
    ])

    # --- TAB 1: CUSTOM RISK REPORT ---
    with tab1:
        st.markdown("##### Filter & Export Shipment Risk Analytics")
        c1, c2, c3 = st.columns(3)
        with c1:
            risk_sel = st.multiselect(
                "Filter Risk Categories:",
                ["Critical Risk", "High Risk", "Medium Risk", "Low Risk"],
                default=["Critical Risk", "High Risk", "Medium Risk"]
            )
        with c2:
            mode_sel = st.multiselect(
                "Transportation Modes:",
                ["Road", "Air", "Sea", "Rail"],
                default=["Road", "Air", "Sea", "Rail"]
            )
        with c3:
            sla_only = st.checkbox("Only Include SLA Breaches", value=False)

        # Apply filters
        rep_df = df.copy()
        rep_df["risk_level"] = rep_df["risk_score"].apply(get_risk_category)
        
        if risk_sel:
            rep_df = rep_df[rep_df["risk_level"].isin(risk_sel)]
        if mode_sel:
            rep_df = rep_df[rep_df["transportation_mode"].isin(mode_sel)]
        if sla_only:
            rep_df = rep_df[rep_df["sla_breach"] == 1]

        st.markdown(f"**Selected dataset contains {len(rep_df):,} records**")
        st.dataframe(rep_df.head(15), use_container_width=True)

        # CSV Download Button
        csv_data = rep_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download Filtered Shipment Risk Report (CSV)",
            data=csv_data,
            file_name=f"logiai_risk_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --- TAB 2: SLA BREACH AUDIT REPORT ---
    with tab2:
        st.markdown("##### Comprehensive SLA Breach Diagnostics & Root Cause Export")
        breach_df = df[df["sla_breach"] == 1].copy()
        breach_df["delay_days"] = breach_df["actual_delivery_days"] - breach_df["expected_delivery_days"]
        breach_df["risk_level"] = breach_df["risk_score"].apply(get_risk_category)

        # Summary Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Breached Shipments", f"{len(breach_df):,}")
        m2.metric("Avg Extra Delay", f"{breach_df['delay_days'].mean():.1f} days")
        m3.metric("Max Recorded Delay", f"{breach_df['delay_days'].max():.0f} days")
        m4.metric("Avg Risk Score", f"{breach_df['risk_score'].mean():.1f} / 10")

        st.dataframe(breach_df.head(15), use_container_width=True)

        sla_csv = breach_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download SLA Breach Audit Report (CSV)",
            data=sla_csv,
            file_name=f"logiai_sla_breach_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --- TAB 3: HISTORICAL PREDICTIONS LOG ---
    with tab3:
        st.markdown("##### Persistent Real-Time Prediction Audit Trail")
        st.caption("Live predictions audit stream synced to SQLite `database/risk_analysis.db` (table: `prediction_logs`)")
        hist_df = load_prediction_history(PREDICTION_HISTORY_PATH)
        
        if hist_df.empty:
            st.info("No interactive predictions have been logged yet. Use the 'Single Shipment AI Predictor' on the Shipments page to run live inferences.")
        else:
            st.markdown(f"**Found {len(hist_df)} logged predictions**")
            st.dataframe(hist_df, use_container_width=True)

            hist_csv = hist_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Complete Prediction History (CSV)",
                data=hist_csv,
                file_name=f"logiai_prediction_history_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )
