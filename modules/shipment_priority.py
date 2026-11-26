"""
LogiAI - Shipment Priority Prediction & Management System
Primary SQLite Store: database/logiai.db (Tables: shipments, shipment_priority_history)
Calculates and updates shipment priority:
- Critical: Urgent perishables/pharma, high risk score (>=8), or imminent deadline
- High: High value, tight SLA deadline, or medium-high risk (6-7)
- Medium: Standard commercial shipment with normal transit time (4-5)
- Low: Non-urgent buffer shipment (1-3)
Maintains audit trail of all priority adjustments in shipment_priority_history table.
"""
import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go

from utils.config import SHIPMENT_PRIORITIES, PRODUCT_CATEGORIES, URGENCY_LEVELS
from database.db_operations import (
    get_all_shipments, record_priority_change, get_priority_history
)

def evaluate_shipment_priority(shipment_data: dict) -> tuple:
    """
    Computes recommended priority level based on:
    - Product Category (Cold Chain Pharma / High-Tech get elevated baseline)
    - Urgency Level (Emergency Overnight, Next-Day Priority)
    - Delivery Deadline & Remaining Days
    - AI Risk Score & SLA Breach Status
    """
    cat = str(shipment_data.get("product_category", "General Freight"))
    urg = str(shipment_data.get("urgency_level", "Standard"))
    score = int(shipment_data.get("risk_score", 4))
    sla_breach = int(shipment_data.get("sla_breach", 0))
    exp_days = float(shipment_data.get("expected_delivery_days", 4.0))
    
    # Priority rules
    reasons = []
    if "Emergency" in urg or (cat == "Pharmaceuticals & Cold Chain" and score >= 6) or (score >= 8 and sla_breach):
        level = "Critical"
        reasons.append("Emergency urgency / high-risk temperature-sensitive cargo")
    elif "Next-Day" in urg or score >= 7 or sla_breach or cat == "High-Tech Electronics":
        level = "High"
        reasons.append("Elevated disruption risk or time-critical delivery schedule")
    elif score >= 4 or exp_days <= 3.0:
        level = "Medium"
        reasons.append("Standard commercial priority on normal corridor")
    else:
        level = "Low"
        reasons.append("Non-time-critical freight with adequate transit buffer")
        
    return level, " • ".join(reasons)

def render_shipment_priority_page():
    """Renders the Shipment Priority Management & History UI."""
    st.title("⚡ Shipment Priority Allocation & Analytics")
    st.caption("Multi-attribute priority scoring (Critical, High, Medium, Low) and audit trail in SQLite")
    st.write("")

    shipments_df = get_all_shipments(limit=1000)
    history_df = get_priority_history()

    # Priority distribution summary
    counts = shipments_df["shipment_priority"].value_counts() if not shipments_df.empty else {}
    crit_c = counts.get("Critical", 0)
    high_c = counts.get("High", 0)
    med_c = counts.get("Medium", 0)
    low_c = counts.get("Low", 0)

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        with st.container(border=True):
            st.metric("Critical Priority", f"{crit_c:,}", "Immediate Action", delta_color="inverse")
    with p2:
        with st.container(border=True):
            st.metric("High Priority", f"{high_c:,}", "Priority Dispatch")
    with p3:
        with st.container(border=True):
            st.metric("Medium Priority", f"{med_c:,}", "Standard Queue")
    with p4:
        with st.container(border=True):
            st.metric("Low Priority", f"{low_c:,}", "Flexible Buffer")

    st.write("")

    tab_manage, tab_analytics, tab_history = st.tabs([
        "⚡ Adjust Shipment Priority",
        "📊 Priority Analytics & Distribution",
        "📑 Priority Change Audit History"
    ])

    with tab_manage:
        st.subheader("⚡ Manual / AI-Assisted Priority Adjustment")
        st.caption("Change priority level for a shipment and record the explicit reason in SQLite `shipment_priority_history`.")

        if not shipments_df.empty:
            shp_options = [
                f"{r['shipment_id']} | Current: {r['shipment_priority']} | Category: {r['product_category']} | Risk: {r['risk_score']}/10"
                for _, r in shipments_df.head(150).iterrows()
            ]
            sel_str = st.selectbox("Select Target Shipment", shp_options, key="pri_sel_box")
            sel_id = sel_str.split(" | ")[0]
            sel_row = shipments_df[shipments_df["shipment_id"] == sel_id].iloc[0].to_dict()
            
            rec_pri, rec_reason = evaluate_shipment_priority(sel_row)

            st.info(f"💡 **AI Recommendation:** Suggested Priority is **{rec_pri}** ({rec_reason})")

            with st.form("priority_change_form"):
                col_a, col_b = st.columns(2)
                with col_a:
                    cur_pri = sel_row.get("shipment_priority", "Medium")
                    st.text_input("Current Priority", cur_pri, disabled=True)
                with col_b:
                    new_pri = st.selectbox("New Assigned Priority", SHIPMENT_PRIORITIES, index=SHIPMENT_PRIORITIES.index(rec_pri) if rec_pri in SHIPMENT_PRIORITIES else 1)

                reason_txt = st.text_input("Operational Justification for Priority Adjustment", f"Adjusted per {rec_reason}")

                if st.form_submit_button("Update Priority & Save Audit Log to SQLite", type="primary"):
                    record_priority_change(sel_id, cur_pri, new_pri, reason_txt)
                    st.success(f"✓ Updated Shipment {sel_id} priority from `{cur_pri}` to `{new_pri}` in SQLite!")
                    st.rerun()

    with tab_analytics:
        st.subheader("📊 Priority Distribution Across Fleet")
        
        if not shipments_df.empty:
            a_col1, a_col2 = st.columns(2)
            with a_col1:
                # Donut chart
                fig_pri = px.pie(
                    names=list(counts.keys()),
                    values=list(counts.values()),
                    title="<b>Shipment Priority Distribution</b>",
                    hole=0.6,
                    color=list(counts.keys()),
                    color_discrete_map={
                        "Critical": "#EF4444",
                        "High": "#F97316",
                        "Medium": "#F59E0B",
                        "Low": "#10B981"
                    }
                )
                fig_pri.update_layout(height=340, margin=dict(t=40, b=20, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_pri, use_container_width=True, config={"displayModeBar": False})

            with a_col2:
                # Cross tab by product category
                cross_df = shipments_df.groupby(["product_category", "shipment_priority"]).size().reset_index(name="count")
                fig_bar = px.bar(
                    cross_df,
                    x="product_category",
                    y="count",
                    color="shipment_priority",
                    title="<b>Priority Breakdown by Cargo Category</b>",
                    barmode="stack",
                    color_discrete_map={
                        "Critical": "#EF4444",
                        "High": "#F97316",
                        "Medium": "#F59E0B",
                        "Low": "#10B981"
                    }
                )
                fig_bar.update_layout(height=340, margin=dict(t=40, b=50, l=40, r=20), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with tab_history:
        st.subheader("📑 Priority Adjustment Audit Logs (`shipment_priority_history` table)")
        st.caption("Permanent trace of all priority escalations and adjustments in SQLite.")

        if not history_df.empty:
            st.dataframe(
                history_df.rename(columns={
                    "priority_id": "Log ID",
                    "shipment_id": "Shipment ID",
                    "previous_priority": "Previous",
                    "new_priority": "Updated Priority",
                    "priority_reason": "Justification Reason",
                    "updated_date": "Timestamp"
                }),
                use_container_width=True,
                height=350
            )
        else:
            st.info("No manual priority adjustments recorded yet.")
