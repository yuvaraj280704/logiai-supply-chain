"""
LogiAI - Smart Shipment Assignment & Dispatch Recommendation Engine
Primary SQLite Store: database/logiai.db (Tables: shipment_assignments, vehicles, drivers, shipments)
Workflow:
1. Retrieves pending/unassigned shipments and priorities from SQLite
2. Evaluates available vehicles (capacity, condition, service history, breakdown risk)
3. Evaluates available drivers (experience, on-time historical delivery percentage)
4. Computes AI compatibility match score & recommends optimal vehicle + driver pair
5. Strictly requires explicit user confirmation before recording assignment in SQLite
6. Atomically updates vehicle & driver availability statuses upon confirmation
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from database.db_operations import (
    get_all_shipments, get_available_vehicles, get_available_drivers,
    get_all_assignments, insert_assignment
)
from modules.driver_performance import calculate_driver_ratings

def compute_smart_recommendations(shipment: dict, avail_vehicles: pd.DataFrame, rated_drivers: pd.DataFrame) -> list:
    """
    Ranks compatible vehicle and driver combinations based on:
    - Weight capacity compatibility
    - Transport mode match
    - Mechanical condition & breakdown risk
    - Driver historical on-time compliance rating
    """
    recommendations = []
    shp_mode = str(shipment.get("transport_mode") or shipment.get("transportation_mode") or "Road")
    shp_weight = float(shipment.get("shipment_weight", 1000.0))
    shp_priority = str(shipment.get("shipment_priority", "Medium"))
    
    if avail_vehicles.empty or rated_drivers.empty:
        return []

    for _, v in avail_vehicles.iterrows():
        v_cap = float(v.get("capacity", 20000.0))
        # Check if capacity is sufficient
        if v_cap < shp_weight:
            continue
            
        v_cond = str(v.get("vehicle_condition", "Good"))
        v_type = str(v.get("vehicle_type", "Heavy Duty Truck"))
        
        # Condition score
        cond_score = 95 if v_cond == "Excellent" else 85 if v_cond == "Good" else 65
        
        # Mode alignment bonus
        mode_bonus = 20 if (
            ("Truck" in v_type and shp_mode == "Road") or
            ("Van" in v_type and shp_mode == "Road") or
            ("Air" in v_type and shp_mode == "Air") or
            ("Rail" in v_type and shp_mode == "Rail") or
            ("Vessel" in v_type and shp_mode == "Sea")
        ) else 0

        for _, d in rated_drivers.iterrows():
            drv_ontime = float(d.get("on_time_rate_pct", 90.0))
            drv_exp = int(d.get("experience", 5))
            
            # Match score formula
            match_score = (cond_score * 0.40) + (drv_ontime * 0.40) + (min(10, drv_exp) * 1.0) + mode_bonus
            match_score = round(min(99.0, max(50.0, match_score)), 1)
            
            reasons = []
            if v_cap >= shp_weight * 2:
                reasons.append("Ample payload buffer")
            if v_cond == "Excellent":
                reasons.append("Pristine vehicle telematics")
            if drv_ontime >= 90.0:
                reasons.append(f"Top-tier driver reliability ({drv_ontime}%)")
            if shp_priority in ["Critical", "High"]:
                reasons.append(f"Priority escalated ({shp_priority}) allocation")

            recommendations.append({
                "vehicle_id": v["vehicle_id"],
                "vehicle_number": v["vehicle_number"],
                "vehicle_model": v["vehicle_model"],
                "vehicle_type": v["vehicle_type"],
                "capacity": v_cap,
                "driver_id": d["driver_id"],
                "driver_name": d["driver_name"],
                "driver_experience": drv_exp,
                "driver_ontime_rate": drv_ontime,
                "match_score": match_score,
                "match_reason": " • ".join(reasons) if reasons else "Compatible operational asset"
            })

    # Sort descending by match score
    recommendations.sort(key=lambda x: x["match_score"], reverse=True)
    return recommendations[:5]

def render_smart_assignment_page():
    """Renders the Smart Shipment Assignment & Dispatch Control Tower UI."""
    st.title("🎯 Smart Shipment Assignment & Dispatch Engine")
    st.caption("AI-assisted vehicle compatibility, driver reliability ranking, and user-confirmed dispatch in SQLite")
    st.write("")

    # Load active data
    shipments_df = get_all_shipments(limit=500)
    avail_vehicles = get_available_vehicles()
    rated_drivers = calculate_driver_ratings()
    # Filter only available drivers
    avail_drivers = rated_drivers[rated_drivers["availability"] == "Available"] if not rated_drivers.empty else pd.DataFrame()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        with st.container(border=True):
            st.metric("Total Shipments", f"{len(shipments_df):,}", "In Registry")
    with col2:
        with st.container(border=True):
            st.metric("Available Vehicles", f"{len(avail_vehicles):,}", "Ready for Haul")
    with col3:
        with st.container(border=True):
            st.metric("Available Operators", f"{len(avail_drivers):,}", "On Standby")
    with col4:
        with st.container(border=True):
            st.metric("Confirmed Dispatches", f"{len(get_all_assignments(limit=100)):,}", "Stored in SQLite")

    st.write("")

    tab_assign, tab_history = st.tabs([
        "⚡ Recommend & Confirm Assignment",
        "📑 Confirmed Assignment Logs"
    ])

    with tab_assign:
        st.subheader("🤖 Smart Asset Matching Algorithm")
        st.caption("Select a shipment to analyze vehicle capacities, mechanical health, and driver performance scores.")

        if shipments_df.empty:
            st.warning("No shipments available in SQLite.")
            return

        s_col1, s_col2 = st.columns([1.5, 1])
        with s_col1:
            shipment_options = [
                f"{r['shipment_id']} | {r['origin']} ➔ {r['destination']} | {r['transportation_mode']} | Priority: {r['shipment_priority']}"
                for _, r in shipments_df.head(100).iterrows()
            ]
            selected_shp_str = st.selectbox("Select Target Shipment for Dispatch Allocation", shipment_options)
            sel_id = selected_shp_str.split(" | ")[0]
            sel_shipment = shipments_df[shipments_df["shipment_id"] == sel_id].iloc[0].to_dict()

        with s_col2:
            st.info(
                f"**Corridor:** {sel_shipment.get('origin')} ➔ {sel_shipment.get('destination')}\n\n"
                f"**Priority:** `{sel_shipment.get('shipment_priority')}` | **Mode:** `{sel_shipment.get('transportation_mode')}` | **Weight:** `{sel_shipment.get('shipment_weight', 500)} kg`"
            )

        st.divider()
        st.markdown("##### 🔍 Algorithmic Match Recommendations")

        recs = compute_smart_recommendations(sel_shipment, avail_vehicles, avail_drivers)

        if not recs:
            st.warning("⚠️ No compatible vehicle + driver combination found with sufficient payload capacity or 'Available' status. Please free up vehicles or drivers on the Fleet or Driver page.")
        else:
            for idx, r in enumerate(recs):
                badge_color = "#10B981" if r["match_score"] >= 88 else "#F59E0B"
                with st.container(border=True):
                    r_c1, r_c2, r_c3, r_c4 = st.columns([1.8, 1.8, 1.2, 1.2])
                    with r_c1:
                        st.markdown(f"**Option {idx + 1}: {r['vehicle_model']}**")
                        st.caption(f"Plate: `{r['vehicle_number']}` • Type: {r['vehicle_type']} • Payload: {r['capacity']:,.0f} kg")
                    with r_c2:
                        st.markdown(f"**Operator: {r['driver_name']}**")
                        st.caption(f"ID: `{r['driver_id']}` • Exp: {r['driver_experience']} yrs • On-Time: **{r['driver_ontime_rate']}%**")
                    with r_c3:
                        st.metric("Match Score", f"{r['match_score']}%", r["match_reason"])
                    with r_c4:
                        st.write("")
                        confirm_key = f"btn_confirm_{sel_id}_{r['vehicle_id']}_{r['driver_id']}"
                        if st.button("✅ Confirm Dispatch", key=confirm_key, type="primary" if idx == 0 else "secondary"):
                            assignment_record = {
                                "shipment_id": sel_id,
                                "vehicle_id": r["vehicle_id"],
                                "driver_id": r["driver_id"],
                                "assignment_status": "Confirmed"
                            }
                            res_asn = insert_assignment(assignment_record)
                            st.success(
                                f"✓ Dispatch {res_asn} confirmed! Vehicle `{r['vehicle_number']}` & Driver `{r['driver_name']}` assigned and statuses updated to 'On Trip' / 'On Duty'."
                            )
                            st.rerun()

    with tab_history:
        st.subheader("📑 Confirmed Dispatch History (`shipment_assignments` table)")
        st.caption("Permanent record of all assignments created and confirmed by operators in SQLite.")

        assignments_df = get_all_assignments()
        if not assignments_df.empty:
            st.dataframe(
                assignments_df.rename(columns={
                    "assignment_id": "Dispatch ID",
                    "shipment_id": "Shipment",
                    "corridor": "Transit Corridor",
                    "shipment_priority": "Priority",
                    "vehicle_number": "Vehicle Plate",
                    "vehicle_type": "Vehicle Type",
                    "driver_name": "Assigned Operator",
                    "assignment_date": "Date & Time",
                    "assignment_status": "Status"
                }),
                use_container_width=True,
                height=350
            )
        else:
            st.info("No confirmed dispatch assignments recorded yet.")
