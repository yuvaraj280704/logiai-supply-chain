"""
LogiAI - Fleet Management & Vehicle Telematics Module
Primary SQLite Store: database/logiai.db (Table: vehicles, vehicle_maintenance)
Features:
- Comprehensive multi-modal fleet directory (Road, Air, Rail, Sea)
- Register new vehicles & update conditions/mileage
- Overdue service & critical condition alert triggers
- Add & audit maintenance records
- Search, filter & export fleet manifests
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go

from utils.config import (
    THEME, VEHICLE_TYPES, VEHICLE_CONDITIONS, VEHICLE_STATUSES
)
from database.db_operations import (
    get_all_vehicles, insert_vehicle, update_vehicle_status,
    delete_vehicle, insert_maintenance_record, get_maintenance_history,
    get_overdue_maintenance_alerts
)

def render_fleet_management_page():
    """Renders the comprehensive Fleet Management & Vehicle Telematics UI."""
    st.title("🚚 Commercial Fleet Management & Telematics")
    st.caption("Active multi-modal fleet inventory, operational availability, maintenance schedules & telematics in SQLite")
    st.write("")

    # Top metric cards
    vehicles_df = get_all_vehicles()
    overdue_df = get_overdue_maintenance_alerts()
    
    total_count = len(vehicles_df)
    avail_count = len(vehicles_df[vehicles_df["availability"] == "Available"]) if not vehicles_df.empty else 0
    ontrip_count = len(vehicles_df[vehicles_df["availability"] == "On Trip"]) if not vehicles_df.empty else 0
    maint_count = len(overdue_df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric("Total Fleet Assets", f"{total_count:,}", "Commercial Vehicles")
    with c2:
        with st.container(border=True):
            st.metric("Available for Dispatch", f"{avail_count:,}", f"{(avail_count/max(1, total_count)*100):.1f}% Ready")
    with c3:
        with st.container(border=True):
            st.metric("Active on Transit", f"{ontrip_count:,}", "On-Route Hauls")
    with c4:
        with st.container(border=True):
            st.metric("Maintenance Alerts", f"{maint_count:,}", "Overdue / Attention", delta_color="inverse")

    st.write("")

    tab_inv, tab_add, tab_maint, tab_alerts = st.tabs([
        "📋 Fleet Directory & Inventory",
        "➕ Register New Vehicle",
        "🔧 Maintenance Records & Scheduling",
        "⚠️ Overdue Service Alerts"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: FLEET INVENTORY
    # -------------------------------------------------------------------------
    with tab_inv:
        st.subheader("📋 Multi-Modal Fleet Inventory (`vehicles` table)")
        
        f_c1, f_c2, f_c3 = st.columns([1.5, 1, 1])
        with f_c1:
            q_search = st.text_input("🔍 Search Vehicle Number, ID, Model", "", key="fleet_search_box")
        with f_c2:
            type_sel = st.selectbox("Vehicle Type", ["All Types"] + VEHICLE_TYPES, key="fleet_type_sel")
        with f_c3:
            avail_sel = st.selectbox("Availability", ["All Status"] + VEHICLE_STATUSES, key="fleet_avail_sel")

        filtered = vehicles_df.copy()
        if q_search:
            s = q_search.lower().strip()
            filtered = filtered[
                filtered["vehicle_number"].str.lower().str.contains(s, na=False) |
                filtered["vehicle_id"].str.lower().str.contains(s, na=False) |
                filtered["vehicle_model"].str.lower().str.contains(s, na=False)
            ]
        if type_sel != "All Types":
            filtered = filtered[filtered["vehicle_type"] == type_sel]
        if avail_sel != "All Status":
            filtered = filtered[filtered["availability"] == avail_sel]

        st.caption(f"Displaying **{len(filtered)}** matching vehicles from SQLite `logiai.db`:")
        
        if not filtered.empty:
            display_cols = [
                "vehicle_id", "vehicle_number", "vehicle_type", "vehicle_model",
                "capacity", "fuel_type", "manufacturing_year", "current_mileage",
                "vehicle_condition", "availability", "next_service_date"
            ]
            st.dataframe(
                filtered[display_cols].rename(columns={
                    "vehicle_id": "Vehicle ID",
                    "vehicle_number": "License / Reg #",
                    "vehicle_type": "Mode / Type",
                    "vehicle_model": "Make & Model",
                    "capacity": "Capacity (kg)",
                    "fuel_type": "Fuel / Power",
                    "manufacturing_year": "Year",
                    "current_mileage": "Current Odometer (km)",
                    "vehicle_condition": "Condition",
                    "availability": "Status",
                    "next_service_date": "Next Service"
                }),
                use_container_width=True,
                height=320
            )
        else:
            st.info("No vehicles match the selected search criteria.")

        # Quick Status Update / Action Drawer
        st.divider()
        st.subheader("⚡ Quick Status Update")
        with st.form("quick_status_form"):
            u_c1, u_c2, u_c3 = st.columns(3)
            with u_c1:
                v_ids = list(vehicles_df["vehicle_id"].unique()) if not vehicles_df.empty else ["None"]
                target_v = st.selectbox("Select Target Vehicle", v_ids, key="target_v_update")
            with u_c2:
                new_avail = st.selectbox("New Availability Status", VEHICLE_STATUSES, key="new_v_avail")
            with u_c3:
                new_cond = st.selectbox("Updated Condition", VEHICLE_CONDITIONS, key="new_v_cond")
            
            if st.form_submit_button("Update Vehicle Status in SQLite", type="primary"):
                update_vehicle_status(target_v, new_avail, new_cond)
                st.success(f"✓ Updated status for {target_v} in `database/logiai.db`!")
                st.rerun()

    # -------------------------------------------------------------------------
    # TAB 2: REGISTER NEW VEHICLE
    # -------------------------------------------------------------------------
    with tab_add:
        st.subheader("➕ Register New Fleet Asset into SQLite")
        st.caption("Inserts a validated physical asset into the `vehicles` table in `database/logiai.db`.")

        with st.form("add_vehicle_form"):
            r1_1, r1_2, r1_3 = st.columns(3)
            with r1_1:
                v_id = st.text_input("Vehicle ID", f"VEH-{np.random.randint(600, 999)}", key="add_v_id")
            with r1_2:
                v_num = st.text_input("Registration / Plate #", "MH-04-TR-8822", key="add_v_num")
            with r1_3:
                v_type = st.selectbox("Vehicle Type", VEHICLE_TYPES, key="add_v_type")

            r2_1, r2_2, r2_3 = st.columns(3)
            with r2_1:
                v_model = st.text_input("Make & Model", "Volvo FH16 Globetrotter", key="add_v_model")
            with r2_2:
                v_cap = st.number_input("Payload Capacity (kg)", min_value=500.0, max_value=200000000.0, value=25000.0, step=500.0, key="add_v_cap")
            with r2_3:
                v_fuel = st.selectbox("Fuel / Power Type", ["Diesel", "Electric", "CNG / LNG", "Hybrid", "Aviation Jet A-1", "Marine Heavy Fuel"], key="add_v_fuel")

            r3_1, r3_2, r3_3 = st.columns(3)
            with r3_1:
                v_year = st.number_input("Manufacturing Year", min_value=2000, max_value=2026, value=2022, step=1, key="add_v_year")
            with r3_2:
                v_mil = st.number_input("Initial Odometer Mileage (km)", min_value=0.0, max_value=10000000.0, value=42000.0, step=1000.0, key="add_v_mil")
            with r3_3:
                v_cond = st.selectbox("Initial Vehicle Condition", VEHICLE_CONDITIONS, index=0, key="add_v_cond")

            r4_1, r4_2 = st.columns(2)
            with r4_1:
                v_last_srv = st.date_input("Last Scheduled Service Date", value=datetime.now() - timedelta(days=30), key="add_v_lsrv")
            with r4_2:
                v_next_srv = st.date_input("Next Scheduled Service Date", value=datetime.now() + timedelta(days=90), key="add_v_nsrv")

            if st.form_submit_button("🚀 Persist Vehicle to SQLite Database", use_container_width=True, type="primary"):
                v_record = {
                    "vehicle_id": v_id,
                    "vehicle_number": v_num,
                    "vehicle_type": v_type,
                    "vehicle_model": v_model,
                    "capacity": v_cap,
                    "fuel_type": v_fuel,
                    "manufacturing_year": v_year,
                    "current_mileage": v_mil,
                    "vehicle_condition": v_cond,
                    "availability": "Available",
                    "last_service_date": str(v_last_srv),
                    "next_service_date": str(v_next_srv)
                }
                res_id = insert_vehicle(v_record)
                st.success(f"✓ Vehicle {res_id} ({v_num}) successfully stored in `database/logiai.db`!")
                st.rerun()

    # -------------------------------------------------------------------------
    # TAB 3: MAINTENANCE RECORDS & SCHEDULING
    # -------------------------------------------------------------------------
    with tab_maint:
        st.subheader("🔧 Workshop Maintenance Logs (`vehicle_maintenance` table)")
        
        m_col1, m_col2 = st.columns([1.8, 1.2])
        
        with m_col2:
            st.markdown("##### 📝 Log New Workshop Maintenance")
            with st.form("log_maintenance_form"):
                m_vid = st.selectbox("Select Serviced Vehicle", list(vehicles_df["vehicle_id"].unique()) if not vehicles_df.empty else ["None"], key="m_vid_sel")
                m_type = st.selectbox("Maintenance Service Type", [
                    "Routine Oil & Filter Replacement",
                    "Full Braking System Overhaul",
                    "Tire Rotation & Axle Balancing",
                    "High-Voltage Battery Diagnostic & Coolant Flush",
                    "Engine Turbocharger Calibration",
                    "Transmission & Gearbox Servicing"
                ], key="m_type_sel")
                m_cost = st.number_input("Service Cost (₹)", min_value=500.0, max_value=2000000.0, value=18500.0, step=500.0, key="m_cost_in")
                m_mil = st.number_input("Odometer at Service (km)", min_value=0.0, max_value=10000000.0, value=55000.0, step=500.0, key="m_mil_in")
                m_desc = st.text_area("Maintenance Description / Workshop Remarks", "Replaced synthetic lubricants and validated braking pad wear indicators.", key="m_desc_in")
                m_next = st.date_input("Next Service Due Date", value=datetime.now() + timedelta(days=90), key="m_next_date")
                
                if st.form_submit_button("Record Maintenance to SQLite", use_container_width=True, type="primary"):
                    m_rec = {
                        "vehicle_id": m_vid,
                        "service_date": datetime.now().strftime("%Y-%m-%d"),
                        "service_type": m_type,
                        "maintenance_cost": m_cost,
                        "mileage_at_service": m_mil,
                        "maintenance_description": m_desc,
                        "next_service_date": str(m_next)
                    }
                    res_m = insert_maintenance_record(m_rec)
                    st.success(f"✓ Maintenance log {res_m} saved to SQLite!")
                    st.rerun()

        with m_col1:
            st.markdown("##### 🔍 Recent Maintenance History")
            m_df = get_maintenance_history()
            if not m_df.empty:
                st.dataframe(
                    m_df[[
                        "maintenance_id", "vehicle_id", "service_type",
                        "service_date", "maintenance_cost", "mileage_at_service", "next_service_date"
                    ]].rename(columns={
                        "maintenance_id": "Log ID",
                        "vehicle_id": "Vehicle",
                        "service_type": "Service Type",
                        "service_date": "Service Date",
                        "maintenance_cost": "Cost (₹)",
                        "mileage_at_service": "Odometer (km)",
                        "next_service_date": "Next Due"
                    }),
                    use_container_width=True,
                    height=350
                )
            else:
                st.info("No maintenance logs recorded yet.")

    # -------------------------------------------------------------------------
    # TAB 4: OVERDUE ALERTS
    # -------------------------------------------------------------------------
    with tab_alerts:
        st.subheader("⚠️ Overdue Service & Critical Vehicle Alerts")
        st.caption("Active monitoring of vehicle safety thresholds and preventative inspection cadences.")

        if not overdue_df.empty:
            st.error(f"🚨 **{len(overdue_df)}** fleet assets require immediate workshop intervention or are overdue for service!")
            st.dataframe(
                overdue_df.rename(columns={
                    "vehicle_id": "Vehicle ID",
                    "vehicle_number": "License / Reg #",
                    "vehicle_type": "Mode",
                    "current_mileage": "Odometer (km)",
                    "vehicle_condition": "Current Condition",
                    "last_service_date": "Last Serviced",
                    "next_service_date": "Target Due Date"
                }),
                use_container_width=True
            )
        else:
            st.success("✓ All fleet vehicles are within scheduled maintenance windows and operational condition parameters.")
