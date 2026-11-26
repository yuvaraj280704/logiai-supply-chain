"""
LogiAI - Driver Management & Performance Analytics Module
Primary SQLite Store: database/logiai.db (Tables: drivers, driver_deliveries)
Features:
- Driver registration, commercial license tracking, and contact registry
- Assign drivers to fleet vehicles
- Track live operational availability (Available, On Duty, On Leave, Resting)
- Record actual physical delivery outcomes into driver_deliveries table
- Real-time driver scorecard & performance ranking calculated directly from SQLite
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go

from utils.config import THEME, DRIVER_STATUSES
from database.db_operations import (
    get_all_drivers, insert_driver, update_driver_status,
    delete_driver, insert_driver_delivery, get_all_vehicles
)
from modules.driver_performance import calculate_driver_ratings

def render_driver_management_page():
    """Renders the comprehensive Driver Management & Performance Analytics UI."""
    st.title("👨‍✈️ Driver Fleet Operations & Performance Analytics")
    st.caption("Commercial driver profiles, vehicle pairings, delivery tracking, and performance scorecards in SQLite")
    st.write("")

    # Top summary metrics
    perf_df = calculate_driver_ratings()
    drivers_df = get_all_drivers()
    
    total_drivers = len(drivers_df)
    avail_drivers = len(drivers_df[drivers_df["availability"] == "Available"]) if not drivers_df.empty else 0
    on_duty_drivers = len(drivers_df[drivers_df["availability"] == "On Duty"]) if not drivers_df.empty else 0
    avg_ontime = round(perf_df["on_time_rate_pct"].mean(), 1) if not perf_df.empty else 95.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric("Total Operators", f"{total_drivers:,}", "Registered Drivers")
    with c2:
        with st.container(border=True):
            st.metric("Available for Dispatch", f"{avail_drivers:,}", f"{(avail_drivers/max(1, total_drivers)*100):.1f}% Standby")
    with c3:
        with st.container(border=True):
            st.metric("Active On Duty", f"{on_duty_drivers:,}", "On Transit Corridors")
    with c4:
        with st.container(border=True):
            st.metric("Fleet Average On-Time Rate", f"{avg_ontime}%", "Calculated from SQLite")

    st.write("")

    tab_scorecard, tab_dir, tab_add, tab_deliv = st.tabs([
        "📊 Driver Performance Scorecards",
        "📋 Driver Directory & Assignments",
        "➕ Register New Driver",
        "📦 Log Completed Delivery Outcome"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: DRIVER PERFORMANCE SCORECARDS
    # -------------------------------------------------------------------------
    with tab_scorecard:
        st.subheader("📊 Empirical Driver Performance Ranking (`driver_deliveries` analytics)")
        st.caption("Calculated purely from verified delivery arrival outcomes permanently logged in SQLite.")

        if not perf_df.empty:
            sc_c1, sc_c2 = st.columns([1.6, 1])
            with sc_c1:
                # Performance Leaderboard Table
                display_cols = [
                    "driver_id", "driver_name", "experience", "total_deliveries",
                    "on_time_deliveries", "delayed_deliveries", "on_time_rate_pct",
                    "status_badge"
                ]
                st.dataframe(
                    perf_df[display_cols].rename(columns={
                        "driver_id": "Driver ID",
                        "driver_name": "Full Name",
                        "experience": "Exp (Yrs)",
                        "total_deliveries": "Total Trips",
                        "on_time_deliveries": "On-Time",
                        "delayed_deliveries": "Delayed",
                        "on_time_rate_pct": "Success Rate (%)",
                        "status_badge": "Rank Badge"
                    }),
                    use_container_width=True,
                    height=340
                )
            
            with sc_c2:
                # Compliance distribution chart
                top_drivers = perf_df.head(8)
                fig = px.bar(
                    top_drivers,
                    x="on_time_rate_pct",
                    y="driver_name",
                    orientation="h",
                    title="<b>Top Operators: On-Time Delivery Compliance (%)</b>",
                    labels={"on_time_rate_pct": "On-Time %", "driver_name": "Driver"},
                    color="on_time_rate_pct",
                    color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"]
                )
                fig.update_layout(
                    height=340,
                    margin=dict(t=40, b=30, l=110, r=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No driver performance records available yet.")

    # -------------------------------------------------------------------------
    # TAB 2: DRIVER DIRECTORY & ASSIGNMENTS
    # -------------------------------------------------------------------------
    with tab_dir:
        st.subheader("📋 Operator Registry & Vehicle Linkage (`drivers` table)")
        
        f1, f2 = st.columns([2, 1])
        with f1:
            q_driver = st.text_input("🔍 Search Driver by Name, License, ID", "", key="drv_search_in")
        with f2:
            status_f = st.selectbox("Filter Status", ["All Statuses"] + DRIVER_STATUSES, key="drv_status_f")

        filtered = drivers_df.copy()
        if q_driver:
            s = q_driver.lower().strip()
            filtered = filtered[
                filtered["driver_name"].str.lower().str.contains(s, na=False) |
                filtered["driver_id"].str.lower().str.contains(s, na=False) |
                filtered["license_number"].str.lower().str.contains(s, na=False)
            ]
        if status_f != "All Statuses":
            filtered = filtered[filtered["availability"] == status_f]

        if not filtered.empty:
            st.dataframe(
                filtered[[
                    "driver_id", "driver_name", "license_number", "experience",
                    "assigned_vehicle", "contact_number", "availability", "joining_date"
                ]].rename(columns={
                    "driver_id": "Driver ID",
                    "driver_name": "Name",
                    "license_number": "License #",
                    "experience": "Experience (Years)",
                    "assigned_vehicle": "Paired Vehicle",
                    "contact_number": "Contact Phone",
                    "availability": "Availability",
                    "joining_date": "Joined"
                }),
                use_container_width=True,
                height=300
            )
        else:
            st.info("No drivers match search parameters.")

        # Reassign or Change Driver Status
        st.divider()
        st.subheader("⚡ Update Vehicle Assignment or Operator Status")
        vehicles_list = get_all_vehicles()
        v_options = ["None"] + list(vehicles_list["vehicle_id"].unique()) if not vehicles_list.empty else ["None"]
        
        with st.form("driver_assign_form"):
            c_d1, c_d2, c_d3 = st.columns(3)
            with c_d1:
                t_drv = st.selectbox("Select Driver", list(drivers_df["driver_id"].unique()) if not drivers_df.empty else ["None"])
            with c_d2:
                t_stat = st.selectbox("New Availability Status", DRIVER_STATUSES)
            with c_d3:
                t_veh = st.selectbox("Assign Vehicle Asset", v_options)

            if st.form_submit_button("Update Driver Assignment in SQLite", type="primary"):
                update_driver_status(t_drv, t_stat, t_veh)
                st.success(f"✓ Updated Driver {t_drv} assignment in `database/logiai.db`!")
                st.rerun()

    # -------------------------------------------------------------------------
    # TAB 3: REGISTER NEW DRIVER
    # -------------------------------------------------------------------------
    with tab_add:
        st.subheader("➕ Register New Commercial Operator into SQLite")
        st.caption("Inserts a validated physical operator into the `drivers` table.")

        with st.form("register_driver_form"):
            r1_1, r1_2, r1_3 = st.columns(3)
            with r1_1:
                n_did = st.text_input("Driver ID", f"DRV-{np.random.randint(600, 999)}", key="reg_did")
            with r1_2:
                n_name = st.text_input("Full Name", "Vikramaditya Rao", key="reg_dname")
            with r1_3:
                n_lic = st.text_input("Commercial Driver License #", f"DL-IND-{np.random.randint(10000, 99999)}", key="reg_dlic")

            r2_1, r2_2, r2_3 = st.columns(3)
            with r2_1:
                n_exp = st.number_input("Commercial Driving Experience (Years)", 1, 40, 8, key="reg_dexp")
            with r2_2:
                n_phone = st.text_input("Contact Phone Number", "+91 98450 12345", key="reg_dphone")
            with r2_3:
                n_date = st.date_input("Company Joining Date", value=datetime.now() - timedelta(days=180), key="reg_ddate")

            if st.form_submit_button("🚀 Persist Driver to SQLite Database", use_container_width=True, type="primary"):
                d_rec = {
                    "driver_id": n_did,
                    "driver_name": n_name,
                    "license_number": n_lic,
                    "experience": n_exp,
                    "assigned_vehicle": "None",
                    "contact_number": n_phone,
                    "joining_date": str(n_date),
                    "availability": "Available"
                }
                res = insert_driver(d_rec)
                st.success(f"✓ Driver {res} ({n_name}) registered in SQLite!")
                st.rerun()

    # -------------------------------------------------------------------------
    # TAB 4: LOG COMPLETED DELIVERY OUTCOME
    # -------------------------------------------------------------------------
    with tab_deliv:
        st.subheader("📦 Record Verified Physical Delivery Outcome")
        st.caption("Logs ground-truth arrival times. This verified historical outcome immediately updates driver rating and unlocks model retraining data.")

        with st.form("log_delivery_form"):
            d1, d2, d3 = st.columns(3)
            with d1:
                d_drv_id = st.selectbox("Assigned Driver", list(drivers_df["driver_id"].unique()) if not drivers_df.empty else ["None"], key="ld_drv")
            with d2:
                d_shp_id = st.text_input("Shipment ID", "SHP-1002", key="ld_shp")
            with d3:
                d_dist = st.number_input("Haul Distance Traveled (km)", min_value=10.0, max_value=20000.0, value=650.0, step=50.0, key="ld_dist")

            d4, d5, d6 = st.columns(3)
            with d4:
                d_date = st.date_input("Delivery Date", value=datetime.now(), key="ld_date")
            with d5:
                d_exp_time = st.text_input("Expected Arrival Time", "17:00", key="ld_expt")
            with d6:
                d_act_time = st.text_input("Actual Arrival Time", "16:45", key="ld_actt")

            d_status = st.selectbox("Verified Arrival Outcome", ["On-Time", "Delayed", "In-Transit", "Failed"], key="ld_stat")

            if st.form_submit_button("Record Delivery Outcome to SQLite", use_container_width=True, type="primary"):
                deliv_rec = {
                    "driver_id": d_drv_id,
                    "shipment_id": d_shp_id,
                    "delivery_date": str(d_date),
                    "expected_delivery_time": d_exp_time,
                    "actual_delivery_time": d_act_time,
                    "delivery_status": d_status,
                    "distance_travelled": d_dist
                }
                res_deliv = insert_driver_delivery(deliv_rec)
                st.success(f"✓ Delivery outcome {res_deliv} permanently recorded in SQLite `driver_deliveries` table!")
                st.rerun()
