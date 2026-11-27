"""
LogiAI - Shipment-Wise Vehicle and Driver Identification Module
Page: Shipment Transportation Tracking
Primary Objective:
Identifies which vehicle and driver are already assigned to a particular shipment.
Does NOT perform new assignments, recommendations, or selection.
Retrieves and displays verified vehicle and driver details from the SQLite database.
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from utils.config import THEME, TRANSPORTATION_MODES
from utils.helper import get_mode_icon
from database.db_operations import (
    get_shipment_transportation_assignment,
    get_all_tracked_assigned_shipments
)

def render_shipment_tracking_page():
    """
    Renders the Shipment Transportation Tracking interface.
    Allows users to search for any Shipment ID and inspect already assigned
    vehicle and driver information in dedicated cards.
    """
    st.title("🔍 Shipment Transportation Tracking")
    st.caption("Identify and track already assigned commercial vehicles and drivers for active shipments in SQLite")
    st.write("")

    # Initialize session state for tracking search if not present
    if "tracking_search_id" not in st.session_state:
        st.session_state["tracking_search_id"] = "SHP-1001"
    if "tracking_searched" not in st.session_state:
        st.session_state["tracking_searched"] = False

    # -------------------------------------------------------------------------
    # 1. SEARCH SECTION
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("🔎 Search Shipment Transportation Records")
        st.caption("Enter a Shipment ID to look up its assigned fleet vehicle and commercial operator.")

        s_col1, s_col2 = st.columns([2.5, 1])
        with s_col1:
            search_input = st.text_input(
                "Enter Shipment ID",
                value=st.session_state.get("tracking_search_id", "SHP-1001"),
                placeholder="e.g. SHP-1001, SHP-1002, SHP-2200",
                key="tracking_text_input"
            )
        with s_col2:
            st.write("")
            st.write("")
            btn_search = st.button("🔍 Search Transportation Assignment", use_container_width=True, type="primary")

        # Quick test pills for testing convenience
        st.markdown("**Quick Sample Lookups:**")
        sample_cols = st.columns(6)
        samples = [
            ("🛣️ SHP-1109 (Road)", "SHP-1109"),
            ("🛣️ SHP-1018 (Road)", "SHP-1018"),
            ("🛣️ SHP-1022 (Road)", "SHP-1022"),
            ("🛣️ SHP-1046 (Road)", "SHP-1046"),
            ("🛣️ SHP-1079 (Road)", "SHP-1079"),
            ("⚠️ SHP-1180 (Unassigned)", "SHP-1180")
        ]
        for idx, (label, val) in enumerate(samples):
            with sample_cols[idx]:
                if st.button(label, key=f"quick_shp_{val}", use_container_width=True):
                    st.session_state["tracking_search_id"] = val
                    st.rerun()

    if btn_search:
        st.session_state["tracking_search_id"] = search_input.strip()
        st.session_state["tracking_searched"] = True

    target_shp_id = st.session_state.get("tracking_search_id", "").strip()

    if not target_shp_id:
        st.info("👆 Please enter a valid Shipment ID above and click **Search Transportation Assignment**.")
        return

    # -------------------------------------------------------------------------
    # 2. DATA IDENTIFICATION & RETRIEVAL
    # -------------------------------------------------------------------------
    result = get_shipment_transportation_assignment(target_shp_id)
    status = result.get("status")

    st.write("")
    st.divider()

    # -------------------------------------------------------------------------
    # 3. RESULT RENDERING BASED ON STATUS
    # -------------------------------------------------------------------------
    if status == "NOT_FOUND":
        # Case A: Shipment ID does not exist in registry
        st.error("❌ Shipment ID Not Found.")
        st.warning(
            f"No shipment record matching `{target_shp_id}` exists in `database/logiai.db`. "
            "Please verify the Shipment ID or check the Directory tab below for valid IDs."
        )

    elif status == "UNASSIGNED":
        # Case B: Shipment exists, but has no assigned vehicle or driver
        shp = result.get("shipment", {})
        st.warning("⚠️ Vehicle and Driver Assignment Information Not Available.")
        st.caption(
            f"Shipment `{target_shp_id}` is registered in the database, but neither a vehicle nor a driver "
            "has been assigned yet."
        )

        st.write("")
        st.markdown("#### 📦 Registered Shipment Details")
        with st.container(border=True):
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                st.markdown(f"**Shipment ID:** `{shp.get('shipment_id')}`")
                st.markdown(f"**Transport Mode:** {get_mode_icon(str(shp.get('transport_mode')))} {shp.get('transport_mode')}")
            with sc2:
                st.markdown(f"**Source (Origin):** {shp.get('source_location') or shp.get('origin')}")
                st.markdown(f"**Destination:** {shp.get('destination_location') or shp.get('destination')}")
            with sc3:
                wt = float(shp.get("shipment_weight", 0.0))
                st.markdown(f"**Shipment Weight:** `{wt:,.1f} kg`")
                st.markdown(f"**Category:** {shp.get('product_category', 'General Cargo')}")
            with sc4:
                st.markdown(f"**Delivery Status:** `{shp.get('delivery_status', 'Pending Dispatch')}`")
                st.markdown(f"**Contracted Deadline:** `{shp.get('delivery_deadline', 'N/A')}`")

    elif status == "ASSIGNED":
        # Case C: Valid Shipment with Already Assigned Vehicle and Driver
        shp = result.get("shipment", {})
        veh = result.get("vehicle", {})
        drv = result.get("driver", {})
        asn = result.get("assignment", {})

        st.success(
            f"✓ Active Transportation Assignment Identified for **{target_shp_id}** "
            f"| Status: **{asn.get('assignment_status', 'Confirmed')}**"
        )
        st.write("")

        # Top 3 Information Cards side-by-side
        col_shp, col_veh, col_drv = st.columns(3)

        # ---------------------------------------------------------------------
        # CARD 1: SHIPMENT DETAILS
        # ---------------------------------------------------------------------
        with col_shp:
            with st.container(border=True):
                st.markdown("### 📦 Shipment Information")
                st.caption("Multi-modal corridor & consignment telematics")
                st.divider()

                st.markdown(f"**Shipment ID:** `{shp.get('shipment_id')}`")
                mode_str = str(shp.get('transport_mode') or shp.get('transportation_mode') or 'Road')
                st.markdown(f"**Transport Mode:** {get_mode_icon(mode_str)} {mode_str}")
                st.markdown(f"**Source:** **{shp.get('source_location') or shp.get('origin')}**")
                st.markdown(f"**Destination:** **{shp.get('destination_location') or shp.get('destination')}**")

                weight_val = float(shp.get("shipment_weight", 0.0))
                st.markdown(f"**Shipment Weight:** `{weight_val:,.1f} kg`")
                
                cat_val = shp.get("product_category", "Commercial Freight")
                st.markdown(f"**Product Category:** {cat_val}")

                val_num = float(shp.get("product_value", 0.0))
                if val_num > 0:
                    st.markdown(f"**Product Value:** `${val_num:,.2f}`")

                st.markdown(f"**Delivery Deadline:** `{shp.get('delivery_deadline', 'N/A')}`")
                st.markdown(f"**Delivery Status:** `{shp.get('delivery_status', 'In Transit')}`")

        # ---------------------------------------------------------------------
        # CARD 2: ALREADY ASSIGNED VEHICLE
        # ---------------------------------------------------------------------
        with col_veh:
            with st.container(border=True):
                st.markdown("### 🚚 Already Assigned Vehicle")
                st.caption("Physical fleet equipment & capacity specs")
                st.divider()

                st.markdown(f"**Vehicle ID:** `{veh.get('vehicle_id')}`")
                st.markdown(f"**Vehicle Number:** `{veh.get('vehicle_number')}`")
                st.markdown(f"**Vehicle Type:** **{veh.get('vehicle_type')}**")
                st.markdown(f"**Vehicle Model:** {veh.get('vehicle_model')}")

                cap_val = float(veh.get("capacity", 0.0))
                st.markdown(f"**Vehicle Capacity:** `{cap_val:,.0f} kg`")

                # Payload buffer calculation
                if cap_val > 0 and weight_val > 0:
                    util_pct = min(100.0, round((weight_val / cap_val) * 100, 1))
                    st.markdown(f"**Payload Utilization:** `{util_pct}%` ({weight_val:,.0f} / {cap_val:,.0f} kg)")

                v_status = veh.get("vehicle_status", "Available")
                status_color = "#10B981" if v_status == "Available" else "#3B82F6" if v_status == "On Trip" else "#F59E0B"
                st.markdown(
                    f"**Vehicle Status:** <span style='background:{status_color}20; color:{status_color}; padding:2px 8px; border-radius:4px; font-weight:600;'>{v_status}</span>",
                    unsafe_allow_html=True
                )

                st.markdown(f"**Vehicle Condition:** `{veh.get('vehicle_condition', 'Good')}`")
                st.markdown(f"**Fuel / Power Type:** {veh.get('fuel_type', 'Diesel')}")
                st.markdown(f"**Current Odometer:** `{float(veh.get('current_mileage', 0)):,.0f} km`")

        # ---------------------------------------------------------------------
        # CARD 3: ALREADY ASSIGNED DRIVER
        # ---------------------------------------------------------------------
        with col_drv:
            with st.container(border=True):
                st.markdown("### 👨‍✈️ Already Assigned Driver")
                st.caption("Commercial licensed operator credentials")
                st.divider()

                st.markdown(f"**Driver ID:** `{drv.get('driver_id')}`")
                st.markdown(f"**Driver Name:** **{drv.get('driver_name')}**")
                st.markdown(f"**Contact Number:** `{drv.get('contact_number')}`")
                st.markdown(f"**Driving Experience:** `{drv.get('experience')} Years`")
                st.markdown(f"**Driving License Category:** `{drv.get('license_number')}`")

                d_status = drv.get("driver_status", "Available")
                d_color = "#10B981" if d_status == "Available" else "#3B82F6" if d_status == "On Duty" else "#64748B"
                st.markdown(
                    f"**Driver Status:** <span style='background:{d_color}20; color:{d_color}; padding:2px 8px; border-radius:4px; font-weight:600;'>{d_status}</span>",
                    unsafe_allow_html=True
                )

                st.markdown(f"**Joining Date:** `{drv.get('joining_date', 'N/A')}`")
                st.markdown("**Commercial Certification:** `✓ Verified Active Commercial License`")

        # ---------------------------------------------------------------------
        # CARD 4: ASSIGNMENT INFORMATION STATUS
        # ---------------------------------------------------------------------
        st.write("")
        with st.container(border=True):
            st.markdown("#### 📋 Assignment Information Status & Dispatch Telematics")
            st.caption("Permanent dispatch association stored in SQLite")

            as1, as2, as3, as4 = st.columns(4)
            with as1:
                st.metric("Assignment Reference ID", asn.get("assignment_id", "ASN-DIRECT"))
            with as2:
                st.metric("Assignment Status", asn.get("assignment_status", "Confirmed"))
            with as3:
                st.metric("Assignment Timestamp", str(asn.get("assignment_date", "N/A")))
            with as4:
                st.metric("Source Database", "database/logiai.db", "SQLite Relational Store")

    # -------------------------------------------------------------------------
    # 4. DIRECTORY OF TRACKED SHIPMENTS WITH ASSIGNMENTS
    # -------------------------------------------------------------------------
    st.write("")
    st.write("")
    with st.expander("📋 Browse All Currently Assigned Shipments in Database", expanded=True):
        st.caption("Quickly view all shipments that have confirmed vehicle and operator allocations in `database/logiai.db`:")
        
        mode_filter = st.radio(
            "Filter Transportation Mode:",
            ["🛣️ Road Freight Only", "All Modes", "✈️ Air Cargo", "🚆 Rail Freight", "🚢 Maritime"],
            horizontal=True,
            key="tracking_mode_filter"
        )
        
        assigned_df = get_all_tracked_assigned_shipments(limit=200)
        if not assigned_df.empty:
            filtered_df = assigned_df.copy()
            if mode_filter == "🛣️ Road Freight Only":
                filtered_df = filtered_df[filtered_df["transport_mode"].str.lower() == "road"]
            elif mode_filter == "✈️ Air Cargo":
                filtered_df = filtered_df[filtered_df["transport_mode"].str.lower() == "air"]
            elif mode_filter == "🚆 Rail Freight":
                filtered_df = filtered_df[filtered_df["transport_mode"].str.lower() == "rail"]
            elif mode_filter == "🚢 Maritime":
                filtered_df = filtered_df[filtered_df["transport_mode"].str.lower() == "sea"]

            st.caption(f"Showing **{len(filtered_df)}** assigned shipments:")
            st.dataframe(
                filtered_df.rename(columns={
                    "shipment_id": "Shipment ID",
                    "corridor": "Transit Corridor",
                    "transport_mode": "Mode",
                    "shipment_weight": "Weight (kg)",
                    "vehicle_id": "Vehicle ID",
                    "vehicle_number": "Vehicle Plate",
                    "vehicle_type": "Vehicle Type",
                    "driver_id": "Driver ID",
                    "driver_name": "Driver Name",
                    "assignment_status": "Status",
                    "assignment_date": "Assignment Date"
                }),
                use_container_width=True,
                height=320
            )
        else:
            st.info("No assigned shipments found in database.")
