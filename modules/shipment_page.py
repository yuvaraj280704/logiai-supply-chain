"""
LogiAI - Shipment Management & Directory Module
Pure Streamlit UI Implementation (Zero raw HTML to prevent code leakage)
Features purely shipment details, transit telematics, physical fleet directory, and shipment registration.
(Note: AI Risk Prediction and AI Alternate Solutions are located in the Risk Analysis Page).
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from utils.config import (
    THEME, TRANSPORTATION_MODES, WEATHER_CONDITIONS, LOGISTICS_HUBS,
    SAMPLE_DATA_PATH, PRODUCT_CATEGORIES, SHIPMENT_PRIORITIES, URGENCY_LEVELS
)
from utils.helper import (
    get_mode_icon, get_weather_icon
)
from modules.data_loader import validate_uploaded_csv

def render_shipment_page(df: pd.DataFrame):
    """
    Renders the Shipment Management Page containing ONLY shipment details,
    fleet manifests, physical transit telematics, and new shipment registration.
    Uses purely native Streamlit components (no raw HTML code).
    """
    st.title("📦 Supply Chain Shipment Management & Directory")
    st.caption("Active fleet manifests, transit telematics, logistics corridors, and shipment registry")
    st.write("")

    tab_dir, tab_inspect, tab_add, tab_fleet = st.tabs([
        "📋 Shipment Directory & Manifest",
        "🔍 Single Shipment Telematics Inspector",
        "➕ Add New Shipment",
        "📊 Fleet Logistics Distribution"
    ])

    # =========================================================================
    # --- TAB 1: SHIPMENT DIRECTORY & MANIFEST ---
    # =========================================================================
    with tab_dir:
        st.subheader("📋 Active Shipment Directory & Telematics Manifest")
        st.caption("Browse, search, and inspect physical shipment telemetry across global multi-modal logistics corridors.")

        # Search and filters
        f1, f2, f3, f4 = st.columns([1.5, 1, 1, 1])
        with f1:
            search_txt = st.text_input("🔍 Search Shipment ID, Origin, Destination", "", key="dir_search_box")
        with f2:
            mode_choice = st.selectbox("Transport Mode", ["All Modes"] + TRANSPORTATION_MODES, key="dir_mode_sel")
        with f3:
            weather_choice = st.selectbox("Weather Filter", ["All Weather"] + WEATHER_CONDITIONS, key="dir_weather_sel")
        with f4:
            status_choice = st.selectbox("Delivery Status", ["All Status", "Delayed", "On Schedule"], key="dir_status_sel")

        filtered = df.copy()
        if search_txt:
            q = search_txt.lower().strip()
            filtered = filtered[
                filtered["shipment_id"].str.lower().str.contains(q, na=False) |
                filtered["origin"].str.lower().str.contains(q, na=False) |
                filtered["destination"].str.lower().str.contains(q, na=False)
            ]
        if mode_choice != "All Modes":
            filtered = filtered[filtered["transportation_mode"] == mode_choice]

        if weather_choice != "All Weather":
            filtered = filtered[filtered["weather_condition"] == weather_choice]

        if "actual_delivery_days" in filtered.columns and "expected_delivery_days" in filtered.columns:
            filtered["is_delayed"] = filtered["actual_delivery_days"] > filtered["expected_delivery_days"]
            if status_choice == "Delayed":
                filtered = filtered[filtered["is_delayed"] == True]
            elif status_choice == "On Schedule":
                filtered = filtered[filtered["is_delayed"] == False]

        st.caption(f"**Found {len(filtered):,} active shipments matching criteria**")

        if filtered.empty:
            st.info("No shipments match the selected filters. Please adjust your search criteria.")
        else:
            page_size = 12
            total_p = max(1, int(np.ceil(len(filtered) / page_size)))
            
            p_c1, p_c2 = st.columns([3, 1])
            with p_c2:
                p_num = st.number_input("Page", min_value=1, max_value=total_p, value=1, step=1, key="dir_page_ctrl")
            with p_c1:
                st.caption(f"Showing page {p_num} of {total_p} ({len(filtered):,} total shipments)")

            start = (p_num - 1) * page_size
            page_df = filtered.iloc[start : start + page_size]

            # Display table with pure shipment details columns
            display_cols = [
                "shipment_id", "origin", "destination", "transportation_mode",
                "weather_condition", "weather_severity", "traffic_congestion", "port_congestion",
                "flight_delay_minutes", "geopolitical_risk", "historical_delay",
                "shipment_distance", "expected_delivery_days", "actual_delivery_days"
            ]
            valid_cols = [c for c in display_cols if c in page_df.columns]
            
            styled_df = page_df[valid_cols].copy()
            styled_df.rename(columns={
                "shipment_id": "Shipment ID",
                "origin": "Origin",
                "destination": "Destination",
                "transportation_mode": "Mode",
                "weather_condition": "Weather",
                "weather_severity": "Weather Sev (1-5)",
                "traffic_congestion": "Traffic (1-5)",
                "port_congestion": "Port (1-5)",
                "flight_delay_minutes": "Flight Delay (m)",
                "geopolitical_risk": "Geo Risk (1-5)",
                "historical_delay": "Hist Delay (d)",
                "shipment_distance": "Distance (km)",
                "expected_delivery_days": "Planned Days",
                "actual_delivery_days": "Actual Days"
            }, inplace=True)

            st.dataframe(styled_df, use_container_width=True, height=360, hide_index=True)

            # Detailed Shipment Telematics Card (Native Streamlit - Zero HTML)
            st.divider()
            st.subheader("📦 Detailed Physical Shipment Telematics Inspector")
            inspect_ids = page_df["shipment_id"].tolist()
            selected_inspect = st.selectbox("Select Shipment to Inspect Details:", inspect_ids, key="dir_inspect_select")
            
            row = page_df[page_df["shipment_id"] == selected_inspect].iloc[0]
            delay_days = max(0, int(row.get("actual_delivery_days", 0)) - int(row.get("expected_delivery_days", 0)))
            
            with st.container(border=True):
                col_h1, col_h2 = st.columns([3, 1])
                with col_h1:
                    st.markdown(f"### 📦 Shipment ID: **{row['shipment_id']}**")
                    st.write(f"**Mode:** {row['transportation_mode']} ({get_mode_icon(row['transportation_mode'])}) &nbsp;|&nbsp; **Corridor:** {row['origin']} ➔ **{row['destination']}**")
                with col_h2:
                    if delay_days > 0:
                        st.error(f"⚠️ Delayed by {delay_days} day(s)")
                    else:
                        st.success("🟢 On Schedule (Nominal)")

                st.divider()

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    with st.container(border=True):
                        st.metric("Haul Distance", f"{row['shipment_distance']:,} km")
                with m2:
                    with st.container(border=True):
                        st.metric("Planned Transit", f"{row['expected_delivery_days']} Days")
                with m3:
                    with st.container(border=True):
                        st.metric("Actual Transit", f"{row['actual_delivery_days']} Days", delta=f"+{delay_days}d" if delay_days > 0 else "On time", delta_color="inverse" if delay_days > 0 else "normal")
                with m4:
                    with st.container(border=True):
                        st.metric("Weather En Route", f"{row['weather_condition']}", f"Severity {row['weather_severity']}/5", delta_color="off")

                st.write("")

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    with st.container(border=True):
                        st.metric("Weather Severity", f"{row['weather_severity']} / 5")
                with c2:
                    with st.container(border=True):
                        st.metric("Traffic Congestion", f"{row['traffic_congestion']} / 5")
                with c3:
                    with st.container(border=True):
                        st.metric("Port Congestion", f"{row['port_congestion']} / 5")
                with c4:
                    with st.container(border=True):
                        st.metric("Flight Delay", f"{row['flight_delay_minutes']} mins")

    # =========================================================================
    # --- TAB 2: SINGLE SHIPMENT TELEMATICS INSPECTOR ---
    # =========================================================================
    with tab_inspect:
        st.subheader("🔍 Single Shipment Telematics & Parameters Inspector")
        st.caption("Enter or lookup physical shipment parameters to review haul geometry, expected schedules, and transit conditions.")

        with st.form("single_shipment_inspect_form"):
            r1_1, r1_2, r1_3, r1_4 = st.columns(4)
            with r1_1:
                lookup_id = st.text_input("Shipment Identifier", f"SHP-{np.random.randint(1000, 4999)}")
            with r1_2:
                in_orig = st.selectbox("Origin Hub", LOGISTICS_HUBS, index=0, key="insp_orig")
            with r1_3:
                in_dest = st.selectbox("Destination Hub", [h for h in LOGISTICS_HUBS if h != in_orig], index=1, key="insp_dest")
            with r1_4:
                in_mode = st.selectbox("Transportation Mode", TRANSPORTATION_MODES, index=0, key="insp_mode")

            r2_1, r2_2, r2_3, r2_4 = st.columns(4)
            with r2_1:
                in_weath = st.selectbox("Weather Condition", WEATHER_CONDITIONS, index=0, key="insp_weath")
            with r2_2:
                in_w_sev = st.slider("Weather Severity (1=Mild, 5=Severe)", 1, 5, 2, key="insp_w_sev")
            with r2_3:
                in_traf = st.slider("Highway Traffic Congestion (1-5)", 1, 5, 3, key="insp_traf")
            with r2_4:
                in_port = st.slider("Maritime Port Congestion (1-5)", 1, 5, 1, key="insp_port")

            r3_1, r3_2, r3_3, r3_4 = st.columns(4)
            with r3_1:
                in_flt = st.number_input("Recorded Flight Delay (Minutes)", min_value=0, max_value=480, value=0, step=15, key="insp_flt")
            with r3_2:
                in_geo = st.slider("Geopolitical / Border Risk (1-5)", 1, 5, 1, key="insp_geo")
            with r3_3:
                in_hist = st.slider("Carrier Historical Delay (Days)", 0, 10, 1, key="insp_hist")
            with r3_4:
                in_dist = st.number_input("Total Haul Distance (km)", min_value=50, max_value=20000, value=1250, step=50, key="insp_dist")

            r4_1, _ = st.columns([1, 3])
            with r4_1:
                in_exp = st.number_input("Planned Transit Time (Days)", min_value=1, max_value=60, value=4, step=1, key="insp_exp")

            inspect_submitted = st.form_submit_button("🔍 Load Shipment Telematics Profile", use_container_width=True, type="primary")

        if inspect_submitted:
            st.session_state["active_inspected_shipment"] = {
                "shipment_id": lookup_id,
                "origin": in_orig,
                "destination": in_dest,
                "transportation_mode": in_mode,
                "weather_condition": in_weath,
                "weather_severity": in_w_sev,
                "traffic_congestion": in_traf,
                "port_congestion": in_port,
                "flight_delay_minutes": in_flt,
                "geopolitical_risk": in_geo,
                "historical_delay": in_hist,
                "shipment_distance": in_dist,
                "expected_delivery_days": in_exp
            }

        if "active_inspected_shipment" in st.session_state:
            s_data = st.session_state["active_inspected_shipment"]
            now_dt = datetime.now()
            plan_arr = (now_dt + timedelta(days=s_data["expected_delivery_days"])).strftime("%B %d, %Y")

            st.divider()
            st.subheader(f"📋 Telematics Profile for {s_data['shipment_id']}")
            
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    with st.container(border=True):
                        st.metric("Corridor", f"{s_data['origin']} ➔ {s_data['destination']}", s_data['transportation_mode'])
                with c2:
                    with st.container(border=True):
                        st.metric("Haul Distance", f"{s_data['shipment_distance']:,} km", "Standard Corridor")
                with c3:
                    with st.container(border=True):
                        st.metric("Planned Transit", f"{s_data['expected_delivery_days']} Days", f"Arrival: {plan_arr}")
                with c4:
                    with st.container(border=True):
                        st.metric("Weather En Route", f"{s_data['weather_condition']}", f"Sev {s_data['weather_severity']}/5 • Traffic {s_data['traffic_congestion']}/5")

            st.caption("ℹ️ To analyze risk scores, SLA breach probabilities, and generate AI alternate routes/planes/ports, navigate to the **⚠️ Risk Analysis** page.")

    # =========================================================================
    # --- TAB 3: ADD NEW SHIPMENT ---
    # =========================================================================
    with tab_add:
        st.subheader("➕ Register New Shipment in Fleet Directory")
        st.caption("Add a new shipment into the physical logistics registry and database (`database/shipments.db`).")

        if "new_shipment_added_msg" in st.session_state and st.session_state["new_shipment_added_msg"]:
            st.success(st.session_state["new_shipment_added_msg"])
            st.session_state["new_shipment_added_msg"] = None

        with st.form("add_new_shipment_form"):
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                n_id = st.text_input("New Shipment ID", f"SHP-{np.random.randint(6000, 9999)}", key="add_id_box")
            with a2:
                n_orig = st.selectbox("Origin Hub", LOGISTICS_HUBS, index=0, key="add_orig_box")
            with a3:
                n_dest = st.selectbox("Destination Hub", [h for h in LOGISTICS_HUBS if h != n_orig], index=1, key="add_dest_box")
            with a4:
                n_mode = st.selectbox("Transportation Mode", TRANSPORTATION_MODES, index=0, key="add_mode_box")

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                n_cat = st.selectbox("Cargo Product Category", PRODUCT_CATEGORIES, index=0, key="add_cat_box")
            with b2:
                n_val = st.number_input("Declared Cargo Value (₹)", min_value=100.0, max_value=50000000.0, value=35000.0, step=1000.0, key="add_val_box")
            with b3:
                n_wt = st.number_input("Cargo Weight (kg)", min_value=1.0, max_value=500000.0, value=650.0, step=50.0, key="add_wt_box")
            with b4:
                n_urg = st.selectbox("Shipment Urgency Level", URGENCY_LEVELS, index=3, key="add_urg_box")

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                n_weath = st.selectbox("Weather Condition", WEATHER_CONDITIONS, index=0, key="add_weath_box")
            with c2:
                n_weath_sev = st.slider("Weather Severity (1=Mild, 5=Severe)", 1, 5, 2, key="add_wsev_box")
            with c3:
                n_traf = st.slider("Traffic Congestion (1=Low, 5=Severe)", 1, 5, 2, key="add_traf_box")
            with c4:
                n_port = st.slider("Port Congestion (1=Low, 5=Severe)", 1, 5, 1, key="add_port_box")

            d1, d2, d3, d4 = st.columns(4)
            with d1:
                n_flt = st.number_input("Flight Delay (Mins)", 0, 480, 0, key="add_flt_box")
            with d2:
                n_geo = st.slider("Geopolitical Risk Level", 1, 5, 1, key="add_geo_box")
            with d3:
                n_hist = st.slider("Carrier Historical Delay (Days)", 0, 10, 0, key="add_hist_box")
            with d4:
                n_dist = st.number_input("Distance (km)", 50, 20000, 1200, key="add_dist_box")

            e1, e2 = st.columns(2)
            with e1:
                n_exp = st.number_input("Expected Transit Days", 1, 60, 4, key="add_exp_box")
            with e2:
                n_pri = st.selectbox("Assigned Shipment Priority", SHIPMENT_PRIORITIES, index=2, key="add_pri_box")

            add_submit = st.form_submit_button("🚀 Save New Shipment to Database & Run AI Evaluation", use_container_width=True, type="primary")

        if add_submit:
            new_record = {
                "shipment_id": n_id,
                "origin": n_orig,
                "destination": n_dest,
                "source_location": n_orig,
                "destination_location": n_dest,
                "transportation_mode": n_mode,
                "transport_mode": n_mode,
                "product_category": n_cat,
                "product_value": n_val,
                "shipment_weight": n_wt,
                "urgency_level": n_urg,
                "shipment_priority": n_pri,
                "weather_condition": n_weath,
                "weather_severity": n_weath_sev,
                "traffic_congestion": n_traf,
                "port_congestion": n_port,
                "flight_delay_minutes": n_flt,
                "geopolitical_risk": n_geo,
                "historical_delay": n_hist,
                "shipment_distance": n_dist,
                "distance": n_dist,
                "expected_delivery_days": n_exp,
                "actual_delivery_days": n_exp,
                "delivery_deadline": (datetime.now() + timedelta(days=n_exp)).strftime("%Y-%m-%d"),
                "is_verified_outcome": 0,
                "delivery_status": "Pending Dispatch"
            }

            # 1. AI Real-Time Risk & SLA Evaluation
            pred_score = 4
            pred_risk_cat = "Medium Risk"
            pred_sla_breach = 0
            pred_sla_status = "On-Time"
            pred_action = "Standard Corridor"

            try:
                from modules.risk_prediction import predict_shipment_risk
                r_pred = predict_shipment_risk(new_record)
                pred_score = int(r_pred.get("risk_score", 4))
                pred_risk_cat = str(r_pred.get("risk_category", "Medium Risk"))
            except Exception:
                pass

            try:
                from modules.sla_prediction import predict_sla_breach
                sla_res = predict_sla_breach(new_record)
                pred_sla_breach = 1 if sla_res.get("is_breach") else 0
                pred_sla_status = "⚠️ Breached" if pred_sla_breach else "✓ On-Time"
            except Exception:
                pass

            try:
                from modules.recommendation_engine import generate_risk_solution
                sol_res = generate_risk_solution(new_record, risk_score=pred_score, sla_breach=bool(pred_sla_breach))
                pred_action = sol_res.get("recommended_action_type", "Standard Corridor Monitoring")
            except Exception:
                pass

            new_record["risk_score"] = pred_score
            new_record["risk_category"] = pred_risk_cat
            new_record["sla_breach"] = pred_sla_breach
            new_record["sla_status"] = pred_sla_status
            new_record["recommended_action_type"] = pred_action

            # 2. Persist to Primary SQLite Database (database/logiai.db)
            try:
                from database.db_operations import insert_or_update_shipment, record_ai_prediction
                insert_or_update_shipment(new_record)
                record_ai_prediction({
                    "shipment_id": n_id,
                    "risk_score": pred_score,
                    "risk_category": pred_risk_cat,
                    "sla_prediction": pred_sla_status,
                    "ai_recommendation": pred_action
                })
            except Exception as pe:
                st.warning(f"Primary SQLite note: {pe}")

            # 3. Synchronize with Legacy companion database and CSV
            try:
                from modules.db_manager import insert_new_shipment_to_db
                insert_new_shipment_to_db(new_record)
            except Exception:
                pass

            new_df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
            new_df.to_csv(SAMPLE_DATA_PATH, index=False)

            st.session_state["new_shipment_added_msg"] = (
                f"✓ Shipment {n_id} ({n_orig} ➔ {n_dest}) successfully saved in `database/logiai.db`! "
                f"Predicted Risk Score: **{pred_score}/10** ({pred_risk_cat}) | SLA: **{pred_sla_status}** | Priority: **{n_pri}**."
            )
            st.rerun()

    # =========================================================================
    # --- TAB 4: FLEET LOGISTICS DISTRIBUTION ---
    # =========================================================================
    with tab_fleet:
        st.subheader("📊 Fleet Transit & Logistics Distribution")
        st.caption("Macro overview of transportation modes, distances, and corridor density across active operations.")

        fc1, fc2 = st.columns(2)
        with fc1:
            mode_counts = df["transportation_mode"].value_counts().reset_index()
            mode_counts.columns = ["Mode", "Count"]
            fig_mode = px.pie(
                mode_counts,
                names="Mode",
                values="Count",
                title="<b>Shipment Volume by Transportation Mode</b>",
                color="Mode",
                color_discrete_map={
                    "Road": "#2563EB",
                    "Air": "#0284C7",
                    "Sea": "#0D9488",
                    "Rail": "#7C3AED"
                },
                hole=0.4
            )
            fig_mode.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
            st.plotly_chart(fig_mode, use_container_width=True)

        with fc2:
            fig_dist = px.histogram(
                df,
                x="shipment_distance",
                color="transportation_mode",
                nbins=30,
                title="<b>Haul Distance Distribution (km) by Mode</b>",
                color_discrete_map={
                    "Road": "#2563EB",
                    "Air": "#0284C7",
                    "Sea": "#0D9488",
                    "Rail": "#7C3AED"
                }
            )
            fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
            st.plotly_chart(fig_dist, use_container_width=True)
