"""
LogiAI - Risk Analysis & AI Prescriptive Alternate Solutions Module
Comprehensive risk evaluation, machine learning scoring, SLA breach prediction,
and AI-trained alternative solutions (Alternative Routes, Alternative Planes, Alternative Ports, Modal Shifts).
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from utils.config import (
    THEME, TRANSPORTATION_MODES, WEATHER_CONDITIONS, LOGISTICS_HUBS,
    AI_SOLUTIONS_DB_PATH 
)
from utils.helper import (
    get_risk_category, get_risk_badge, get_sla_badge, get_mode_icon,
    get_weather_icon
)
from modules.risk_prediction import predict_shipment_risk, load_risk_models
from modules.sla_prediction import predict_sla_breach, load_sla_model
from modules.preprocessing import get_feature_data
from modules.recommendation_engine import generate_risk_solution
from modules.data_loader import save_prediction_to_history, validate_uploaded_csv

def batch_predict_shipments_with_solutions(df_in: pd.DataFrame, df_trained: pd.DataFrame = None):
    """
    Executes batch machine learning prediction across an entire dataset
    and generates empirical solutions for high risk and SLA-breached shipments.
    """
    classifier, regressor = load_risk_models()
    sla_model = load_sla_model()

    X_feat = get_feature_data(df_in)

    raw_scores = regressor.predict(X_feat)
    clipped_scores = np.clip(raw_scores, 1.0, 10.0)
    rounded_scores = np.round(clipped_scores).astype(int)

    risk_cats = classifier.predict(X_feat)

    sla_preds = sla_model.predict(X_feat)
    sla_probs = sla_model.predict_proba(X_feat)
    
    classes = list(sla_model.classes_)
    idx_breach = classes.index(1) if 1 in classes else 1
    breach_probs = sla_probs[:, idx_breach]

    df_result = df_in.copy()
    df_result["predicted_risk_score"] = rounded_scores
    df_result["predicted_risk_level"] = risk_cats
    df_result["predicted_sla_breach"] = ["SLA Breach" if p == 1 else "On Track" for p in sla_preds]
    df_result["sla_breach_probability"] = [round(prob * 100, 1) for prob in breach_probs]

    solutions_list = []
    root_causes_list = []
    recovery_list = []
    action_types_list = []
    alt_routes_list = []
    alt_planes_list = []
    alt_ports_list = []

    for idx, row in df_result.iterrows():
        r_score = int(row["predicted_risk_score"])
        is_breach = row["predicted_sla_breach"] == "SLA Breach"
        b_prob = float(row["sla_breach_probability"])

        sol_pkg = generate_risk_solution(row.to_dict(), r_score, is_breach, b_prob, df_trained)
        
        primary_sol = sol_pkg["solutions"][0]["solution_title"] if sol_pkg["solutions"] else "Standard Monitoring"
        action_summary = " • ".join(sol_pkg["solutions"][0]["action_steps"][:2]) if sol_pkg["solutions"] else "Nominal transit"
        recovery_time = sol_pkg["solutions"][0].get("recovery_estimate", "Standard operational buffer")
        causes_str = ", ".join(sol_pkg["root_causes"]) if sol_pkg["root_causes"] else "Nominal operating envelope"

        solutions_list.append(f"[{sol_pkg['solutions'][0]['tier']}] {primary_sol}: {action_summary}")
        root_causes_list.append(causes_str)
        recovery_list.append(recovery_time)
        action_types_list.append(sol_pkg["predicted_action"])
        alt_routes_list.append(sol_pkg.get("alternative_route", "N/A"))
        alt_planes_list.append(sol_pkg.get("alternative_plane", "N/A"))
        alt_ports_list.append(sol_pkg.get("alternative_port", "N/A"))

    df_result["ai_predicted_action"] = action_types_list
    df_result["recommended_alt_route"] = alt_routes_list
    df_result["recommended_alt_plane"] = alt_planes_list
    df_result["recommended_alt_port"] = alt_ports_list
    df_result["ai_root_cause_diagnosis"] = root_causes_list
    df_result["ai_prescriptive_solution"] = solutions_list
    df_result["estimated_solution_recovery"] = recovery_list

    return df_result

def render_risk_analysis_page(df: pd.DataFrame):
    """
    Renders the comprehensive Risk Analysis and AI Prescriptive Alternate Solutions Hub.
    Uses purely native Streamlit components (no raw HTML).
    """
    st.title("⚠️ Supply Chain Risk Analysis & AI Alternate Solutions Engine")
    st.caption("Predict delivery risks, diagnose root causes, and prescribe alternative routes, planes, and ports")
    st.write("")

    tab_pred, tab_queue, tab_batch, tab_db = st.tabs([
        "🔮 Single Shipment Risk & AI Solution",
        "🚨 High-Risk Exceptions & Operational Remedies",
        "⚡ Batch CSV Risk & Solution Engine",
        "🗄️ SQLite AI Solutions Store"
    ])

    # =========================================================================
    # --- TAB 1: SINGLE SHIPMENT RISK & AI SOLUTION ---
    # =========================================================================
    with tab_pred:
        st.markdown("### 🔮 Interactive AI Risk Predictor & Prescriptive Solutions Engine")
        st.markdown("Calculate machine learning risk scores and **prescribe concrete alternative routes, planes, and ports** to prevent delays.")

        # Quick pre-fill from existing shipments
        existing_ids = ["-- Custom Parameters Form --"] + df["shipment_id"].head(50).tolist()
        sel_existing = st.selectbox("⚡ Quick Pre-Fill from Active Shipments Database:", existing_ids, key="risk_prefill_sel")

        defaults = {
            "shipment_id": f"SHP-{np.random.randint(5000, 9999)}",
            "origin": "Mumbai",
            "destination": "Frankfurt",
            "transportation_mode": "Air",
            "weather_condition": "Rain",
            "weather_severity": 3,
            "traffic_congestion": 2,
            "port_congestion": 1,
            "flight_delay_minutes": 75,
            "geopolitical_risk": 1,
            "historical_delay": 2,
            "shipment_distance": 6570,
            "expected_delivery_days": 2
        }

        if sel_existing != "-- Custom Parameters Form --":
            match = df[df["shipment_id"] == sel_existing].iloc[0]
            defaults = {
                "shipment_id": str(match["shipment_id"]),
                "origin": str(match["origin"]),
                "destination": str(match["destination"]),
                "transportation_mode": str(match["transportation_mode"]),
                "weather_condition": str(match["weather_condition"]),
                "weather_severity": int(match["weather_severity"]),
                "traffic_congestion": int(match["traffic_congestion"]),
                "port_congestion": int(match["port_congestion"]),
                "flight_delay_minutes": int(match["flight_delay_minutes"]),
                "geopolitical_risk": int(match["geopolitical_risk"]),
                "historical_delay": int(match["historical_delay"]),
                "shipment_distance": float(match["shipment_distance"]),
                "expected_delivery_days": int(match["expected_delivery_days"])
            }

        with st.form("single_risk_solution_form"):
            r1_1, r1_2, r1_3, r1_4 = st.columns(4)
            with r1_1:
                shp_id_in = st.text_input("Shipment ID", defaults["shipment_id"])
            with r1_2:
                orig_idx = LOGISTICS_HUBS.index(defaults["origin"]) if defaults["origin"] in LOGISTICS_HUBS else 0
                origin_in = st.selectbox("Origin Hub", LOGISTICS_HUBS, index=orig_idx)
            with r1_3:
                dest_candidates = [h for h in LOGISTICS_HUBS if h != origin_in]
                dest_idx = dest_candidates.index(defaults["destination"]) if defaults["destination"] in dest_candidates else 0
                dest_in = st.selectbox("Destination Hub", dest_candidates, index=dest_idx)
            with r1_4:
                mode_idx = TRANSPORTATION_MODES.index(defaults["transportation_mode"]) if defaults["transportation_mode"] in TRANSPORTATION_MODES else 0
                mode_in = st.selectbox("Transportation Mode", TRANSPORTATION_MODES, index=mode_idx)

            r2_1, r2_2, r2_3, r2_4 = st.columns(4)
            with r2_1:
                weath_idx = WEATHER_CONDITIONS.index(defaults["weather_condition"]) if defaults["weather_condition"] in WEATHER_CONDITIONS else 0
                weather_in = st.selectbox("Weather Condition", WEATHER_CONDITIONS, index=weath_idx)
            with r2_2:
                weather_sev_in = st.slider("Weather Severity (1=Mild, 5=Severe)", 1, 5, defaults["weather_severity"])
            with r2_3:
                traffic_in = st.slider("Traffic Congestion (1=Low, 5=Severe)", 1, 5, defaults["traffic_congestion"])
            with r2_4:
                port_in = st.slider("Port Congestion (1=Low, 5=Severe)", 1, 5, defaults["port_congestion"])

            r3_1, r3_2, r3_3, r3_4 = st.columns(4)
            with r3_1:
                flight_delay_in = st.number_input("Flight Delay Recorded (Minutes)", min_value=0, max_value=480, value=defaults["flight_delay_minutes"], step=15)
            with r3_2:
                geopol_in = st.slider("Geopolitical Risk Level (1=Low, 5=High)", 1, 5, defaults["geopolitical_risk"])
            with r3_3:
                hist_delay_in = st.slider("Carrier Historical Delay (Days)", 0, 10, defaults["historical_delay"])
            with r3_4:
                dist_in = st.number_input("Shipment Distance (km)", min_value=50, max_value=20000, value=int(defaults["shipment_distance"]), step=50)

            r4_1, _ = st.columns([1, 3])
            with r4_1:
                exp_days_in = st.number_input("Expected Delivery (Days)", min_value=1, max_value=60, value=defaults["expected_delivery_days"], step=1)

            predict_submitted = st.form_submit_button("🚀 Run AI Risk Analysis & Prescribe Alternative Solutions", use_container_width=True, type="primary")

        if predict_submitted:
            input_dict = {
                "shipment_id": shp_id_in,
                "origin": origin_in,
                "destination": dest_in,
                "transportation_mode": mode_in,
                "weather_condition": weather_in,
                "weather_severity": weather_sev_in,
                "traffic_congestion": traffic_in,
                "port_congestion": port_in,
                "flight_delay_minutes": flight_delay_in,
                "geopolitical_risk": geopol_in,
                "historical_delay": hist_delay_in,
                "shipment_distance": dist_in,
                "expected_delivery_days": exp_days_in
            }

            with st.spinner("Analyzing risk factors & predicting alternative logistics assets..."):
                risk_res = predict_shipment_risk(input_dict)
                sla_res = predict_sla_breach(input_dict)
                
                # Generate prescriptive solutions using the trained AI Solution model
                sol_pkg = generate_risk_solution(
                    input_dict,
                    risk_score=risk_res["risk_score"],
                    sla_breach=sla_res["sla_breach"],
                    breach_prob=sla_res["breach_probability"],
                    df_trained=df
                )

                now_dt = datetime.now()
                p_date = (now_dt + timedelta(days=exp_days_in)).strftime("%b %d, %Y")
                est_days = exp_days_in + sla_res["estimated_delay_days"]
                pred_date = (now_dt + timedelta(days=est_days)).strftime("%b %d, %Y")

                st.session_state["risk_analysis_result"] = {
                    "shipment_id": shp_id_in,
                    "input_dict": input_dict,
                    "risk_res": risk_res,
                    "sla_res": sla_res,
                    "sol_pkg": sol_pkg,
                    "planned_date": p_date,
                    "predicted_date": pred_date
                }

                # Log to SQLite risk_analysis.db prediction_logs table
                history_record = {
                    "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "shipment_id": shp_id_in,
                    "origin": origin_in,
                    "destination": dest_in,
                    "transportation_mode": mode_in,
                    "predicted_risk_score": risk_res["risk_score"],
                    "predicted_risk_level": risk_res["risk_category"],
                    "predicted_sla_breach": "Yes" if sla_res["sla_breach"] else "No",
                    "sla_breach_probability": f"{sla_res['breach_probability']}%",
                    "predicted_solution_action": sol_pkg["predicted_action"],
                    "alternative_asset_recommended": sol_pkg["solutions"][0]["alternative_asset_name"] if sol_pkg["solutions"] else "Standard corridor"
                }
                save_prediction_to_history(history_record)

        # Display Prediction & Solution Results
        if "risk_analysis_result" in st.session_state:
            pred_state = st.session_state["risk_analysis_result"]
            risk_res = pred_state["risk_res"]
            sla_res = pred_state["sla_res"]
            sol_pkg = pred_state["sol_pkg"]
            score = risk_res["risk_score"]
            cat = risk_res["risk_category"]

            if score <= 3:
                color_hex = THEME["low_risk"]
            elif score <= 7:
                color_hex = THEME["medium_risk"]
            elif score == 8:
                color_hex = THEME["high_risk"]
            else:
                color_hex = THEME["critical_risk"]

            st.divider()
            st.subheader(f"🎯 Risk Analysis & Prediction Results for {pred_state['shipment_id']}")

            out_c1, out_c2, out_c3, out_c4 = st.columns(4)
            with out_c1:
                with st.container(border=True):
                    st.metric("1. Risk Score", f"{score} / 10", f"Exact: {risk_res['raw_risk_score']}")
            with out_c2:
                with st.container(border=True):
                    st.metric("2. Risk Level", cat.upper(), "Random Forest")
            with out_c3:
                with st.container(border=True):
                    st.metric(
                        "3. SLA Status",
                        "BREACH PREDICTED" if sla_res["sla_breach"] else "ON TRACK",
                        f"{sla_res['breach_probability']}% prob",
                        delta_color="inverse" if sla_res["sla_breach"] else "normal"
                    )
            with out_c4:
                with st.container(border=True):
                    st.metric("4. Delivery Schedule", f"Est: {pred_state['predicted_date']}", f"Plan: {pred_state['planned_date']}")

            # Concrete Alternative Assets Grid (Pure Native Streamlit Container)
            st.write("")
            with st.container(border=True):
                top_s1, top_s2 = st.columns([3, 1])
                with top_s1:
                    st.markdown("#### 🎯 AI-Trained Alternate Logistics Assets & Operational Solutions")
                    st.caption(f"Predicted by Random Forest Solution Recommender • Model Confidence: **{sol_pkg['ml_confidence']}%**")
                with top_s2:
                    st.info(f"**Action:** {sol_pkg['predicted_action']}")

                st.divider()

                alt_c1, alt_c2, alt_c3 = st.columns(3)
                with alt_c1:
                    with st.container(border=True):
                        st.markdown("🛣️ **Alternative Route**")
                        st.write(sol_pkg['alternative_route'])
                with alt_c2:
                    with st.container(border=True):
                        st.markdown("✈️ **Alternative Plane / Flight**")
                        st.write(sol_pkg['alternative_plane'])
                with alt_c3:
                    with st.container(border=True):
                        st.markdown("🚢 **Alternative Port**")
                        st.write(sol_pkg['alternative_port'])

            # Solution Sub-Tabs
            sol_t1, sol_t2, sol_t3 = st.tabs([
                "💡 Prescriptive Operational Solutions",
                "📊 Trained Data Benchmark & Proof Cohort",
                "✉️ Customer Exception Notice Template"
            ])

            with sol_t1:
                st.markdown("##### 🚀 Recommended Mitigation Actions (Ranked by Operational Urgency)")
                for idx, sol in enumerate(sol_pkg["solutions"], 1):
                    with st.container(border=True):
                        st.markdown(f"**{sol['icon']} Solution {idx}: {sol['solution_title']}** &nbsp; `[{sol['tier']}]`")
                        for act in sol['action_steps']:
                            st.markdown(f"- {act}")
                        st.caption(f"✓ **Benefit & Recovery:** {sol['recovery_estimate']}")

                st.success(
                    f"📈 **Projected Outcome After Solution Deployment:** "
                    f"Risk score decreases from {score}/10 down to {sol_pkg['projected_risk_score']}/10 (Low Risk). "
                    f"SLA breach likelihood reduced to {sol_pkg['projected_breach_prob']}%."
                )

            with sol_t2:
                st.markdown("##### 🔍 Empirical Evidence from Trained Historical SQLite Dataset")
                c_stats = sol_pkg["historical_cohort"]
                
                h_c1, h_c2, h_c3 = st.columns(3)
                h_c1.metric("Similar Historical Cohort", f"{c_stats['cohort_size']} cases", delta="Trained database sample")
                h_c2.metric("Historical Breach Rate", f"{c_stats['historical_breach_rate']}%", delta="Without early intervention", delta_color="inverse")
                h_c3.metric("Avg Historical Extra Delay", f"{c_stats['avg_historical_delay']} days", delta="Observed in past shipments", delta_color="inverse")

                st.info(
                    f"**Model Intelligence Note:** {c_stats.get('weather_impact_str', 'Normal weather variance')}. "
                    f"The Random Forest models mapped these historical disruption patterns to prescribe the optimal alternative assets above."
                )

            with sol_t3:
                st.markdown("##### ✉️ Auto-Generated Customer Delivery Communication Notice")
                st.markdown("Copy and dispatch this proactive delay notice to your customer success team:")
                st.text_area("Customer SLA Notice", value=sol_pkg["customer_template"], height=200, key="cust_notice_box_ra")

    # =========================================================================
    # --- TAB 2: HIGH-RISK EXCEPTIONS & OPERATIONAL REMEDIES ---
    # =========================================================================
    with tab_queue:
        st.markdown("### 🚨 Active Incident Escalation Queue & High-Risk Remedies")
        st.markdown("Real-time list of shipments requiring immediate operational intervention, paired with AI-trained alternate asset diversions.")

        critical_df = df[df["risk_score"] >= 9]
        high_df = df[df["risk_score"] == 8]
        med_df = df[(df["risk_score"] >= 4) & (df["risk_score"] < 8)]
        sla_breaches_df = df[df["sla_breach"] == 1]

        # Top summary cards (Pure Native Streamlit Metrics)
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            with st.container(border=True):
                st.metric("CRITICAL ALERTS", len(critical_df), "Score 9-10 • Immediate Divert", delta_color="inverse")
        with b2:
            with st.container(border=True):
                st.metric("HIGH RISK", len(high_df), "Score 8 • Priority Expedite", delta_color="inverse")
        with b3:
            with st.container(border=True):
                st.metric("MEDIUM ADVISORY", len(med_df), "Score 4-7 • Monitoring", delta_color="off")
        with b4:
            with st.container(border=True):
                st.metric("SLA VIOLATIONS", len(sla_breaches_df), "Delivery Slips Predicted", delta_color="inverse")

        st.write("")

        alert_tab = st.radio(
            "Filter High-Risk Queue:",
            ["🚨 Critical Risk (9-10)", "⚠️ High Risk (8)", "⏱️ Predicted SLA Breaches", "All Active Disruptions"],
            horizontal=True,
            key="queue_filter_radio"
        )

        if alert_tab == "🚨 Critical Risk (9-10)":
            target_df = critical_df
        elif alert_tab == "⚠️ High Risk (8)":
            target_df = high_df
        elif alert_tab == "⏱️ Predicted SLA Breaches":
            target_df = sla_breaches_df
        else:
            target_df = df[df["risk_score"] >= 4].sort_values("risk_score", ascending=False)

        st.caption(f"Displaying **{len(target_df)}** high-risk shipments")

        page_limit = 8
        total_pages = max(1, (len(target_df) + page_limit - 1) // page_limit)
        curr_page = st.number_input("Queue Page", 1, total_pages, 1, key="queue_page_ctrl")

        start_i = (curr_page - 1) * page_limit
        slice_alerts = target_df.iloc[start_i : start_i + page_limit]

        for _, row in slice_alerts.iterrows():
            score = int(row["risk_score"])
            cat = get_risk_category(score)
            delay = max(0, int(row["actual_delivery_days"]) - int(row["expected_delivery_days"]))
            delay_txt = f"{delay} day(s) predicted delay" if delay > 0 else "Minor transit variance"

            # Fetch AI alternate solution
            sol_pkg = generate_risk_solution(row.to_dict(), risk_score=score, sla_breach=row["sla_breach"] == 1, df_trained=df)
            sol = sol_pkg["solutions"][0] if sol_pkg["solutions"] else None
            sol_title = sol["solution_title"] if sol else "Standard telematics monitoring"
            sol_action = sol["action_steps"][0] if sol and sol["action_steps"] else "Maintain route adherence"
            sol_recovery = sol.get("recovery_estimate", "On-schedule baseline")

            with st.container(border=True):
                qc1, qc2 = st.columns([3, 1])
                with qc1:
                    st.markdown(f"### 📦 **{row['shipment_id']}** &nbsp;•&nbsp; `{score}/10 {cat.upper()}`")
                    st.write(f"📍 **{row['origin']}** ➔ **{row['destination']}** ({get_mode_icon(row['transportation_mode'])})")
                with qc2:
                    if row["sla_breach"] == 1:
                        st.error("⚠️ SLA BREACH")
                    else:
                        st.success("🟢 ON TRACK")

                st.caption(
                    f"**Delay Forecast:** {delay_txt} &nbsp;|&nbsp; "
                    f"**Weather:** {row['weather_condition']} (Sev {row['weather_severity']}/5) &nbsp;|&nbsp; "
                    f"**Traffic:** Lvl {row['traffic_congestion']}/5 &nbsp;|&nbsp; "
                    f"**Port:** Lvl {row['port_congestion']}/5 &nbsp;|&nbsp; "
                    f"**Flight Delay:** {row['flight_delay_minutes']} mins"
                )

                st.divider()

                with st.container(border=True):
                    sc1, sc2 = st.columns([3, 1])
                    with sc1:
                        st.markdown(f"**🛠️ Prescribed Strategy:** {sol_title}")
                    with sc2:
                        st.caption(f"✓ {sol_recovery}")

                    ac1, ac2 = st.columns(2)
                    with ac1:
                        st.write(f"🛣️ **Alt Route:** {sol_pkg['alternative_route']}")
                        st.write(f"✈️ **Alt Plane:** {sol_pkg['alternative_plane']}")
                    with ac2:
                        st.write(f"🚢 **Alt Port:** {sol_pkg['alternative_port']}")
                        st.write(f"⚡ **Immediate Action:** {sol_action}")

    # =========================================================================
    # --- TAB 3: BATCH CSV RISK & SOLUTION ENGINE ---
    # =========================================================================
    with tab_batch:
        st.markdown("### ⚡ Batch CSV AI Risk Scoring & Alternate Solutions Engine")
        st.markdown("""
        Upload a shipment CSV dataset or analyze the active database. 
        Our multi-model Machine Learning engine will compute risk scores, identify SLA breaches, 
        and **synthesize concrete alternative routes, planes, and ports for every record**.
        """)

        batch_source = st.radio(
            "Select Data Source for Batch Risk & Solution Processing:",
            ["Active Unified Database (1,200 records)", "Upload Custom CSV File"],
            horizontal=True,
            key="batch_data_src_radio"
        )

        batch_df_to_run = None
        if batch_source == "Active Unified Database (1,200 records)":
            batch_df_to_run = df.copy()
            st.info(f"Loaded **{len(batch_df_to_run):,}** records from active database store.")
        else:
            up_file = st.file_uploader("Upload CSV file for Batch AI Scoring & Solution Generation", type=["csv"], key="batch_risk_uploader")
            if up_file is not None:
                try:
                    up_df = pd.read_csv(up_file)
                    is_v, msgs = validate_uploaded_csv(up_df)
                    if is_v:
                        st.success(f"✓ Validated CSV file with {len(up_df):,} records!")
                        batch_df_to_run = up_df
                    else:
                        st.error("Validation failed:")
                        for m in msgs:
                            st.write(f"- {m}")
                except Exception as e:
                    st.error(f"Error parsing CSV: {e}")

        if batch_df_to_run is not None:
            if st.button("🚀 Execute Batch Machine Learning Prediction & Solution Synthesis", use_container_width=True, type="primary"):
                with st.spinner("Processing batch with Classifier, Regressor, SLA Model & Solution Recommender..."):
                    res_df = batch_predict_shipments_with_solutions(batch_df_to_run, df_trained=df)
                    st.session_state["batch_risk_solutions_result"] = res_df
                st.success(f"✓ Batch AI processing complete for {len(res_df):,} shipments!")

        if "batch_risk_solutions_result" in st.session_state:
            res_df = st.session_state["batch_risk_solutions_result"]
            st.markdown("---")
            st.markdown(f"#### 📊 Batch Processing Results ({len(res_df):,} Shipments)")

            bm1, bm2, bm3, bm4 = st.columns(4)
            c_breach = len(res_df[res_df["predicted_sla_breach"] == "SLA Breach"])
            c_high = len(res_df[res_df["predicted_risk_score"] >= 8])
            bm1.metric("Total Analyzed", f"{len(res_df):,}")
            bm2.metric("Predicted SLA Breaches", f"{c_breach:,}", f"{round(c_breach/len(res_df)*100, 1)}%", delta_color="inverse")
            bm3.metric("High & Critical Risks", f"{c_high:,}", delta_color="inverse")
            bm4.metric("Avg Predicted Score", f"{res_df['predicted_risk_score'].mean():.1f} / 10")

            view_cols = [
                "shipment_id", "origin", "destination", "transportation_mode",
                "predicted_risk_score", "predicted_risk_level", "predicted_sla_breach",
                "ai_predicted_action", "recommended_alt_route", "recommended_alt_plane", "recommended_alt_port"
            ]
            valid_view_cols = [c for c in view_cols if c in res_df.columns]
            st.dataframe(res_df[valid_view_cols].head(50), use_container_width=True, height=350)

            # Download CSV Button
            csv_bytes = res_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Complete AI Risk & Alternate Solutions Report (CSV)",
                data=csv_bytes,
                file_name=f"logiai_batch_solutions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )

    # =========================================================================
    # --- TAB 4: SQLITE AI SOLUTIONS STORE ---
    # =========================================================================
    with tab_db:
        st.markdown("### 🗄️ Relational SQLite AI Solutions Repository (`database/ai_solutions.db`)")
        st.markdown("""
        All AI-prescribed alternative routes, planes, ports, and recovery estimates are persisted in 
        **`database/ai_solutions.db`** under the **`alternate_solutions`** table.
        """)

        try:
            import sqlite3
            conn = sqlite3.connect(str(AI_SOLUTIONS_DB_PATH))
            sol_db_df = pd.read_sql_query("SELECT * FROM alternate_solutions LIMIT 50;", conn)
            total_sol_count = conn.cursor().execute("SELECT COUNT(*) FROM alternate_solutions").fetchone()[0]
            conn.close()

            s1, s2 = st.columns([1, 3])
            s1.metric("Stored Solutions", f"{total_sol_count:,} records")
            s2.caption(f"Database Path: `{AI_SOLUTIONS_DB_PATH}` | Primary Key: `shipment_id`")

            st.dataframe(sol_db_df, use_container_width=True, height=360)
        except Exception as dbe:
            st.warning(f"Error querying ai_solutions.db: {dbe}")

# For backward compatibility
render_alerts_page = render_risk_analysis_page
