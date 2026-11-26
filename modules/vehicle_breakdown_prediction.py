"""
LogiAI - Vehicle Breakdown AI Risk Prediction Module
Primary SQLite Store: database/logiai.db (Table: vehicle_breakdown_predictions)
Trained Model: models/vehicle_breakdown_model.pkl
Features:
- Telematics inspection: Engine temperature, battery health, tire wear, distance since service
- Supervised Random Forest breakdown probability estimation (0-100%)
- Preventive maintenance prescriptions
- Permanent storage of predictions and verified breakdown ground truth in SQLite
"""
import streamlit as st
import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go

from utils.config import VEHICLE_BREAKDOWN_MODEL_PATH, THEME
from database.db_operations import (
    get_all_vehicles, insert_breakdown_prediction, get_breakdown_predictions
)
from database.train_models_from_database import train_vehicle_breakdown_model

_BREAKDOWN_MODEL = None

def load_breakdown_model():
    """Loads the trained Vehicle Breakdown Random Forest model with automatic bootstrap."""
    global _BREAKDOWN_MODEL
    if _BREAKDOWN_MODEL is None:
        if os.path.exists(VEHICLE_BREAKDOWN_MODEL_PATH):
            try:
                _BREAKDOWN_MODEL = joblib.load(VEHICLE_BREAKDOWN_MODEL_PATH)
            except Exception:
                _BREAKDOWN_MODEL = None
        if _BREAKDOWN_MODEL is None:
            train_vehicle_breakdown_model(force_sample_fallback=True)
            _BREAKDOWN_MODEL = joblib.load(VEHICLE_BREAKDOWN_MODEL_PATH)
    return _BREAKDOWN_MODEL

def predict_breakdown_risk(telemetry: dict) -> dict:
    """Predicts breakdown probability and prescribes mechanical actions."""
    model = load_breakdown_model()
    
    df_in = pd.DataFrame([{
        "vehicle_age": int(telemetry.get("vehicle_age", 3)),
        "mileage": float(telemetry.get("mileage", 50000.0)),
        "distance_since_service": float(telemetry.get("distance_since_service", 4500.0)),
        "engine_temperature": float(telemetry.get("engine_temperature", 88.0)),
        "engine_condition": str(telemetry.get("engine_condition", "Normal")),
        "tire_condition": str(telemetry.get("tire_condition", "Good")),
        "battery_health": float(telemetry.get("battery_health", 90.0)),
        "maintenance_count": int(telemetry.get("maintenance_count", 3))
    }])
    
    probs = model.predict_proba(df_in)[0]
    classes = list(model.classes_)
    idx_1 = classes.index(1) if 1 in classes else 1
    prob = round(float(probs[idx_1]) * 100.0, 1)
    
    # Risk categorization
    if prob >= 70.0:
        risk_level = "Critical Risk"
        badge_color = "#EF4444"
        action = "🚨 IMMEDIATE WORKSHOP GROUNDING: High risk of engine or transmission failure on transit corridor."
    elif prob >= 40.0:
        risk_level = "High Risk"
        badge_color = "#F97316"
        action = "⚠️ PREVENTATIVE SERVICE REQUIRED: Inspect coolant loop, brake pads, and battery voltage before dispatch."
    elif prob >= 20.0:
        risk_level = "Moderate Risk"
        badge_color = "#F59E0B"
        action = "ℹ️ ADVISORY MONITORING: Operational for medium haul; schedule routine service within 14 days."
    else:
        risk_level = "Low Risk"
        badge_color = "#10B981"
        action = "✓ NOMINAL TELEMATICS: Vehicle in optimal operational health; certified for long-haul dispatch."
        
    return {
        "breakdown_probability": prob,
        "breakdown_risk": risk_level,
        "badge_color": badge_color,
        "recommendation": action
    }

def render_vehicle_breakdown_page():
    """Renders the AI Vehicle Breakdown Risk Diagnostics UI."""
    st.title("⚙️ AI Vehicle Breakdown Risk & Mechanical Diagnostics")
    st.caption("Supervised Random Forest telemetry model predicting commercial fleet breakdown probabilities in SQLite")
    st.write("")

    vehicles_df = get_all_vehicles()
    v_ids = list(vehicles_df["vehicle_id"].unique()) if not vehicles_df.empty else ["VEH-101"]

    tab_eval, tab_history = st.tabs([
        "🔍 Single-Vehicle Telemetry Diagnostics",
        "📑 Breakdown Prediction Audit Trail"
    ])

    with tab_eval:
        st.subheader("🔍 Fleet Asset Diagnostic Input")
        st.caption("Select an asset or specify real-time sensor measurements to evaluate breakdown risk.")

        with st.form("breakdown_eval_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                sel_vid = st.selectbox("Select Target Fleet Asset", v_options := v_ids)
            with c2:
                age_in = st.number_input("Vehicle Age (Years)", min_value=1, max_value=25, value=4, step=1)
            with c3:
                mileage_in = st.number_input("Total Lifetime Odometer (km)", min_value=1000.0, max_value=10000000.0, value=78000.0, step=2000.0)

            c4, c5, c6 = st.columns(3)
            with c4:
                dist_serv_in = st.number_input("Distance Since Last Service (km)", min_value=0.0, max_value=50000.0, value=6500.0, step=500.0)
            with c5:
                temp_in = st.number_input("Recorded Engine Temp (°C)", min_value=50.0, max_value=130.0, value=89.5, step=1.0)
            with c6:
                battery_in = st.number_input("Battery State of Health (%)", min_value=10.0, max_value=100.0, value=88.0, step=1.0)

            c7, c8, c9 = st.columns(3)
            with c7:
                eng_cond_in = st.selectbox("Engine Acoustic & Vibration Condition", ["Normal", "Elevated Wear", "Overheating", "Severe Fault"])
            with c8:
                tire_cond_in = st.selectbox("Tire Tread Condition", ["Good", "Worn", "Critical"])
            with c9:
                mnt_count_in = st.number_input("Historical Workshop Maintenance Count", min_value=0, max_value=40, value=4, step=1)

            submitted = st.form_submit_button("🚀 Execute Breakdown Risk Prediction & Store in SQLite", use_container_width=True, type="primary")

        if submitted:
            telemetry_data = {
                "vehicle_id": sel_vid,
                "vehicle_age": age_in,
                "mileage": mileage_in,
                "distance_since_service": dist_serv_in,
                "engine_temperature": temp_in,
                "engine_condition": eng_cond_in,
                "tire_condition": tire_cond_in,
                "battery_health": battery_in,
                "maintenance_count": mnt_count_in
            }
            res = predict_breakdown_risk(telemetry_data)
            
            # Save to SQLite
            pred_record = {
                **telemetry_data,
                "breakdown_probability": res["breakdown_probability"],
                "breakdown_risk": res["breakdown_risk"],
                "recommendation": res["recommendation"]
            }
            pred_id = insert_breakdown_prediction(pred_record)
            
            st.divider()
            st.subheader(f"📊 AI Diagnostic Report for {sel_vid} (Log ID: `{pred_id}`)")

            m1, m2, m3 = st.columns(3)
            with m1:
                with st.container(border=True):
                    st.metric("Breakdown Probability", f"{res['breakdown_probability']}%")
            with m2:
                with st.container(border=True):
                    st.metric("Risk Classification", res["breakdown_risk"])
            with m3:
                with st.container(border=True):
                    st.metric("Battery & Engine Index", f"{battery_in}% Health • {temp_in}°C")

            if "Critical" in res["breakdown_risk"]:
                st.error(res["recommendation"])
            elif "High" in res["breakdown_risk"]:
                st.warning(res["recommendation"])
            else:
                st.success(res["recommendation"])

    with tab_history:
        st.subheader("📑 Breakdown Prediction Audit History (`vehicle_breakdown_predictions` table)")
        st.caption("Historical AI evaluations permanently stored in SQLite. Verified breakdown occurrences will unlock supervised retraining.")

        history_df = get_breakdown_predictions()
        if not history_df.empty:
            st.dataframe(
                history_df[[
                    "prediction_id", "vehicle_id", "vehicle_number", "vehicle_type",
                    "breakdown_probability", "breakdown_risk", "engine_temperature",
                    "engine_condition", "battery_health", "prediction_date"
                ]].rename(columns={
                    "prediction_id": "Prediction ID",
                    "vehicle_id": "Vehicle ID",
                    "vehicle_number": "Plate / Tail #",
                    "vehicle_type": "Asset Type",
                    "breakdown_probability": "Breakdown Prob (%)",
                    "breakdown_risk": "Risk Level",
                    "engine_temperature": "Engine Temp (°C)",
                    "engine_condition": "Engine Condition",
                    "battery_health": "Battery %",
                    "prediction_date": "Timestamp"
                }),
                use_container_width=True,
                height=350
            )
        else:
            st.info("No breakdown evaluations logged in SQLite yet.")
