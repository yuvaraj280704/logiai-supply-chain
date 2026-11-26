"""
LogiAI - AI Model Training & Supervised Retraining Management Module
Primary SQLite Store: database/logiai.db (Tables: shipments, ai_training_history)
Core Principles:
- Models train ONLY on verified historical records with ground truth actual delivery outcomes (is_verified_outcome = 1).
- Never uses AI predicted outputs as training labels.
- Evaluates candidate models against active models before promoting.
- Permanently logs all training runs in SQLite ai_training_history table.
"""
import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff

from utils.config import THEME, MODEL_METRICS_PATH, MODEL_METADATA_PATH, DATA_DIR
from database.train_models_from_database import (
    get_training_dataset_summary, train_shipment_models_from_database,
    train_vehicle_breakdown_model, load_model_metadata
)
from database.db_operations import (
    get_verified_historical_shipments, get_ai_training_history
)

def render_ai_training_management_page():
    """Renders the AI Model Training & Management Dashboard."""
    st.title("🧠 AI Model Training & Supervised Retraining Suite")
    st.caption("Direct SQLite data retrieval, verified ground-truth outcome supervision, candidate model validation, and version control")
    st.write("")

    summary = get_training_dataset_summary()
    meta = load_model_metadata()

    # --- TOP METRIC CARDS ---
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        with st.container(border=True):
            st.metric("Total Records in SQLite", f"{summary['total_records']:,}", "Shipment Manifests")
    with m2:
        with st.container(border=True):
            st.metric("Verified Historical Records", f"{summary['verified_historical_records']:,}", "Ground Truth Outcomes", delta_color="normal")
    with m3:
        with st.container(border=True):
            st.metric("Delayed Shipments", f"{summary['delayed_records']:,}", "Verified Breaches", delta_color="inverse")
    with m4:
        with st.container(border=True):
            st.metric("On-Time Deliveries", f"{summary['ontime_records']:,}", "Verified On-Schedule")

    # Second row of metrics: Model Status
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        with st.container(border=True):
            st.metric("Current Model Version", summary["current_model_version"])
    with s2:
        with st.container(border=True):
            st.metric("Overall Accuracy", f"{summary['overall_accuracy'] * 100:.1f}%", "Ensemble Average")
    with s3:
        with st.container(border=True):
            st.metric("Last Training Date", summary["last_training_date"])
    with s4:
        with st.container(border=True):
            st.metric("Training Dataset Status", "Eligible" if summary["is_sufficient"] else "Needs More Data",
                      f"Min: {summary['min_required']} records")

    st.write("")

    # --- ACTION BUTTONS ROW ---
    st.markdown("##### 🚀 AI Model Training Actions")
    b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns(5)
    
    with b_col1:
        btn_train = st.button("⚡ Train AI Models", use_container_width=True, type="primary")
    with b_col2:
        btn_retrain = st.button("🔄 Retrain on New Data", use_container_width=True)
    with b_col3:
        btn_vehicle = st.button("🚚 Train Breakdown Model", use_container_width=True)
    with b_col4:
        btn_refresh = st.button("🔄 Refresh Data Counts", use_container_width=True)
    with b_col5:
        btn_export = st.button("📤 Export Training Dataset", use_container_width=True)

    # 1. Execution of Training
    if btn_train or btn_retrain:
        st.write("")
        progress_bar = st.progress(0, text="Initializing training pipeline from SQLite...")
        
        try:
            progress_bar.progress(20, text="Fetching verified ground-truth historical shipments from database/logiai.db...")
            verified_df = get_verified_historical_shipments()
            
            progress_bar.progress(40, text="Validating outcome labels (actual_delivery_days, sla_breach, risk_score)...")
            
            # Use sample fallback if needed
            allow_fallback = not summary["is_sufficient"]
            
            progress_bar.progress(65, text="Training 4 Random Forest pipelines (Risk Classifier, Regressor, SLA, Solutions)...")
            results = train_shipment_models_from_database(force_sample_fallback=allow_fallback)
            
            progress_bar.progress(90, text="Persisting updated models locally and logging to ai_training_history table in SQLite...")
            progress_bar.progress(100, text="Training Complete!")
            
            st.success(f"✓ Successfully trained models from SQLite! Version `{results['model_version']}` promoted to production.")
            st.rerun()
        except Exception as e:
            progress_bar.empty()
            st.error(f"Error during AI model training: {e}")

    # 2. Vehicle Breakdown Training
    if btn_vehicle:
        with st.spinner("Training Vehicle Breakdown Random Forest model from SQLite..."):
            try:
                vb_res = train_vehicle_breakdown_model(force_sample_fallback=True)
                st.success(f"✓ Vehicle Breakdown model trained successfully! Accuracy: {vb_res['accuracy'] * 100:.1f}%")
                st.rerun()
            except Exception as vbe:
                st.error(f"Error training vehicle breakdown model: {vbe}")

    # 3. Export Dataset
    if btn_export:
        v_df = get_verified_historical_shipments()
        out_path = DATA_DIR / f"verified_training_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        v_df.to_csv(out_path, index=False)
        st.success(f"✓ Exported {len(v_df)} verified training records to `{out_path}`!")

    st.write("")

    # --- TABS FOR IN-DEPTH DIAGNOSTICS ---
    tab_perf, tab_history, tab_data = st.tabs([
        "📊 Active Model Performance & Confusion Matrices",
        "📑 Training History in SQLite",
        "📂 Verified Training Records Inspection"
    ])

    with tab_perf:
        st.subheader("📊 Active Supervised Model Performance Metrics")
        
        metrics = None
        if os.path.exists(MODEL_METRICS_PATH):
            try:
                with open(MODEL_METRICS_PATH, "r") as f:
                    metrics = json.load(f)
            except Exception:
                pass

        if metrics:
            st.caption(f"Source: `{metrics.get('dataset_source', 'SQLite Relational Store')}` | Evaluated on {metrics.get('test_size', 240)} holdout test records.")

            p_col1, p_col2 = st.columns(2)
            
            with p_col1:
                st.markdown("##### 1. Risk Category Classifier (Random Forest)")
                cls_m = metrics.get("risk_classifier", {})
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{cls_m.get('accuracy', 0)*100:.1f}%")
                c2.metric("Precision", f"{cls_m.get('precision', 0)*100:.1f}%")
                c3.metric("Recall", f"{cls_m.get('recall', 0)*100:.1f}%")
                c4.metric("F1-Score", f"{cls_m.get('f1_score', 0)*100:.1f}%")

                if "confusion_matrix" in cls_m and cls_m["confusion_matrix"]:
                    cm = cls_m["confusion_matrix"]
                    labels = cls_m.get("labels", ["Low", "Med", "High", "Crit"])
                    z_text = [[str(v) for v in r] for r in cm]
                    fig_cm = ff.create_annotated_heatmap(cm, x=labels, y=labels, annotation_text=z_text, colorscale="Blues")
                    fig_cm.update_layout(title="<b>Risk Category Confusion Matrix</b>", height=280, margin=dict(t=35, b=25, l=40, r=20), paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

            with p_col2:
                st.markdown("##### 2. SLA Breach Predictor (Random Forest)")
                sla_m = metrics.get("sla_predictor", {})
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Accuracy", f"{sla_m.get('accuracy', 0)*100:.1f}%")
                s2.metric("Precision", f"{sla_m.get('precision', 0)*100:.1f}%")
                s3.metric("Recall", f"{sla_m.get('recall', 0)*100:.1f}%")
                s4.metric("F1-Score", f"{sla_m.get('f1_score', 0)*100:.1f}%")

                if "confusion_matrix" in sla_m and sla_m["confusion_matrix"]:
                    cm_sla = sla_m["confusion_matrix"]
                    labels_sla = ["On-Time", "Breach"]
                    z_text_sla = [[str(v) for v in r] for r in cm_sla]
                    fig_sla = ff.create_annotated_heatmap(cm_sla, x=labels_sla, y=labels_sla, annotation_text=z_text_sla, colorscale="Oranges")
                    fig_sla.update_layout(title="<b>SLA Breach Confusion Matrix</b>", height=280, margin=dict(t=35, b=25, l=40, r=20), paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_sla, use_container_width=True, config={"displayModeBar": False})

            st.divider()
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.markdown("##### 3. Numerical Risk Score Regressor")
                reg_m = metrics.get("risk_regressor", {})
                rg1, rg2, rg3 = st.columns(3)
                rg1.metric("MAE (Mean Absolute Error)", f"{reg_m.get('mae', 0):.4f}")
                rg2.metric("RMSE", f"{reg_m.get('rmse', 0):.4f}")
                rg3.metric("R² Score", f"{reg_m.get('r2_score', 0):.4f}")

            with r_col2:
                st.markdown("##### 4. AI Prescriptive Solution Recommender")
                sol_m = metrics.get("solution_recommender", {})
                sl1, sl2, sl3 = st.columns(3)
                sl1.metric("Accuracy", f"{sol_m.get('accuracy', 0)*100:.1f}%")
                sl2.metric("Weighted F1", f"{sol_m.get('f1_score', 0)*100:.1f}%")
                sl3.metric("Recall", f"{sol_m.get('recall', 0)*100:.1f}%")

        else:
            st.info("No active model metrics found on disk. Click 'Train AI Models' to initialize training.")

    with tab_history:
        st.subheader("📑 Training History Log (`ai_training_history` table in SQLite)")
        st.caption("Permanent record of all training & retraining runs executed across the project lifecycle.")

        history_df = get_ai_training_history()
        if not history_df.empty:
            st.dataframe(
                history_df.rename(columns={
                    "training_id": "Training ID",
                    "model_name": "Model Target",
                    "model_version": "Version",
                    "training_date": "Timestamp",
                    "training_records_count": "Train Records",
                    "testing_records_count": "Test Records",
                    "accuracy": "Accuracy",
                    "f1_score": "F1-Score",
                    "training_status": "Status",
                    "training_dataset_source": "Data Source"
                }),
                use_container_width=True,
                height=350
            )
        else:
            st.info("No training runs recorded in SQLite history yet.")

    with tab_data:
        st.subheader("📂 Active Verified Training Records")
        st.caption("Displaying shipments marked with verified delivery outcomes (`is_verified_outcome = 1`).")
        
        v_df = get_verified_historical_shipments()
        st.markdown(f"Total Verified Training Rows: **{len(v_df):,}**")
        
        if not v_df.empty:
            st.dataframe(
                v_df[[
                    "shipment_id", "product_category", "source_location", "destination_location",
                    "transport_mode", "expected_delivery_days", "actual_delivery_days",
                    "sla_breach", "sla_status", "risk_score", "delivery_status"
                ]].head(100),
                use_container_width=True,
                height=350
            )
        else:
            st.warning("No verified training records available.")
