"""
LogiAI - Physical SQLite Database Management & Health Administration
Primary SQLite Store: database/logiai.db
Provides:
- Real-time connection status & disk footprint metrics
- All 10 table names and live record counts
- Non-destructive database backup generation in backups/ directory
- Database restoration from selected backup
- CSV export for individual tables
- Interactive multi-table record viewer and query search
"""
import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime

from database.database_manager import (
    get_database_info, backup_database, restore_database_from_backup,
    export_table_to_csv
)
from database.db_connection import get_db_connection, PRIMARY_DB_PATH
from utils.config import BACKUPS_DIR

def render_database_management_page():
    """Renders the comprehensive SQLite Database Administration & Health Page."""
    st.title("🗄️ SQLite Primary Database Management & Health")
    st.caption("Permanent physical storage administration for `database/logiai.db` (Schemas, Backups, CSV Migration, Table Inspection)")
    st.write("")

    info = get_database_info()

    # --- TOP METRICS ---
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric("Database Status", info["status"], "Local Physical Store")
    with c2:
        with st.container(border=True):
            st.metric("Database File Size", f"{info['size_kb']} KB", f"{info['size_mb']} MB on disk")
    with c3:
        with st.container(border=True):
            st.metric("Total Stored Records", f"{info['total_records']:,}", "Across 10 Tables")
    with c4:
        with st.container(border=True):
            st.metric("Available Backups", f"{len(info['available_backups']):,}", "In backups/")

    st.write("")

    # Database file location banner
    st.info(f"📁 **Physical SQLite File Location:** `{info['path']}`\n\n🕒 **Last Modified:** {info['last_modified']}")

    tab_tables, tab_backup, tab_browse, tab_export = st.tabs([
        "📋 Table Record Counts & Schemas",
        "💾 Database Backup & Restore",
        "🔍 Interactive Table Record Browser",
        "📤 Export SQLite Tables to CSV"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: TABLE COUNTS
    # -------------------------------------------------------------------------
    with tab_tables:
        st.subheader("📋 SQLite Database Schema & Live Record Audit")
        
        counts = info.get("table_counts", {})
        table_descriptions = {
            "shipments": "Core fleet shipment registry, multi-modal haul parameters, deadlines, and actual delivery outcomes.",
            "vehicles": "Physical vehicle fleet registry (Trucks, Vans, Cargo Planes, Trains, Vessels) with mileage and service dates.",
            "drivers": "Professional commercial operators, license credentials, contact info, and availability.",
            "driver_deliveries": "Physical delivery arrival logs, actual timestamps, on-time delivery outcomes, and distance traveled.",
            "vehicle_maintenance": "Workshop service logs, maintenance costs, mileage at service, and next due service dates.",
            "vehicle_breakdown_predictions": "AI mechanical sensor diagnostics (temperature, battery health, wear) and breakdown probabilities.",
            "shipment_assignments": "Confirmed smart dispatch pairings matching shipments with optimal vehicles and operators.",
            "shipment_priority_history": "Audit log of all priority adjustments (Critical, High, Medium, Low) and operational justifications.",
            "ai_prediction_history": "Real-time AI risk and SLA prediction history logged at registration.",
            "ai_training_history": "Supervised model training and retraining performance metrics and dataset sources."
        }
        
        table_data = []
        for t_name, count in counts.items():
            table_data.append({
                "Table Name": t_name,
                "Record Count": count,
                "Storage Role": table_descriptions.get(t_name, "Relational store")
            })
            
        td_df = pd.DataFrame(table_data)
        st.dataframe(td_df, use_container_width=True, height=380)

    # -------------------------------------------------------------------------
    # TAB 2: BACKUP & RESTORE
    # -------------------------------------------------------------------------
    with tab_backup:
        st.subheader("💾 Online Database Backup & Non-Destructive Restore")
        st.caption("Creates physical timestamped `.db` files inside the `backups/` directory using SQLite's online backup engine.")

        b_c1, b_c2 = st.columns(2)
        
        with b_c1:
            with st.container(border=True):
                st.markdown("##### 📦 Create Safe Database Backup")
                st.markdown("Generates a point-in-time snapshot of `logiai.db` without locking operational users.")
                custom_backup_label = st.text_input("Optional Backup Label", "", placeholder="e.g. pre_training_snapshot")
                
                if st.button("🚀 Create Instant SQLite Backup", use_container_width=True, type="primary"):
                    with st.spinner("Generating physical SQLite backup..."):
                        b_path = backup_database(custom_backup_label if custom_backup_label else None)
                    st.success(f"✓ Backup created successfully! Saved to: `{b_path}`")
                    st.rerun()

        with b_c2:
            with st.container(border=True):
                st.markdown("##### 🔄 Restore Database from Backup")
                st.markdown("Restores `logiai.db` from an existing physical snapshot in `backups/`.")
                
                backups = info.get("available_backups", [])
                if backups:
                    sel_backup = st.selectbox("Select Backup to Restore", backups)
                    target_backup_path = BACKUPS_DIR / sel_backup
                    
                    st.warning("⚠️ Restoring will replace current records in `logiai.db` with the snapshot data.")
                    if st.button("⚠️ Restore Selected Backup", use_container_width=True):
                        with st.spinner(f"Restoring from {sel_backup}..."):
                            restore_database_from_backup(target_backup_path)
                        st.success(f"✓ Database restored from `{sel_backup}`!")
                        st.rerun()
                else:
                    st.info("No backup snapshots found in `backups/` directory. Create one on the left.")

    # -------------------------------------------------------------------------
    # TAB 3: RECORD BROWSER & SEARCH
    # -------------------------------------------------------------------------
    with tab_browse:
        st.subheader("🔍 Interactive Table Record Browser & Search")
        
        tables = list(info.get("table_counts", {}).keys())
        sel_table = st.selectbox("Select Table to Inspect", tables, key="inspect_table_sel")
        
        search_kw = st.text_input(f"Filter records in {sel_table} (matches any text column)", "", key="search_table_kw")
        
        conn = get_db_connection()
        try:
            query = f"SELECT * FROM {sel_table} LIMIT 100;"
            t_df = pd.read_sql_query(query, conn)
            
            if search_kw:
                kw = search_kw.lower().strip()
                # Filter across all string columns
                mask = t_df.apply(lambda row: row.astype(str).str.lower().str.contains(kw).any(), axis=1)
                t_df = t_df[mask]

            st.caption(f"Displaying top **{len(t_df)}** records from `{sel_table}` in `database/logiai.db`:")
            st.dataframe(t_df, use_container_width=True, height=380)
        finally:
            conn.close()

    # -------------------------------------------------------------------------
    # TAB 4: EXPORT TO CSV
    # -------------------------------------------------------------------------
    with tab_export:
        st.subheader("📤 Export SQLite Tables to CSV")
        st.caption("Exports live operational tables into CSV files in `data/` for external reporting or auditing.")

        e_col1, e_col2 = st.columns([2, 1])
        with e_col1:
            export_table = st.selectbox("Select Table to Export", tables, key="exp_table_sel")
        with e_col2:
            st.write("")
            if st.button("📥 Export Table to CSV", use_container_width=True, type="primary"):
                out = export_table_to_csv(export_table)
                st.success(f"✓ Table `{export_table}` exported to: `{out}`")
