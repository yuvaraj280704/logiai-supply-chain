"""
LogiAI - Central SQLite Database Management & Orchestration Subsystem
Coordinates:
- Automatic schema creation & persistence
- Safe CSV-to-SQLite data migration & idempotency
- Complete fleet, driver, maintenance & telemetry bootstrapping
- Non-destructive online database backups & restoration
- Physical file metrics & diagnostics
"""
import sqlite3
import shutil
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional

from database.db_connection import get_db_connection, get_connection, PRIMARY_DB_PATH
from database.db_schema import create_all_tables
from utils.config import (
    BACKUPS_DIR, SAMPLE_DATA_PATH, DATA_DIR, LOGISTICS_HUBS,
    TRANSPORTATION_MODES, WEATHER_CONDITIONS, PRODUCT_CATEGORIES,
    SHIPMENT_PRIORITIES, URGENCY_LEVELS, VEHICLE_TYPES
)

def init_database_ecosystem() -> Dict[str, Any]:
    """
    Initializes the primary database (database/logiai.db).
    Executes table creation, ensures persistence, and auto-migrates existing data if needed.
    Runs once on application startup.
    """
    PRIMARY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    
    conn = get_db_connection()
    try:
        # 1. Create all schemas & indexes
        create_all_tables(conn)
        
        # 2. Check if shipments table has data
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM shipments;")
        shipment_count = cursor.fetchone()[0]
        
        # 3. Bootstrap data if brand new or empty
        if shipment_count == 0:
            print("Bootstrapping primary SQLite database (database/logiai.db)...")
            # Migrate from CSV or existing database
            migrate_initial_shipments(conn)
            bootstrap_fleet_vehicles(conn)
            bootstrap_professional_drivers(conn)
            bootstrap_historical_deliveries_and_maintenance(conn)
            
        # Ensure vehicles and drivers exist
        cursor.execute("SELECT COUNT(*) FROM vehicles;")
        if cursor.fetchone()[0] == 0:
            bootstrap_fleet_vehicles(conn)
            
        cursor.execute("SELECT COUNT(*) FROM drivers;")
        if cursor.fetchone()[0] == 0:
            bootstrap_professional_drivers(conn)
            
        cursor.execute("SELECT COUNT(*) FROM driver_deliveries;")
        if cursor.fetchone()[0] == 0:
            bootstrap_historical_deliveries_and_maintenance(conn)
            
        return get_database_info()
    finally:
        conn.close()

def migrate_initial_shipments(conn: sqlite3.Connection):
    """Imports initial records from sample CSV or legacy databases into logiai.db."""
    df = None
    if SAMPLE_DATA_PATH.exists():
        try:
            df = pd.read_csv(SAMPLE_DATA_PATH)
        except Exception:
            pass
            
    if df is None or df.empty:
        # Generate clean benchmark records
        from modules.data_loader import generate_sample_dataset
        df = generate_sample_dataset(file_path=str(SAMPLE_DATA_PATH), num_records=1200)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.cursor()
    
    # Priority & category generators
    cat_cycle = PRODUCT_CATEGORIES * ((len(df) // len(PRODUCT_CATEGORIES)) + 1)
    pri_cycle = SHIPMENT_PRIORITIES * ((len(df) // len(SHIPMENT_PRIORITIES)) + 1)
    urg_cycle = URGENCY_LEVELS * ((len(df) // len(URGENCY_LEVELS)) + 1)
    
    insert_sql = """
    INSERT OR IGNORE INTO shipments (
        shipment_id, product_category, product_value, shipment_weight,
        source_location, destination_location, distance, transport_mode,
        delivery_deadline, urgency_level, risk_score, risk_category,
        sla_status, shipment_priority, created_date,
        origin, destination, transportation_mode, weather_condition,
        weather_severity, traffic_congestion, port_congestion,
        flight_delay_minutes, geopolitical_risk, historical_delay,
        shipment_distance, expected_delivery_days, actual_delivery_days,
        sla_breach, is_verified_outcome, delivery_status,
        primary_risk_driver, recommended_action_type, concrete_ai_solution
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    
    from utils.helper import get_risk_category
    records = []
    for idx, row in df.iterrows():
        shp_id = str(row.get("shipment_id", f"SHP-{1000 + idx}"))
        source = str(row.get("origin", "Mumbai"))
        dest = str(row.get("destination", "Delhi"))
        mode = str(row.get("transportation_mode", "Road"))
        score = int(row.get("risk_score", 4))
        risk_cat = get_risk_category(score)
        sla_breach = int(row.get("sla_breach", 0))
        sla_status = "⚠️ Breached" if sla_breach == 1 else "✓ On-Time"
        
        # Priority mapping: high risk gets elevated priority
        if score >= 8:
            priority = "Critical"
        elif score >= 6:
            priority = "High"
        elif score >= 4:
            priority = "Medium"
        else:
            priority = "Low"
            
        dist = float(row.get("shipment_distance", 1200.0))
        exp_days = float(row.get("expected_delivery_days", 4.0))
        act_days = float(row.get("actual_delivery_days", exp_days + (1.5 if sla_breach else 0.0)))
        deadline = (datetime.now() + timedelta(days=int(exp_days))).strftime("%Y-%m-%d")
        
        val = round(float(np.random.uniform(5000, 150000)), 2)
        wt = round(float(np.random.uniform(50, 4200)), 1)
        cat = cat_cycle[idx]
        urg = urg_cycle[idx]
        
        driver = "Nominal Corridors"
        if int(row.get("weather_severity", 1)) >= 3:
            driver = "Adverse Weather Hazard"
        elif int(row.get("port_congestion", 1)) >= 3:
            driver = "Port Quayside Bottleneck"
        elif int(row.get("traffic_congestion", 1)) >= 3:
            driver = "Highway Congestion Chokepoint"
            
        action = str(row.get("optimal_solution_strategy", "Standard Route Telematics"))
        sol = str(row.get("concrete_ai_solution", "Maintain normal monitoring"))
        
        records.append((
            shp_id, cat, val, wt, source, dest, dist, mode,
            deadline, urg, score, risk_cat, sla_status, priority, now_str,
            source, dest, mode, str(row.get("weather_condition", "Clear")),
            int(row.get("weather_severity", 1)), int(row.get("traffic_congestion", 1)),
            int(row.get("port_congestion", 1)), int(row.get("flight_delay_minutes", 0)),
            int(row.get("geopolitical_risk", 1)), int(row.get("historical_delay", 0)),
            dist, exp_days, act_days, sla_breach, 1, "Delivered",
            driver, action, sol
        ))
        
    cursor.executemany(insert_sql, records)
    conn.commit()
    print(f"✓ Migrated {len(records)} records into logiai.db shipments table.")

def bootstrap_fleet_vehicles(conn: sqlite3.Connection):
    """Seeds 25 realistic commercial multi-modal fleet vehicles."""
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    vehicles_data = [
        # Road Trucks
        ("VEH-101", "MH-04-TR-9102", "Heavy Duty Truck", "Volvo FH16 Globetrotter (650 HP)", 28000.0, "Diesel", 2022, 64200.0, "Excellent", "Available", "2026-10-15", "2026-12-15"),
        ("VEH-102", "DL-01-TR-4481", "Heavy Duty Truck", "Scania R500 V8 Streamline", 32000.0, "Diesel", 2021, 88400.0, "Good", "Available", "2026-09-20", "2026-11-20"),
        ("VEH-103", "KA-05-TR-3390", "Heavy Duty Truck", "Mercedes-Benz Actros 2645", 26000.0, "Diesel", 2023, 31200.0, "Excellent", "Available", "2026-10-28", "2026-12-28"),
        ("VEH-104", "TN-09-TR-7812", "Heavy Duty Truck", "Tata Signa 4825.TK Heavy Tipper", 24000.0, "Diesel", 2020, 112000.0, "Needs Maintenance", "In Maintenance", "2026-08-10", "2026-10-10"),
        ("VEH-105", "GJ-01-TR-5521", "Medium Van", "Iveco Daily 50C18 High Roof", 4500.0, "Diesel", 2022, 52100.0, "Good", "Available", "2026-10-02", "2026-12-02"),
        ("VEH-106", "MH-12-VN-1190", "Medium Van", "Ford Transit EcoBlue 350", 3800.0, "Diesel", 2023, 24600.0, "Excellent", "Available", "2026-10-25", "2026-12-25"),
        ("VEH-107", "TS-07-EV-8820", "Medium Van", "Mercedes-Benz eSprinter Electric", 3200.0, "Electric", 2024, 12500.0, "Excellent", "Available", "2026-11-01", "2027-01-01"),
        ("VEH-108", "KA-51-VN-4091", "Light Commercial Van", "Renault Master Cargo Van", 2800.0, "Diesel", 2021, 68000.0, "Fair", "Available", "2026-09-12", "2026-11-12"),
        ("VEH-109", "DL-04-TR-6632", "Heavy Duty Truck", "Ashok Leyland 4220 HG Hauler", 26000.0, "Diesel", 2019, 145000.0, "Needs Maintenance", "In Maintenance", "2026-07-15", "2026-09-15"),
        ("VEH-110", "WB-02-TR-2201", "Heavy Duty Truck", "BharatBenz 3528C Heavy Rig", 27000.0, "Diesel", 2022, 74200.0, "Good", "Available", "2026-10-10", "2026-12-10"),
        
        # Aviation Assets
        ("VEH-201", "VT-LOG-B77F", "Cargo Widebody Aircraft", "Boeing 777F Twin-Engine Freighter", 102000.0, "Aviation Jet A-1", 2020, 1850000.0, "Excellent", "Available", "2026-10-20", "2026-11-20"),
        ("VEH-202", "VT-EXP-A332", "Cargo Widebody Aircraft", "Airbus A330-200F Express Carrier", 65000.0, "Aviation Jet A-1", 2018, 2400000.0, "Good", "Available", "2026-09-15", "2026-11-15"),
        ("VEH-203", "VT-BEL-B748", "Cargo Widebody Aircraft", "Boeing 747-8F Heavy Nose-Loader", 137000.0, "Aviation Jet A-1", 2019, 2100000.0, "Good", "Available", "2026-10-05", "2026-12-05"),
        
        # Intermodal Rail
        ("VEH-301", "WAG-12B-60021", "Intermodal Freight Rail", "Alstom Prima WAG-12B Twin-Section (12,000 HP)", 5500000.0, "Electric", 2022, 380000.0, "Excellent", "Available", "2026-10-18", "2026-12-18"),
        ("VEH-302", "WAG-9HC-32810", "Intermodal Freight Rail", "Chittaranjan WAG-9HC Dedicated Freight Unit", 4800000.0, "Electric", 2021, 450000.0, "Good", "Available", "2026-09-30", "2026-11-30"),
        ("VEH-303", "WDG-4G-49012", "Intermodal Freight Rail", "GE Evolution WDG-4G Dual-Cab Locomotive", 4200000.0, "Diesel", 2020, 520000.0, "Fair", "Available", "2026-08-25", "2026-10-25"),
        
        # Maritime Vessels
        ("VEH-401", "IMO-9839438", "Container Freight Vessel", "Maersk Triple-E Class (18,000 TEU)", 165000000.0, "Marine Heavy Fuel", 2018, 8900000.0, "Good", "Available", "2026-09-01", "2026-12-01"),
        ("VEH-402", "IMO-9755933", "Container Freight Vessel", "CMA CGM Antoine de Saint Exupery (20,600 TEU)", 195000000.0, "LNG Dual Fuel", 2020, 5800000.0, "Excellent", "Available", "2026-10-10", "2027-01-10"),
        
        # Regional Urban Fleet
        ("VEH-501", "MH-01-EV-3101", "Light Commercial Van", "Tata Ace EV Urban Delivery Van", 1200.0, "Electric", 2024, 8500.0, "Excellent", "Available", "2026-11-05", "2027-01-05"),
        ("VEH-502", "KA-01-EV-4422", "Light Commercial Van", "Mahindra Zor Grand Cargo EV", 1100.0, "Electric", 2023, 14200.0, "Good", "Available", "2026-10-14", "2026-12-14"),
        ("VEH-503", "DL-02-VN-8710", "Medium Van", "Ashok Leyland Bada Dost i4", 3200.0, "Diesel", 2022, 41000.0, "Good", "Available", "2026-09-22", "2026-11-22"),
        ("VEH-504", "TS-09-TR-9901", "Heavy Duty Truck", "Eicher Pro 6048 Multi-Axle Hauler", 25000.0, "Diesel", 2021, 95000.0, "Critical Attention", "In Maintenance", "2026-06-15", "2026-08-15"),
        ("VEH-505", "GJ-06-VN-1290", "Medium Van", "Isuzu D-Max V-Cross Commercial Flatbed", 2500.0, "Diesel", 2023, 33000.0, "Excellent", "Available", "2026-10-11", "2026-12-11")
    ]
    
    insert_sql = """
    INSERT OR IGNORE INTO vehicles (
        vehicle_id, vehicle_number, vehicle_type, vehicle_model,
        capacity, fuel_type, manufacturing_year, current_mileage,
        vehicle_condition, availability, last_service_date, next_service_date, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    for v in vehicles_data:
        cursor.execute(insert_sql, (*v, now_str))
    conn.commit()
    print("✓ Bootstrapped 23 fleet vehicles into logiai.db.")

def bootstrap_professional_drivers(conn: sqlite3.Connection):
    """Seeds professional licensed commercial fleet drivers."""
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    drivers_data = [
        ("DRV-001", "Rajesh Sharma", "DL-MH-04-2012001", 12, "VEH-101", "+91 98201 11223", "2018-03-15", "Available"),
        ("DRV-002", "Amitabh Singh", "DL-DL-01-2015891", 9, "VEH-102", "+91 98112 22334", "2019-07-20", "Available"),
        ("DRV-003", "Suresh Venkatesh", "DL-KA-05-2014552", 10, "VEH-103", "+91 99001 33445", "2018-11-05", "Available"),
        ("DRV-004", "Karthik Subramanian", "DL-TN-09-2016330", 8, "VEH-104", "+91 94440 44556", "2020-02-14", "Available"),
        ("DRV-005", "Vikram Rathore", "DL-GJ-01-2013890", 11, "VEH-105", "+91 98250 55667", "2017-09-10", "Available"),
        ("DRV-006", "Manpreet Grewal", "DL-PB-03-2011442", 13, "VEH-106", "+91 98720 66778", "2016-04-22", "Available"),
        ("DRV-007", "Devendra Joshi", "DL-MH-12-2017221", 7, "VEH-107", "+91 98900 77889", "2021-05-30", "Available"),
        ("DRV-008", "Naveen Reddy", "DL-TS-07-2018119", 6, "VEH-108", "+91 99490 88990", "2022-01-18", "Available"),
        ("DRV-009", "Harish Chaurasia", "DL-UP-32-2014008", 10, "None", "+91 94150 99001", "2019-10-12", "Available"),
        ("DRV-010", "Pradeep Mukherjee", "DL-WB-02-2015663", 9, "VEH-110", "+91 98300 12345", "2019-03-25", "Available"),
        ("DRV-011", "Capt. Alok Verma (Aviation)", "ATPL-IND-6842", 16, "VEH-201", "+91 98101 45678", "2015-06-10", "Available"),
        ("DRV-012", "First Officer R. Nair", "CPL-IND-9201", 8, "VEH-202", "+91 98470 56789", "2020-11-01", "Available"),
        ("DRV-013", "Loco Pilot D. K. Yadav", "IR-LP-33921", 15, "VEH-301", "+91 94310 67890", "2014-08-19", "Available"),
        ("DRV-014", "Sr. Loco Pilot B. S. Meena", "IR-LP-44812", 18, "VEH-302", "+91 94140 78901", "2012-05-14", "Available"),
        ("DRV-015", "Capt. K. Sundaram (Maritime)", "MMD-COC-FG-112", 22, "VEH-401", "+91 98210 89012", "2010-02-20", "Available"),
        ("DRV-016", "Anand Kulkarni", "DL-MH-20-2019331", 5, "VEH-501", "+91 98220 90123", "2022-08-01", "Available"),
        ("DRV-017", "Gopalakrishnan P.", "DL-KL-07-2016449", 8, "VEH-502", "+91 94470 01234", "2021-02-11", "Available"),
        ("DRV-018", "Santosh Pandey", "DL-BR-01-2017882", 7, "VEH-503", "+91 99340 12340", "2021-09-17", "Available"),
        ("DRV-019", "Rahul Deshmukh", "DL-MH-31-2018550", 6, "None", "+91 98230 23451", "2023-03-01", "Available"),
        ("DRV-020", "Pravin Chauhan", "DL-GJ-05-2016112", 8, "None", "+91 98240 34562", "2020-10-15", "Available")
    ]
    
    insert_sql = """
    INSERT OR IGNORE INTO drivers (
        driver_id, driver_name, license_number, experience,
        assigned_vehicle, contact_number, joining_date,
        availability, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    for d in drivers_data:
        cursor.execute(insert_sql, (*d, now_str))
    conn.commit()
    print("✓ Bootstrapped 20 professional drivers into logiai.db.")

def bootstrap_historical_deliveries_and_maintenance(conn: sqlite3.Connection):
    """Seeds verified driver delivery records and vehicle maintenance logs."""
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 1. Driver Deliveries
    cursor.execute("SELECT shipment_id, shipment_distance, created_date FROM shipments LIMIT 120;")
    shipment_rows = cursor.fetchall()
    
    deliv_records = []
    for idx, s_row in enumerate(shipment_rows):
        drv_id = f"DRV-{(idx % 18) + 1:03d}"
        s_id = s_row["shipment_id"]
        dist = float(s_row["shipment_distance"])
        # 85% on-time, 15% delayed
        is_delayed = 1 if (idx % 7 == 0) else 0
        status = "Delayed" if is_delayed else "On-Time"
        deliv_id = f"DEL-{10000 + idx}"
        
        deliv_records.append((
            deliv_id, drv_id, s_id,
            (datetime.now() - timedelta(days=(idx % 60) + 1)).strftime("%Y-%m-%d"),
            "18:00",
            "19:45" if is_delayed else "17:15",
            status, dist, now_str
        ))
        
    cursor.executemany("""
    INSERT OR IGNORE INTO driver_deliveries (
        delivery_id, driver_id, shipment_id, delivery_date,
        expected_delivery_time, actual_delivery_time,
        delivery_status, distance_travelled, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, deliv_records)
    
    # 2. Vehicle Maintenance Logs
    cursor.execute("SELECT vehicle_id, current_mileage FROM vehicles;")
    v_rows = cursor.fetchall()
    
    m_types = [
        ("Routine Oil & Filter Replacement", 14500.0),
        ("Full Braking System Overhaul", 38000.0),
        ("Tire Rotation & Axle Balancing", 22000.0),
        ("High-Voltage Battery Diagnostic & Coolant Flush", 18500.0),
        ("Engine Turbocharger Calibration", 65000.0)
    ]
    
    m_records = []
    for idx, v in enumerate(v_rows):
        m_id = f"MNT-{5000 + idx}"
        v_id = v["vehicle_id"]
        mil = float(v["current_mileage"])
        s_type, cost = m_types[idx % len(m_types)]
        s_date = (datetime.now() - timedelta(days=(idx * 7) % 180 + 10)).strftime("%Y-%m-%d")
        next_d = (datetime.now() + timedelta(days=90 - ((idx * 5) % 60))).strftime("%Y-%m-%d")
        
        m_records.append((
            m_id, v_id, s_date, s_type, cost, mil * 0.85,
            f"Authorized OEM workshop maintenance: {s_type}",
            next_d, now_str
        ))
        
    cursor.executemany("""
    INSERT OR IGNORE INTO vehicle_maintenance (
        maintenance_id, vehicle_id, service_date, service_type,
        maintenance_cost, mileage_at_service, maintenance_description,
        next_service_date, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, m_records)
    
    conn.commit()
    print("✓ Bootstrapped delivery history and vehicle maintenance logs.")

def backup_database(custom_name: Optional[str] = None) -> Path:
    """
    Creates a physical SQLite backup file in backups/ directory.
    Uses SQLite online backup API to ensure safety even during active transactions.
    """
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = custom_name.strip().replace(" ", "_") if custom_name else f"logiai_backup_{timestamp}.db"
    if not name.endswith(".db"):
        name += ".db"
        
    backup_file_path = BACKUPS_DIR / name
    
    src_conn = get_db_connection()
    dst_conn = sqlite3.connect(str(backup_file_path))
    try:
        with dst_conn:
            src_conn.backup(dst_conn, pages=100)
        print(f"✓ Created database backup: {backup_file_path}")
        return backup_file_path
    finally:
        src_conn.close()
        dst_conn.close()

def restore_database_from_backup(backup_file_path: Path) -> bool:
    """Restores database/logiai.db from a designated backup file."""
    if not Path(backup_file_path).exists():
        raise FileNotFoundError(f"Backup file does not exist at {backup_file_path}")
        
    src_conn = sqlite3.connect(str(backup_file_path))
    dst_conn = get_db_connection()
    try:
        with dst_conn:
            src_conn.backup(dst_conn, pages=100)
        print(f"✓ Restored database from {backup_file_path}")
        return True
    finally:
        src_conn.close()
        dst_conn.close()

def get_database_info() -> Dict[str, Any]:
    """Returns comprehensive metadata, table counts, and disk metrics."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        tables = [
            "shipments", "vehicles", "drivers", "driver_deliveries",
            "vehicle_maintenance", "vehicle_breakdown_predictions",
            "shipment_assignments", "shipment_priority_history",
            "ai_prediction_history", "ai_training_history"
        ]
        
        counts = {}
        for t in tables:
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {t};")
                counts[t] = cursor.fetchone()[0]
            except Exception:
                counts[t] = 0
                
        exists = PRIMARY_DB_PATH.exists()
        size_bytes = PRIMARY_DB_PATH.stat().st_size if exists else 0
        size_kb = round(size_bytes / 1024, 2)
        size_mb = round(size_bytes / (1024 * 1024), 2)
        
        last_mod = datetime.fromtimestamp(PRIMARY_DB_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if exists else "N/A"
        
        # Check backups
        backups = list(BACKUPS_DIR.glob("*.db"))
        backup_list = [b.name for b in sorted(backups, key=lambda x: x.stat().st_mtime, reverse=True)]
        
        return {
            "path": str(PRIMARY_DB_PATH),
            "filename": PRIMARY_DB_PATH.name,
            "status": "Online & Connected" if exists else "Uninitialized",
            "size_bytes": size_bytes,
            "size_kb": size_kb,
            "size_mb": size_mb,
            "last_modified": last_mod,
            "table_counts": counts,
            "total_records": sum(counts.values()),
            "available_backups": backup_list
        }
    finally:
        conn.close()

def export_table_to_csv(table_name: str, export_path: Optional[Path] = None) -> Path:
    """Exports any table from logiai.db into a CSV file."""
    conn = get_db_connection()
    try:
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        if export_path is None:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            export_path = DATA_DIR / f"exported_{table_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(export_path, index=False)
        return export_path
    finally:
        conn.close()
