"""
LogiAI - Comprehensive SQLite Database CRUD Operations
Database File: database/logiai.db
Provides fully parameterized, transaction-safe queries for:
- Shipments & Priority Management
- Vehicle Fleet & Telematics
- Driver Registry & Deliveries
- Vehicle Maintenance & Breakdown Logs
- Smart Shipment Assignments
- AI Prediction & Model Training History
"""
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from database.db_connection import get_connection, get_db_connection

# =============================================================================
# 1. SHIPMENT OPERATIONS
# =============================================================================

def insert_or_update_shipment(s: Dict[str, Any]) -> str:
    """Inserts or updates a shipment record using parameterized SQL."""
    shipment_id = s.get("shipment_id", f"SHP-{int(datetime.now().timestamp())}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Harmonize origin/destination and source/destination
    source = s.get("source_location") or s.get("origin") or "Mumbai"
    dest = s.get("destination_location") or s.get("destination") or "Delhi"
    mode = s.get("transport_mode") or s.get("transportation_mode") or "Road"
    dist = float(s.get("distance") or s.get("shipment_distance") or 1000.0)
    
    # Priority and Risk mappings
    score = int(s.get("risk_score", 3))
    risk_cat = s.get("risk_category", "Low Risk")
    sla_stat = s.get("sla_status", "On-Time")
    sla_breach_int = int(s.get("sla_breach", 1 if "Breach" in str(sla_stat) else 0))
    priority = s.get("shipment_priority", "Medium")
    
    query = """
    INSERT INTO shipments (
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
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(shipment_id) DO UPDATE SET
        product_category = excluded.product_category,
        product_value = excluded.product_value,
        shipment_weight = excluded.shipment_weight,
        source_location = excluded.source_location,
        destination_location = excluded.destination_location,
        distance = excluded.distance,
        transport_mode = excluded.transport_mode,
        delivery_deadline = excluded.delivery_deadline,
        urgency_level = excluded.urgency_level,
        risk_score = excluded.risk_score,
        risk_category = excluded.risk_category,
        sla_status = excluded.sla_status,
        shipment_priority = excluded.shipment_priority,
        origin = excluded.origin,
        destination = excluded.destination,
        transportation_mode = excluded.transportation_mode,
        weather_condition = excluded.weather_condition,
        weather_severity = excluded.weather_severity,
        traffic_congestion = excluded.traffic_congestion,
        port_congestion = excluded.port_congestion,
        flight_delay_minutes = excluded.flight_delay_minutes,
        geopolitical_risk = excluded.geopolitical_risk,
        historical_delay = excluded.historical_delay,
        shipment_distance = excluded.shipment_distance,
        expected_delivery_days = excluded.expected_delivery_days,
        actual_delivery_days = excluded.actual_delivery_days,
        sla_breach = excluded.sla_breach,
        is_verified_outcome = excluded.is_verified_outcome,
        delivery_status = excluded.delivery_status,
        primary_risk_driver = excluded.primary_risk_driver,
        recommended_action_type = excluded.recommended_action_type,
        concrete_ai_solution = excluded.concrete_ai_solution;
    """
    
    params = (
        shipment_id,
        str(s.get("product_category", "High-Tech Electronics")),
        float(s.get("product_value", 25000.0)),
        float(s.get("shipment_weight", 450.0)),
        source, dest, dist, mode,
        str(s.get("delivery_deadline", (datetime.now() + timedelta(days=4)).strftime("%Y-%m-%d"))),
        str(s.get("urgency_level", "Standard")),
        score, risk_cat, sla_stat, priority,
        str(s.get("created_date", now_str)),
        source, dest, mode,
        str(s.get("weather_condition", "Clear")),
        int(s.get("weather_severity", 1)),
        int(s.get("traffic_congestion", 1)),
        int(s.get("port_congestion", 1)),
        int(s.get("flight_delay_minutes", 0)),
        int(s.get("geopolitical_risk", 1)),
        int(s.get("historical_delay", 0)),
        dist,
        float(s.get("expected_delivery_days", 3.0)),
        float(s.get("actual_delivery_days", s.get("expected_delivery_days", 3.0))),
        sla_breach_int,
        int(s.get("is_verified_outcome", 1)),
        str(s.get("delivery_status", "Delivered")),
        str(s.get("primary_risk_driver", "Nominal Variance")),
        str(s.get("recommended_action_type", "Standard Corridor")),
        str(s.get("concrete_ai_solution", "Maintain scheduled telematics tracking"))
    )
    
    with get_connection() as conn:
        conn.execute(query, params)
        
    return shipment_id

def get_shipment_by_id(shipment_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a single shipment by its ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM shipments WHERE shipment_id = ?", (shipment_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

def get_all_shipments(limit: int = 5000) -> pd.DataFrame:
    """Returns a Pandas DataFrame of all shipments stored in logiai.db."""
    conn = get_db_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM shipments ORDER BY created_date DESC LIMIT ?", conn, params=(limit,))
        return df
    finally:
        conn.close()

def get_verified_historical_shipments() -> pd.DataFrame:
    """
    CRUCIAL: Retrieves ONLY verified historical shipments where actual delivery outcomes
    are confirmed (is_verified_outcome = 1). Used for training machine learning models.
    """
    conn = get_db_connection()
    try:
        query = """
        SELECT * FROM shipments
        WHERE is_verified_outcome = 1
        ORDER BY created_date DESC;
        """
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()

def update_delivery_outcome(shipment_id: str, actual_delivery_days: float, delivery_status: str = "Delivered"):
    """
    Updates the actual verified delivery outcome in SQLite.
    Marks the record as eligible for verified supervised AI training.
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT expected_delivery_days FROM shipments WHERE shipment_id = ?", (shipment_id,))
        row = cursor.fetchone()
        if not row:
            return False
            
        exp_days = float(row["expected_delivery_days"])
        is_breach = 1 if actual_delivery_days > exp_days else 0
        sla_status = "⚠️ Breached" if is_breach else "✓ On-Time"
        
        cursor.execute("""
        UPDATE shipments SET
            actual_delivery_days = ?,
            sla_breach = ?,
            sla_status = ?,
            delivery_status = ?,
            is_verified_outcome = 1
        WHERE shipment_id = ?;
        """, (actual_delivery_days, is_breach, sla_status, delivery_status, shipment_id))
        return True

def delete_shipment(shipment_id: str) -> bool:
    """Deletes a shipment and associated records via foreign key cascading."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM shipments WHERE shipment_id = ?", (shipment_id,))
        return cursor.rowcount > 0

# =============================================================================
# 2. VEHICLE FLEET OPERATIONS
# =============================================================================

def insert_vehicle(v: Dict[str, Any]) -> str:
    """Inserts a new vehicle record."""
    vehicle_id = v.get("vehicle_id", f"VEH-{int(datetime.now().timestamp()) % 100000:05d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO vehicles (
        vehicle_id, vehicle_number, vehicle_type, vehicle_model,
        capacity, fuel_type, manufacturing_year, current_mileage,
        vehicle_condition, availability, last_service_date,
        next_service_date, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(vehicle_id) DO UPDATE SET
        vehicle_number = excluded.vehicle_number,
        vehicle_type = excluded.vehicle_type,
        vehicle_model = excluded.vehicle_model,
        capacity = excluded.capacity,
        fuel_type = excluded.fuel_type,
        manufacturing_year = excluded.manufacturing_year,
        current_mileage = excluded.current_mileage,
        vehicle_condition = excluded.vehicle_condition,
        availability = excluded.availability,
        last_service_date = excluded.last_service_date,
        next_service_date = excluded.next_service_date;
    """
    params = (
        vehicle_id,
        str(v.get("vehicle_number", f"TRK-{vehicle_id[-4:]}")),
        str(v.get("vehicle_type", "Heavy Duty Truck")),
        str(v.get("vehicle_model", "Volvo FH16 Globetrotter")),
        float(v.get("capacity", 24000.0)),
        str(v.get("fuel_type", "Diesel")),
        int(v.get("manufacturing_year", 2021)),
        float(v.get("current_mileage", 45000.0)),
        str(v.get("vehicle_condition", "Good")),
        str(v.get("availability", "Available")),
        str(v.get("last_service_date", (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d"))),
        str(v.get("next_service_date", (datetime.now() + timedelta(days=45)).strftime("%Y-%m-%d"))),
        now_str
    )
    with get_connection() as conn:
        conn.execute(query, params)
    return vehicle_id

def get_all_vehicles() -> pd.DataFrame:
    """Retrieves all fleet vehicles as a DataFrame."""
    conn = get_db_connection()
    try:
        return pd.read_sql_query("SELECT * FROM vehicles ORDER BY vehicle_id ASC", conn)
    finally:
        conn.close()

def get_available_vehicles() -> pd.DataFrame:
    """Retrieves vehicles that are currently marked Available."""
    conn = get_db_connection()
    try:
        return pd.read_sql_query("SELECT * FROM vehicles WHERE availability = 'Available' ORDER BY current_mileage ASC", conn)
    finally:
        conn.close()

def update_vehicle_status(vehicle_id: str, availability: str, condition: Optional[str] = None):
    """Updates the availability or condition of a vehicle."""
    with get_connection() as conn:
        if condition:
            conn.execute("UPDATE vehicles SET availability = ?, vehicle_condition = ? WHERE vehicle_id = ?",
                         (availability, condition, vehicle_id))
        else:
            conn.execute("UPDATE vehicles SET availability = ? WHERE vehicle_id = ?",
                         (availability, vehicle_id))

def delete_vehicle(vehicle_id: str) -> bool:
    """Deletes a vehicle from the fleet registry."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM vehicles WHERE vehicle_id = ?", (vehicle_id,))
        return cursor.rowcount > 0

# =============================================================================
# 3. DRIVER OPERATIONS
# =============================================================================

def insert_driver(d: Dict[str, Any]) -> str:
    """Inserts or updates a professional driver record."""
    driver_id = d.get("driver_id", f"DRV-{int(datetime.now().timestamp()) % 100000:05d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO drivers (
        driver_id, driver_name, license_number, experience,
        assigned_vehicle, contact_number, joining_date,
        availability, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(driver_id) DO UPDATE SET
        driver_name = excluded.driver_name,
        license_number = excluded.license_number,
        experience = excluded.experience,
        assigned_vehicle = excluded.assigned_vehicle,
        contact_number = excluded.contact_number,
        availability = excluded.availability;
    """
    params = (
        driver_id,
        str(d.get("driver_name", "Fleet Operator")),
        str(d.get("license_number", f"DL-{driver_id[-5:]}-IND")),
        int(d.get("experience", 5)),
        str(d.get("assigned_vehicle", "None")),
        str(d.get("contact_number", "+91 98765 43210")),
        str(d.get("joining_date", "2022-01-15")),
        str(d.get("availability", "Available")),
        now_str
    )
    with get_connection() as conn:
        conn.execute(query, params)
    return driver_id

def get_all_drivers() -> pd.DataFrame:
    """Retrieves all drivers as a DataFrame."""
    conn = get_db_connection()
    try:
        return pd.read_sql_query("SELECT * FROM drivers ORDER BY experience DESC", conn)
    finally:
        conn.close()

def get_available_drivers() -> pd.DataFrame:
    """Retrieves active drivers currently marked Available."""
    conn = get_db_connection()
    try:
        return pd.read_sql_query("SELECT * FROM drivers WHERE availability = 'Available' ORDER BY experience DESC", conn)
    finally:
        conn.close()

def update_driver_status(driver_id: str, availability: str, assigned_vehicle: Optional[str] = None):
    """Updates driver availability and optional vehicle assignment."""
    with get_connection() as conn:
        if assigned_vehicle is not None:
            conn.execute("UPDATE drivers SET availability = ?, assigned_vehicle = ? WHERE driver_id = ?",
                         (availability, assigned_vehicle, driver_id))
        else:
            conn.execute("UPDATE drivers SET availability = ? WHERE driver_id = ?",
                         (availability, driver_id))

def delete_driver(driver_id: str) -> bool:
    """Deletes a driver record."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM drivers WHERE driver_id = ?", (driver_id,))
        return cursor.rowcount > 0

# =============================================================================
# 4. DRIVER DELIVERIES & PERFORMANCE
# =============================================================================

def insert_driver_delivery(deliv: Dict[str, Any]) -> str:
    """Logs a completed or active delivery record for a driver."""
    deliv_id = deliv.get("delivery_id", f"DEL-{int(datetime.now().timestamp()) % 1000000:06d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO driver_deliveries (
        delivery_id, driver_id, shipment_id, delivery_date,
        expected_delivery_time, actual_delivery_time,
        delivery_status, distance_travelled, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(delivery_id) DO UPDATE SET
        delivery_status = excluded.delivery_status,
        actual_delivery_time = excluded.actual_delivery_time,
        distance_travelled = excluded.distance_travelled;
    """
    params = (
        deliv_id,
        str(deliv.get("driver_id")),
        str(deliv.get("shipment_id")),
        str(deliv.get("delivery_date", datetime.now().strftime("%Y-%m-%d"))),
        str(deliv.get("expected_delivery_time", "18:00")),
        str(deliv.get("actual_delivery_time", "17:30")),
        str(deliv.get("delivery_status", "On-Time")),
        float(deliv.get("distance_travelled", 450.0)),
        now_str
    )
    with get_connection() as conn:
        conn.execute(query, params)
    return deliv_id

def get_driver_performance_metrics() -> pd.DataFrame:
    """
    Calculates driver performance metrics directly from SQLite delivery records:
    - Total Deliveries
    - Successful / On-Time Deliveries
    - Delayed Deliveries
    - On-Time Delivery Percentage
    - Total Distance Logged
    """
    conn = get_db_connection()
    try:
        sql = """
        SELECT 
            d.driver_id,
            d.driver_name,
            d.experience,
            d.availability,
            d.assigned_vehicle,
            COUNT(dd.delivery_id) AS total_deliveries,
            SUM(CASE WHEN dd.delivery_status = 'On-Time' THEN 1 ELSE 0 END) AS on_time_deliveries,
            SUM(CASE WHEN dd.delivery_status = 'Delayed' THEN 1 ELSE 0 END) AS delayed_deliveries,
            ROUND(
                CASE 
                    WHEN COUNT(dd.delivery_id) > 0 
                    THEN (SUM(CASE WHEN dd.delivery_status = 'On-Time' THEN 1.0 ELSE 0.0 END) / COUNT(dd.delivery_id)) * 100.0
                    ELSE 95.0 
                END, 1
            ) AS on_time_rate_pct,
            COALESCE(SUM(dd.distance_travelled), 0) AS total_km_travelled
        FROM drivers d
        LEFT JOIN driver_deliveries dd ON d.driver_id = dd.driver_id
        GROUP BY d.driver_id
        ORDER BY on_time_rate_pct DESC, total_deliveries DESC;
        """
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()

# =============================================================================
# 5. VEHICLE MAINTENANCE OPERATIONS
# =============================================================================

def insert_maintenance_record(m: Dict[str, Any]) -> str:
    """Inserts a maintenance/service record for a vehicle."""
    m_id = m.get("maintenance_id", f"MNT-{int(datetime.now().timestamp()) % 1000000:06d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO vehicle_maintenance (
        maintenance_id, vehicle_id, service_date, service_type,
        maintenance_cost, mileage_at_service, maintenance_description,
        next_service_date, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    params = (
        m_id,
        str(m.get("vehicle_id")),
        str(m.get("service_date", datetime.now().strftime("%Y-%m-%d"))),
        str(m.get("service_type", "Routine Inspection")),
        float(m.get("maintenance_cost", 12000.0)),
        float(m.get("mileage_at_service", 45000.0)),
        str(m.get("maintenance_description", "Scheduled oil, filter & brake inspection")),
        str(m.get("next_service_date", (datetime.now() + timedelta(days=90)).strftime("%Y-%m-%d"))),
        now_str
    )
    with get_connection() as conn:
        conn.execute(query, params)
        # Update vehicle's service dates
        conn.execute("""
        UPDATE vehicles SET 
            last_service_date = ?,
            next_service_date = ?,
            current_mileage = MAX(current_mileage, ?)
        WHERE vehicle_id = ?;
        """, (m.get("service_date"), m.get("next_service_date"), m.get("mileage_at_service", 0.0), m.get("vehicle_id")))
    return m_id

def get_maintenance_history(vehicle_id: Optional[str] = None) -> pd.DataFrame:
    """Retrieves maintenance history records from SQLite."""
    conn = get_db_connection()
    try:
        if vehicle_id:
            sql = "SELECT * FROM vehicle_maintenance WHERE vehicle_id = ? ORDER BY service_date DESC"
            return pd.read_sql_query(sql, conn, params=(vehicle_id,))
        else:
            sql = """
            SELECT m.*, v.vehicle_number, v.vehicle_type 
            FROM vehicle_maintenance m
            JOIN vehicles v ON m.vehicle_id = v.vehicle_id
            ORDER BY m.service_date DESC LIMIT 500;
            """
            return pd.read_sql_query(sql, conn)
    finally:
        conn.close()

def get_overdue_maintenance_alerts() -> pd.DataFrame:
    """Identifies vehicles with overdue service dates or critical conditions."""
    conn = get_db_connection()
    today_str = datetime.now().strftime("%Y-%m-%d")
    try:
        sql = """
        SELECT vehicle_id, vehicle_number, vehicle_type, current_mileage,
               vehicle_condition, last_service_date, next_service_date
        FROM vehicles
        WHERE next_service_date < ? OR vehicle_condition IN ('Needs Maintenance', 'Critical Attention')
        ORDER BY next_service_date ASC;
        """
        return pd.read_sql_query(sql, conn, params=(today_str,))
    finally:
        conn.close()

# =============================================================================
# 6. VEHICLE BREAKDOWN PREDICTION OPERATIONS
# =============================================================================

def insert_breakdown_prediction(p: Dict[str, Any]) -> str:
    """Logs an AI vehicle breakdown risk evaluation in SQLite."""
    p_id = p.get("prediction_id", f"BKP-{int(datetime.now().timestamp()) % 1000000:06d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO vehicle_breakdown_predictions (
        prediction_id, vehicle_id, vehicle_age, mileage,
        distance_since_service, engine_temperature, engine_condition,
        tire_condition, battery_health, maintenance_count,
        breakdown_probability, breakdown_risk, recommendation,
        prediction_date, actual_breakdown
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    params = (
        p_id,
        str(p.get("vehicle_id")),
        int(p.get("vehicle_age", 3)),
        float(p.get("mileage", 50000.0)),
        float(p.get("distance_since_service", 4500.0)),
        float(p.get("engine_temperature", 88.5)),
        str(p.get("engine_condition", "Normal")),
        str(p.get("tire_condition", "Good")),
        float(p.get("battery_health", 92.0)),
        int(p.get("maintenance_count", 3)),
        float(p.get("breakdown_probability", 15.0)),
        str(p.get("breakdown_risk", "Low Risk")),
        str(p.get("recommendation", "Nominal mechanical telemetry; safe for dispatch")),
        str(p.get("prediction_date", now_str)),
        p.get("actual_breakdown", None)
    )
    with get_connection() as conn:
        conn.execute(query, params)
    return p_id

def get_breakdown_predictions(limit: int = 200) -> pd.DataFrame:
    """Retrieves recent breakdown predictions from SQLite."""
    conn = get_db_connection()
    try:
        sql = """
        SELECT b.*, v.vehicle_number, v.vehicle_type
        FROM vehicle_breakdown_predictions b
        JOIN vehicles v ON b.vehicle_id = v.vehicle_id
        ORDER BY b.prediction_date DESC LIMIT ?;
        """
        return pd.read_sql_query(sql, conn, params=(limit,))
    finally:
        conn.close()

# =============================================================================
# 7. SMART SHIPMENT ASSIGNMENT OPERATIONS
# =============================================================================

def insert_assignment(a: Dict[str, Any]) -> str:
    """Records a confirmed smart assignment and updates vehicle and driver statuses."""
    assign_id = a.get("assignment_id", f"ASN-{int(datetime.now().timestamp()) % 1000000:06d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO shipment_assignments (
        assignment_id, shipment_id, vehicle_id, driver_id,
        assignment_date, assignment_status, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?);
    """
    params = (
        assign_id,
        str(a.get("shipment_id")),
        str(a.get("vehicle_id")),
        str(a.get("driver_id")),
        str(a.get("assignment_date", now_str)),
        str(a.get("assignment_status", "Confirmed")),
        now_str
    )
    with get_connection() as conn:
        conn.execute(query, params)
        # Update vehicle and driver to On Trip / On Duty
        conn.execute("UPDATE vehicles SET availability = 'On Trip' WHERE vehicle_id = ?", (a.get("vehicle_id"),))
        conn.execute("UPDATE drivers SET availability = 'On Duty', assigned_vehicle = ? WHERE driver_id = ?",
                     (a.get("vehicle_id"), a.get("driver_id")))
        # Update shipment delivery status
        conn.execute("UPDATE shipments SET delivery_status = 'In Transit' WHERE shipment_id = ?", (a.get("shipment_id"),))
    return assign_id

def get_all_assignments(limit: int = 300) -> pd.DataFrame:
    """Retrieves full assignments with joined shipment, vehicle, and driver details."""
    conn = get_db_connection()
    try:
        sql = """
        SELECT 
            sa.assignment_id,
            sa.shipment_id,
            s.origin || ' ➔ ' || s.destination AS corridor,
            sa.vehicle_id,
            v.vehicle_number,
            v.vehicle_type,
            sa.driver_id,
            d.driver_name,
            sa.assignment_date,
            sa.assignment_status
        FROM shipment_assignments sa
        LEFT JOIN shipments s ON sa.shipment_id = s.shipment_id
        LEFT JOIN vehicles v ON sa.vehicle_id = v.vehicle_id
        LEFT JOIN drivers d ON sa.driver_id = d.driver_id
        ORDER BY sa.created_at DESC LIMIT ?;
        """
        return pd.read_sql_query(sql, conn, params=(limit,))
    finally:
        conn.close()

def get_shipment_transportation_assignment(shipment_id: str) -> Dict[str, Any]:
    """
    Identifies which vehicle and driver are already assigned to a shipment.
    Searches:
    1. shipments table (verifies shipment existence)
    2. shipment_assignments table (confirmed dispatch allocations)
    3. driver_deliveries table joined with drivers and vehicles (verified delivery records)
    Returns:
    - {'status': 'NOT_FOUND'} if shipment does not exist in registry.
    - {'status': 'UNASSIGNED', 'shipment': dict} if shipment exists but no assignment record exists.
    - {'status': 'ASSIGNED', 'shipment': dict, 'vehicle': dict, 'driver': dict, 'assignment': dict} if assignment found.
    """
    clean_id = str(shipment_id).strip()
    if not clean_id:
        return {"status": "NOT_FOUND"}

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        # 1. Verify if shipment exists
        cursor.execute("SELECT * FROM shipments WHERE UPPER(shipment_id) = UPPER(?) LIMIT 1;", (clean_id,))
        s_row = cursor.fetchone()
        if not s_row:
            return {"status": "NOT_FOUND"}
            
        shipment_data = dict(s_row)
        
        # 2. Check shipment_assignments table (primary dispatch store)
        cursor.execute("""
        SELECT 
            sa.assignment_id,
            sa.assignment_date,
            sa.assignment_status,
            sa.created_at AS record_created_at,
            'shipment_assignments' AS assignment_source,
            v.vehicle_id,
            v.vehicle_number,
            v.vehicle_type,
            v.vehicle_model,
            v.capacity,
            v.fuel_type,
            v.current_mileage,
            v.vehicle_condition,
            v.availability AS vehicle_status,
            v.next_service_date,
            d.driver_id,
            d.driver_name,
            d.license_number,
            d.experience,
            d.contact_number,
            d.availability AS driver_status,
            d.joining_date
        FROM shipment_assignments sa
        LEFT JOIN vehicles v ON sa.vehicle_id = v.vehicle_id
        LEFT JOIN drivers d ON sa.driver_id = d.driver_id
        WHERE UPPER(sa.shipment_id) = UPPER(?)
        ORDER BY sa.created_at DESC LIMIT 1;
        """, (clean_id,))
        a_row = cursor.fetchone()
        
        # 3. If not in shipment_assignments, check driver_deliveries (delivery log store)
        if not a_row:
            cursor.execute("""
            SELECT 
                dd.delivery_id AS assignment_id,
                dd.delivery_date AS assignment_date,
                dd.delivery_status AS assignment_status,
                dd.created_at AS record_created_at,
                'driver_deliveries' AS assignment_source,
                v.vehicle_id,
                v.vehicle_number,
                v.vehicle_type,
                v.vehicle_model,
                v.capacity,
                v.fuel_type,
                v.current_mileage,
                v.vehicle_condition,
                v.availability AS vehicle_status,
                v.next_service_date,
                d.driver_id,
                d.driver_name,
                d.license_number,
                d.experience,
                d.contact_number,
                d.availability AS driver_status,
                d.joining_date
            FROM driver_deliveries dd
            JOIN drivers d ON dd.driver_id = d.driver_id
            LEFT JOIN vehicles v ON d.assigned_vehicle = v.vehicle_id
            WHERE UPPER(dd.shipment_id) = UPPER(?)
            ORDER BY dd.created_at DESC LIMIT 1;
            """, (clean_id,))
            a_row = cursor.fetchone()
            
        if not a_row or (not a_row["vehicle_id"] and not a_row["driver_id"]):
            return {
                "status": "UNASSIGNED",
                "shipment": shipment_data
            }
            
        a_dict = dict(a_row)
        
        vehicle_data = {
            "vehicle_id": a_dict.get("vehicle_id") or "N/A",
            "vehicle_number": a_dict.get("vehicle_number") or "N/A",
            "vehicle_type": a_dict.get("vehicle_type") or "N/A",
            "vehicle_model": a_dict.get("vehicle_model") or "N/A",
            "capacity": a_dict.get("capacity") or 0.0,
            "vehicle_status": a_dict.get("vehicle_status") or "Available",
            "vehicle_condition": a_dict.get("vehicle_condition") or "Normal",
            "fuel_type": a_dict.get("fuel_type") or "N/A",
            "current_mileage": a_dict.get("current_mileage") or 0.0,
            "next_service_date": a_dict.get("next_service_date") or "N/A"
        }
        
        driver_data = {
            "driver_id": a_dict.get("driver_id") or "N/A",
            "driver_name": a_dict.get("driver_name") or "N/A",
            "license_number": a_dict.get("license_number") or "N/A",
            "experience": a_dict.get("experience") or 0,
            "contact_number": a_dict.get("contact_number") or "N/A",
            "driver_status": a_dict.get("driver_status") or "Available",
            "joining_date": a_dict.get("joining_date") or "N/A"
        }
        
        assignment_data = {
            "assignment_id": a_dict.get("assignment_id") or "ASN-DIRECT",
            "assignment_date": a_dict.get("assignment_date") or "N/A",
            "assignment_status": a_dict.get("assignment_status") or "Assigned",
            "source": a_dict.get("assignment_source")
        }
        
        return {
            "status": "ASSIGNED",
            "shipment": shipment_data,
            "vehicle": vehicle_data,
            "driver": driver_data,
            "assignment": assignment_data
        }
    finally:
        conn.close()

def get_all_tracked_assigned_shipments(limit: int = 150) -> pd.DataFrame:
    """Retrieves all shipments that currently have confirmed vehicle and driver assignments."""
    conn = get_db_connection()
    try:
        sql = """
        SELECT 
            s.shipment_id,
            s.source_location || ' ➔ ' || s.destination_location AS corridor,
            s.transport_mode,
            s.shipment_weight,
            v.vehicle_id,
            v.vehicle_number,
            v.vehicle_type,
            d.driver_id,
            d.driver_name,
            sa.assignment_status,
            sa.assignment_date
        FROM shipment_assignments sa
        JOIN shipments s ON sa.shipment_id = s.shipment_id
        LEFT JOIN vehicles v ON sa.vehicle_id = v.vehicle_id
        LEFT JOIN drivers d ON sa.driver_id = d.driver_id
        UNION
        SELECT 
            s.shipment_id,
            s.source_location || ' ➔ ' || s.destination_location AS corridor,
            s.transport_mode,
            s.shipment_weight,
            v.vehicle_id,
            v.vehicle_number,
            v.vehicle_type,
            d.driver_id,
            d.driver_name,
            dd.delivery_status AS assignment_status,
            dd.delivery_date AS assignment_date
        FROM driver_deliveries dd
        JOIN shipments s ON dd.shipment_id = s.shipment_id
        JOIN drivers d ON dd.driver_id = d.driver_id
        LEFT JOIN vehicles v ON d.assigned_vehicle = v.vehicle_id
        WHERE NOT EXISTS (
            SELECT 1 FROM shipment_assignments sa2 WHERE sa2.shipment_id = dd.shipment_id
        )
        ORDER BY assignment_date DESC LIMIT ?;
        """
        return pd.read_sql_query(sql, conn, params=(limit,))
    finally:
        conn.close()

# =============================================================================
# 8. AI PREDICTION & TRAINING HISTORY
# =============================================================================

def record_ai_prediction(pred: Dict[str, Any]) -> str:
    """Records real-time AI risk and SLA predictions in SQLite."""
    p_id = pred.get("prediction_id", f"PRD-{int(datetime.now().timestamp()) % 1000000:06d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO ai_prediction_history (
        prediction_id, shipment_id, risk_score, risk_category,
        sla_prediction, ai_recommendation, prediction_date
    ) VALUES (?, ?, ?, ?, ?, ?, ?);
    """
    params = (
        p_id,
        str(pred.get("shipment_id")),
        int(pred.get("risk_score", 5)),
        str(pred.get("risk_category", "Medium Risk")),
        str(pred.get("sla_prediction", "On-Time")),
        str(pred.get("ai_recommendation", "Standard corridor monitoring")),
        now_str
    )
    with get_connection() as conn:
        conn.execute(query, params)
    return p_id

def get_ai_prediction_history(limit: int = 500) -> pd.DataFrame:
    """Retrieves prediction history records."""
    conn = get_db_connection()
    try:
        sql = "SELECT * FROM ai_prediction_history ORDER BY prediction_date DESC LIMIT ?"
        return pd.read_sql_query(sql, conn, params=(limit,))
    finally:
        conn.close()

def record_training_history(th: Dict[str, Any]) -> str:
    """Logs an AI model training or retraining run in SQLite."""
    t_id = th.get("training_id", f"TRN-{int(datetime.now().timestamp()) % 1000000:06d}")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    query = """
    INSERT INTO ai_training_history (
        training_id, model_name, model_version, training_date,
        training_records_count, testing_records_count,
        accuracy, precision, recall, f1_score,
        training_status, training_dataset_source, model_file_location
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    params = (
        t_id,
        str(th.get("model_name")),
        str(th.get("model_version", "v2.4.0")),
        str(th.get("training_date", now_str)),
        int(th.get("training_records_count", 0)),
        int(th.get("testing_records_count", 0)),
        float(th.get("accuracy", 0.0)),
        float(th.get("precision", 0.0)),
        float(th.get("recall", 0.0)),
        float(th.get("f1_score", 0.0)),
        str(th.get("training_status", "Active Production")),
        str(th.get("training_dataset_source", "SQLite Verified Historical")),
        str(th.get("model_file_location", "models/"))
    )
    with get_connection() as conn:
        conn.execute(query, params)
    return t_id

def get_ai_training_history() -> pd.DataFrame:
    """Retrieves AI model training history."""
    conn = get_db_connection()
    try:
        sql = "SELECT * FROM ai_training_history ORDER BY training_date DESC LIMIT 100"
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()

# =============================================================================
# 10. FAST DASHBOARD AGGREGATIONS (Direct SQL Metrics)
# =============================================================================

def get_dashboard_summary_stats() -> Dict[str, Any]:
    """
    High-performance aggregate statistics retrieved in a single optimized query
    for real-time dashboard rendering without loading large DataFrames into memory.
    """
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        # Shipments summary
        cursor.execute("""
        SELECT 
            COUNT(*) AS total_shipments,
            SUM(CASE WHEN risk_score >= 8 OR risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
            SUM(CASE WHEN (risk_score >= 4 AND risk_score < 8) OR risk_category = 'Medium Risk' THEN 1 ELSE 0 END) AS medium_risk_count,
            SUM(CASE WHEN risk_score < 4 OR risk_category = 'Low Risk' THEN 1 ELSE 0 END) AS low_risk_count,
            SUM(CASE WHEN sla_breach = 1 OR sla_status LIKE '%Breach%' THEN 1 ELSE 0 END) AS delayed_count,
            SUM(CASE WHEN sla_breach = 0 AND (sla_status NOT LIKE '%Breach%' OR sla_status IS NULL) THEN 1 ELSE 0 END) AS ontime_count,
            SUM(CASE WHEN is_verified_outcome = 1 THEN 1 ELSE 0 END) AS verified_outcomes_count
        FROM shipments;
        """)
        s_row = cursor.fetchone()
        
        # Vehicles summary
        cursor.execute("""
        SELECT 
            COUNT(*) AS total_vehicles,
            SUM(CASE WHEN availability = 'Available' THEN 1 ELSE 0 END) AS available_vehicles,
            SUM(CASE WHEN availability = 'On Trip' THEN 1 ELSE 0 END) AS on_trip_vehicles,
            SUM(CASE WHEN vehicle_condition IN ('Needs Maintenance', 'Critical Attention') THEN 1 ELSE 0 END) AS maintenance_alerts
        FROM vehicles;
        """)
        v_row = cursor.fetchone()
        
        # Drivers summary
        cursor.execute("""
        SELECT 
            COUNT(*) AS total_drivers,
            SUM(CASE WHEN availability = 'Available' THEN 1 ELSE 0 END) AS available_drivers,
            SUM(CASE WHEN availability = 'On Duty' THEN 1 ELSE 0 END) AS on_duty_drivers
        FROM drivers;
        """)
        d_row = cursor.fetchone()
        
        return {
            "total_shipments": s_row["total_shipments"] if s_row else 0,
            "high_risk": s_row["high_risk_count"] if s_row else 0,
            "medium_risk": s_row["medium_risk_count"] if s_row else 0,
            "low_risk": s_row["low_risk_count"] if s_row else 0,
            "delayed_shipments": s_row["delayed_count"] if s_row else 0,
            "ontime_shipments": s_row["ontime_count"] if s_row else 0,
            "verified_historical_count": s_row["verified_outcomes_count"] if s_row else 0,
            "total_vehicles": v_row["total_vehicles"] if v_row else 0,
            "available_vehicles": v_row["available_vehicles"] if v_row else 0,
            "on_trip_vehicles": v_row["on_trip_vehicles"] if v_row else 0,
            "maintenance_alerts": v_row["maintenance_alerts"] if v_row else 0,
            "total_drivers": d_row["total_drivers"] if d_row else 0,
            "available_drivers": d_row["available_drivers"] if d_row else 0,
            "on_duty_drivers": d_row["on_duty_drivers"] if d_row else 0
        }
    finally:
        conn.close()
