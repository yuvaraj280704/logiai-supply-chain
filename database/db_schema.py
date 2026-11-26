"""
LogiAI - Physical SQLite Database Schema Definitions
Database File: database/logiai.db
Defines relational DDL schemas, indexes, and constraints for all 10 core tables:
1. shipments
2. vehicles
3. drivers
4. driver_deliveries
5. vehicle_maintenance
6. vehicle_breakdown_predictions
7. shipment_assignments
8. shipment_priority_history
9. ai_prediction_history
10. ai_training_history
"""
import sqlite3

SCHEMA_STATEMENTS = [
    # 1. SHIPMENTS TABLE
    """
    CREATE TABLE IF NOT EXISTS shipments (
        shipment_id TEXT PRIMARY KEY,
        product_category TEXT NOT NULL DEFAULT 'General Freight',
        product_value REAL NOT NULL DEFAULT 10000.0,
        shipment_weight REAL NOT NULL DEFAULT 500.0,
        source_location TEXT NOT NULL,
        destination_location TEXT NOT NULL,
        distance REAL NOT NULL DEFAULT 500.0,
        transport_mode TEXT NOT NULL DEFAULT 'Road',
        delivery_deadline TEXT,
        urgency_level TEXT NOT NULL DEFAULT 'Standard',
        risk_score INTEGER NOT NULL DEFAULT 3,
        risk_category TEXT NOT NULL DEFAULT 'Low Risk',
        sla_status TEXT NOT NULL DEFAULT 'On-Time',
        shipment_priority TEXT NOT NULL DEFAULT 'Medium',
        created_date TEXT NOT NULL,
        
        -- Compatibility & Operational Features for ML
        origin TEXT,
        destination TEXT,
        transportation_mode TEXT,
        weather_condition TEXT NOT NULL DEFAULT 'Clear',
        weather_severity INTEGER NOT NULL DEFAULT 1,
        traffic_congestion INTEGER NOT NULL DEFAULT 1,
        port_congestion INTEGER NOT NULL DEFAULT 1,
        flight_delay_minutes INTEGER NOT NULL DEFAULT 0,
        geopolitical_risk INTEGER NOT NULL DEFAULT 1,
        historical_delay INTEGER NOT NULL DEFAULT 0,
        shipment_distance REAL NOT NULL DEFAULT 500.0,
        expected_delivery_days REAL NOT NULL DEFAULT 3.0,
        actual_delivery_days REAL NOT NULL DEFAULT 3.0,
        sla_breach INTEGER NOT NULL DEFAULT 0,
        is_verified_outcome INTEGER NOT NULL DEFAULT 1,
        delivery_status TEXT NOT NULL DEFAULT 'Delivered',
        primary_risk_driver TEXT DEFAULT 'Nominal Variance',
        recommended_action_type TEXT DEFAULT 'Standard Corridor',
        concrete_ai_solution TEXT DEFAULT 'Maintain scheduled telemetry tracking'
    );
    """,

    # 2. VEHICLES TABLE
    """
    CREATE TABLE IF NOT EXISTS vehicles (
        vehicle_id TEXT PRIMARY KEY,
        vehicle_number TEXT NOT NULL UNIQUE,
        vehicle_type TEXT NOT NULL,
        vehicle_model TEXT NOT NULL,
        capacity REAL NOT NULL,
        fuel_type TEXT NOT NULL DEFAULT 'Diesel',
        manufacturing_year INTEGER NOT NULL,
        current_mileage REAL NOT NULL DEFAULT 0.0,
        vehicle_condition TEXT NOT NULL DEFAULT 'Good',
        availability TEXT NOT NULL DEFAULT 'Available',
        last_service_date TEXT,
        next_service_date TEXT,
        created_at TEXT NOT NULL
    );
    """,

    # 3. DRIVERS TABLE
    """
    CREATE TABLE IF NOT EXISTS drivers (
        driver_id TEXT PRIMARY KEY,
        driver_name TEXT NOT NULL,
        license_number TEXT NOT NULL UNIQUE,
        experience INTEGER NOT NULL DEFAULT 3,
        assigned_vehicle TEXT,
        contact_number TEXT NOT NULL,
        joining_date TEXT NOT NULL,
        availability TEXT NOT NULL DEFAULT 'Available',
        created_at TEXT NOT NULL
    );
    """,

    # 4. DRIVER DELIVERIES TABLE
    """
    CREATE TABLE IF NOT EXISTS driver_deliveries (
        delivery_id TEXT PRIMARY KEY,
        driver_id TEXT NOT NULL,
        shipment_id TEXT NOT NULL,
        delivery_date TEXT NOT NULL,
        expected_delivery_time TEXT NOT NULL,
        actual_delivery_time TEXT,
        delivery_status TEXT NOT NULL DEFAULT 'On-Time',
        distance_travelled REAL NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (driver_id) REFERENCES drivers(driver_id) ON DELETE CASCADE,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id) ON DELETE CASCADE
    );
    """,

    # 5. VEHICLE MAINTENANCE TABLE
    """
    CREATE TABLE IF NOT EXISTS vehicle_maintenance (
        maintenance_id TEXT PRIMARY KEY,
        vehicle_id TEXT NOT NULL,
        service_date TEXT NOT NULL,
        service_type TEXT NOT NULL,
        maintenance_cost REAL NOT NULL DEFAULT 0.0,
        mileage_at_service REAL NOT NULL DEFAULT 0.0,
        maintenance_description TEXT,
        next_service_date TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id) ON DELETE CASCADE
    );
    """,

    # 6. VEHICLE BREAKDOWN PREDICTIONS TABLE
    """
    CREATE TABLE IF NOT EXISTS vehicle_breakdown_predictions (
        prediction_id TEXT PRIMARY KEY,
        vehicle_id TEXT NOT NULL,
        vehicle_age INTEGER NOT NULL,
        mileage REAL NOT NULL,
        distance_since_service REAL NOT NULL,
        engine_temperature REAL NOT NULL,
        engine_condition TEXT NOT NULL,
        tire_condition TEXT NOT NULL,
        battery_health REAL NOT NULL,
        maintenance_count INTEGER NOT NULL DEFAULT 0,
        breakdown_probability REAL NOT NULL,
        breakdown_risk TEXT NOT NULL,
        recommendation TEXT NOT NULL,
        prediction_date TEXT NOT NULL,
        actual_breakdown INTEGER DEFAULT NULL,
        FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id) ON DELETE CASCADE
    );
    """,

    # 7. SHIPMENT ASSIGNMENTS TABLE
    """
    CREATE TABLE IF NOT EXISTS shipment_assignments (
        assignment_id TEXT PRIMARY KEY,
        shipment_id TEXT NOT NULL,
        vehicle_id TEXT NOT NULL,
        driver_id TEXT NOT NULL,
        assignment_date TEXT NOT NULL,
        assignment_status TEXT NOT NULL DEFAULT 'Confirmed',
        created_at TEXT NOT NULL,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id) ON DELETE CASCADE,
        FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id) ON DELETE CASCADE,
        FOREIGN KEY (driver_id) REFERENCES drivers(driver_id) ON DELETE CASCADE
    );
    """,

    # 8. SHIPMENT PRIORITY HISTORY TABLE
    """
    CREATE TABLE IF NOT EXISTS shipment_priority_history (
        priority_id TEXT PRIMARY KEY,
        shipment_id TEXT NOT NULL,
        previous_priority TEXT NOT NULL,
        new_priority TEXT NOT NULL,
        priority_reason TEXT NOT NULL,
        updated_date TEXT NOT NULL,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id) ON DELETE CASCADE
    );
    """,

    # 9. AI PREDICTION HISTORY TABLE
    """
    CREATE TABLE IF NOT EXISTS ai_prediction_history (
        prediction_id TEXT PRIMARY KEY,
        shipment_id TEXT NOT NULL,
        risk_score INTEGER NOT NULL,
        risk_category TEXT NOT NULL,
        sla_prediction TEXT NOT NULL,
        ai_recommendation TEXT NOT NULL,
        prediction_date TEXT NOT NULL,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id) ON DELETE CASCADE
    );
    """,

    # 10. AI TRAINING HISTORY TABLE
    """
    CREATE TABLE IF NOT EXISTS ai_training_history (
        training_id TEXT PRIMARY KEY,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        training_date TEXT NOT NULL,
        training_records_count INTEGER NOT NULL,
        testing_records_count INTEGER NOT NULL,
        accuracy REAL NOT NULL,
        precision REAL NOT NULL,
        recall REAL NOT NULL,
        f1_score REAL NOT NULL,
        training_status TEXT NOT NULL DEFAULT 'Active Production',
        training_dataset_source TEXT NOT NULL DEFAULT 'SQLite Verified Historical',
        model_file_location TEXT NOT NULL
    );
    """
]

INDEX_STATEMENTS = [
    "CREATE INDEX IF NOT EXISTS idx_shipments_priority ON shipments(shipment_priority);",
    "CREATE INDEX IF NOT EXISTS idx_shipments_verified ON shipments(is_verified_outcome);",
    "CREATE INDEX IF NOT EXISTS idx_shipments_created ON shipments(created_date);",
    "CREATE INDEX IF NOT EXISTS idx_vehicles_availability ON vehicles(availability);",
    "CREATE INDEX IF NOT EXISTS idx_drivers_availability ON drivers(availability);",
    "CREATE INDEX IF NOT EXISTS idx_deliveries_driver ON driver_deliveries(driver_id);",
    "CREATE INDEX IF NOT EXISTS idx_maintenance_vehicle ON vehicle_maintenance(vehicle_id);",
    "CREATE INDEX IF NOT EXISTS idx_assignments_shipment ON shipment_assignments(shipment_id);",
    "CREATE INDEX IF NOT EXISTS idx_priority_history_shipment ON shipment_priority_history(shipment_id);",
    "CREATE INDEX IF NOT EXISTS idx_ai_history_shipment ON ai_prediction_history(shipment_id);",
    "CREATE INDEX IF NOT EXISTS idx_training_history_model ON ai_training_history(model_name);"
]

def create_all_tables(conn: sqlite3.Connection):
    """Executes DDL statements to construct schemas and indexes within transaction."""
    cursor = conn.cursor()
    for sql in SCHEMA_STATEMENTS:
        cursor.execute(sql)
    for idx_sql in INDEX_STATEMENTS:
        cursor.execute(idx_sql)
    conn.commit()
