"""
LogiAI - Data Loader and Generator Module
Generates realistic multi-modal shipment data and alternative asset solutions
(Alternative Routes, Alternative Planes, Alternative Ports, Modal Shifts).
"""
import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from utils.config import (
    SAMPLE_DATA_PATH, PREDICTION_HISTORY_PATH,
    DATASET_COLUMNS, TRANSPORTATION_MODES, WEATHER_CONDITIONS, LOGISTICS_HUBS
)

# Hub-specific alternative assets dictionary
ALTERNATIVE_ASSETS = {
    "ports": {
        "Mumbai": "Mundra Deep-Water Port / Pipavav Terminal (ICD Rail Connected)",
        "Chennai": "Ennore Kamarajar Port / Kattupalli Container Terminal",
        "Kolkata": "Haldia Dock Complex / Paradip Secondary Terminal",
        "Singapore": "Jurong Port Offshore Anchorage & Tuas Megaport Bypass",
        "Dubai": "Sharjah Port Khalid / Khorfakkan Deep Sea Terminal",
        "Rotterdam": "Antwerp Deep-Sea Terminal & Moerdijk Inland Waterway Hub",
        "Frankfurt": "Duisburg Inland Port / Hamburg Container Gateway",
        "Shanghai": "Ningbo-Zhoushan Port & Taicang Feeder Berth",
        "Los Angeles": "Long Beach Pier T / Port of Oakland Express Berth",
        "Tokyo": "Yokohama Port Pier D / Kawasaki Coastal Terminal"
    },
    "flights": {
        "Mumbai": "Flight EK-501 (Bellyhold Boeing 777-300ER - Departure: +2h 15m)",
        "Delhi": "Flight AI-102 (Express Cargo A350 - Departure: +1h 45m)",
        "Bangalore": "Flight SQ-511 (Airbus A350 Passenger Bellyhold - Departure: +3h 10m)",
        "Chennai": "Flight QR-529 (Qatar Airways Cargo Relay - Departure: +2h 30m)",
        "Singapore": "Flight SQ-022 (Dedicated Express Freighter - Departure: +1h 30m)",
        "Dubai": "Flight EK-9204 (Emirates SkyCargo 777F - Departure: +2h 00m)",
        "Frankfurt": "Flight LH-8220 (Lufthansa Cargo MD-11F - Departure: +1h 50m)",
        "Shanghai": "Flight CX-086 (Cathay Cargo Jumbo 747-8F - Departure: +2h 15m)",
        "Los Angeles": "Flight FX-018 (FedEx Global Express MD-11 - Departure: +1h 20m)",
        "Tokyo": "Flight NH-8411 (ANA Cargo 767-300F - Departure: +2h 40m)"
    },
    "routes": {
        "Road": [
            "Express Greenfield Peripheral Bypass (Outer Ring Expressway / SH-42)",
            "National Corridor Alternate: Western Bypass via Expressway-4 (Avoids Urban Ring)",
            "Coastal Corridor Route via Multi-Lane High-Speed Highway NH-66",
            "Inland Elevated Freight Corridor bypassing city center bottlenecks"
        ],
        "Rail": [
            "Dedicated Freight Corridor (DFC Western Electric High-Axle Loop)",
            "Express Intermodal Rail Shuttle (Direct Inland Container Depot Link)",
            "Fast-Track High-Priority Container Train (Green Signal Corridor)"
        ]
    }
}

def determine_solution_targets(row):
    """
    Determines:
    1. recommended_action_type (ML classification target)
    2. alternative_route (concrete route recommendation)
    3. alternative_plane (concrete flight recommendation)
    4. alternative_port (concrete maritime port recommendation)
    """
    mode = str(row.get("transportation_mode", "Road"))
    origin = str(row.get("origin", "Mumbai"))
    destination = str(row.get("destination", "Delhi"))
    weather_sev = int(row.get("weather_severity", 1))
    weather = str(row.get("weather_condition", "Clear"))
    traffic = int(row.get("traffic_congestion", 1))
    port = int(row.get("port_congestion", 1))
    flight = int(row.get("flight_delay_minutes", 0))
    geopol = int(row.get("geopolitical_risk", 1))
    hist = int(row.get("historical_delay", 0))

    # Fallbacks for specific hubs
    alt_port = ALTERNATIVE_ASSETS["ports"].get(origin, ALTERNATIVE_ASSETS["ports"].get(destination, "Regional Deep-Sea Secondary Harbor"))
    alt_flight = ALTERNATIVE_ASSETS["flights"].get(origin, ALTERNATIVE_ASSETS["flights"].get(destination, "Scheduled Commercial Widebody Bellyhold Flight (+2h)"))
    alt_road = f"Divert from primary choked highway to {random.choice(ALTERNATIVE_ASSETS['routes']['Road'])}"
    alt_rail = random.choice(ALTERNATIVE_ASSETS['routes']['Rail'])

    # Determine optimal ML action target
    if mode == "Sea" and port >= 3:
        action_type = "Alternative Port Divert"
        alt_sol = f"Divert vessel from congested primary berth to {alt_port} with express ICD rail link."
    elif mode == "Air" and flight >= 45:
        action_type = "Alternative Flight Re-booking"
        alt_sol = f"Re-manifest cargo onto {alt_flight} to eliminate tarmac delay."
    elif weather_sev >= 3 or weather in ["Storm", "Heavy Rain", "Snow"]:
        action_type = "Alternative Route Weather Bypass"
        alt_sol = f"Activate storm diversion: {alt_road} avoiding flood/storm chokepoints."
    elif mode == "Road" and traffic >= 3:
        if traffic >= 4 and random.random() < 0.40:
            action_type = "Modal Shift to Rail Intermodal"
            alt_sol = f"Modal shift: Transfer freight container to {alt_rail} saving 22 hours."
        else:
            action_type = "Alternative Road Corridor Divert"
            alt_sol = f"Reroute highway dispatch via {alt_road}."
    elif geopol >= 3:
        action_type = "Alternative Regulatory Border Corridor"
        alt_sol = f"Pre-clear customs via AEO Green Corridor and divert to secondary neutral border checkpoint."
    elif hist >= 3:
        action_type = "Alternative Fleet & Carrier Dispatch"
        alt_sol = "Replace primary sluggish carrier with pre-contracted expedited secondary fleet."
    elif mode == "Rail" and traffic >= 3:
        action_type = "Alternative Rail Corridor Shift"
        alt_sol = f"Shift rail manifest to {alt_rail}."
    else:
        action_type = "Standard Route Adherence"
        alt_sol = "Current route and schedule are nominal. Maintain continuous IoT telematics polling."

    return {
        "recommended_action_type": action_type,
        "alternative_route": alt_road,
        "alternative_plane": alt_flight,
        "alternative_port": alt_port,
        "concrete_ai_solution": alt_sol
    }

def generate_sample_dataset(file_path=SAMPLE_DATA_PATH, num_records=1200, seed=42) -> pd.DataFrame:
    """
    Generates a realistic, logically consistent supply chain shipment dataset
    including alternative route, plane, and port solution assets.
    """
    np.random.seed(seed)
    random.seed(seed)

    records = []
    international_hubs = {"Singapore", "Dubai", "Rotterdam", "Frankfurt", "Shanghai", "Los Angeles", "Tokyo"}

    for i in range(1, num_records + 1):
        shipment_id = f"SHP-{1000 + i}"
        
        origin = random.choice(LOGISTICS_HUBS)
        dest_choices = [h for h in LOGISTICS_HUBS if h != origin]
        destination = random.choice(dest_choices)
        
        is_international = (origin in international_hubs) or (destination in international_hubs)
        
        if is_international:
            shipment_distance = int(random.uniform(3000, 14000))
            mode = random.choices(["Air", "Sea"], weights=[0.45, 0.55])[0]
        else:
            shipment_distance = int(random.uniform(150, 2400))
            mode = random.choices(["Road", "Rail", "Air"], weights=[0.60, 0.25, 0.15])[0]
            
        if mode == "Air":
            base_days = max(1, int(round(shipment_distance / 2500)) + random.choice([1, 2]))
        elif mode == "Road":
            base_days = max(1, int(round(shipment_distance / 450)) + 1)
        elif mode == "Rail":
            base_days = max(2, int(round(shipment_distance / 550)) + 1)
        else: # Sea
            base_days = max(7, int(round(shipment_distance / 600)) + random.randint(4, 10))
            
        expected_delivery_days = base_days
        
        weather_condition = random.choices(
            WEATHER_CONDITIONS, 
            weights=[0.42, 0.24, 0.12, 0.08, 0.06, 0.08]
        )[0]
        
        if weather_condition == "Clear":
            weather_severity = 1
        elif weather_condition in ["Rain", "Fog"]:
            weather_severity = random.randint(2, 3)
        elif weather_condition in ["Heavy Rain", "Snow"]:
            weather_severity = random.randint(3, 5)
        else: # Storm
            weather_severity = random.randint(4, 5)
            
        if mode == "Road":
            traffic_congestion = random.randint(1, 5)
            port_congestion = 1
            flight_delay_minutes = 0
        elif mode == "Air":
            traffic_congestion = random.randint(1, 2)
            port_congestion = 1
            base_flight_delay = random.choice([0, 15, 30, 45])
            if weather_severity >= 3:
                flight_delay_minutes = int(random.uniform(45, 320))
            else:
                flight_delay_minutes = base_flight_delay
        elif mode == "Sea":
            traffic_congestion = random.randint(1, 2)
            port_congestion = random.randint(1, 5)
            flight_delay_minutes = 0
        else: # Rail
            traffic_congestion = random.randint(1, 4)
            port_congestion = 1
            flight_delay_minutes = 0

        if is_international:
            geopolitical_risk = random.choices([1, 2, 3, 4, 5], weights=[0.45, 0.25, 0.15, 0.10, 0.05])[0]
        else:
            geopolitical_risk = random.choices([1, 2, 3], weights=[0.80, 0.15, 0.05])[0]
            
        historical_delay = random.choices([0, 1, 2, 3, 4, 5, 6], weights=[0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02])[0]
        
        w_score = 1.0
        w_score += (weather_severity - 1) * 0.75
        if mode == "Road":
            w_score += (traffic_congestion - 1) * 0.85
        elif mode == "Air":
            w_score += (flight_delay_minutes / 60.0) * 0.95
        elif mode == "Sea":
            w_score += (port_congestion - 1) * 0.95
        elif mode == "Rail":
            w_score += (traffic_congestion - 1) * 0.65
            
        w_score += (geopolitical_risk - 1) * 0.70
        w_score += historical_delay * 0.50
        w_score += min(1.2, (shipment_distance / 10000.0) * 1.0)
        
        noise = random.uniform(-0.35, 0.35)
        raw_score = w_score + noise
        risk_score = int(np.clip(round(raw_score), 1, 10))
        
        extra_delay = 0
        if risk_score <= 3:
            if random.random() < 0.06:
                extra_delay = 1
        elif risk_score <= 6:
            if random.random() < 0.60:
                extra_delay = random.randint(1, max(2, int(round(expected_delivery_days * 0.25))))
        elif risk_score <= 8:
            if random.random() < 0.88:
                extra_delay = random.randint(2, max(3, int(round(expected_delivery_days * 0.45))))
        else:
            extra_delay = random.randint(3, max(5, int(round(expected_delivery_days * 0.75))))
            
        actual_delivery_days = expected_delivery_days + extra_delay
        sla_breach = 1 if actual_delivery_days > expected_delivery_days else 0

        record = {
            "shipment_id": shipment_id,
            "origin": origin,
            "destination": destination,
            "transportation_mode": mode,
            "weather_condition": weather_condition,
            "weather_severity": weather_severity,
            "traffic_congestion": traffic_congestion,
            "port_congestion": port_congestion,
            "flight_delay_minutes": flight_delay_minutes,
            "geopolitical_risk": geopolitical_risk,
            "historical_delay": historical_delay,
            "shipment_distance": shipment_distance,
            "expected_delivery_days": expected_delivery_days,
            "actual_delivery_days": actual_delivery_days,
            "risk_score": risk_score,
            "sla_breach": sla_breach
        }
        
        # Derive solution attributes & classification target
        sol_data = determine_solution_targets(record)
        record["recommended_action_type"] = sol_data["recommended_action_type"]
        record["alternative_route"] = sol_data["alternative_route"]
        record["alternative_plane"] = sol_data["alternative_plane"]
        record["alternative_port"] = sol_data["alternative_port"]
        record["concrete_ai_solution"] = sol_data["concrete_ai_solution"]

        records.append(record)

    df = pd.DataFrame(records)
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Generated {len(df)} sample shipment records at {file_path}")
    return df

def load_shipment_data(file_path=SAMPLE_DATA_PATH) -> pd.DataFrame:
    """
    Loads shipment data directly from the primary SQLite database (database/logiai.db).
    Falls back to legacy database stores or CSV if not yet populated.
    """
    try:
        from database.db_operations import get_all_shipments
        db_df = get_all_shipments()
        if db_df is not None and not db_df.empty and len(db_df) >= 10:
            return db_df
    except Exception:
        pass

    try:
        from modules.db_manager import get_all_shipments_from_db, push_csv_to_databases
        db_df = get_all_shipments_from_db()
        if db_df is not None and not db_df.empty:
            return db_df
        # If database is empty, push CSV data into SQLite databases
        if os.path.exists(file_path):
            push_csv_to_databases(file_path)
            db_df = get_all_shipments_from_db()
            if db_df is not None and not db_df.empty:
                return db_df
    except Exception as e:
        print(f"Notice: SQLite loader fallback to CSV: {e}")

    if not os.path.exists(file_path):
        return generate_sample_dataset(file_path=file_path)
    try:
        df = pd.read_csv(file_path)
        # Ensure solution columns exist
        if "recommended_action_type" not in df.columns:
            sol_series = df.apply(determine_solution_targets, axis=1)
            df["recommended_action_type"] = [s["recommended_action_type"] for s in sol_series]
            df["alternative_route"] = [s["alternative_route"] for s in sol_series]
            df["alternative_plane"] = [s["alternative_plane"] for s in sol_series]
            df["alternative_port"] = [s["alternative_port"] for s in sol_series]
            df["concrete_ai_solution"] = [s["concrete_ai_solution"] for s in sol_series]
            df.to_csv(file_path, index=False)
        return df
    except Exception as e:
        print(f"Error reading CSV {file_path}: {e}. Regenerating...")
        return generate_sample_dataset(file_path=file_path)

def load_prediction_history(file_path=PREDICTION_HISTORY_PATH) -> pd.DataFrame:
    """Loads prediction history from SQLite risk_analysis.db or fallback CSV."""
    try:
        from modules.db_manager import get_prediction_logs_from_db
        db_logs = get_prediction_logs_from_db()
        if db_logs is not None and not db_logs.empty:
            return db_logs
    except Exception:
        pass

    if os.path.exists(file_path):
        try:
            return pd.read_csv(file_path)
        except Exception:
            pass
    cols = [
        "timestamp", "shipment_id", "origin", "destination", "transportation_mode",
        "predicted_risk_score", "predicted_risk_level", "predicted_sla_breach",
        "sla_breach_probability", "predicted_solution_action", "alternative_asset_recommended"
    ]
    return pd.DataFrame(columns=cols)

def save_prediction_to_history(record: dict, file_path=PREDICTION_HISTORY_PATH):
    """Appends a new prediction record to both SQLite risk_analysis.db and CSV."""
    # 1. Save to SQLite risk_analysis.db
    try:
        from modules.db_manager import log_prediction_to_db
        log_prediction_to_db(record)
    except Exception as e:
        print(f"Notice: SQLite log error: {e}")

    # 2. Save to CSV backup
    df_existing = load_prediction_history(file_path)
    df_new = pd.DataFrame([record])
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df_combined.to_csv(file_path, index=False)
    return df_combined

def clear_prediction_history(file_path=PREDICTION_HISTORY_PATH):
    """Clears the prediction history CSV."""
    if os.path.exists(file_path):
        os.remove(file_path)
    return load_prediction_history(file_path)

def validate_uploaded_csv(df: pd.DataFrame):
    """Validates uploaded CSV format against system expectations."""
    issues = []
    if df is None or df.empty:
        return False, ["The uploaded file is empty."]
        
    required_features = [
        "transportation_mode", "weather_condition", "weather_severity",
        "traffic_congestion", "port_congestion", "flight_delay_minutes",
        "geopolitical_risk", "historical_delay", "shipment_distance", "expected_delivery_days"
    ]
    
    missing = [col for col in required_features if col not in df.columns]
    if missing:
        issues.append(f"Missing required feature columns: {', '.join(missing)}")
        
    targets = ["risk_score", "sla_breach"]
    missing_targets = [t for t in targets if t not in df.columns]
    if missing_targets:
        issues.append(f"Notice: Missing target columns for training: {', '.join(missing_targets)}. Can still be used for inference.")
        
    is_valid = len([i for i in issues if not i.startswith("Notice:")]) == 0
    return is_valid, issues
