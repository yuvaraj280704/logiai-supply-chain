"""
LogiAI - Configuration and Constants
"""
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
BACKUPS_DIR = BASE_DIR / "backups"

DATA_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)

# File & Database Paths
SAMPLE_DATA_PATH = DATA_DIR / "sample_shipments.csv"
PREDICTION_HISTORY_PATH = DATA_DIR / "prediction_history.csv"
USERS_CSV_PATH = DATA_DIR / "users.csv"

# Primary Permanent SQLite Database
PRIMARY_DB_PATH = DATABASE_DIR / "logiai.db"

# Legacy / Companion Databases (Maintained for Seamless Backward Compatibility)
SHIPMENTS_DB_PATH = DATABASE_DIR / "shipments.db"
RISK_ANALYSIS_DB_PATH = DATABASE_DIR / "risk_analysis.db"
AI_SOLUTIONS_DB_PATH = DATABASE_DIR / "ai_solutions.db"

# Machine Learning Model Paths
RISK_CLASSIFIER_PATH = MODELS_DIR / "risk_classifier.pkl"
RISK_REGRESSOR_PATH = MODELS_DIR / "risk_score_regressor.pkl"
SLA_PREDICTOR_PATH = MODELS_DIR / "sla_predictor.pkl"
SOLUTION_RECOMMENDER_PATH = MODELS_DIR / "solution_recommender.pkl"
VEHICLE_BREAKDOWN_MODEL_PATH = MODELS_DIR / "vehicle_breakdown_model.pkl"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
LOGO_PATH = ASSETS_DIR / "logo.png"

# Brand Color Palette
THEME = {
    "sidebar_bg": "#14294B",
    "main_bg": "#F5F7FC",
    "card_bg": "#FFFFFF",
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "primary_light": "#DBEAFE",
    "low_risk": "#10B981",       # Green
    "medium_risk": "#F59E0B",    # Yellow/Amber
    "high_risk": "#F97316",      # Orange
    "critical_risk": "#EF4444",  # Red
    "text_dark": "#0F172A",
    "text_muted": "#64748B",
    "border": "#E2E8F0"
}

# Categorical Options
TRANSPORTATION_MODES = ["Road", "Air", "Sea", "Rail"]
WEATHER_CONDITIONS = ["Clear", "Rain", "Heavy Rain", "Storm", "Snow", "Fog"]

PRODUCT_CATEGORIES = [
    "High-Tech Electronics",
    "Pharmaceuticals & Cold Chain",
    "Industrial Machinery",
    "Automotive Parts",
    "Consumer Retail & Apparel",
    "Perishables & Food",
    "Chemicals & Raw Materials"
]

SHIPMENT_PRIORITIES = ["Critical", "High", "Medium", "Low"]
URGENCY_LEVELS = ["Emergency Overnight", "Next-Day Priority", "Express", "Standard"]

VEHICLE_TYPES = [
    "Heavy Duty Truck",
    "Medium Van",
    "Light Commercial Van",
    "Cargo Widebody Aircraft",
    "Container Freight Vessel",
    "Intermodal Freight Rail"
]

VEHICLE_CONDITIONS = ["Excellent", "Good", "Fair", "Needs Maintenance", "Critical Attention"]
VEHICLE_STATUSES = ["Available", "On Trip", "In Maintenance", "Out of Service"]
DRIVER_STATUSES = ["Available", "On Duty", "On Leave", "Resting"]

LOGISTICS_HUBS = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad",
    "Kolkata", "Ahmedabad", "Pune", "Singapore", "Dubai",
    "Rotterdam", "Frankfurt", "Shanghai", "Los Angeles", "Tokyo"
]

# Risk Classifications
RISK_CATEGORIES = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]

# AI Solution Strategy Taxonomy
SOLUTION_STRATEGIES = [
    "Dynamic Route Bypass & Adverse Weather Corridor Divert",
    "Night Window Line-Haul & GPS Urban Bypass",
    "Inland Container Depot (ICD) Rail Shuttle & Port Pre-Clearance",
    "Air Cargo Passenger Bellyhold Re-booking & Direct Ramp Transfer",
    "Express Intermodal Rail Modal Shift",
    "Enforced Carrier IoT Telematics & Secondary Fleet Standby",
    "Pre-Audited Trade Corridor & Electronic Border Pre-Filing",
    "Standard Telematics Monitoring & Automated Milestone Tracking"
]

# Column Definitions for Dataset
DATASET_COLUMNS = [
    "shipment_id",
    "origin",
    "destination",
    "transportation_mode",
    "weather_condition",
    "weather_severity",
    "traffic_congestion",
    "port_congestion",
    "flight_delay_minutes",
    "geopolitical_risk",
    "historical_delay",
    "shipment_distance",
    "expected_delivery_days",
    "actual_delivery_days",
    "risk_score",
    "sla_breach",
    "optimal_solution_strategy"
]

# Safe Features for Model Training (Excluding target leakage columns)
FEATURE_COLUMNS = [
    "transportation_mode",
    "weather_condition",
    "weather_severity",
    "traffic_congestion",
    "port_congestion",
    "flight_delay_minutes",
    "geopolitical_risk",
    "historical_delay",
    "shipment_distance",
    "expected_delivery_days"
]

CATEGORICAL_FEATURES = ["transportation_mode", "weather_condition"]
NUMERICAL_FEATURES = [
    "weather_severity",
    "traffic_congestion",
    "port_congestion",
    "flight_delay_minutes",
    "geopolitical_risk",
    "historical_delay",
    "shipment_distance",
    "expected_delivery_days"
]
