"""
LogiAI - Risk Prediction Module
"""
import joblib
import numpy as np
import pandas as pd
from utils.config import RISK_CLASSIFIER_PATH, RISK_REGRESSOR_PATH
from modules.preprocessing import get_feature_data
from utils.helper import get_risk_category

def load_risk_models():
    """Loads trained risk classification and regression models."""
    classifier = joblib.load(RISK_CLASSIFIER_PATH)
    regressor = joblib.load(RISK_REGRESSOR_PATH)
    return classifier, regressor

def predict_shipment_risk(input_data: dict or pd.DataFrame):
    """
    Predicts shipment risk score (1-10) and category (Low, Medium, High, Critical).
    Also derives risk factor contributions for transparency.
    """
    classifier, regressor = load_risk_models()
    
    if isinstance(input_data, dict):
        df_input = pd.DataFrame([input_data])
    else:
        df_input = input_data.copy()

    X_feat = get_feature_data(df_input)
    
    # Predict continuous score and clip to 1-10
    raw_scores = regressor.predict(X_feat)
    clipped_scores = np.clip(raw_scores, 1.0, 10.0)
    rounded_scores = np.round(clipped_scores).astype(int)
    
    # Predict category
    predicted_categories = classifier.predict(X_feat)
    
    # For single instance, calculate factor breakdown
    row = df_input.iloc[0]
    
    # Analyze contributing disruption factors
    factor_weights = {}
    weather_score = (float(row.get("weather_severity", 1)) / 5.0) * 100
    traffic_score = (float(row.get("traffic_congestion", 1)) / 5.0) * 100
    port_score = (float(row.get("port_congestion", 1)) / 5.0) * 100
    flight_score = min(100, (float(row.get("flight_delay_minutes", 0)) / 240.0) * 100)
    geopol_score = (float(row.get("geopolitical_risk", 1)) / 5.0) * 100
    hist_score = min(100, (float(row.get("historical_delay", 0)) / 6.0) * 100)

    mode = str(row.get("transportation_mode", "Road"))
    
    # Weight factors according to mode relevance
    if mode == "Road":
        factor_weights = {
            "Traffic Congestion": traffic_score * 0.35,
            "Weather Conditions": weather_score * 0.25,
            "Historical Delay": hist_score * 0.20,
            "Geopolitical Risk": geopol_score * 0.10,
            "Route Distance": min(100, float(row.get("shipment_distance", 500)) / 30.0) * 0.10
        }
    elif mode == "Air":
        factor_weights = {
            "Flight Schedule Delays": flight_score * 0.40,
            "Weather Conditions": weather_score * 0.30,
            "Geopolitical Risk": geopol_score * 0.15,
            "Historical Delay": hist_score * 0.15
        }
    elif mode == "Sea":
        factor_weights = {
            "Port Congestion": port_score * 0.40,
            "Weather & Sea State": weather_score * 0.25,
            "Geopolitical Risk": geopol_score * 0.20,
            "Historical Delay": hist_score * 0.15
        }
    else: # Rail
        factor_weights = {
            "Track / Corridor Traffic": traffic_score * 0.35,
            "Weather Conditions": weather_score * 0.30,
            "Historical Delay": hist_score * 0.20,
            "Geopolitical Risk": geopol_score * 0.15
        }

    # Normalize factor breakdown to 100%
    total_w = sum(factor_weights.values())
    if total_w > 0:
        factor_contributions = {k: round((v / total_w) * 100, 1) for k, v in factor_weights.items()}
    else:
        factor_contributions = {k: 20.0 for k in factor_weights}

    top_factor = max(factor_contributions.items(), key=lambda x: x[1])[0]

    return {
        "risk_score": int(rounded_scores[0]),
        "raw_risk_score": float(np.round(clipped_scores[0], 2)),
        "risk_category": str(predicted_categories[0]),
        "factor_contributions": factor_contributions,
        "top_factor": top_factor
    }
