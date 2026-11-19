"""
LogiAI - SLA Breach Prediction Module
"""
import joblib
import numpy as np
import pandas as pd
from utils.config import SLA_PREDICTOR_PATH
from modules.preprocessing import get_feature_data

def load_sla_model():
    """Loads the trained SLA breach classifier."""
    return joblib.load(SLA_PREDICTOR_PATH)

def predict_sla_breach(input_data: dict or pd.DataFrame):
    """
    Predicts whether a shipment will breach its SLA along with calibrated probability.
    """
    model = load_sla_model()

    if isinstance(input_data, dict):
        df_input = pd.DataFrame([input_data])
    else:
        df_input = input_data.copy()

    X_feat = get_feature_data(df_input)

    # Predictions
    preds = model.predict(X_feat)
    probs = model.predict_proba(X_feat)

    # Class 1 is Breach
    # Get index of class 1 if classes are [0, 1]
    classes = list(model.classes_)
    idx_breach = classes.index(1) if 1 in classes else 1
    
    breach_prob = float(probs[0][idx_breach])
    is_breach = int(preds[0]) == 1

    # Estimate delay days based on input parameters and expected delivery days
    row = df_input.iloc[0]
    expected_days = float(row.get("expected_delivery_days", 3))
    
    # Calculate an estimated delay range
    if not is_breach and breach_prob < 0.35:
        est_delay_str = "0 days (On Schedule)"
        delay_days = 0
    elif breach_prob < 0.60:
        delay_days = max(1, int(round(expected_days * 0.20)))
        est_delay_str = f"~{delay_days} day(s) possible delay"
    elif breach_prob < 0.85:
        delay_days = max(2, int(round(expected_days * 0.40)))
        est_delay_str = f"~{delay_days} - {delay_days + 1} days delay likely"
    else:
        delay_days = max(3, int(round(expected_days * 0.65)))
        est_delay_str = f"~{delay_days} - {delay_days + 2} days severe delay"

    return {
        "sla_breach": is_breach,
        "sla_status": "SLA Breach" if is_breach else "On Track",
        "breach_probability": round(breach_prob * 100, 1),
        "estimated_delay_days": delay_days,
        "estimated_delay_text": est_delay_str
    }
