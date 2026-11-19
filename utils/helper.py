"""
LogiAI - Helper Functions and Utilities
"""
import datetime
import pandas as pd
import numpy as np

def get_risk_category(score: float) -> str:
    """Categorizes a numeric risk score (1-10) into discrete risk tier."""
    if score >= 9:
        return "Critical Risk"
    elif score >= 8:
        return "High Risk"
    elif score >= 4:
        return "Medium Risk"
    else:
        return "Low Risk"

def get_risk_badge(score: float, category: str = None) -> str:
    """Returns HTML badge for risk score and level."""
    if not category:
        category = get_risk_category(score)
        
    cat_lower = category.lower()
    if "critical" in cat_lower:
        cls = "badge-critical"
    elif "high" in cat_lower:
        cls = "badge-high"
    elif "medium" in cat_lower:
        cls = "badge-medium"
    else:
        cls = "badge-low"
        
    return f'<span class="badge {cls}">{score:.0f}/10 • {category}</span>'

def get_sla_badge(sla_breach: int) -> str:
    """Returns HTML badge for SLA status."""
    if sla_breach == 1 or sla_breach is True or str(sla_breach).lower() in ["1", "breach", "true"]:
        return '<span class="badge badge-breach">⚠️ At Risk / Breach</span>'
    return '<span class="badge badge-ontrack">✓ On Track</span>'

def get_mode_icon(mode: str) -> str:
    """Returns transport mode icon."""
    mode_map = {
        "Road": "🚛 Road Freight",
        "Air": "✈️ Air Cargo",
        "Sea": "🚢 Ocean Freight",
        "Rail": "🚆 Rail Intermodal"
    }
    return mode_map.get(mode, f"📦 {mode}")

def get_weather_icon(condition: str) -> str:
    """Returns weather condition icon."""
    weather_map = {
        "Clear": "☀️ Clear",
        "Rain": "🌧️ Rain",
        "Heavy Rain": "⛈️ Heavy Rain",
        "Storm": "🌪️ Storm",
        "Snow": "❄️ Snow",
        "Fog": "🌫️ Fog"
    }
    return weather_map.get(condition, condition)

def calculate_kpis(df: pd.DataFrame):
    """
    Calculates the 5 key dashboard metrics dynamically from the dataframe.
    """
    if df is None or len(df) == 0:
        return {
            "total_shipments": 0,
            "high_risk": 0,
            "medium_risk": 0,
            "low_risk": 0,
            "sla_breaches": 0,
            "high_risk_pct": 0,
            "med_risk_pct": 0,
            "low_risk_pct": 0,
            "sla_breach_pct": 0
        }

    total = len(df)
    
    # Risk scores: 8-10 is high/critical, 4-7 is medium, 1-3 is low
    high_risk = len(df[df["risk_score"] >= 8])
    medium_risk = len(df[(df["risk_score"] >= 4) & (df["risk_score"] < 8)])
    low_risk = len(df[df["risk_score"] < 4])
    
    # SLA Breaches
    sla_breaches = len(df[df["sla_breach"] == 1])

    return {
        "total_shipments": total,
        "high_risk": high_risk,
        "medium_risk": medium_risk,
        "low_risk": low_risk,
        "sla_breaches": sla_breaches,
        "high_risk_pct": round((high_risk / total) * 100, 1) if total > 0 else 0,
        "med_risk_pct": round((medium_risk / total) * 100, 1) if total > 0 else 0,
        "low_risk_pct": round((low_risk / total) * 100, 1) if total > 0 else 0,
        "sla_breach_pct": round((sla_breaches / total) * 100, 1) if total > 0 else 0
    }
