"""
LogiAI - Driver Performance Analytics & Rating Engine
Primary SQLite Store: database/logiai.db (Tables: drivers, driver_deliveries)
Calculates real-world performance metrics from actual verified delivery outcomes:
- Total deliveries completed
- Successful on-time deliveries
- Delayed deliveries
- On-time delivery compliance percentage
- Safety, reliability rating & distance logged
"""
import pandas as pd
import numpy as np
from database.db_operations import get_driver_performance_metrics

def calculate_driver_ratings() -> pd.DataFrame:
    """
    Computes empirical driver performance scores based on actual delivery logs.
    Ratings:
    - 5 Stars: >= 92% On-time compliance & > 5 deliveries
    - 4 Stars: >= 85% On-time compliance
    - 3 Stars: >= 75% On-time compliance
    - 2 Stars: < 75% On-time compliance
    """
    df = get_driver_performance_metrics()
    if df.empty:
        return df
        
    ratings = []
    badges = []
    for _, row in df.iterrows():
        rate = float(row.get("on_time_rate_pct", 95.0))
        total = int(row.get("total_deliveries", 0))
        
        if total >= 5 and rate >= 92.0:
            ratings.append("⭐⭐⭐⭐⭐ (Elite Top-Tier)")
            badges.append("🥇 Top Performer")
        elif rate >= 85.0:
            ratings.append("⭐⭐⭐⭐ (Reliable Standard)")
            badges.append("🥈 Certified Reliable")
        elif rate >= 75.0:
            ratings.append("⭐⭐⭐ (Needs Coaching)")
            badges.append("🥉 Acceptable")
        else:
            ratings.append("⭐⭐ (High Delay Risk)")
            badges.append("⚠️ Audit Required")
            
    df["performance_rating"] = ratings
    df["status_badge"] = badges
    return df
