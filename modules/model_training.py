"""
LogiAI - Multi-Model Training and Evaluation Module
Trains 4 distinct AI Machine Learning models DIRECTLY FROM SQLITE DATABASE:
1. Risk Classifier (Low, Medium, High, Critical)
2. Risk Regressor (Numerical 1-10 Risk Score)
3. SLA Predictor (Binary Breach / On Track)
4. AI Solution & Asset Recommender (Predicts Alternative Route, Plane, Port, or Modal Shift)
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)
from utils.config import (
    RISK_CLASSIFIER_PATH, RISK_REGRESSOR_PATH, SLA_PREDICTOR_PATH, SOLUTION_RECOMMENDER_PATH,
    MODEL_METRICS_PATH
)
from modules.preprocessing import create_preprocessor, get_feature_data
from modules.db_manager import get_training_dataset_from_db
from utils.helper import get_risk_category

def map_risk_level(score):
    """Maps 1-10 numerical score into risk classes."""
    return get_risk_category(score)

def train_all_models(df: pd.DataFrame = None):
    """
    Trains all four AI models using Pipeline with ColumnTransformer DIRECTLY FROM SQLITE DATABASE:
    1. Risk Classifier (Random Forest)
    2. Risk Regressor (Random Forest)
    3. SLA Predictor (Random Forest)
    4. AI Solution & Asset Recommender (Random Forest)
    """
    # Always retrieve verified dataset directly from the 3 SQLite databases
    df = get_training_dataset_from_db()

    print(f"Training 4 AI models directly from SQLite database ({len(df)} records from shipments.db, risk_analysis.db, ai_solutions.db)...")
    
    # Feature matrix X (Safe features without target leakage)
    X = get_feature_data(df)
    
    # Target variables queried from the separate databases
    y_reg = df["risk_score"].values
    y_cls = np.array([map_risk_level(s) for s in y_reg])
    y_sla = df["sla_breach"].values.astype(int)
    y_sol = df["recommended_action_type"].values.astype(str)

    # Train / Test split (80/20)
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y_sla)

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_reg_train, y_reg_test = y_reg[train_idx], y_reg[test_idx]
    y_cls_train, y_cls_test = y_cls[train_idx], y_cls[test_idx]
    y_sla_train, y_sla_test = y_sla[train_idx], y_sla[test_idx]
    y_sol_train, y_sol_test = y_sol[train_idx], y_sol[test_idx]

    # --- 1. RISK CATEGORY CLASSIFIER ---
    preprocessor_cls = create_preprocessor()
    risk_classifier = Pipeline(steps=[
        ("preprocessor", preprocessor_cls),
        ("classifier", RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42))
    ])
    risk_classifier.fit(X_train, y_cls_train)
    y_cls_pred = risk_classifier.predict(X_test)

    labels_order = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
    cls_acc = accuracy_score(y_cls_test, y_cls_pred)
    cls_prec = precision_score(y_cls_test, y_cls_pred, average="weighted", zero_division=0)
    cls_rec = recall_score(y_cls_test, y_cls_pred, average="weighted", zero_division=0)
    cls_f1 = f1_score(y_cls_test, y_cls_pred, average="weighted", zero_division=0)
    cm_cls = confusion_matrix(y_cls_test, y_cls_pred, labels=labels_order).tolist()

    # --- 2. RISK SCORE REGRESSOR ---
    preprocessor_reg = create_preprocessor()
    risk_regressor = Pipeline(steps=[
        ("preprocessor", preprocessor_reg),
        ("regressor", RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42))
    ])
    risk_regressor.fit(X_train, y_reg_train)
    y_reg_pred = risk_regressor.predict(X_test)

    reg_mae = mean_absolute_error(y_reg_test, y_reg_pred)
    reg_rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
    reg_r2 = r2_score(y_reg_test, y_reg_pred)

    # --- 3. SLA BREACH PREDICTOR ---
    preprocessor_sla = create_preprocessor()
    sla_predictor = Pipeline(steps=[
        ("preprocessor", preprocessor_sla),
        ("classifier", RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42))
    ])
    sla_predictor.fit(X_train, y_sla_train)
    y_sla_pred = sla_predictor.predict(X_test)

    sla_acc = accuracy_score(y_sla_test, y_sla_pred)
    sla_prec = precision_score(y_sla_test, y_sla_pred, zero_division=0)
    sla_rec = recall_score(y_sla_test, y_sla_pred, zero_division=0)
    sla_f1 = f1_score(y_sla_test, y_sla_pred, zero_division=0)
    cm_sla = confusion_matrix(y_sla_test, y_sla_pred).tolist()

    # --- 4. AI SOLUTION & ASSET RECOMMENDER (MODEL 4) ---
    preprocessor_sol = create_preprocessor()
    solution_recommender = Pipeline(steps=[
        ("preprocessor", preprocessor_sol),
        ("classifier", RandomForestClassifier(n_estimators=130, max_depth=12, random_state=42))
    ])
    solution_recommender.fit(X_train, y_sol_train)
    y_sol_pred = solution_recommender.predict(X_test)

    sol_labels = sorted(list(set(y_sol)))
    sol_acc = accuracy_score(y_sol_test, y_sol_pred)
    sol_prec = precision_score(y_sol_test, y_sol_pred, average="weighted", zero_division=0)
    sol_rec = recall_score(y_sol_test, y_sol_pred, average="weighted", zero_division=0)
    sol_f1 = f1_score(y_sol_test, y_sol_pred, average="weighted", zero_division=0)
    cm_sol = confusion_matrix(y_sol_test, y_sol_pred, labels=sol_labels).tolist()

    # Save models using Joblib
    os.makedirs(os.path.dirname(RISK_CLASSIFIER_PATH), exist_ok=True)
    joblib.dump(risk_classifier, RISK_CLASSIFIER_PATH)
    joblib.dump(risk_regressor, RISK_REGRESSOR_PATH)
    joblib.dump(sla_predictor, SLA_PREDICTOR_PATH)
    joblib.dump(solution_recommender, SOLUTION_RECOMMENDER_PATH)

    # Save metrics JSON with SQLite database source attribution
    metrics = {
        "status": "Trained from SQLite Database (shipments.db + risk_analysis.db + ai_solutions.db)",
        "database_source": "SQLite Relational Store",
        "train_size": len(X_train),
        "test_size": len(X_test),
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "risk_classifier": {
            "accuracy": round(cls_acc, 4),
            "precision": round(cls_prec, 4),
            "recall": round(cls_rec, 4),
            "f1_score": round(cls_f1, 4),
            "confusion_matrix": cm_cls,
            "labels": labels_order
        },
        "risk_regressor": {
            "mae": round(reg_mae, 4),
            "rmse": round(reg_rmse, 4),
            "r2_score": round(reg_r2, 4)
        },
        "sla_predictor": {
            "accuracy": round(sla_acc, 4),
            "precision": round(sla_prec, 4),
            "recall": round(sla_rec, 4),
            "f1_score": round(sla_f1, 4),
            "confusion_matrix": cm_sla,
            "labels": ["No Breach", "SLA Breach"]
        },
        "solution_recommender": {
            "accuracy": round(sol_acc, 4),
            "precision": round(sol_prec, 4),
            "recall": round(sol_rec, 4),
            "f1_score": round(sol_f1, 4),
            "confusion_matrix": cm_sol,
            "labels": sol_labels
        }
    }

    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Successfully trained all 4 AI models directly from SQLite database.")
    return metrics

def load_metrics():
    """Loads metrics dictionary from JSON."""
    if os.path.exists(MODEL_METRICS_PATH):
        try:
            with open(MODEL_METRICS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def check_or_train_models():
    """Ensures all 4 models exist; if not, triggers training directly from SQLite."""
    models_exist = (
        os.path.exists(RISK_CLASSIFIER_PATH) and
        os.path.exists(RISK_REGRESSOR_PATH) and
        os.path.exists(SLA_PREDICTOR_PATH) and
        os.path.exists(SOLUTION_RECOMMENDER_PATH) and
        os.path.exists(MODEL_METRICS_PATH)
    )
    if not models_exist:
        return train_all_models()
    return load_metrics()
