"""
LogiAI - Preprocessing Pipeline
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from utils.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, FEATURE_COLUMNS

def create_preprocessor():
    """
    Creates a scikit-learn ColumnTransformer for standard preprocessing
    across training and real-time inference.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor

def get_feature_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts only safe prediction features, strictly avoiding target leakage.
    Ensures input dataframe contains all required feature columns.
    """
    df_clean = df.copy()
    for col in NUMERICAL_FEATURES:
        if col not in df_clean.columns:
            df_clean[col] = 1.0
        else:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(1.0)

    for col in CATEGORICAL_FEATURES:
        if col not in df_clean.columns:
            df_clean[col] = "Road" if col == "transportation_mode" else "Clear"
        else:
            df_clean[col] = df_clean[col].astype(str).fillna("Unknown")

    return df_clean[FEATURE_COLUMNS]
