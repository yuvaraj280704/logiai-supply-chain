"""
LogiAI - Authentication & User Management Module (CSV-Based)
"""
import os
import hashlib
import secrets
import pandas as pd
from datetime import datetime
from pathlib import Path
from utils.config import DATA_DIR

USERS_CSV_PATH = DATA_DIR / "users.csv"

def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    """Hashes a password with a cryptographic salt using SHA-256."""
    if not salt:
        salt = secrets.token_hex(16)
    salted = (salt + password).encode('utf-8')
    pwd_hash = hashlib.sha256(salted).hexdigest()
    return pwd_hash, salt

def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """Verifies a plain password against the stored salt and SHA-256 hash."""
    computed_hash, _ = hash_password(password, salt=salt)
    return secrets.compare_digest(computed_hash, stored_hash)

def init_users_file():
    """Initializes users.csv with default demo accounts if not present."""
    if not os.path.exists(USERS_CSV_PATH):
        # Default seeded enterprise accounts
        demo_users = [
            {
                "username": "admin",
                "full_name": "Yuvaraj (Director)",
                "email": "director@logiai.internal",
                "role": "Supply Chain Ops Director",
                "password": "admin"
            },
            {
                "username": "dispatcher",
                "full_name": "Marcus Vance",
                "email": "m.vance@logiai.internal",
                "role": "Chief Dispatch Officer",
                "password": "dispatch123"
            },
            {
                "username": "analyst",
                "full_name": "Elena Rostova",
                "email": "e.rostova@logiai.internal",
                "role": "Risk & Compliance Analyst",
                "password": "analyst123"
            }
        ]

        records = []
        for u in demo_users:
            pwd_hash, salt = hash_password(u["password"])
            records.append({
                "username": u["username"],
                "password_hash": pwd_hash,
                "salt": salt,
                "full_name": u["full_name"],
                "email": u["email"],
                "role": u["role"],
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "last_login": "Never"
            })

        df = pd.DataFrame(records)
        os.makedirs(os.path.dirname(USERS_CSV_PATH), exist_ok=True)
        df.to_csv(USERS_CSV_PATH, index=False)
        return df
    else:
        try:
            return pd.read_csv(USERS_CSV_PATH, dtype=str).fillna("")
        except Exception:
            # If corrupted, re-seed
            os.remove(USERS_CSV_PATH)
            return init_users_file()

def load_users() -> pd.DataFrame:
    """Loads users dataframe as strings."""
    if os.path.exists(USERS_CSV_PATH):
        return pd.read_csv(USERS_CSV_PATH, dtype=str).fillna("")
    return init_users_file()

def authenticate_user(username: str, password: str):
    """
    Authenticates a user against users.csv.
    Returns user dict on success, None on failure.
    """
    df = load_users()
    username_clean = str(username).strip().lower()

    matches = df[df["username"].str.lower() == username_clean]
    if matches.empty:
        return None

    user_row = matches.iloc[0]
    stored_hash = str(user_row["password_hash"])
    salt = str(user_row["salt"])

    if verify_password(password, stored_hash, salt):
        # Update last_login
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df.loc[df["username"].str.lower() == username_clean, "last_login"] = now_str
        df.to_csv(USERS_CSV_PATH, index=False)

        return {
            "username": user_row["username"],
            "full_name": user_row["full_name"],
            "email": user_row["email"],
            "role": user_row["role"],
            "last_login": now_str
        }
    return None

def register_user(username: str, password: str, full_name: str, email: str, role: str) -> tuple[bool, str]:
    """Registers a new user into users.csv."""
    username_clean = str(username).strip().lower()
    if not username_clean or len(username_clean) < 3:
        return False, "Username must be at least 3 characters."
    if not password or len(password) < 4:
        return False, "Password must be at least 4 characters."
    if not full_name:
        return False, "Please enter your full name."

    df = load_users()
    if not df[df["username"].str.lower() == username_clean].empty:
        return False, "Username already exists. Please choose another."

    pwd_hash, salt = hash_password(password)
    new_user = {
        "username": username_clean,
        "password_hash": pwd_hash,
        "salt": salt,
        "full_name": full_name.strip(),
        "email": email.strip() if email else f"{username_clean}@logiai.internal",
        "role": role if role else "Logistics Operator",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "last_login": "Never"
    }

    df_new = pd.concat([df, pd.DataFrame([new_user])], ignore_index=True)
    df_new.to_csv(USERS_CSV_PATH, index=False)
    return True, f"Account for '{username_clean}' created successfully!"
