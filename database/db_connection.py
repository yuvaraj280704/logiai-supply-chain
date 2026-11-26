"""
LogiAI - Physical SQLite Database Connection Manager
Primary Database: database/logiai.db
Provides robust, thread-safe SQLite connection management for local storage,
transaction safety, foreign key enforcement, and connection pooling helpers.
"""
import sqlite3
import os
from pathlib import Path
from contextlib import contextmanager

# Resolve absolute path to ensure persistence regardless of execution directory
DB_DIR = Path(__file__).resolve().parent
PRIMARY_DB_PATH = DB_DIR / "logiai.db"

def get_db_path() -> Path:
    """Returns the absolute Path object to logiai.db."""
    return PRIMARY_DB_PATH

def get_db_connection(timeout: float = 30.0) -> sqlite3.Connection:
    """
    Returns an active, configured SQLite connection to database/logiai.db.
    Enforces:
    - Foreign key constraints (PRAGMA foreign_keys = ON)
    - Thread safety for Streamlit multi-threading (check_same_thread = False)
    - Row factory for dictionary-like column access
    - Write-Ahead Logging (WAL) for high concurrency
    """
    # Ensure parent directory exists
    PRIMARY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(
        str(PRIMARY_DB_PATH),
        timeout=timeout,
        check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    
    # Enforce SQLite foreign keys and WAL mode for high performance
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
    except Exception:
        pass
        
    return conn

@contextmanager
def get_connection(timeout: float = 30.0):
    """
    Context manager for atomic database operations and transactions.
    Automatically commits on normal completion or rolls back if an exception occurs.
    Usage:
        with get_connection() as conn:
            conn.execute("INSERT INTO ...")
    """
    conn = get_db_connection(timeout=timeout)
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

def check_database_status() -> dict:
    """Returns real-time physical database metadata and disk metrics."""
    exists = PRIMARY_DB_PATH.exists()
    size_bytes = PRIMARY_DB_PATH.stat().st_size if exists else 0
    size_kb = round(size_bytes / 1024, 2)
    size_mb = round(size_bytes / (1024 * 1024), 2)
    
    return {
        "exists": exists,
        "path": str(PRIMARY_DB_PATH),
        "filename": PRIMARY_DB_PATH.name,
        "size_bytes": size_bytes,
        "size_kb": size_kb,
        "size_mb": size_mb,
        "is_writable": os.access(str(PRIMARY_DB_PATH.parent), os.W_OK)
    }
