import sqlite3
from pathlib import Path

# NOTE: new file name on purpose. The old sales app used "streamlit_predictions.db"
# with a different table layout, so it must not be reused here.
DB_PATH = Path(__file__).resolve().parent / "ransomware_predictions.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            features_json TEXT NOT NULL,
            probability REAL NOT NULL,
            threshold REAL NOT NULL,
            prediction TEXT NOT NULL
        )
        """)
        conn.commit()


def insert_prediction(
    created_at: str,
    features_json: str,
    probability: float,
    threshold: float,
    prediction: str,
):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions "
            "(created_at, features_json, probability, threshold, prediction) "
            "VALUES (?, ?, ?, ?, ?)",
            (created_at, features_json, probability, threshold, prediction),
        )
        conn.commit()


def fetch_latest(limit: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "SELECT id, created_at, features_json, probability, threshold, prediction "
            "FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return cur.fetchall()
