import sqlite3
import os

DB_PATH = os.path.join("webapp", "predictions.db")

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT (datetime('now')),
            math_score INTEGER,
            reading_score INTEGER,
            writing_score INTEGER,
            gender TEXT,
            lunch TEXT,
            test_prep TEXT,
            parent_edu TEXT,
            race_group TEXT,
            result INTEGER
        )
    """)
    conn.commit()
    conn.close()

def insert_prediction(row: dict):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO predictions (
            math_score, reading_score, writing_score,
            gender, lunch, test_prep, parent_edu, race_group, result
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        row["math_score"], row["reading_score"], row["writing_score"],
        row["gender"], row["lunch"], row["test_prep"], row["parent_edu"], row["race_group"],
        row["result"]
    ))
    conn.commit()
    conn.close()

def fetch_predictions(limit: int = 50):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows
