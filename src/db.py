"""Store complaints and cases. Uses MySQL when MYSQL_HOST is set, otherwise a local SQLite file.

Both understand the same simple SQL. Only the placeholder (%s or ?) and the automatic id differ.
"""
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

from config import DATA

load_dotenv()
MYSQL = bool(os.environ.get("MYSQL_HOST"))
AUTO_ID = "INT PRIMARY KEY AUTO_INCREMENT" if MYSQL else "INTEGER PRIMARY KEY AUTOINCREMENT"

TABLES = [
    """CREATE TABLE IF NOT EXISTS complaints (
        complaint_id INT PRIMARY KEY, date_received DATE NOT NULL, category VARCHAR(30) NOT NULL,
        issue VARCHAR(200), text TEXT NOT NULL, response VARCHAR(50))""",
    f"""CREATE TABLE IF NOT EXISTS cases (
        case_id {AUTO_ID}, created_at DATETIME NOT NULL, text TEXT NOT NULL, category VARCHAR(30) NOT NULL,
        relief_chance FLOAT NOT NULL, priority VARCHAR(10) NOT NULL, draft TEXT NOT NULL, policies TEXT NOT NULL,
        status VARCHAR(10) NOT NULL DEFAULT 'waiting', final_reply TEXT, staff VARCHAR(50), decided_at DATETIME)""",
]


@contextmanager
def connect():
    if MYSQL:
        import mysql.connector
        con = mysql.connector.connect(host=os.environ["MYSQL_HOST"], user=os.environ["MYSQL_USER"],
                                      password=os.environ["MYSQL_PASSWORD"], database=os.environ["MYSQL_DATABASE"])
    else:
        con = sqlite3.connect(os.environ.get("SQLITE_FILE", DATA / "resolveiq.db"))
    try:
        yield con
        con.commit()
    finally:
        con.close()


def run(sql, values=()):
    """Run one statement. Values are always passed separately, which prevents SQL injection."""
    with connect() as con:
        cur = con.cursor()
        cur.execute(sql if MYSQL else sql.replace("%s", "?"), values)
        if cur.description:
            names = [c[0] for c in cur.description]
            return [dict(zip(names, row)) for row in cur.fetchall()]
        return cur.lastrowid


def setup():
    """Create the tables and load the demo complaints once."""
    for table in TABLES:
        run(table)
    if run("SELECT COUNT(*) AS n FROM complaints")[0]["n"] == 0:
        load_complaints(DATA / "demo_complaints.csv")


def load_complaints(path):
    df = pd.read_csv(path)[["complaint_id", "date_received", "category", "issue", "text", "response"]]
    df["text"] = df["text"].str[:15000]
    rows = [tuple(None if pd.isna(v) else v for v in r) for r in df.astype(object).itertuples(index=False)]
    sql = "INSERT INTO complaints VALUES (%s, %s, %s, %s, %s, %s)"
    with connect() as con:
        cur = con.cursor()
        cur.execute("DELETE FROM complaints")
        for i in range(0, len(rows), 1000):         # in parts: MySQL limits the size of one message
            cur.executemany(sql if MYSQL else sql.replace("%s", "?"), rows[i:i + 1000])
    print("loaded", len(rows), "complaints")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def add_case(text, category, relief_chance, priority, draft, policies):
    return run("""INSERT INTO cases (created_at, text, category, relief_chance, priority, draft, policies)
                  VALUES (%s, %s, %s, %s, %s, %s, %s)""",
               (now(), text, category, relief_chance, priority, draft, policies))


def get_case(case_id):
    rows = run("SELECT * FROM cases WHERE case_id = %s", (case_id,))
    return rows[0] if rows else None


def list_cases(status):
    """High priority first, then the oldest."""
    return run("""SELECT * FROM cases WHERE status = %s
                  ORDER BY CASE WHEN priority = 'high' THEN 0 ELSE 1 END, created_at""", (status,))


def decide(case_id, status, final_reply, staff):
    """Approve or reject a case. Works only once, while the case is still waiting."""
    case = get_case(case_id)
    if not case or case["status"] != "waiting":
        return False
    run("""UPDATE cases SET status = %s, final_reply = %s, staff = %s, decided_at = %s
           WHERE case_id = %s AND status = 'waiting'""", (status, final_reply, staff, now(), case_id))
    return True


def category_stats():
    return run("""SELECT category, COUNT(*) AS complaints,
                  ROUND(100.0 * SUM(CASE WHEN response = 'Closed with monetary relief' THEN 1 ELSE 0 END) / COUNT(*), 1)
                      AS percent_money_back
                  FROM complaints GROUP BY category ORDER BY complaints DESC""")


if __name__ == "__main__":          # python src/db.py : load the full 50,000 rows
    setup()
    load_complaints(DATA / "complaints.csv")
    print(pd.DataFrame(category_stats()).to_string(index=False))
