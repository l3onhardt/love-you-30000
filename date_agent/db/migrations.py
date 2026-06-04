from pathlib import Path
import sqlite3


SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def migrate(conn: sqlite3.Connection) -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    try:
        conn.executescript(f"BEGIN;\n{schema}\nCOMMIT;")
    except sqlite3.Error:
        conn.rollback()
        raise
