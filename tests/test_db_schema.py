import sqlite3

import pytest

from date_agent.db.connection import connect
from date_agent.db.migrations import migrate


REQUIRED_TABLES = {
    "telegram_users",
    "telegram_updates",
    "app_config",
    "user_profile",
    "user_profile_evidence",
    "targets",
    "target_profile",
    "evidence_items",
    "interaction_events",
    "insights",
    "advice_records",
    "memory_transactions",
    "pending_actions",
    "memory_summaries",
}


def test_migrate_creates_required_tables(tmp_path):
    db_path = tmp_path / "state.db"
    conn = connect(db_path)

    migrate(conn)

    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    assert REQUIRED_TABLES.issubset({row[0] for row in rows})


def test_insight_confidence_constraint(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO insights(subject_type, subject_id, claim, confidence, evidence_ids_json, status, created_at, updated_at)
            VALUES ('target', 't1', 'bad confidence', 2.0, '[1]', 'active', 1.0, 1.0)
            """
        )
