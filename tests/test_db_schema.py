import sqlite3

import pytest

import date_agent.db.migrations as migrations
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
    "target_profile_updates",
    "evidence_items",
    "interaction_events",
    "insights",
    "advice_records",
    "memory_transactions",
    "pending_actions",
    "memory_summaries",
}


REQUIRED_INDEXES = {
    "idx_evidence_target_created",
    "idx_target_profile_updates_target_created",
    "idx_events_target_time",
    "idx_insights_subject",
    "idx_advice_target_created",
    "idx_advice_trigger_evidence",
    "idx_advice_outcome_evidence",
    "idx_memory_transactions_update",
    "idx_memory_transactions_target_created",
    "idx_telegram_updates_user_received",
}


@pytest.fixture
def conn(tmp_path):
    db_conn = connect(tmp_path / "state.db")
    try:
        yield db_conn
    finally:
        db_conn.close()


def _foreign_key_specs(conn, table_name):
    return {
        (row["from"], row["table"], row["to"], row["on_delete"])
        for row in conn.execute(f"PRAGMA foreign_key_list({table_name})")
    }


def _index_names(conn, table_name):
    return {
        row["name"]
        for row in conn.execute(f"PRAGMA index_list({table_name})")
    }


def test_connect_creates_file_database_with_expected_pragmas(tmp_path):
    db_path = tmp_path / "nested" / "state.db"
    conn = connect(db_path)
    try:
        assert db_path.parent.exists()
        assert db_path.exists()
        assert conn.row_factory is sqlite3.Row
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_migrate_creates_required_tables(conn):
    migrate(conn)

    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    assert REQUIRED_TABLES.issubset({row[0] for row in rows})


def test_migrate_rolls_back_failed_schema(monkeypatch, tmp_path, conn):
    bad_schema_path = tmp_path / "bad_schema.sql"
    bad_schema_path.write_text(
        """
        CREATE TABLE partial_table(id INTEGER);
        THIS IS NOT VALID SQL;
        """,
        encoding="utf-8",
    )
    monkeypatch.setattr(migrations, "SCHEMA_PATH", bad_schema_path)

    with pytest.raises(sqlite3.Error):
        migrate(conn)

    row = conn.execute(
        """
        SELECT name FROM sqlite_master
        WHERE type='table' AND name='partial_table'
        """
    ).fetchone()
    assert row is None


def test_declares_core_foreign_keys(conn):
    migrate(conn)

    assert (
        "active_target_id",
        "targets",
        "id",
        "SET NULL",
    ) in _foreign_key_specs(conn, "telegram_users")
    assert (
        "telegram_user_id",
        "telegram_users",
        "telegram_user_id",
        "SET NULL",
    ) in _foreign_key_specs(conn, "telegram_updates")
    assert (
        "target_id",
        "targets",
        "id",
        "CASCADE",
    ) in _foreign_key_specs(conn, "target_profile")
    assert (
        "target_id",
        "targets",
        "id",
        "CASCADE",
    ) in _foreign_key_specs(conn, "target_profile_updates")
    assert (
        "target_id",
        "targets",
        "id",
        "CASCADE",
    ) in _foreign_key_specs(conn, "evidence_items")
    assert (
        "target_id",
        "targets",
        "id",
        "CASCADE",
    ) in _foreign_key_specs(conn, "interaction_events")


def test_declares_core_indexes(conn):
    migrate(conn)

    actual_indexes = (
        _index_names(conn, "evidence_items")
        | _index_names(conn, "target_profile_updates")
        | _index_names(conn, "interaction_events")
        | _index_names(conn, "insights")
        | _index_names(conn, "advice_records")
        | _index_names(conn, "memory_transactions")
        | _index_names(conn, "telegram_updates")
    )
    assert REQUIRED_INDEXES.issubset(actual_indexes)


def test_core_foreign_key_delete_behaviors(conn):
    migrate(conn)

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO interaction_events(target_id, event_type, event_time, summary, created_at)
            VALUES ('missing-target', 'message', 1.0, 'missing target', 1.0)
            """
        )

    conn.execute(
        """
        INSERT INTO targets(id, alias, created_at, last_active_at)
        VALUES ('t1', 'Taylor', 1.0, 1.0)
        """
    )
    conn.execute(
        """
        INSERT INTO target_profile(target_id, updated_at)
        VALUES ('t1', 1.0)
        """
    )
    conn.execute(
        """
        INSERT INTO evidence_items(target_id, source_type, created_at)
        VALUES ('t1', 'message', 1.0)
        """
    )
    conn.execute(
        """
        INSERT INTO interaction_events(target_id, event_type, event_time, summary, created_at)
        VALUES ('t1', 'message', 1.0, 'first message', 1.0)
        """
    )
    conn.execute(
        """
        INSERT INTO telegram_users(telegram_user_id, active_target_id, created_at, updated_at)
        VALUES (123, 't1', 1.0, 1.0)
        """
    )

    conn.execute("DELETE FROM targets WHERE id = 't1'")

    assert conn.execute("SELECT COUNT(*) FROM target_profile").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM evidence_items").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM interaction_events").fetchone()[0] == 0
    active_target_id = conn.execute(
        "SELECT active_target_id FROM telegram_users WHERE telegram_user_id = 123"
    ).fetchone()[0]
    assert active_target_id is None


def test_insight_confidence_constraint(conn):
    migrate(conn)

    for bad_confidence in (-0.1, 2.0):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO insights(subject_type, subject_id, claim, confidence, evidence_ids_json, status, created_at, updated_at)
                VALUES ('target', 't1', 'bad confidence', ?, '[1]', 'active', 1.0, 1.0)
                """,
                (bad_confidence,),
            )

    for confidence in (0.0, 0.5, 1.0):
        conn.execute(
            """
            INSERT INTO insights(subject_type, subject_id, claim, confidence, evidence_ids_json, status, created_at, updated_at)
            VALUES ('target', 't1', 'valid confidence', ?, '[1]', 'active', 1.0, 1.0)
            """,
            (confidence,),
        )
