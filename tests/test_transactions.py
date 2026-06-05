import json
import sqlite3

import pytest

from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.db.transactions import MemoryTransaction


@pytest.fixture
def conn(tmp_path):
    db_conn = connect(tmp_path / "state.db")
    migrate(db_conn)
    try:
        yield db_conn
    finally:
        db_conn.close()


def test_undo_reverts_created_evidence(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    try:
        repo = Repository(conn)
        target = repo.create_target("target-a")

        with MemoryTransaction(
            conn, target_id=target.id, transaction_type="evidence_ingest"
        ) as tx:
            item = repo.add_evidence(
                target_id=target.id,
                source_type="chat_text",
                raw_content="hello",
                commit=False,
            )
            tx.record_created("evidence_items", item.id)

        tx.undo_latest()

        assert repo.list_evidence_for_target(target.id) == []
    finally:
        conn.close()


def test_undo_restores_updated_evidence_facts(conn):
    repo = Repository(conn)
    target = repo.create_target("target-a")
    item = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="hello",
    )
    before = {
        "extracted_facts_json": conn.execute(
            "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
            (item.id,),
        ).fetchone()["extracted_facts_json"]
    }

    with MemoryTransaction(
        conn, target_id=target.id, transaction_type="advice"
    ) as tx:
        conn.execute(
            """
            UPDATE evidence_items
            SET extracted_facts_json = ?
            WHERE id = ?
            """,
            (json.dumps([{"text": "hello"}]), item.id),
        )
        tx.record_updated("evidence_items", item.id, before)

    MemoryTransaction(conn, transaction_type="undo").undo_latest()

    row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (item.id,),
    ).fetchone()
    assert row["extracted_facts_json"] == "[]"


def test_undo_reverts_new_user_profile_intro(conn):
    repo = Repository(conn)

    with MemoryTransaction(conn, transaction_type="user_profile") as tx:
        result = repo.save_user_profile_intro(
            "I am 29 and want grounded dating advice.",
            commit=False,
        )
        tx.record_created("user_profile", result.profile.id)
        tx.record_created("user_profile_evidence", result.evidence_id)

    MemoryTransaction(conn, transaction_type="undo").undo_latest()

    assert repo.get_user_profile() is None
    assert conn.execute("SELECT COUNT(*) FROM user_profile_evidence").fetchone()[0] == 0


def test_undo_restores_updated_user_profile_intro(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro("I am a quiet engineer.")

    with MemoryTransaction(conn, transaction_type="user_profile") as tx:
        result = repo.save_user_profile_intro(
            "I prefer direct but warm coaching.",
            commit=False,
        )
        tx.record_updated(
            "user_profile",
            result.profile.id,
            result.previous_profile_snapshot,
        )
        tx.record_created("user_profile_evidence", result.evidence_id)

    MemoryTransaction(conn, transaction_type="undo").undo_latest()

    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.summary == "I am a quiet engineer."
    assert profile.voice_samples == ["I am a quiet engineer."]
    evidence_rows = conn.execute(
        """
        SELECT raw_content
        FROM user_profile_evidence
        ORDER BY id
        """
    ).fetchall()
    assert [row["raw_content"] for row in evidence_rows] == [
        "I am a quiet engineer."
    ]


def test_undo_restores_updated_target_profile_and_strategy(conn):
    repo = Repository(conn)
    target = repo.create_target("target-a")
    profile_before = repo.get_target_profile_snapshot(target.id)
    target_before = repo.get_target_snapshot(target.id)

    with MemoryTransaction(
        conn,
        target_id=target.id,
        transaction_type="target_profile",
    ) as tx:
        repo.update_target_profile(
            target.id,
            structured_profile={
                "summary": "She replies warmly but slowly.",
                "identity": {"source": "Douyin"},
                "relationship_context": {},
                "communication_style": [],
                "interest_signals": ["warm reply"],
                "hesitation_signals": [],
                "preferences": {},
                "boundaries_and_taboo": [],
                "match_assessment": {},
                "risk_summary": "",
                "open_questions": [],
                "current_strategy": "Keep rapport light.",
                "evidence_refs": ["current_input"],
            },
            commit=False,
        )
        tx.record_updated("target_profile", target.id, profile_before)
        tx.record_updated("targets", target.id, target_before)

    MemoryTransaction(conn, transaction_type="undo").undo_latest()

    profile = repo.get_target_profile(target.id)
    restored_target = repo.get_target(target.id)
    assert profile.summary == ""
    assert profile.interest_signals == []
    assert restored_target.current_strategy is None


def test_context_manager_rollback_on_exception_leaves_no_transaction(conn):
    repo = Repository(conn)
    target = repo.create_target("target-a")

    with pytest.raises(RuntimeError):
        with MemoryTransaction(
            conn, target_id=target.id, transaction_type="evidence_ingest"
        ) as tx:
            item = repo.add_evidence(
                target_id=target.id,
                source_type="chat_text",
                raw_content="hello",
                commit=False,
            )
            tx.record_created("evidence_items", item.id)
            raise RuntimeError("ingest failed")

    assert repo.list_evidence_for_target(target.id) == []
    assert conn.execute("SELECT COUNT(*) FROM memory_transactions").fetchone()[0] == 0


def test_undo_latest_with_no_active_transactions_is_no_op(conn):
    MemoryTransaction(conn, transaction_type="evidence_ingest").undo_latest()

    assert conn.execute("SELECT COUNT(*) FROM memory_transactions").fetchone()[0] == 0


def test_undo_latest_marks_transaction_reverted(conn):
    repo = Repository(conn)
    target = repo.create_target("target-a")

    with MemoryTransaction(
        conn, target_id=target.id, transaction_type="evidence_ingest"
    ) as tx:
        item = repo.add_evidence(
            target_id=target.id,
            source_type="chat_text",
            raw_content="hello",
            commit=False,
        )
        tx.record_created("evidence_items", item.id)

    tx.undo_latest()

    row = conn.execute(
        "SELECT status, reverted_at FROM memory_transactions WHERE id = ?",
        (tx.id,),
    ).fetchone()
    assert row["status"] == "reverted"
    assert isinstance(row["reverted_at"], float)


def test_exit_rolls_back_body_writes_when_transaction_record_fails(conn):
    repo = Repository(conn)
    target = repo.create_target("target-a")

    with pytest.raises(sqlite3.IntegrityError):
        with MemoryTransaction(
            conn,
            target_id="missing-target",
            transaction_type="evidence_ingest",
        ) as tx:
            item = repo.add_evidence(
                target_id=target.id,
                source_type="chat_text",
                raw_content="hello",
                commit=False,
            )
            tx.record_created("evidence_items", item.id)

    assert repo.list_evidence_for_target(target.id) == []
    assert (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM memory_transactions
            WHERE status = 'active'
            """
        ).fetchone()[0]
        == 0
    )
    assert conn.in_transaction is False


def test_undo_latest_rolls_back_partial_delete_when_revert_fails(conn):
    repo = Repository(conn)
    target = repo.create_target("target-a")
    item = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="hello",
    )
    conn.execute(
        """
        INSERT INTO memory_transactions(
          target_id, transaction_type, created_rows_json, updated_rows_json,
          status, created_at
        )
        VALUES (?, ?, ?, '[]', 'active', ?)
        """,
        (
            target.id,
            "evidence_ingest",
            json.dumps(
                [
                    {"table": "unsupported_table", "id": 1},
                    {"table": "evidence_items", "id": item.id},
                ]
            ),
            1.0,
        ),
    )
    conn.commit()

    with pytest.raises(ValueError):
        MemoryTransaction(conn, transaction_type="evidence_ingest").undo_latest()

    assert repo.list_evidence_for_target(target.id) == [item]
    row = conn.execute(
        """
        SELECT status
        FROM memory_transactions
        WHERE status = 'active'
        """
    ).fetchone()
    assert row["status"] == "active"
    assert conn.in_transaction is False


def test_enter_rejects_existing_sqlite_transaction(conn):
    conn.execute("BEGIN")

    try:
        with pytest.raises(RuntimeError, match="active sqlite transaction"):
            with MemoryTransaction(conn, transaction_type="evidence_ingest"):
                pass
    finally:
        conn.rollback()
