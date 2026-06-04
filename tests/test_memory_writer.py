import json
import sqlite3

import pytest

from date_agent.agent.memory_writer import MemoryWriter
from date_agent.agent.output import AgentOutput
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository


def valid_output_payload():
    return {
        "facts": [{"text": "She said next week is easier.", "evidence_ref": "1"}],
        "inferences": [
            {
                "claim": "She left the scheduling window open.",
                "confidence": 0.66,
                "evidence_refs": ["1"],
            }
        ],
        "risk_for_user": ["Do not over-push."],
        "current_goal": "Keep the window open.",
        "strategy": "Low-pressure reply.",
        "drafts": {
            "safe": "No rush.",
            "natural": "All good, get through this week first.",
            "progressive": "I will ask again when next week feels lighter.",
        },
        "observe_after_send": ["Watch whether she keeps next week open."],
        "memory_patch": {
            "new_events": [],
            "new_insights": [],
            "updated_stage": None,
            "pending_feedback": True,
        },
    }


@pytest.fixture
def target_with_evidence(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    target = repo.create_target("target-a")
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    try:
        yield conn, target, evidence
    finally:
        conn.close()


def _valid_output_for_evidence(evidence_id: int) -> AgentOutput:
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = str(evidence_id)
    payload["inferences"][0]["evidence_refs"] = [str(evidence_id)]
    return AgentOutput.model_validate(payload)


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_memory_writer_persists_advice_and_insight(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = _valid_output_for_evidence(evidence.id)

    writer = MemoryWriter(conn)
    writer.write_advice(
        target_id=target.id, trigger_evidence_id=evidence.id, output=output
    )

    advice_count = conn.execute("SELECT COUNT(*) FROM advice_records").fetchone()[0]
    insight_count = conn.execute("SELECT COUNT(*) FROM insights").fetchone()[0]
    assert advice_count == 1
    assert insight_count == 1


def test_memory_writer_persists_advice_fields(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = _valid_output_for_evidence(evidence.id)

    MemoryWriter(conn).write_advice(
        target_id=target.id, trigger_evidence_id=evidence.id, output=output
    )

    row = conn.execute(
        """
        SELECT
          target_id,
          trigger_evidence_id,
          strategy,
          draft_safe,
          draft_natural,
          draft_progressive,
          observe_after_send_json
        FROM advice_records
        """
    ).fetchone()
    assert row["target_id"] == target.id
    assert row["trigger_evidence_id"] == evidence.id
    assert row["strategy"] == output.strategy
    assert row["draft_safe"] == output.drafts.safe
    assert row["draft_natural"] == output.drafts.natural
    assert row["draft_progressive"] == output.drafts.progressive
    assert json.loads(row["observe_after_send_json"]) == output.observe_after_send


def test_memory_writer_persists_target_insight_fields(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = _valid_output_for_evidence(evidence.id)

    MemoryWriter(conn).write_advice(
        target_id=target.id, trigger_evidence_id=evidence.id, output=output
    )

    row = conn.execute(
        """
        SELECT
          subject_type,
          subject_id,
          claim,
          confidence,
          evidence_ids_json,
          status
        FROM insights
        """
    ).fetchone()
    inference = output.inferences[0]
    assert row["subject_type"] == "target"
    assert row["subject_id"] == target.id
    assert row["claim"] == inference.claim
    assert row["confidence"] == inference.confidence
    assert json.loads(row["evidence_ids_json"]) == inference.evidence_refs
    assert row["status"] == "active"


def test_memory_writer_rejects_inference_without_evidence_and_writes_nothing(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = str(evidence.id)
    payload["inferences"][0]["evidence_refs"] = []
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="evidence"):
        MemoryWriter(conn).write_advice(
            target_id=target.id, trigger_evidence_id=evidence.id, output=output
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0


def test_memory_writer_rolls_back_insights_when_advice_insert_fails(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    output = _valid_output_for_evidence(evidence.id)

    with pytest.raises(sqlite3.IntegrityError):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id + 999,
            output=output,
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False
