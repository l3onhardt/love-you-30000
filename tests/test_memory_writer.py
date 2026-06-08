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
        "facts": [
            {"text": "She said next week is easier.", "evidence_ref": "current_input"}
        ],
        "inferences": [
            {
                "claim": "She left the scheduling window open.",
                "confidence": 0.66,
                "evidence_refs": ["current_input"],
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


def _valid_output() -> AgentOutput:
    payload = valid_output_payload()
    return AgentOutput.model_validate(payload)


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_memory_writer_persists_advice_and_insight(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = _valid_output()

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
    output = _valid_output()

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
    output = _valid_output()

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
    assert json.loads(row["evidence_ids_json"]) == [evidence.id]
    assert row["status"] == "active"


def test_memory_writer_persists_facts_on_referenced_evidence(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = _valid_output()

    MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
    )

    row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (evidence.id,),
    ).fetchone()
    assert json.loads(row["extracted_facts_json"]) == [
        {
            "text": "She said next week is easier.",
            "source": "agent_output.fact",
            "evidence_ref": "current_input",
        }
    ]


def test_memory_writer_persists_facts_on_timeline_evidence_refs(target_with_evidence):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    timeline_evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="Earlier she said work is intense.",
    )
    payload = valid_output_payload()
    payload["facts"] = [
        {
            "text": "Earlier she said work is intense.",
            "evidence_ref": "timeline_event_1",
        },
        {
            "text": "She said next week is easier.",
            "evidence_ref": "current_input",
        },
    ]
    output = AgentOutput.model_validate(payload)

    MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
        evidence_ref_map={"timeline_event_1": timeline_evidence.id},
    )

    timeline_row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (timeline_evidence.id,),
    ).fetchone()
    trigger_row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (evidence.id,),
    ).fetchone()
    assert json.loads(timeline_row["extracted_facts_json"]) == [
        {
            "text": "Earlier she said work is intense.",
            "source": "agent_output.fact",
            "evidence_ref": "timeline_event_1",
        }
    ]
    assert json.loads(trigger_row["extracted_facts_json"]) == [
        {
            "text": "She said next week is easier.",
            "source": "agent_output.fact",
            "evidence_ref": "current_input",
        }
    ]


def test_memory_writer_preserves_dict_evidence_facts_when_appending_agent_facts(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    conn.execute(
        """
        UPDATE evidence_items
        SET extracted_facts_json = ?
        WHERE id = ?
        """,
        (
            json.dumps(
                {
                    "source_kind": "chat_screenshot",
                    "visible_text": ["She: haha"],
                }
            ),
            evidence.id,
        ),
    )
    conn.commit()
    output = _valid_output()

    MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
    )

    row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (evidence.id,),
    ).fetchone()
    extracted = json.loads(row["extracted_facts_json"])
    assert extracted["source_kind"] == "chat_screenshot"
    assert extracted["visible_text"] == ["She: haha"]
    assert extracted["agent_output_facts"] == [
        {
            "text": "She said next week is easier.",
            "source": "agent_output.fact",
            "evidence_ref": "current_input",
        }
    ]


def test_memory_writer_rejects_unsafe_advice_without_writing(target_with_evidence):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["strategy"] = "Keep messaging her even if she says no until she answers."
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="unsafe dating advice"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0


def test_memory_writer_maps_current_input_to_trigger_evidence_id(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = AgentOutput.model_validate(valid_output_payload())

    MemoryWriter(conn).write_advice(
        target_id=target.id, trigger_evidence_id=evidence.id, output=output
    )

    row = conn.execute("SELECT evidence_ids_json FROM insights").fetchone()
    assert json.loads(row["evidence_ids_json"]) == [evidence.id]


def test_memory_writer_uses_supplied_evidence_ref_map(target_with_evidence):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    timeline_evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="Earlier timeline event.",
    )
    payload = valid_output_payload()
    payload["inferences"][0]["evidence_refs"] = ["timeline_event_1", "current_input"]
    output = AgentOutput.model_validate(payload)

    MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
        evidence_ref_map={"timeline_event_1": timeline_evidence.id},
    )

    row = conn.execute("SELECT evidence_ids_json FROM insights").fetchone()
    assert json.loads(row["evidence_ids_json"]) == [timeline_evidence.id, evidence.id]


def test_memory_writer_can_join_existing_transaction_when_commit_false(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    output = _valid_output()
    conn.execute("BEGIN")

    try:
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            commit=False,
        )

        assert conn.in_transaction is True
        assert _table_count(conn, "advice_records") == 1
        assert _table_count(conn, "insights") == 1
    finally:
        conn.rollback()

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0


def test_memory_writer_rejects_numeric_ref_not_exposed_in_prompt(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = str(evidence.id)
    payload["inferences"][0]["evidence_refs"] = [str(evidence.id)]
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="Unknown evidence ref"):
        MemoryWriter(conn).write_advice(
            target_id=target.id, trigger_evidence_id=evidence.id, output=output
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_unknown_fact_evidence_ref_and_rolls_back(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = "not_in_prompt"
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="Unknown evidence ref"):
        MemoryWriter(conn).write_advice(
            target_id=target.id, trigger_evidence_id=evidence.id, output=output
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_derived_context_fact_ref_even_if_mapped(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = "relationship_boundary_timeline"
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="derived context"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            evidence_ref_map={"relationship_boundary_timeline": evidence.id},
        )

    row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (evidence.id,),
    ).fetchone()
    assert json.loads(row["extracted_facts_json"]) == []
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_fact_ref_mapped_to_another_target(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    other_target = repo.create_target("target-b")
    other_evidence = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target timeline.",
    )
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = "timeline_event_1"
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="target"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            evidence_ref_map={"timeline_event_1": other_evidence.id},
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_unknown_evidence_ref_and_rolls_back(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["inferences"][0]["evidence_refs"] = ["timeline_event_9"]
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="evidence ref"):
        MemoryWriter(conn).write_advice(
            target_id=target.id, trigger_evidence_id=evidence.id, output=output
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_derived_context_inference_ref_even_if_mapped(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["inferences"][0]["evidence_refs"] = ["relationship_boundary_timeline"]
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="derived context"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            evidence_ref_map={"relationship_boundary_timeline": evidence.id},
        )

    row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (evidence.id,),
    ).fetchone()
    assert json.loads(row["extracted_facts_json"]) == []
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


@pytest.mark.parametrize(
    "context_ref",
    [
        "user_profile",
        "memory_summary",
        "user_advantage_profile",
        "latest_advice_outcome",
        "judgment_confidence",
        "investment_signal_summary",
        "relationship_boundary_timeline",
        "current_action",
        "next_action",
        "target_question_queue: direct_interaction",
    ],
)
def test_memory_writer_rejects_known_derived_context_refs_even_if_mapped(
    target_with_evidence,
    context_ref,
):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["facts"][0]["evidence_ref"] = context_ref
    payload["inferences"][0]["evidence_refs"] = [context_ref]
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="derived context"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            evidence_ref_map={context_ref: evidence.id},
        )

    row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (evidence.id,),
    ).fetchone()
    assert json.loads(row["extracted_facts_json"]) == []
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_trigger_evidence_from_another_target(
    target_with_evidence,
):
    conn, target, _evidence = target_with_evidence
    repo = Repository(conn)
    other_target = repo.create_target("target-b")
    other_evidence = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target message.",
    )
    output = AgentOutput.model_validate(valid_output_payload())

    with pytest.raises(ValueError, match="trigger evidence"):
        MemoryWriter(conn).write_advice(
            target_id=target.id, trigger_evidence_id=other_evidence.id, output=output
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_mapped_evidence_from_another_target(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    other_target = repo.create_target("target-b")
    other_evidence = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target timeline.",
    )
    payload = valid_output_payload()
    payload["inferences"][0]["evidence_refs"] = ["timeline_event_1"]
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="target"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            evidence_ref_map={"timeline_event_1": other_evidence.id},
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_persists_multiple_inferences(target_with_evidence):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    timeline_evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She also kept a softer tone.",
    )
    payload = valid_output_payload()
    payload["inferences"] = [
        {
            "claim": "She left the scheduling window open.",
            "confidence": 0.66,
            "evidence_refs": ["current_input"],
        },
        {
            "claim": "She is still engaged enough to continue lightly.",
            "confidence": 0.52,
            "evidence_refs": ["timeline_event_1", "current_input"],
        },
    ]
    output = AgentOutput.model_validate(payload)

    MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
        evidence_ref_map={"timeline_event_1": timeline_evidence.id},
    )

    rows = conn.execute(
        """
        SELECT claim, confidence, evidence_ids_json
        FROM insights
        ORDER BY id
        """
    ).fetchall()
    assert len(rows) == 2
    assert rows[0]["claim"] == "She left the scheduling window open."
    assert rows[0]["confidence"] == 0.66
    assert json.loads(rows[0]["evidence_ids_json"]) == [evidence.id]
    assert rows[1]["claim"] == "She is still engaged enough to continue lightly."
    assert rows[1]["confidence"] == 0.52
    assert json.loads(rows[1]["evidence_ids_json"]) == [
        timeline_evidence.id,
        evidence.id,
    ]


def test_memory_writer_persists_structured_memory_patch(target_with_evidence):
    conn, target, evidence = target_with_evidence
    payload = valid_output_payload()
    payload["memory_patch"] = {
        "new_events": [
            {
                "event_type": "reply",
                "summary": "She left next week as a possible window.",
                "evidence_refs": ["current_input"],
            }
        ],
        "new_insights": [
            {
                "claim": "She is open to continuing if pressure stays low.",
                "confidence": 0.58,
                "evidence_refs": ["current_input"],
            }
        ],
        "updated_stage": "warming",
        "pending_feedback": True,
    }
    output = AgentOutput.model_validate(payload)

    result = MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
    )

    event_rows = conn.execute(
        """
        SELECT event_type, summary, evidence_ids_json
        FROM interaction_events
        WHERE target_id = ?
        """,
        (target.id,),
    ).fetchall()
    insight_rows = conn.execute(
        """
        SELECT claim, confidence, evidence_ids_json
        FROM insights
        WHERE subject_type = 'target' AND subject_id = ?
        ORDER BY id
        """,
        (target.id,),
    ).fetchall()
    target_row = conn.execute(
        "SELECT relationship_stage FROM targets WHERE id = ?",
        (target.id,),
    ).fetchone()

    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "reply"
    assert event_rows[0]["summary"] == "She left next week as a possible window."
    assert json.loads(event_rows[0]["evidence_ids_json"]) == [evidence.id]
    assert [row["claim"] for row in insight_rows] == [
        "She left the scheduling window open.",
        "She is open to continuing if pressure stays low.",
    ]
    assert json.loads(insight_rows[1]["evidence_ids_json"]) == [evidence.id]
    assert target_row["relationship_stage"] == "warming"
    assert len(result.event_ids) == 1
    assert len(result.insight_ids) == 2
    assert result.stage_updated is True


def test_memory_writer_resolves_structured_patch_refs_from_prompt_map(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    timeline_evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="Earlier she kept the tone light.",
    )
    payload = valid_output_payload()
    payload["memory_patch"]["new_events"] = [
        {
            "event_type": "followup_context",
            "summary": "Earlier light tone still matters.",
            "evidence_refs": ["timeline_event_1", "current_input"],
        }
    ]
    payload["memory_patch"]["new_insights"] = [
        {
            "claim": "Use earlier light tone as pacing context.",
            "confidence": 0.5,
            "evidence_refs": ["timeline_event_1"],
        }
    ]
    output = AgentOutput.model_validate(payload)

    MemoryWriter(conn).write_advice(
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        output=output,
        evidence_ref_map={"timeline_event_1": timeline_evidence.id},
    )

    event_row = conn.execute(
        "SELECT evidence_ids_json FROM interaction_events WHERE target_id = ?",
        (target.id,),
    ).fetchone()
    insight_row = conn.execute(
        """
        SELECT evidence_ids_json
        FROM insights
        WHERE claim = 'Use earlier light tone as pacing context.'
        """
    ).fetchone()
    assert json.loads(event_row["evidence_ids_json"]) == [
        timeline_evidence.id,
        evidence.id,
    ]
    assert json.loads(insight_row["evidence_ids_json"]) == [timeline_evidence.id]


def test_memory_writer_rejects_structured_patch_refs_from_another_target(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    repo = Repository(conn)
    other_target = repo.create_target("target-b")
    other_evidence = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target evidence.",
    )
    payload = valid_output_payload()
    payload["memory_patch"]["new_events"] = [
        {
            "event_type": "reply",
            "summary": "This must not cross targets.",
            "evidence_refs": ["timeline_event_1"],
        }
    ]
    output = AgentOutput.model_validate(payload)

    with pytest.raises(ValueError, match="target"):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
            evidence_ref_map={"timeline_event_1": other_evidence.id},
        )

    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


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
    assert conn.in_transaction is False


def test_memory_writer_rolls_back_insights_when_advice_insert_fails(
    target_with_evidence,
):
    conn, target, evidence = target_with_evidence
    output = _valid_output()
    conn.execute(
        """
        CREATE TRIGGER fail_advice_insert
        BEFORE INSERT ON advice_records
        BEGIN
          SELECT RAISE(FAIL, 'advice insert failed');
        END
        """
    )
    conn.commit()

    with pytest.raises(sqlite3.IntegrityError):
        MemoryWriter(conn).write_advice(
            target_id=target.id,
            trigger_evidence_id=evidence.id,
            output=output,
        )

    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_memory_writer_rejects_active_sqlite_transaction(target_with_evidence):
    conn, target, evidence = target_with_evidence
    output = _valid_output()
    conn.execute("BEGIN")

    try:
        with pytest.raises(RuntimeError, match="active sqlite transaction"):
            MemoryWriter(conn).write_advice(
                target_id=target.id, trigger_evidence_id=evidence.id, output=output
            )
        assert conn.in_transaction is True
    finally:
        conn.rollback()
