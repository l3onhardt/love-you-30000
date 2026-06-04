import json

from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.llm.fake import FakeLlmClient


def make_output(
    text: str,
    *,
    strategy: str,
    safe: str,
    natural: str,
    progressive: str,
) -> AgentOutput:
    return AgentOutput.model_validate(
        {
            "facts": [{"text": text, "evidence_ref": "current_input"}],
            "inferences": [
                {
                    "claim": f"{text} insight",
                    "confidence": 0.5,
                    "evidence_refs": ["current_input"],
                }
            ],
            "risk_for_user": [],
            "current_goal": "reply",
            "strategy": strategy,
            "drafts": {
                "safe": safe,
                "natural": natural,
                "progressive": progressive,
            },
            "observe_after_send": [],
            "memory_patch": {
                "new_events": [],
                "new_insights": [],
                "updated_stage": None,
                "pending_feedback": True,
            },
        }
    )


def test_target_context_does_not_cross_contaminate(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    try:
        repo = Repository(conn)
        repo.upsert_telegram_user(123, allowed=True)
        target_a = repo.create_target(alias="target-a", source="telegram")
        target_b = repo.create_target(alias="target-b", source="telegram")

        llm = FakeLlmClient(
            make_output(
                "A fact",
                strategy="A strategy",
                safe="A safe",
                natural="A natural",
                progressive="A progressive",
            )
        )
        runtime = AgentRuntime(conn=conn, llm=llm)

        repo.set_active_target(123, target_a.id)
        runtime.handle_text(telegram_user_id=123, text="A chat")

        repo.set_active_target(123, target_b.id)
        llm.output = make_output(
            "B fact",
            strategy="B strategy",
            safe="B safe",
            natural="B natural",
            progressive="B progressive",
        )
        runtime.handle_text(telegram_user_id=123, text="B chat")

        evidence_a = repo.list_evidence_for_target(target_a.id)
        evidence_b = repo.list_evidence_for_target(target_b.id)
        assert [item.raw_content for item in evidence_a] == ["A chat"]
        assert [item.raw_content for item in evidence_b] == ["B chat"]

        insight_rows = conn.execute(
            """
            SELECT subject_type, subject_id, claim, evidence_ids_json
            FROM insights
            ORDER BY id
            """
        ).fetchall()
        assert len(insight_rows) == 2
        assert insight_rows[0]["subject_type"] == "target"
        assert insight_rows[0]["subject_id"] == target_a.id
        assert insight_rows[0]["claim"] == "A fact insight"
        assert json.loads(insight_rows[0]["evidence_ids_json"]) == [evidence_a[0].id]
        assert insight_rows[1]["subject_type"] == "target"
        assert insight_rows[1]["subject_id"] == target_b.id
        assert insight_rows[1]["claim"] == "B fact insight"
        assert json.loads(insight_rows[1]["evidence_ids_json"]) == [evidence_b[0].id]

        advice_rows = conn.execute(
            """
            SELECT
              target_id,
              trigger_evidence_id,
              strategy,
              draft_safe,
              draft_natural,
              draft_progressive
            FROM advice_records
            ORDER BY id
            """
        ).fetchall()
        assert len(advice_rows) == 2
        assert dict(advice_rows[0]) == {
            "target_id": target_a.id,
            "trigger_evidence_id": evidence_a[0].id,
            "strategy": "A strategy",
            "draft_safe": "A safe",
            "draft_natural": "A natural",
            "draft_progressive": "A progressive",
        }
        assert dict(advice_rows[1]) == {
            "target_id": target_b.id,
            "trigger_evidence_id": evidence_b[0].id,
            "strategy": "B strategy",
            "draft_safe": "B safe",
            "draft_natural": "B natural",
            "draft_progressive": "B progressive",
        }

        assert len(llm.prompts) == 2
        assert "target-a" in llm.prompts[0]
        assert "target-b" not in llm.prompts[0]
        assert "A chat" in llm.prompts[0]
        assert "B chat" not in llm.prompts[0]
        assert "target-b" in llm.prompts[1]
        assert "target-a" not in llm.prompts[1]
        assert "B chat" in llm.prompts[1]
        assert "A chat" not in llm.prompts[1]
    finally:
        conn.close()
