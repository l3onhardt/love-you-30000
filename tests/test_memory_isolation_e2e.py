from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.llm.fake import FakeLlmClient


def make_output(text: str) -> AgentOutput:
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
            "strategy": "reply",
            "drafts": {
                "safe": "safe",
                "natural": "natural",
                "progressive": "progressive",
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

        repo.set_active_target(123, target_a.id)
        llm_a = FakeLlmClient(make_output("A fact"))
        runtime_a = AgentRuntime(conn=conn, llm=llm_a)
        runtime_a.handle_text(telegram_user_id=123, text="A chat")

        repo.set_active_target(123, target_b.id)
        llm_b = FakeLlmClient(make_output("B fact"))
        runtime_b = AgentRuntime(conn=conn, llm=llm_b)
        runtime_b.handle_text(telegram_user_id=123, text="B chat")

        evidence_a = repo.list_evidence_for_target(target_a.id)
        evidence_b = repo.list_evidence_for_target(target_b.id)
        assert [item.raw_content for item in evidence_a] == ["A chat"]
        assert [item.raw_content for item in evidence_b] == ["B chat"]

        assert _insight_claims(conn, target_a.id) == ["A fact insight"]
        assert _insight_claims(conn, target_b.id) == ["B fact insight"]

        advice_rows = conn.execute(
            """
            SELECT target_id, trigger_evidence_id
            FROM advice_records
            ORDER BY id
            """
        ).fetchall()
        assert [row["target_id"] for row in advice_rows] == [
            target_a.id,
            target_b.id,
        ]
        assert [row["trigger_evidence_id"] for row in advice_rows] == [
            evidence_a[0].id,
            evidence_b[0].id,
        ]

        assert len(llm_a.prompts) == 1
        assert "target-a" in llm_a.prompts[0]
        assert "target-b" not in llm_a.prompts[0]
        assert "A chat" in llm_a.prompts[0]
        assert len(llm_b.prompts) == 1
        assert "target-b" in llm_b.prompts[0]
        assert "target-a" not in llm_b.prompts[0]
        assert "B chat" in llm_b.prompts[0]
        assert "A chat" not in llm_b.prompts[0]
    finally:
        conn.close()


def _insight_claims(conn, target_id: str) -> list[str]:
    rows = conn.execute(
        """
        SELECT claim
        FROM insights
        WHERE subject_type = 'target' AND subject_id = ?
        ORDER BY id
        """,
        (target_id,),
    ).fetchall()
    return [row["claim"] for row in rows]
