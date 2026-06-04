import json
import sqlite3

import pytest

from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.llm.fake import FakeLlmClient


def output_payload(**overrides):
    payload = {
        "facts": [{"text": "She replied haha.", "evidence_ref": "current_input"}],
        "inferences": [
            {
                "claim": "She accepted the light tone.",
                "confidence": 0.6,
                "evidence_refs": ["current_input"],
            }
        ],
        "risk_for_user": ["Do not over-explain."],
        "current_goal": "Keep it light.",
        "strategy": "Reply lightly.",
        "drafts": {
            "safe": "Haha, fair.",
            "natural": "那我先收着点。",
            "progressive": "下次现场发挥。",
        },
        "observe_after_send": ["See whether she continues the thread."],
        "memory_patch": {
            "new_events": [],
            "new_insights": [],
            "updated_stage": None,
            "pending_feedback": True,
        },
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def conn(tmp_path):
    db_conn = connect(tmp_path / "state.db")
    migrate(db_conn)
    try:
        yield db_conn
    finally:
        db_conn.close()


def _runtime(conn: sqlite3.Connection, **payload_overrides):
    output = AgentOutput.model_validate(output_payload(**payload_overrides))
    llm = FakeLlmClient(output)
    return AgentRuntime(conn=conn, llm=llm), llm


class RaisingLlmClient:
    def __init__(self):
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        raise RuntimeError("llm failed")


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_runtime_constructor_accepts_positional_args(conn):
    output = AgentOutput.model_validate(output_payload())

    runtime = AgentRuntime(conn, FakeLlmClient(output))

    assert isinstance(runtime, AgentRuntime)


def test_runtime_handle_text_accepts_positional_args_when_switching_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_target(alias="target-a", source="telegram")
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(123, "/use target-a")

    assert "已切换到对象：target-a" in response
    active = repo.get_active_target(123)
    assert active is not None
    assert active.alias == "target-a"


def test_runtime_requires_target_for_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回我这个怎么接")

    assert "哪个对象" in response or "/new" in response
    assert llm.prompts == []
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0


def test_runtime_generates_advice_for_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "推荐发法" in response
    assert "那我先收着点。" in response
    evidence_rows = conn.execute(
        "SELECT id, target_id, source_type, raw_content FROM evidence_items"
    ).fetchall()
    advice_rows = conn.execute("SELECT * FROM advice_records").fetchall()
    insight_rows = conn.execute(
        "SELECT claim, evidence_ids_json FROM insights"
    ).fetchall()
    assert len(evidence_rows) == 1
    assert evidence_rows[0]["target_id"] == target.id
    assert evidence_rows[0]["source_type"] == "chat_text"
    assert evidence_rows[0]["raw_content"] == "她回：哈哈"
    assert len(advice_rows) == 1
    assert len(insight_rows) == 1
    assert json.loads(insight_rows[0]["evidence_ids_json"]) == [evidence_rows[0]["id"]]
    assert "current_input" not in insight_rows[0]["evidence_ids_json"]
    assert len(llm.prompts) == 1
    assert '<current_evidence ref="current_input">' in llm.prompts[0]
    assert "target-a" in llm.prompts[0]


def test_runtime_switches_target_by_alias(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_target(alias="target-a", source="telegram")
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    assert "已切换到对象：target-a" in response
    active = repo.get_active_target(123)
    assert active is not None
    assert active.alias == "target-a"


def test_runtime_new_creates_target_and_sets_active(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/new target-a")

    assert "已创建并切换到对象：target-a" in response
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    assert target.source == "telegram"
    active = repo.get_active_target(123)
    assert active == target


def test_runtime_new_initializes_unknown_user_and_sets_active(conn):
    repo = Repository(conn)
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/new target-a")

    assert "已创建并切换到对象：target-a" in response
    target = repo.find_target_by_alias("target-a")
    active = repo.get_active_target(123)
    assert target is not None
    assert active == target
    assert _table_count(conn, "targets") == 1


def test_runtime_use_initializes_unknown_user_and_sets_active(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    assert "已切换到对象：target-a" in response
    assert repo.get_active_target(123) == target


def test_runtime_use_missing_returns_message_without_changing_active(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/use missing")

    assert "没找到对象：missing" in response
    assert "/new missing" in response
    active = repo.get_active_target(123)
    assert active == target


@pytest.mark.parametrize("command", ["/new", "/use"])
def test_runtime_command_error_asks_for_target_alias(conn, command):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text=command)

    assert "对象代号" in response
    assert "/new 小A" in response
    assert "/use 小A" in response
    assert llm.prompts == []


def test_runtime_llm_failure_does_not_leave_partial_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime = AgentRuntime(conn, RaisingLlmClient())

    with pytest.raises(RuntimeError, match="llm failed"):
        runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_runtime_writer_failure_rolls_back_current_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        inferences=[
            {
                "claim": "This points at missing evidence.",
                "confidence": 0.5,
                "evidence_refs": ["missing_ref"],
            }
        ],
    )

    with pytest.raises(ValueError, match="Unknown evidence ref"):
        runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_runtime_uses_active_target_history_and_maps_timeline_refs(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    history_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A history only.",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B history must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(
        conn,
        inferences=[
            {
                "claim": "A prior signal still matters.",
                "confidence": 0.7,
                "evidence_refs": ["timeline_event_1"],
            }
        ],
    )

    runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "A history only." in llm.prompts[0]
    assert "B history must not leak." not in llm.prompts[0]
    insight_row = conn.execute("SELECT evidence_ids_json FROM insights").fetchone()
    assert json.loads(insight_row["evidence_ids_json"]) == [history_a.id]


def test_runtime_format_response_marks_empty_sections(conn):
    output = AgentOutput.model_validate(
        output_payload(
            facts=[],
            inferences=[],
            risk_for_user=[],
            observe_after_send=[],
        )
    )
    runtime, _llm = _runtime(conn)

    response = runtime._format_response(output)

    assert response.count("- 暂无") >= 4
