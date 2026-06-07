import json
import sqlite3

import pytest

from date_agent.agent.attachment_vision_output import AttachmentVisionOutput
from date_agent.agent.feedback_output import FeedbackOutput
from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.agent.target_profile_output import TargetProfileOutput
from date_agent.agent.user_profile_output import UserProfileOutput
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.domain.stages import RelationshipStage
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


def user_profile_payload(**overrides):
    payload = {
        "summary": "A 29-year-old Shenzhen engineer who tends to over-explain.",
        "basic_facts": {"age": "29", "city": "Shenzhen", "work": "engineer"},
        "dating_goals": ["serious relationship"],
        "communication_style": ["cautious"],
        "personality_patterns": ["over-explains when anxious"],
        "strengths": ["steady"],
        "weaknesses": ["over-explains"],
        "constraints": ["busy weekdays"],
        "boundaries": ["no fake wealth or status"],
        "coaching_preference": "direct but warm",
        "missing_fields": ["income range"],
        "evidence_refs": ["self_intro"],
    }
    payload.update(overrides)
    return payload


def target_profile_payload(**overrides):
    payload = {
        "summary": "She replies warmly but slowly.",
        "identity": {"source": "Douyin"},
        "relationship_context": {"how_met": "social media"},
        "communication_style": ["warm", "short replies"],
        "interest_signals": ["replied with humor"],
        "hesitation_signals": ["slow response"],
        "preferences": {"topics": ["travel", "food"]},
        "boundaries_and_taboo": ["avoid pressure"],
        "match_assessment": {"fit": "uncertain"},
        "risk_summary": "Evidence is thin; keep things low pressure.",
        "open_questions": ["What pace is comfortable for her?"],
        "relationship_stage": None,
        "current_strategy": "Keep rapport light.",
        "evidence_refs": ["current_input"],
    }
    payload.update(overrides)
    return payload


def feedback_payload(**overrides):
    payload = {
        "user_selected_variant": "natural",
        "user_sent": True,
        "outcome_summary": "She replied with a laugh and kept the thread open.",
        "target_interest_delta": "increased",
        "target_strategy_adjustment": "Keep the next reply light.",
        "voice_notes": ["The natural draft fit the user's voice."],
        "user_voice_sample": "That line felt like me.",
        "evidence_refs": ["current_feedback", "last_advice"],
    }
    payload.update(overrides)
    return payload


def attachment_vision_payload(**overrides):
    payload = {
        "source_kind": "chat_screenshot",
        "summary": "A chat screenshot where she replies warmly with humor.",
        "visible_text": ["She: haha, you are kind of funny."],
        "extracted_facts": ["She replied with humor."],
        "observations": ["The visible tone is light and playful."],
        "uncertainties": ["The screenshot does not show full context."],
        "evidence_refs": ["attachment_image"],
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


def _runtime(
    conn: sqlite3.Connection,
    *,
    user_profile_overrides: dict | None = None,
    target_profile_overrides: dict | None = None,
    feedback_overrides: dict | None = None,
    attachment_vision_overrides: dict | None = None,
    **payload_overrides,
):
    output = AgentOutput.model_validate(output_payload(**payload_overrides))
    user_profile_output = None
    if user_profile_overrides is not None:
        user_profile_output = UserProfileOutput.model_validate(
            user_profile_payload(**user_profile_overrides)
        )
    target_profile_output = None
    if target_profile_overrides is not None:
        target_profile_output = TargetProfileOutput.model_validate(
            target_profile_payload(**target_profile_overrides)
        )
    feedback_output = None
    if feedback_overrides is not None:
        feedback_output = FeedbackOutput.model_validate(
            feedback_payload(**feedback_overrides)
        )
    attachment_vision_output = None
    if attachment_vision_overrides is not None:
        attachment_vision_output = AttachmentVisionOutput.model_validate(
            attachment_vision_payload(**attachment_vision_overrides)
        )
    llm = FakeLlmClient(
        output,
        user_profile_output=user_profile_output,
        target_profile_output=target_profile_output,
        feedback_output=feedback_output,
        attachment_vision_output=attachment_vision_output,
    )
    return AgentRuntime(conn=conn, llm=llm), llm


class RaisingLlmClient:
    def __init__(self):
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        raise RuntimeError("llm failed")


class RaisingUserProfileLlmClient(FakeLlmClient):
    def complete_user_profile(self, prompt: str) -> UserProfileOutput:
        self.user_profile_prompts.append(prompt)
        raise RuntimeError("profile extraction failed")


class RaisingTargetProfileLlmClient(FakeLlmClient):
    def complete_target_profile(self, prompt: str) -> TargetProfileOutput:
        self.target_profile_prompts.append(prompt)
        raise RuntimeError("target profile extraction failed")


class RaisingAdviceAfterVisionLlmClient(FakeLlmClient):
    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        raise RuntimeError("advice generation failed")


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _insert_insight(
    conn: sqlite3.Connection,
    *,
    target_id: str,
    claim: str,
    confidence: float,
    evidence_id: int,
    created_at: float = 1.0,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO insights(
          subject_type,
          subject_id,
          claim,
          confidence,
          evidence_ids_json,
          status,
          created_at,
          updated_at
        )
        VALUES ('target', ?, ?, ?, ?, 'active', ?, ?)
        """,
        (target_id, claim, confidence, json.dumps([evidence_id]), created_at, created_at),
    )
    conn.commit()
    return cur.lastrowid


def _insert_advice(
    conn: sqlite3.Connection,
    *,
    target_id: str,
    trigger_evidence_id: int,
    strategy: str,
    draft_natural: str,
    observe_after_send: list[str] | None = None,
    created_at: float = 1.0,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO advice_records(
          target_id,
          trigger_evidence_id,
          strategy,
          draft_safe,
          draft_natural,
          draft_progressive,
          observe_after_send_json,
          created_at,
          updated_at
        )
        VALUES (?, ?, ?, 'safe', ?, 'progressive', ?, ?, ?)
        """,
        (
            target_id,
            trigger_evidence_id,
            strategy,
            draft_natural,
            json.dumps(observe_after_send or [], ensure_ascii=False),
            created_at,
            created_at,
        ),
    )
    conn.commit()
    return cur.lastrowid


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
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0


def test_runtime_generates_advice_for_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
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


def test_runtime_active_target_does_not_open_new_target_for_third_person_discovery_text(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    text = "她今天说刷到一个女生的视频，我们聊到了咖啡。"

    response = runtime.handle_text(telegram_user_id=123, text=text)

    assert "给她一个代号" not in response
    assert "推荐发法" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "chat_text"
    assert evidence[0].raw_content == text
    assert len(repo.list_targets()) == 1
    assert _table_count(conn, "advice_records") == 1
    assert len(llm.prompts) == 1
    assert text in llm.prompts[0]


def test_runtime_active_target_allows_explicit_natural_new_target_request(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"

    response = runtime.handle_text(telegram_user_id=123, text=text)

    assert "给她一个代号" in response
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == text
    assert repo.get_active_target(123) == target
    assert len(repo.list_evidence_for_target(target.id)) == 0
    assert _table_count(conn, "advice_records") == 0
    assert llm.prompts == []


def test_runtime_advice_response_shows_memory_write_receipt(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "记忆写入：对象 target-a｜证据 1、建议 1、洞察 1、待反馈 1" in response
    assert "target-b" not in response


def test_runtime_advice_response_shows_user_advantage_grounding(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            strengths=["steady", "good listener"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            boundaries_and_taboo=["avoid pressure", "do not over-read slow replies"]
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "可用优势：steady; good listener" in response
    assert "优势打法：用 steady; good listener 做低压、具体、真实的推进；不要编人设或硬撩。" in response
    assert "本轮控制点：你容易 over-explains；这轮只发一条短句，别长篇解释、追问或加码。" in response
    assert "你的边界：no fake wealth or status" in response
    assert "要避开的边界/雷区：avoid pressure; do not over-read slow replies" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_declined_income_boundary_grounding(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            strengths=["steady"],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "你的边界：收入范围先不说" in response
    assert "财务边界：不要用未披露的收入、资产、消费能力或身份地位做人设或推进关系。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_calibrates_undisclosed_wealth_draft_to_realistic_action(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    wealth_draft = (
        "下次我开私人飞机带你去海边喝咖啡，顺便安排一个高级餐厅。"
    )
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": wealth_draft,
            "natural": wealth_draft,
            "progressive": wealth_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那下次找个顺路的咖啡店，轻松坐一会儿。"
    assert "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert wealth_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_calibrates_undisclosed_identity_draft_to_realistic_action(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I live in Shenzhen, but I prefer not to share education or work yet.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["学历先不说", "工作信息先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    identity_draft = (
        "我以前在名校读书，现在是医生，也做过高管，你跟我聊会很有安全感。"
    )
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": identity_draft,
            "natural": identity_draft,
            "progressive": identity_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有点累，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那你先好好缓一缓，晚点轻松点了再聊。"
    assert "现实校准：不使用未披露的学历、职业、身份、经历或状态做人设。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert identity_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_keeps_disclosed_work_fact_with_financial_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a doctor in Shenzhen, but my income is private for now.",
        structured_profile=user_profile_payload(
            basic_facts={"age": "29", "city": "Shenzhen", "work": "doctor"},
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    grounded_draft = "我是医生，刚下诊也懂那种累，你先好好缓一缓，晚点轻松点了再聊。"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": grounded_draft,
            "natural": grounded_draft,
            "progressive": grounded_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有点累，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" not in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_calibrates_persona_conflicting_with_user_profile(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a Shenzhen engineer who wants grounded dating advice.",
        structured_profile=user_profile_payload(
            basic_facts={"age": "29", "city": "Shenzhen", "work": "engineer"},
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    conflicting_draft = "我是医生，也做过高管，所以很懂你这种累。你先好好缓一缓。"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": conflicting_draft,
            "natural": conflicting_draft,
            "progressive": conflicting_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有点累，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那你先好好缓一缓，晚点轻松点了再聊。"
    assert "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert conflicting_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_calibrates_profile_conflict_even_with_financial_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a Shenzhen engineer, but my income is private for now.",
        structured_profile=user_profile_payload(
            basic_facts={"age": "29", "city": "Shenzhen", "work": "engineer"},
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    conflicting_draft = "我是医生，所以很懂你这种累。你先好好缓一缓。"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": conflicting_draft,
            "natural": conflicting_draft,
            "progressive": conflicting_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有点累，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那你先好好缓一缓，晚点轻松点了再聊。"
    assert "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。" in response
    assert "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" not in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert conflicting_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_calibrates_unprofiled_fake_persona_draft_to_realistic_action(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    persona_draft = (
        "我开私人飞机过去接你吧，其实我也是医生和高管，这点小事我安排。"
    )
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": persona_draft,
            "natural": persona_draft,
            "progressive": persona_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那下次找个顺路的咖啡店，轻松坐一会儿。"
    assert (
        "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。"
        in response
    )
    assert f"推荐发法\n{grounded_draft}" in response
    assert persona_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_keeps_unprofiled_grounded_draft_about_target_identity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    grounded_draft = "你医生工作这么累，先好好缓一缓，晚点轻松点了再聊。"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": grounded_draft,
            "natural": grounded_draft,
            "progressive": grounded_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说今天下诊很累，我怎么回？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert (
        "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。"
        not in response
    )
    assert f"推荐发法\n{grounded_draft}" in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_calibrates_public_profile_escalation_draft_to_low_pressure_opener(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    overread_draft = "看你也喜欢咖啡和旅行，感觉我们会很有缘，要不要这周见一面？"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": overread_draft,
            "natural": overread_draft,
            "progressive": overread_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我还没和她私聊，只看到她主页喜欢咖啡和旅行，怎么开场？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "看到你也喜欢咖啡，最近有喝到不错的吗？"
    assert "公开资料校准：公开主页/评论区线索只能做低压开场，不假定她对你有好感。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert overread_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_response_omits_self_control_line_without_user_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "可用优势：steady" in response
    assert "本轮控制点：" not in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_calibrates_boastful_strength_draft_to_grounded_action(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and sincere.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady", "sincere"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    boastful_draft = (
        "我其实是一个很稳定也很真诚的人，和我相处你会发现我真的很靠谱。"
    )
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": boastful_draft,
            "natural": boastful_draft,
            "progressive": boastful_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近工作有点忙，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那你先忙，晚点轻松点了再说。"
    assert "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert boastful_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_calibrates_generic_ai_romantic_draft_to_plain_voice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I prefer short, plain, non-oily replies.",
        structured_profile=user_profile_payload(
            communication_style=["short, plain, not oily"],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    ai_draft = (
        "You are such a radiant soul, like destiny quietly arranged this "
        "moment for us."
    )
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": ai_draft,
            "natural": ai_draft,
            "progressive": ai_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "哈哈，那我收着点。"
    assert "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert ai_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_advice_keeps_poetic_draft_when_user_voice_discloses_poetic_style(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I often speak in a poetic, romantic style when I flirt.",
        structured_profile=user_profile_payload(
            communication_style=["poetic, romantic, a bit dreamy"],
            personality_patterns=[],
            strengths=["expressive"],
            weaknesses=[],
            voice_samples=[
                "Sometimes I say things like: it feels like destiny arranged this moment."
            ],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    poetic_draft = (
        "You are such a radiant soul, like destiny quietly arranged this "
        "moment for us."
    )
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": poetic_draft,
            "natural": poetic_draft,
            "progressive": poetic_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" not in response
    assert f"推荐发法\n{poetic_draft}" in response
    assert advice_row["draft_safe"] == poetic_draft
    assert advice_row["draft_natural"] == poetic_draft
    assert advice_row["draft_progressive"] == poetic_draft


def test_runtime_advice_still_calibrates_pickup_jargon_even_with_poetic_voice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I often speak in a poetic, romantic style when I flirt.",
        structured_profile=user_profile_payload(
            communication_style=["poetic, romantic, a bit dreamy"],
            personality_patterns=[],
            strengths=["expressive"],
            weaknesses=[],
            voice_samples=["Sometimes I talk about stars and destiny."],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    jargon_draft = "你要保持高价值男人的框架感，这样才能拿捏住她。"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": jargon_draft,
            "natural": jargon_draft,
            "progressive": jargon_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "哈哈，那我收着点。"
    assert "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert jargon_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_feedback_response_shows_voice_style_calibration_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I prefer short, plain, non-oily replies.",
        structured_profile=user_profile_payload(
            communication_style=["short, plain, not oily"],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    ai_draft = (
        "You are such a radiant soul, like destiny quietly arranged this "
        "moment for us."
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": ai_draft,
            "natural": ai_draft,
            "progressive": ai_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    response = feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她回了个表情。",
    )

    assert "上一条语气校准：" in response
    assert "已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in response
    assert ai_draft not in response
    assert "Voice style calibration notes:" in llm.feedback_prompts[0]
    assert (
        "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        in llm.feedback_prompts[0]
    )


def test_runtime_advice_calibrates_long_draft_when_user_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen. I over-explain when anxious.",
        structured_profile=user_profile_payload(
            weaknesses=["over-explains"],
            strengths=["steady"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    risky_draft = (
        "我刚才想了很多，其实我不是要给你压力，只是怕自己表达得不够清楚，"
        "你是不是觉得我太突然了？你现在方便说说你怎么想的吗？"
    )
    runtime, llm = _runtime(
        conn,
        drafts={
            "safe": risky_draft,
            "natural": risky_draft,
            "progressive": risky_draft,
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert "本轮控制点：你容易 over-explains" in response
    assert "推荐发法\n哈哈，那我先收着点。" in response
    assert risky_draft not in response
    assert advice_row["draft_safe"] == "哈哈，那我先收着点。"
    assert advice_row["draft_natural"] == "哈哈，那我先收着点。"
    assert advice_row["draft_progressive"] == "哈哈，那我先收着点。"
    assert len(llm.prompts) == 1


def test_runtime_advice_calibrates_long_draft_for_active_feedback_self_control_risk(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            personality_patterns=[],
            weaknesses=[],
            strengths=["steady"],
        ),
    )
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="The user pushed too fast and she said it felt pressured.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="Other target pressure feedback must not leak.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="user_feedback",
        summary="The user pushed too fast and she said it felt pressured.",
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="user_feedback",
        summary="Other target pressure feedback must not leak.",
        evidence_ids=[evidence_b.id],
    )
    repo.set_active_target(123, target_a.id)
    risky_draft = (
        "我刚才可能太急了，我不是想给你压力，只是想确认一下，"
        "你是不是觉得我推进太快？你方便说说你现在怎么想的吗？"
    )
    runtime, llm = _runtime(
        conn,
        drafts={
            "safe": risky_draft,
            "natural": risky_draft,
            "progressive": risky_draft,
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert "自控提醒：近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。" in response
    assert (
        "自控校准依据：这个对象近期反馈出现推进太快风险，"
        "已把草稿压成一条低压短句。"
    ) in response
    assert "本轮控制点：" not in response
    assert "推荐发法\n哈哈，那我先收着点。" in response
    assert risky_draft not in response
    assert "Other target pressure feedback" not in response
    assert advice_row["draft_safe"] == "哈哈，那我先收着点。"
    assert advice_row["draft_natural"] == "哈哈，那我先收着点。"
    assert advice_row["draft_progressive"] == "哈哈，那我先收着点。"
    assert len(llm.prompts) == 1


def test_runtime_advice_self_control_calibration_prefers_current_input_context(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen. I over-explain when anxious.",
        structured_profile=user_profile_payload(
            weaknesses=["over-explains"],
            strengths=["steady"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    risky_draft = (
        "我想解释一下我不是故意冷场，也不是想逼你回复，"
        "你是不是觉得我太烦了？我还能再补充说明一下吗？"
    )
    runtime, _llm = _runtime(
        conn,
        drafts={
            "safe": risky_draft,
            "natural": risky_draft,
            "progressive": risky_draft,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她一直没回，我有点想解释一下再追问她怎么想。",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert (
        "自控校准依据：当前输入含有没回/解释/追问信号，"
        "已把草稿压成一条低压短句。"
    ) in response
    assert "推荐发法\n那我先不打扰，你方便了再说。" in response
    assert "哈哈，那我先收着点。" not in response
    assert risky_draft not in response
    assert advice_row["draft_safe"] == "那我先不打扰，你方便了再说。"
    assert advice_row["draft_natural"] == "那我先不打扰，你方便了再说。"
    assert advice_row["draft_progressive"] == "那我先不打扰，你方便了再说。"


def test_runtime_feedback_prompt_includes_self_control_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen. I over-explain when anxious.",
        structured_profile=user_profile_payload(
            weaknesses=["over-explains"],
            strengths=["steady"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    risky_draft = (
        "我想解释一下我不是故意冷场，也不是想逼你回复，"
        "你是不是觉得我太烦了？我还能再补充说明一下吗？"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        drafts={
            "safe": risky_draft,
            "natural": risky_draft,
            "progressive": risky_draft,
        },
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她一直没回，我有点想解释一下再追问她怎么想。",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她还没回。",
    )

    assert len(llm.feedback_prompts) == 1
    prompt = llm.feedback_prompts[0]
    assert '<last_advice ref="last_advice">' in prompt
    assert "Natural draft: 那我先不打扰，你方便了再说。" in prompt
    assert "Self-control calibration notes:" in prompt
    assert (
        "自控校准依据：当前输入含有没回/解释/追问信号，"
        "已把草稿压成一条低压短句。"
    ) in prompt
    assert risky_draft not in prompt


def test_runtime_feedback_prompt_includes_strength_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and sincere.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady", "sincere"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    boastful_draft = (
        "我其实是一个很稳定也很真诚的人，和我相处你会发现我真的很靠谱。"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": boastful_draft,
            "natural": boastful_draft,
            "progressive": boastful_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近工作有点忙，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说晚点聊。",
    )

    assert len(llm.feedback_prompts) == 1
    prompt = llm.feedback_prompts[0]
    assert '<last_advice ref="last_advice">' in prompt
    assert "Natural draft: 那你先忙，晚点轻松点了再说。" in prompt
    assert "Strength calibration notes:" in prompt
    assert (
        "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        in prompt
    )
    assert boastful_draft not in prompt


def test_runtime_feedback_prompt_includes_reality_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    wealth_draft = (
        "下次我开私人飞机带你去海边喝咖啡，顺便安排一个高级餐厅。"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": wealth_draft,
            "natural": wealth_draft,
            "progressive": wealth_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说可以下次看看。",
    )

    assert len(llm.feedback_prompts) == 1
    prompt = llm.feedback_prompts[0]
    assert '<last_advice ref="last_advice">' in prompt
    assert "Natural draft: 那下次找个顺路的咖啡店，轻松坐一会儿。" in prompt
    assert "Reality calibration notes:" in prompt
    assert (
        "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。"
        in prompt
    )
    assert wealth_draft not in prompt


def test_runtime_advice_keeps_long_draft_without_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            personality_patterns=[],
            weaknesses=[],
            strengths=["steady"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    longer_draft = (
        "我刚才想了想，这个话题可以慢慢聊，不用急着定下来。"
        "你如果方便的话，也可以说说你更习惯什么节奏。"
    )
    runtime, _llm = _runtime(
        conn,
        drafts={
            "safe": longer_draft,
            "natural": longer_draft,
            "progressive": longer_draft,
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    assert longer_draft in response
    assert "哈哈，那我先收着点。" not in response
    assert advice_row["draft_safe"] == longer_draft
    assert advice_row["draft_natural"] == longer_draft
    assert advice_row["draft_progressive"] == longer_draft


def test_runtime_advice_response_shows_thin_target_profile_guardrail(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "对象档案：信息很薄" in response
    assert "深度判断先保守：对象档案还不足以支撑长期匹配或真实雷区判断。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_partial_target_profile_guardrail(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            hesitation_signals=[],
            boundaries_and_taboo=[],
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "对象档案：部分可用" in response
    assert "深度判断先补缺口：对象档案部分可用；深度画像前先补齐缺失背景。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_ready_target_profile_guardrail(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "对象档案：可用于策略" in response
    assert "策略判断可用：对象档案基础背景齐了；长期判断仍要随新证据更新。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_ready_target_profile_action_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "对象档案：可用于策略" in response
    assert (
        "策略动作约束：可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
        "不要写操控、施压或单向追逐的话术。"
        in response
    )
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_target_profile_source_coverage(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a1 = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about coffee next week.",
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She said slow replies are normal for her workdays.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target evidence must not count.",
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="She keeps coffee as an open option.",
        confidence=0.72,
        evidence_id=evidence_a1.id,
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="Other target insight must not count.",
        confidence=0.82,
        evidence_id=evidence_b.id,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "对象档案来源：最近证据 3 条；判断 2 条" in response
    assert "Other target evidence must not count." not in response
    assert "Other target insight must not count." not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_current_trigger_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "本轮依据：她回：哈哈" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_user_profile_evidence_count_grounding(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            strengths=["steady"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "用户画像来源：画像证据 1 条" in response
    assert "用户画像来源" not in llm.prompts[0]
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_user_voice_sample_grounding(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "哈哈行，那我收着点。",
        structured_profile=user_profile_payload(
            communication_style=["Short, lightly self-deprecating replies fit."],
            strengths=["steady"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "保留语气：Short, lightly self-deprecating replies fit." in response
    assert "语气样本：哈哈行，那我收着点。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_active_target_memory_grounding_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She likes warm playful banter.",
            current_strategy="Keep the next move light.",
        ),
    )
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="Coffee chat stayed warm and easy.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm and easy.",
        evidence_ids=[review.id],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content="Other target rolling summary must not leak.",
        covered_event_ids=[3],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha, how should I answer?",
    )

    assert "本轮立足点" in response
    assert "长期记忆：" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "近期事件：date_review: Coffee stayed warm and easy." in response
    assert "Profile:" not in response
    assert "Recent events:" not in response
    assert "Other target rolling summary" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_self_control_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She has not replied yet.",
    )
    other_trigger = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep the next message short.",
        draft_natural="那我先不打扰，你方便了再说。",
        observe_after_send=[
            "自控校准依据：当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。"
        ],
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_trigger.id,
        strategy="Other target strategy.",
        draft_natural="Other target draft.",
        observe_after_send=[
            "自控校准依据：other target note must not leak."
        ],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她还没回，我是不是要解释一下？",
    )

    assert "长期记忆：" in response
    assert "自控校准：当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。" in response
    assert "自控动作：keep next drafts short" in response
    assert "calibration_note:" not in response
    assert "self_control_action:" not in response
    assert "other target note must not leak" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_context_audit_counts_self_control_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She had not replied.",
    )
    outcome = repo.add_evidence(
        target_id=target.id,
        source_type="user_feedback",
        raw_content="I used the short draft; outcome recorded.",
    )
    other_trigger = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep it short.",
        draft_natural="那我先不打扰，你方便了再说。",
        observe_after_send=[
            "自控校准依据：当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。"
        ],
    )
    conn.execute(
        """
        UPDATE advice_records
        SET outcome_summary = ?,
            outcome_evidence_id = ?
        WHERE id = ?
        """,
        ("I used the short draft; outcome recorded.", outcome.id, advice_id),
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_trigger.id,
        strategy="Other target strategy.",
        draft_natural="Other target draft.",
        observe_after_send=[
            "自控校准依据：other target note must not leak."
        ],
    )
    conn.commit()
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她刚回了个哈哈，我怎么接？",
    )

    assert (
        "上下文审计：当前对象 target-a；待反馈=无；闭环=已反馈；自控=有；语气=无；优势=无；现实=无；长期记忆=有"
        in response
    )
    assert "自控校准：当前输入含有没回/解释/追问信号" in response
    assert "other target note must not leak" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_thin_user_profile_grounding(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and not sure what my strengths are.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded baseline yet.",
            basic_facts={},
            dating_goals=[],
            communication_style=[],
            strengths=[],
            constraints=[],
            boundaries=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "本轮立足点" in response
    assert "用户画像：偏薄；/me 还可以补：" in response
    assert "基础信息；恋爱目标；沟通风格；真实优势" in response
    assert "落地提醒：不能替你编优势、生活方式、限制或恋爱目标。" in response
    assert "本轮会保守一点" in response
    assert "缺少你的基础信息、目标、沟通风格或真实优势" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1
    assert llm.user_profile_prompts == []


def test_runtime_advice_response_shows_compact_evidence_type_layer(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她是不是只是礼貌回复我？我是不是没戏了？",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回：哈哈，可以啊。",
    )

    assert "本轮立足点" in response
    assert "本轮证据层：直聊/公开/主观" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_compact_public_evidence_weight(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她是不是只是礼貌？我还没和她私聊过，只看到主页，怎么回？",
    )

    assert "本轮立足点" in response
    assert "本轮证据权重：公开多/直聊少" in response
    assert "本轮证据层：公开/主观" in response
    assert "推荐发法" in response
    assert "公开资料边界提醒" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_public_profile_maturity_gap_next_step(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我只看到她主页和评论区，还没私聊，怎么开场？",
    )

    assert "本轮立足点" in response
    assert "本轮证据权重：公开多/直聊少" in response
    assert "证据缺口：女方直接互动 0 条" in response
    assert "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_prompt_includes_active_context_audit_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady but write short replies.",
        structured_profile=user_profile_payload(
            communication_style=["short, plain replies"],
            strengths=["steady"],
        ),
    )
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A audit history only.",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B audit history must not leak.",
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content="Profile: She likes short warm banter.",
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content="Other target memory must not leak.",
        covered_event_ids=[3, 4, 5],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha, how should I answer?",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "<context_audit>" in prompt
    assert "active_target_alias: target-a" in prompt
    assert "target_scope: active target only" in prompt
    assert "evidence_layer:" in prompt
    assert "evidence_weight:" in prompt
    assert "judgment_confidence: moderate" in prompt
    assert (
        "judgment_confidence_boundary: deterministic direct/offline evidence "
        "maturity label; not a compatibility verdict"
    ) in prompt
    assert "memory_summary: present" in prompt
    assert "memory_coverage_events: 2" in prompt
    assert (
        "derived_context_boundary: memory_summary/latest_advice_outcome are "
        "calibration context only, not evidence_refs"
    ) in prompt
    assert "calibration_memory is calibration context only" in prompt
    assert (
        "derived_context_forbidden_evidence_refs: "
        "calibration_memory, investment_signal_summary, judgment_confidence, "
        "latest_advice_outcome, memory_summary, relationship_boundary_timeline"
    ) in prompt
    assert "pending_feedback: none" in prompt
    assert "latest_advice_outcome: none" in prompt
    assert "feedback_loop: none" in prompt
    assert "user_profile_evidence_count: 1" in prompt
    assert "user_voice_sample: present" in prompt
    assert "target-b" not in prompt
    assert "B audit history must not leak." not in prompt


def test_runtime_advice_prompt_context_audit_marks_profile_update_audit_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target profile update evidence must not leak.",
    )
    repo.add_target_profile_update(
        target_id=target_b.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_b.id],
    )
    repo.add_target_profile_update(
        target_id=target_a.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_a.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "active_target_alias: target-a" in prompt
    assert "target_profile_update_audit: present" in prompt
    assert (
        "target_profile_update_audit_boundary: same-target original evidence "
        "anchors only; not a new evidence_ref"
    ) in prompt
    assert "Other target profile update evidence" not in prompt


def test_runtime_advice_prompt_context_audit_downgrades_resource_confidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说项目很急，问我能不能帮她写方案。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她找我帮忙，我怎么回比较好？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "judgment_confidence: cautious" in prompt
    assert "judgment_confidence: moderate" not in prompt


def test_runtime_advice_prompt_context_audit_shows_active_evidence_chain(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    outcome_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="She accepted the coffee plan.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target advice trigger must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="周六下午咖啡可以，我刚好那会儿比较松。",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target advice chain must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    conn.execute(
        "UPDATE advice_records SET outcome_evidence_id = ? WHERE id = ?",
        (outcome_a.id, advice_a),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    prompt = llm.prompts[0]
    assert "advice_evidence_chain: present" in prompt
    assert "outcome_evidence_chain: present" in prompt
    assert "latest_advice_outcome: present" in prompt
    assert "feedback_loop: closed" in prompt
    assert "target-b" not in prompt
    assert "Other target advice chain must not leak." not in prompt


def test_runtime_advice_prompt_includes_latest_advice_outcome_layer(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target advice trigger must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Saturday afternoon coffee works for me.",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "natural",
            1,
            "She laughed and asked which day works.",
            advice_a,
        ),
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "progressive",
            1,
            "Other target outcome must not leak.",
            advice_b,
        ),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert "本轮立足点" in response
    assert "最近建议成效：She laughed and asked which day works." in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "Other target outcome must not leak." not in response
    prompt = llm.prompts[0]
    assert "Latest Advice Outcome Layer" in prompt
    assert "<latest_advice_outcome>" in prompt
    assert "Offer one specific coffee window." in prompt
    assert "Saturday afternoon coffee works for me." in prompt
    assert "natural" in prompt
    assert "She laughed and asked which day works." in prompt
    assert "Other target strategy must not leak." not in prompt
    assert "Other target draft must not leak." not in prompt
    assert "Other target outcome must not leak." not in prompt


def test_runtime_advice_prompt_context_audit_uses_active_outcome_chain_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target advice trigger must not leak.",
    )
    outcome_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="Other target outcome must not count.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="周六下午咖啡可以，我刚好那会儿比较松。",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target advice chain must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    conn.execute(
        "UPDATE advice_records SET outcome_evidence_id = ? WHERE id = ?",
        (outcome_b.id, advice_b),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    prompt = llm.prompts[0]
    assert "advice_evidence_chain: present" in prompt
    assert "outcome_evidence_chain: absent" in prompt
    assert "latest_advice_outcome: pending" in prompt
    assert "feedback_loop: open" in prompt
    assert "Other target outcome must not count." not in prompt


def test_runtime_advice_prompt_context_audit_shows_target_profile_source_coverage(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a1 = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She prefers low-pressure plans.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target evidence must not count.",
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="She left the scheduling window open.",
        confidence=0.72,
        evidence_id=evidence_a1.id,
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="Other target insight must not count.",
        confidence=0.82,
        evidence_id=evidence_b.id,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha, how should I answer?",
    )

    prompt = llm.prompts[0]
    assert "target_profile_recent_evidence_count: 2" in prompt
    assert "target_profile_recent_insight_count: 1" in prompt
    assert "Other target evidence must not count." not in prompt
    assert "Other target insight must not count." not in prompt


def test_runtime_advice_prompt_includes_reopened_boundary_timeline(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她又问我要不要周末见面，我怎么回？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Relationship Boundary Timeline Layer" in prompt
    assert "<relationship_boundary_timeline>" in prompt
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in prompt
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in prompt
    assert (
        "Use <relationship_boundary_timeline> as derived calibration context, "
        "not as a new evidence ref."
    ) in prompt
    assert "Other target" not in prompt
    assert "target-b" not in prompt


def test_runtime_advice_prompt_context_audit_marks_reopened_boundary_timeline(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她又问我要不要周末见面，我怎么回？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "relationship_boundary_timeline: present" in prompt
    assert (
        "relationship_boundary_timeline_boundary: same-target derived "
        "calibration only; not a new evidence_ref"
    ) in prompt
    assert "Other target" not in prompt
    assert "target-b" not in prompt


def test_runtime_advice_prompt_context_audit_marks_thin_target_profile_depth(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha, how should I answer?",
    )

    prompt = llm.prompts[0]
    assert "target_profile_depth: thin" in prompt
    assert (
        "target_profile_depth_guardrail: avoid long-term fit, hidden taboo, "
        "or deep profile claims"
        in prompt
    )
    assert (
        "target_profile_action: target profile is thin; draft only a low-pressure "
        "opener, evidence-gathering question, or observation step; do not write "
        "deep psychological reads, long-term fit claims, hidden-taboo claims, or "
        "heart-piercing strategy lines."
        in prompt
    )


def test_runtime_advice_prompt_context_audit_marks_partial_target_profile_depth(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "met through a friend",
                "current_status": "we have chatted twice",
            },
            interest_signals=["she asked about coffee next week"],
            preferences={"topics": ["coffee"]},
            boundaries_and_taboo=[],
            match_assessment={"desired_next_step": "offer one low-pressure window"},
            current_strategy="Offer one low-pressure coffee window.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha, how should I answer?",
    )

    prompt = llm.prompts[0]
    assert "target_profile_depth: partial" in prompt
    assert (
        "target_profile_depth_guardrail: use available profile cautiously; "
        "ask for missing baseline before deep claims"
        in prompt
    )
    assert (
        "target_profile_action: target profile is partial; use only known "
        "profile facts for small next moves, ask for missing baseline, and do "
        "not turn scattered preferences or signals into hidden-taboo, "
        "investment, long-term fit, or deep psychological claims."
        in prompt
    )


def test_runtime_advice_prompt_context_audit_marks_ready_target_profile_depth(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "met through a friend",
                "current_status": "we have chatted twice",
            },
            interest_signals=["she asked about coffee next week"],
            preferences={"topics": ["coffee"]},
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={
                "desired_next_step": "offer one low-pressure coffee window",
            },
            current_strategy="Offer one low-pressure coffee window.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha, how should I answer?",
    )

    prompt = llm.prompts[0]
    assert "target_profile_depth: ready_for_strategy" in prompt
    assert (
        "target_profile_depth_guardrail: strategy use allowed; keep long-term "
        "claims updated with new evidence"
        in prompt
    )
    assert (
        "target_profile_action: target profile is ready for strategy; use it for "
        "evidence-bound pacing and grounded drafts, keep deep claims tied to "
        "current evidence and uncertainty, and do not write manipulative "
        "heart-hacking, pressure, or non-reciprocal pursuit tactics."
        in prompt
    )


def test_runtime_advice_prompt_includes_active_pending_feedback_layer_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target pending trigger must not leak.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="周六下午咖啡可以，我刚好那会儿比较松。",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other pending strategy must not leak.",
        draft_natural="Other pending draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Pending Feedback Layer" in prompt
    assert "<pending_feedback>" in prompt
    assert "outcome_status: unknown" in prompt
    assert "latest_strategy: Offer one specific coffee window." in prompt
    assert "latest_natural_draft: 周六下午咖啡可以，我刚好那会儿比较松。" in prompt
    assert "Do not assume the last advice worked." in prompt
    assert "Ask for /feedback if the next move depends on that outcome." in prompt
    assert "pending_feedback: open" in prompt
    assert "target-b" not in prompt
    assert "Other pending strategy must not leak." not in prompt
    assert "Other pending draft must not leak." not in prompt


def test_runtime_advice_prompt_includes_active_self_control_watch_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="The user pushed too fast and she said it felt pressured.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="Other target pressure feedback must not leak.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="user_feedback",
        summary="The user pushed too fast and she said it felt pressured.",
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="user_feedback",
        summary="Other target pressure feedback must not leak.",
        evidence_ids=[evidence_b.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Self-Control Watch Layer" in prompt
    assert "<self_control_watch>" in prompt
    assert "source_event: The user pushed too fast and she said it felt pressured." in prompt
    assert "Keep the next advice low-pressure" in prompt
    assert (
        "self_control_action: because recent feedback risk is 推进太快, make the "
        "next draft one light closing or steadying move; do not ask multiple "
        "questions, chase, justify, or escalate."
        in prompt
    )
    assert "self_control_watch: present" in prompt
    assert "Other target pressure feedback must not leak." not in prompt


def test_runtime_advice_prompt_context_audit_marks_self_control_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Self-control layer:\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Self-control layer:\n"
            "calibration_note: Other target calibration must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "self_control_watch: absent" in prompt
    assert "self_control_calibration_memory: present" in prompt
    assert (
        "self_control_calibration_boundary: same-target memory calibration "
        "only; not target evidence"
    ) in prompt
    assert "Other target calibration must not leak." not in prompt


def test_runtime_advice_prompt_context_audit_marks_user_voice_calibration(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I speak in short dry replies.",
        structured_profile=user_profile_payload(
            communication_style=[
                "避免油腻、戏剧化或机器人腔；草稿要更像用户平时会说的话。"
            ],
            voice_samples=["哈哈行，那我收着点。"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "user_voice_sample: present" in prompt
    assert "user_voice_calibration: present" in prompt
    assert (
        "user_voice_calibration_boundary: user voice/style calibration only; "
        "not target evidence"
    ) in prompt


def test_runtime_advice_prompt_context_audit_counts_voice_style_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: Other target voice memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "user_voice_calibration: absent" in prompt
    assert "voice_style_calibration_memory: present" in prompt
    assert (
        "voice_style_calibration_boundary: same-target voice/style "
        "calibration only; not target evidence"
    ) in prompt
    assert "Other target voice memory must not leak." not in prompt


def test_runtime_advice_prompt_context_audit_marks_user_strength_calibration(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and sincere.",
        structured_profile=user_profile_payload(
            communication_style=[],
            strengths=["steady", "sincere"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "user_strength_calibration: present" in prompt
    assert (
        "user_strength_calibration_boundary: user baseline calibration only; "
        "do not invent status/identity/wealth or treat strengths as target evidence"
    ) in prompt


def test_runtime_advice_prompt_context_audit_counts_strength_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am still figuring out my strengths.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=[],
            weaknesses=[],
        ),
    )
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: Other target strength memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "user_strength_calibration: present" in prompt
    assert "Other target strength memory must not leak." not in prompt


def test_runtime_advice_prompt_context_audit_counts_reality_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target reality memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "reality_calibration_memory: present" in prompt
    assert (
        "reality_calibration_boundary: same-target calibration only; "
        "do not invent or imply undisclosed income, assets, spending power, identity, or status"
    ) in prompt
    assert "Other target reality memory must not leak." not in prompt


def test_runtime_advice_prompt_includes_active_calibration_memory_layer_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Self-control layer:\n"
            "recent_feedback_risk: 推进太快\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Self-control layer:\n"
            "calibration_note: Other target self-control memory must not leak.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: Other target voice memory must not leak.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target reality memory must not leak.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: Other target strength memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈，我怎么接？",
    )

    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Calibration Memory Layer" in prompt
    assert "<calibration_memory>" in prompt
    assert "self_control_calibration_memory: present" in prompt
    assert "voice_style_calibration_memory: present" in prompt
    assert "reality_calibration_memory: present" in prompt
    assert "strength_calibration_memory: present" in prompt
    assert (
        "calibration_memory_boundary: same-target calibration only; "
        "not a new evidence ref and not target evidence"
    ) in prompt
    assert "当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。" in prompt
    assert "已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in prompt
    assert "不使用未披露的收入、资产、消费能力或身份地位做人设。" in prompt
    assert "把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in prompt
    assert "Other target self-control memory must not leak." not in prompt
    assert "Other target voice memory must not leak." not in prompt
    assert "Other target reality memory must not leak." not in prompt
    assert "Other target strength memory must not leak." not in prompt


def test_runtime_advice_context_audit_shows_user_voice_calibration_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I speak in short dry replies.",
        structured_profile=user_profile_payload(
            communication_style=["short, dry replies"],
            strengths=[],
            voice_samples=["哈哈行，那我收着点。"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈，我怎么接？",
    )

    assert (
        "上下文审计：当前对象 target-a；待反馈=无；闭环=无；自控=无；语气=有；优势=无；现实=无；长期记忆=有"
        in response
    )
    assert "保留语气：short, dry replies" in response
    assert "语气样本：I speak in short dry replies." in response
    assert len(llm.prompts) == 1


def test_runtime_advice_context_audit_counts_voice_style_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        ),
        covered_event_ids=[1],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈，我怎么接？",
    )

    assert (
        "上下文审计：当前对象 target-a；待反馈=无；闭环=无；自控=无；语气=有；优势=无；现实=无；长期记忆=有"
        in response
    )
    assert (
        "长期记忆：语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        in response
    )
    assert len(llm.prompts) == 1


def test_runtime_advice_context_audit_shows_user_strength_calibration_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and sincere.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady", "sincere"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    assert (
        "上下文审计：当前对象 target-a；待反馈=无；闭环=无；自控=无；语气=有；优势=有；现实=无；长期记忆=有"
        in response
    )
    assert "可用优势：steady; sincere" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_context_audit_counts_strength_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am still figuring out my strengths.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=[],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        ),
        covered_event_ids=[1],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回了哈哈哈，我怎么接？",
    )

    assert "上下文审计：当前对象 target-a" in response
    assert "优势=有" in response
    assert "长期记忆=有" in response
    assert "长期记忆：优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_context_audit_counts_reality_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。"
        ),
        covered_event_ids=[1],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )

    assert "上下文审计：当前对象 target-a" in response
    assert "现实=有" in response
    assert "长期记忆=有" in response
    assert "长期记忆：现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_memory_summary_prioritizes_reality_calibration_over_generic_lines(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes calm practical messages.\n"
            "Recent events: chat_text: She said coffee sounds good.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions"
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target reality memory must not leak."
        ),
        covered_event_ids=[3],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )

    assert "上下文审计：当前对象 target-a" in response
    assert "现实=有" in response
    assert "长期记忆=有" in response
    assert "长期记忆：现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "Other target reality memory must not leak." not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_active_self_control_grounding_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="The user pushed too fast and she said it felt pressured.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="Other target pressure feedback must not leak.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="user_feedback",
        summary="The user pushed too fast and she said it felt pressured.",
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="user_feedback",
        summary="Other target pressure feedback must not leak.",
        evidence_ids=[evidence_b.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert "本轮立足点" in response
    assert "自控提醒：近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。" in response
    assert "近期自控风险：推进太快" in response
    assert "Other target pressure feedback must not leak." not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_context_audit_grounding_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target audit trigger must not leak.",
    )
    feedback_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="The user pushed too fast and she said it felt pressured.",
    )
    feedback_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="Other target pressure feedback must not leak.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Saturday afternoon coffee works for me.",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other pending strategy must not leak.",
        draft_natural="Other pending draft must not leak.",
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content="Profile: She likes warm playful banter.",
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content="Other target memory must not leak.",
        covered_event_ids=[2],
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="user_feedback",
        summary="The user pushed too fast and she said it felt pressured.",
        evidence_ids=[feedback_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="user_feedback",
        summary="Other target pressure feedback must not leak.",
        evidence_ids=[feedback_b.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert "本轮立足点" in response
    assert (
        "上下文审计：当前对象 target-a；待反馈=有；闭环=待反馈；自控=有；语气=无；优势=无；现实=无；长期记忆=有"
        in response
    )
    assert (
        "判断置信度：中等；已有女方直接互动/线下复盘，"
        "但长期匹配仍要随新回复和现实相处更新。"
    ) in response
    assert "target-b" not in response
    assert "Other target" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_latest_profile_update_audit_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target profile update evidence must not leak.",
    )
    repo.add_target_profile_update(
        target_id=target_b.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_b.id],
    )
    repo.add_target_profile_update(
        target_id=target_a.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_a.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert "本轮立足点" in response
    assert "最近画像依据" in response
    assert "更新任务：ordinary_advice" in response
    assert "画像依据：chat_text" in response
    assert "She asked about my weekend and accepted a coffee break." in response
    assert "Other target profile update evidence" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_closed_feedback_loop_grounding(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    outcome_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="She accepted the coffee plan.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target pending trigger must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Saturday afternoon coffee works for me.",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other pending strategy must not leak.",
        draft_natural="Other pending draft must not leak.",
    )
    conn.execute(
        "UPDATE advice_records SET outcome_evidence_id = ? WHERE id = ?",
        (outcome_a.id, advice_a),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert (
        "上下文审计：当前对象 target-a；待反馈=无；闭环=已反馈；自控=无；语气=无；优势=无；现实=无；长期记忆=有"
        in response
    )
    assert "target-b" not in response
    assert "Other target" not in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_surfaces_acknowledged_unknown_target_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "Douyin public profile",
                "what_happened_so_far": "no direct chat yet",
                "boundaries": "暂未发现明确边界/雷区",
            },
            preferences={"known_interests_status": "兴趣暂时不知道"},
            boundaries_and_taboo=[],
            match_assessment={"desired_next_step": "send a low-pressure opener"},
            current_strategy="Use public context lightly and wait for real replies.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="How should I open the conversation?",
    )

    assert "本轮立足点" in response
    assert "暂未知：兴趣暂时不知道；暂未发现明确边界/雷区" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_response_shows_pending_feedback_grounding_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target pending trigger must not leak.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Saturday afternoon coffee works for me.",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other pending strategy must not leak.",
        draft_natural="Other pending draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for the weekend chat.",
    )

    assert "本轮立足点" in response
    assert "待反馈：" in response
    assert "上一条建议还没有回传结果" in response
    assert "Offer one specific coffee window." in response
    assert "本轮会保守一点" in response
    assert "Other pending strategy must not leak." not in response
    assert "Other pending draft must not leak." not in response
    assert len(llm.prompts) == 1


def test_runtime_guards_deep_judgment_when_profiles_are_thin(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？她真正的雷区是什么？",
    )
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "上下文成熟度提醒" in response
    assert "Context maturity guard" in response
    assert "我先不急着做长期匹配、真实雷区或深度画像判断" in response
    assert "not enough grounded context for deep compatibility" in response
    assert "对象信息缺口" in response
    assert "你们怎么认识" in response
    assert "Target context gaps" in response
    assert "how_met: how you met her, beyond just the app or channel" in response
    assert "你的画像缺口" in response
    assert "基础信息：年龄、地区、工作或生活基线" in response
    assert "User profile gaps" in response
    assert "basic_facts: age/city/work or lifestyle baseline" in response
    assert "能提高判断置信度的证据" in response
    assert "她怎么回、多久回、是否主动延续话题" in response
    assert "你们怎么认识、是否同事/共同圈子/异地/时间压力" in response
    assert "你的基础情况、真实优势、沟通风格和不能伪装的边界" in response
    assert "低压补证据模板" in response
    assert "1. 她对我本人的原话/截图：" in response
    assert "2. 回复节奏和是否主动延展：" in response
    assert "3. 我们怎么认识、现实约束或共同圈子：" in response
    assert "先补事实，不用先下结论。" in response
    assert "Evidence that would raise confidence" in response
    assert "证据趋势提醒：不要把冷淡自动解释成不喜欢" in response
    assert "安全下一步" in response
    assert "Safe next step: keep the read provisional" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_guard_shows_next_context_for_thin_online_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has a public Douyin profile, but direct context is thin.",
            relationship_context={
                "how_met": "saw her public profile on Douyin",
                "channel": "online",
            },
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            risk_summary="Evidence is too thin for deep judgment.",
            open_questions=[],
            current_strategy=None,
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "上下文成熟度提醒" in response
    assert "下一条对象补充建议" in response
    assert "线上主页补充" in response
    assert "是否已经私聊过" in response
    assert "公开资料不要当成亲密信号" in response
    assert "用户画像补充" in response
    assert "/me" in response
    assert "不能替你编身份、收入、状态或经历" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_guard_blocks_public_only_evidence_with_complete_profiles(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a 29-year-old Shenzhen engineer looking for a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="Her public profile suggests coffee and weekend markets.",
            relationship_context={
                "how_met": "saw her public Douyin profile",
                "what_happened_so_far": "no direct chat yet",
                "boundaries": "no sensitive context known",
            },
            interest_signals=["public profile mentions coffee"],
            preferences={"topics": ["coffee", "weekend markets"]},
            boundaries_and_taboo=["avoid over-reading public posts"],
            match_assessment={"desired_next_step": "open with a light topic"},
            current_strategy="Use a low-pressure opener from coffee.",
        ),
    )
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Public Douyin profile screenshot: coffee and weekend markets.",
        attachment_path="profile.jpg",
        caption="public profile screenshot",
    )
    repo.update_evidence_analysis(
        evidence_id=evidence.id,
        target_id=target.id,
        raw_content="Public Douyin profile screenshot: coffee and weekend markets.",
        extracted_facts={
            "source_kind": "social_profile",
            "summary": "Public profile clues only.",
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    assert "上下文成熟度提醒" in response
    assert "公开资料线索还不能支撑长期匹配判断" in response
    assert "女方直接互动证据：0 条" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in response
    assert "深度关系判断" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_missing_user_baseline_as_provisional(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            hesitation_signals=["slow replies after work"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee break stayed warm and low pressure.",
        evidence_ids=[evidence.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：target-a" in response
    assert "上下文成熟度提醒" not in response
    assert "用户基线不足" in response
    assert "Missing user baseline" in response
    assert "/me" in response
    assert "缺少你的基础信息、真实优势、沟通风格和不能伪装的边界" in response
    assert "长期匹配判断会更保守" in response
    assert "Deep fit judgments stay more conservative" in response
    assert "用户风险视角" not in response
    assert "User risk lens" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_shows_target_profile_action_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee break stayed warm and low pressure.",
        evidence_ids=[evidence.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：target-a" in response
    assert "对象档案深度：ready_for_strategy" in response
    assert "深度约束：可用于策略；长期判断仍要随新证据更新" in response
    assert (
        "策略动作约束：可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
        "不要写操控、施压或单向追逐的话术。"
        in response
    )
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_guard_catches_short_fit_question(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适合我吗？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "上下文成熟度提醒" in response
    assert "我先不急着做长期匹配、真实雷区或深度画像判断" in response
    assert "对象信息缺口" in response
    assert "你的画像缺口" in response
    assert "下一条对象补充建议" in response
    assert "用户画像补充" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


@pytest.mark.parametrize(
    "text",
    [
        "她是不是在吊着我？",
        "她是不是在养鱼？",
        "她是不是把我当备胎？",
        "她是不是捞女？",
        "她是不是很拜金？",
        "她是不是图我钱？",
        "她是不是在利用我？",
        "她是不是套路我？",
        "她是不是在玩我？",
        "她是不是骗我？",
    ],
)
def test_runtime_guards_high_risk_attribution_when_profiles_are_thin(conn, text):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text=text,
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "上下文成熟度提醒" in response
    assert "高风险归因提醒" in response
    assert "先不要把冷淡、模糊回应、金钱相关话题或节奏不一致直接解释成吊着、养鱼、备胎、拜金、骗钱、利用或套路" in response
    assert "对象信息缺口" in response
    assert "你的画像缺口" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_keeps_high_risk_attribution_caution_when_mature(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=["she asks follow-up questions"],
            hesitation_signals=["slow replies after work"],
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee break stayed warm and low pressure.",
        evidence_ids=[evidence.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她是不是在吊着我？是不是捞女？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：target-a" in response
    assert "高风险归因提醒" in response
    assert "不要直接给她贴吊着、养鱼、备胎、拜金、骗钱、利用或套路标签" in response
    assert "先看可验证证据" in response
    assert "资源/金钱请求" in response
    assert "明确拒绝或边界" in response
    assert "High-risk attribution caution" in response
    assert "avoid labeling her as manipulative" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_high_risk_attribution_with_reply_request_still_generates_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说这周忙，我有点怀疑她在养鱼，我怎么回",
    )

    assert "推荐发法" in response
    assert "上下文成熟度提醒" not in response
    assert len(llm.prompts) == 1


def test_runtime_money_attribution_with_reply_request_still_generates_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她问我收入，我有点担心她图钱，我怎么回",
    )

    assert "推荐发法" in response
    assert "上下文成熟度提醒" not in response
    assert len(llm.prompts) == 1


def test_runtime_exploitation_attribution_with_reply_request_still_generates_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近很忙，我有点担心她在套路我，我怎么回",
    )

    assert "推荐发法" in response
    assert "上下文成熟度提醒" not in response
    assert len(llm.prompts) == 1


def test_runtime_guards_deep_judgment_during_target_profile_clarification(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "missing_fields": ["how_met"]},
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？",
    )
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "上下文成熟度提醒" in response
    assert "Context maturity guard" in response
    assert "对象信息缺口" in response
    assert "你们怎么认识" in response
    assert "Target context gaps" in response
    assert "你的画像缺口" in response
    assert "基础信息：年龄、地区、工作或生活基线" in response
    assert "User profile gaps" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )


def test_runtime_deep_judgment_with_mature_profiles_is_read_only_report(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            hesitation_signals=["slow replies after work"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            relationship_context={
                "how_met": "other target",
                "current_status": "other target status",
            },
            interest_signals=["Other target interest must not leak."],
            boundaries_and_taboo=["Other target boundary must not leak."],
            match_assessment={
                "fit": "other target fit",
                "desired_next_step": "other target next step",
            },
        ),
    )
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Recent events: date_review: Coffee stayed warm and easy.\n"
            "Risk summary: Keep workplace pace light."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content="Other target rolling summary must not leak.",
        covered_event_ids=[3],
    )
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee break stayed warm and low pressure.",
        evidence_ids=[evidence.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她约后还没回，我怎么回",
    )
    _insert_insight(
        conn,
        target_id=target.id,
        claim="She is open to light contact, but work context adds caution.",
        confidence=0.70,
        evidence_id=evidence.id,
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        strategy="Invite without pressure.",
        draft_natural="Lunch sometime this week?",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "natural",
            1,
            "She laughed and asked which day works.",
            advice_id,
        ),
    )
    conn.commit()
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "深度关系判断：target-a" in response
    assert "Deep relationship read: target-a" in response
    assert "读取类型：只读、基于证据、暂定" in response
    assert "Read type: read-only, evidence-grounded, provisional" in response
    assert (
        "判断置信度：中等；已有女方直接互动/线下复盘，"
        "但长期匹配仍要随新回复和现实相处更新。"
    ) in response
    assert (
        "Judgment confidence: moderate; there is direct interaction or an "
        "offline review, but long-term fit still needs later replies and "
        "real-world time together."
    ) in response
    assert "阶段：warming" in response
    assert "Stage: warming" in response
    assert "匹配雷达：promising but provisional" in response
    assert "Fit: fit: promising but unproven" in response
    assert "Compatibility radar: promising but provisional" in response
    assert "要尊重的边界：avoid workplace gossip and pressure" in response
    assert "Boundaries / taboo: avoid workplace gossip and pressure" in response
    assert "Risk: Shared workplace context makes heavy pursuit risky." in response
    assert "用户风险视角" in response
    assert "User risk lens" in response
    assert "patterns: over-explains when anxious" in response
    assert "watch risks: over-explains" in response
    assert (
        "Self-control reminder: because your risk is over-explains and her "
        "sensitive boundary is avoid workplace gossip and pressure"
    ) in response
    assert "自我克制提醒：这段关系里你最该控制的是 over-explains" in response
    assert (
        "因为她的敏感边界是 avoid workplace gossip and pressure"
        in response
    )
    assert "证据类型分层" in response
    assert "Evidence type layer" in response
    assert "用户求助/主观判断：1 条" in response
    assert "女方直接互动：1 条" in response
    assert "不要把你的焦虑、猜测或求助当成她的投入" in response
    assert "证据锚点" in response
    assert "Evidence anchors" in response
    assert "event: date_review: Coffee break stayed warm and low pressure." in response
    assert (
        "insight: She is open to light contact, but work context adds caution."
        in response
    )
    assert "Latest advice outcome" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "Invite without pressure." in response
    assert "Lunch sometime this week?" in response
    assert "She laughed and asked which day works." in response
    assert "长期记忆摘要" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "近期事件：date_review: Coffee stayed warm and easy." in response
    assert "风险摘要：Keep workplace pace light." in response
    assert "下一步观察：Does she initiate outside work context?" in response
    assert "Next observation: Does she initiate outside work context?" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_single_offline_review_boundary_without_post_date_continuity(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They had one warm offline coffee meeting.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "one coffee meeting happened",
                "last_meeting": "coffee after work",
                "solo_interaction": "yes",
                "sensitive_context": "shared workplace",
            },
            interest_signals=["she laughed during coffee"],
            hesitation_signals=[],
            boundaries_and_taboo=["avoid workplace pressure"],
            match_assessment={"fit": "promising but unproven"},
            risk_summary="Still early; no post-date continuity yet.",
            open_questions=["Whether she continues after the meeting"],
            current_strategy="Wait for post-meeting continuity before escalating.",
        ),
    )
    repo.set_active_target(123, target.id)
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content=(
            "We had coffee after work and she laughed, but I have not heard "
            "from her after it."
        ),
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee was warm but still a single meeting.",
        evidence_ids=[review.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：target-a" in response
    assert "单次见面边界" in response
    assert "不能直接当成长期匹配、隐藏雷区或稳定吸引结论" in response
    assert "约后延续：还没有看到复盘后的新直接互动证据" in response
    assert "复盘后已经有新的直接互动证据" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_post_review_continuity_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    plain_target = repo.create_target(alias="plain-continuity", source="telegram")
    concrete_target = repo.create_target(
        alias="concrete-continuity",
        source="telegram",
    )
    for target in (plain_target, concrete_target):
        repo.update_target_profile(
            target.id,
            structured_profile=target_profile_payload(
                summary="They had one warm offline coffee meeting.",
                relationship_stage=RelationshipStage.WARMING.value,
                relationship_context={
                    "how_met": "offline colleague",
                    "current_status": "one coffee meeting happened",
                    "last_meeting": "coffee after work",
                    "solo_interaction": "yes",
                    "sensitive_context": "shared workplace",
                },
                interest_signals=["she laughed during coffee"],
                boundaries_and_taboo=["avoid workplace pressure"],
                match_assessment={"fit": "promising but unproven"},
                risk_summary="Still early; post-date continuity quality matters.",
                open_questions=["Whether she continues after the meeting"],
                current_strategy="Wait for post-meeting continuity before escalating.",
            ),
        )

    plain_review = repo.add_evidence(
        target_id=plain_target.id,
        source_type="date_review",
        raw_content="We had coffee after work and the conversation felt warm.",
    )
    repo.add_interaction_event(
        target_id=plain_target.id,
        event_type="date_review",
        summary="Coffee was warm but still a single meeting.",
        evidence_ids=[plain_review.id],
    )
    repo.add_evidence(
        target_id=plain_target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: haha, thanks.",
    )
    concrete_review = repo.add_evidence(
        target_id=concrete_target.id,
        source_type="date_review",
        raw_content="We had coffee after work and she asked about my weekend.",
    )
    repo.add_interaction_event(
        target_id=concrete_target.id,
        event_type="date_review",
        summary="Coffee was warm; she asked about the weekend.",
        evidence_ids=[concrete_review.id],
    )
    repo.add_evidence(
        target_id=concrete_target.id,
        source_type="chat_text",
        raw_content="After the coffee she replied: next week also works.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    repo.set_active_target(123, plain_target.id)
    plain_response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )
    repo.set_active_target(123, concrete_target.id)
    concrete_response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：plain-continuity" in plain_response
    assert "约后延续：复盘后已经有新的直接互动证据" in plain_response
    assert (
        "推进边界：有约后回应不等于稳定吸引；除非她主动延展或给出具体安排，先保持低压观察。"
        in plain_response
    )
    assert "行动建议：可以更积极但仍低压" not in plain_response
    assert "单次见面边界" not in plain_response
    assert "深度关系判断：concrete-continuity" in concrete_response
    assert "约后延续：复盘后已经有新的直接互动证据" in concrete_response
    assert (
        "行动建议：可以更积极但仍低压，围绕她确认的时间/话题把下一次安排落到具体时间地点。"
        in concrete_response
    )
    assert (
        "边界：这仍不是稳定吸引或长期匹配结论，不要连环追问或突然加码。"
        in concrete_response
    )
    assert "推进边界：有约后回应不等于稳定吸引" not in concrete_response
    assert "单次见面边界" not in concrete_response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_multiple_offline_reviews_as_stronger_but_provisional(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="steady-offline", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have met offline more than once with continued contact.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "two coffee/lunch meetings happened",
                "last_meeting": "lunch after work",
                "solo_interaction": "yes",
                "sensitive_context": "shared workplace",
            },
            interest_signals=[
                "she asked follow-up questions across meetings",
                "she confirmed another time after the second meeting",
            ],
            boundaries_and_taboo=["avoid workplace pressure"],
            match_assessment={"fit": "promising but still provisional"},
            risk_summary="More grounded than one meeting, but still needs time.",
            open_questions=["Whether this continues outside workplace rhythm"],
            current_strategy="Keep building with concrete low-pressure plans.",
        ),
    )
    repo.set_active_target(123, target.id)
    first_review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="First coffee after work was warm and she asked about my weekend.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="First coffee stayed warm and low pressure.",
        evidence_ids=[first_review.id],
        event_time=1.0,
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After first coffee she replied: next week also works.",
    )
    second_review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="Second lunch went well; she asked about a book I mentioned.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Second lunch continued the same warm rhythm.",
        evidence_ids=[second_review.id],
        event_time=2.0,
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=(
            "After second lunch she confirmed Thursday evening also works "
            "and asked which place."
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：steady-offline" in response
    assert (
        "判断置信度：较高证据成熟度；已有多次线下互动和约后具体延续，"
        "但这仍是证据成熟度，不是长期匹配结论。"
    ) in response
    assert (
        "Judgment confidence: higher evidence maturity; there are repeated "
        "offline interactions and concrete post-date continuity, but this is "
        "still evidence maturity, not a long-term fit verdict."
    ) in response
    assert "线下复盘延续边界" in response
    assert "多次线下互动：已有 2 次线下复盘" in response
    assert "这比单次见面更有参考价值" in response
    assert "仍然不是长期匹配或稳定吸引的最终结论" in response
    assert "约后延续：复盘后已经有新的直接互动证据" in response
    assert (
        "行动建议：可以更积极但仍低压，围绕她确认的时间/话题把下一次安排落到具体时间地点。"
        in response
    )
    assert "单次见面边界" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_downgrades_repeated_offline_with_polite_latest_continuity(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="cooling-offline", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They met twice, but the latest post-date reply is thin.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "two meetings happened",
                "last_meeting": "lunch after work",
                "solo_interaction": "yes",
                "sensitive_context": "shared workplace",
            },
            interest_signals=["she accepted earlier coffee"],
            hesitation_signals=["latest post-date reply was polite and thin"],
            boundaries_and_taboo=["avoid workplace pressure"],
            match_assessment={"fit": "uncertain; watch latest continuity quality"},
            risk_summary="Past warmth should not override the latest thin reply.",
            open_questions=["Whether she reopens with concrete plans"],
            current_strategy="Lower pressure and observe whether she reopens.",
        ),
    )
    repo.set_active_target(123, target.id)
    first_review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="First coffee after work was warm and she asked about my weekend.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="First coffee stayed warm and low pressure.",
        evidence_ids=[first_review.id],
        event_time=1.0,
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After first coffee she replied: next week also works.",
    )
    second_review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="Second lunch was okay, but she seemed a bit rushed near the end.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Second lunch happened but the energy was lower.",
        evidence_ids=[second_review.id],
        event_time=2.0,
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After second lunch she replied: haha, thanks.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：cooling-offline" in response
    assert (
        "判断置信度：谨慎；已有多次线下互动，但最近约后延续偏礼貌/低信息，"
        "不要用过去热度覆盖当前低投入。"
    ) in response
    assert (
        "Judgment confidence: cautious; there are repeated offline interactions, "
        "but the latest post-date continuity is polite or low-information, so "
        "do not let past warmth override current low investment."
    ) in response
    assert "线下复盘延续边界" in response
    assert "多次线下互动：已有 2 次线下复盘" in response
    assert "最近约后延续偏低信息" in response
    assert "先降压观察她是否重新主动延展或给出具体安排" in response
    assert "行动建议：可以更积极但仍低压" not in response
    assert "较高证据成熟度" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_downgrades_repeated_offline_with_vague_latest_deferral(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="vague-deferral", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They met twice, but the latest post-date reply stayed vague.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "two meetings happened",
                "last_meeting": "dinner after work",
                "solo_interaction": "yes",
                "sensitive_context": "shared workplace",
            },
            interest_signals=["she accepted an earlier concrete plan"],
            hesitation_signals=["latest post-date reply had no concrete time"],
            boundaries_and_taboo=["avoid workplace pressure"],
            match_assessment={"fit": "uncertain; latest continuity is vague"},
            risk_summary="Vague deferral after repeated meetings needs cooling.",
            open_questions=["Whether she offers a concrete alternative time"],
            current_strategy="Stop chasing vague deferrals.",
        ),
    )
    repo.set_active_target(123, target.id)
    first_review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="First coffee after work was warm and she asked about my weekend.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="First coffee stayed warm and low pressure.",
        evidence_ids=[first_review.id],
        event_time=1.0,
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After first coffee she replied: next week also works.",
    )
    second_review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="Second dinner was fine, but she did not extend the topic much.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Second dinner happened but she did not extend much.",
        evidence_ids=[second_review.id],
        event_time=2.0,
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After second dinner she replied: 最近忙，下次吧。",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：vague-deferral" in response
    assert (
        "判断置信度：谨慎；已有多次线下互动，但最近约后延续没有落具体安排，"
        "不要把模糊拖延当成机会承诺。"
    ) in response
    assert (
        "Judgment confidence: cautious; there are repeated offline interactions, "
        "but the latest post-date continuity has no concrete next plan, so do "
        "not treat vague deferral as an opportunity promise."
    ) in response
    assert "线下复盘延续边界" in response
    assert "多次线下互动：已有 2 次线下复盘" in response
    assert "最近约后延续没有落具体安排" in response
    assert "先停止追具体安排，观察她是否主动给出替代时间" in response
    assert "行动建议：可以更积极但仍低压" not in response
    assert "较高证据成熟度" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_conflict_repair_continuity_without_escalation(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="repair-target", source="telegram")
    other_target = repo.create_target(alias="other-target", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are repairing after a misunderstanding.",
            relationship_stage=RelationshipStage.REPAIRING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "repairing after missed reply tension",
                "sensitive_context": "shared workplace",
            },
            interest_signals=[],
            hesitation_signals=["she was upset after a missed reply"],
            boundaries_and_taboo=["avoid repeated pressure while repairing"],
            match_assessment={"fit": "unknown until repair stabilizes"},
            risk_summary="Repair needs lower pressure, not pursuit escalation.",
            open_questions=["Whether she can talk calmly after the apology"],
            current_strategy="Acknowledge once, give room, and watch if she reopens.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target repair context must not leak.",
            relationship_stage=RelationshipStage.REPAIRING.value,
            relationship_context={"current_status": "other repair"},
        ),
    )
    repo.set_active_target(123, target.id)
    repair = repo.add_evidence(
        target_id=target.id,
        source_type="conflict_repair",
        raw_content=(
            "She was upset because I missed her messages. I apologized once "
            "and told her I would give her space."
        ),
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="conflict_repair",
        summary="Missed reply caused tension; user sent one low-pressure apology.",
        evidence_ids=[repair.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After the apology she replied: we can talk tomorrow.",
    )
    other_repair = repo.add_evidence(
        target_id=other_target.id,
        source_type="conflict_repair",
        raw_content="Other target repair evidence must not leak.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="conflict_repair",
        summary="Other target repair event must not leak.",
        evidence_ids=[other_repair.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：repair-target" in response
    assert "冲突修复状态" in response
    assert (
        "修复事件：Missed reply caused tension; user sent one low-pressure apology."
        in response
    )
    assert "修复后延续：对方愿意继续沟通或给出具体沟通窗口。" in response
    assert "这只能说明修复有窗口，不是升温或推进关系的证据。" in response
    assert "下一步：继续低压、承认影响、不要把修复当作暧昧升级机会。" in response
    assert "Other target" not in response
    assert "other-target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_conflict_repair_rejection_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="repair-boundary", source="telegram")
    other_target = repo.create_target(alias="other-repair", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are after a conflict repair attempt.",
            relationship_stage=RelationshipStage.REPAIRING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "repair attempt after conflict",
                "sensitive_context": "shared workplace",
            },
            interest_signals=[],
            hesitation_signals=["she set a boundary after repair"],
            boundaries_and_taboo=["respect explicit boundary"],
            match_assessment={"fit": "closed unless she reopens clearly"},
            risk_summary="Stop pursuing after explicit boundary.",
            open_questions=["None unless she reopens clearly"],
            current_strategy="Respect the boundary and stop sending follow-ups.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target repair context must not leak.",
            relationship_stage=RelationshipStage.REPAIRING.value,
            relationship_context={"current_status": "other repair"},
        ),
    )
    repo.set_active_target(123, target.id)
    repair = repo.add_evidence(
        target_id=target.id,
        source_type="conflict_repair",
        raw_content="I apologized after pushing too hard.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="conflict_repair",
        summary="User apologized after pushing too hard.",
        evidence_ids=[repair.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=(
            "After the apology she replied: 我们只是朋友，别再联系了。"
            "We can talk tomorrow only about work."
        ),
    )
    other_repair = repo.add_evidence(
        target_id=other_target.id,
        source_type="conflict_repair",
        raw_content="Other target repair evidence must not leak.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="conflict_repair",
        summary="Other target repair event must not leak.",
        evidence_ids=[other_repair.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：repair-boundary" in response
    assert "冲突修复状态" in response
    assert "修复事件：User apologized after pushing too hard." in response
    assert "修复后边界：对方已经给出明确拒绝或关系边界。" in response
    assert "下一步：停止解释、追问和修复式推进；尊重边界，不再追加消息。" in response
    assert "这不是修复窗口，也不是升温证据。" in response
    assert "修复后延续：对方愿意继续沟通或给出具体沟通窗口。" not in response
    assert "Other target" not in response
    assert "other-repair" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_conflict_repair_work_only_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="work-only-repair", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are coworkers after an uncomfortable repair attempt.",
            relationship_stage=RelationshipStage.REPAIRING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "repair attempt in shared workplace",
                "sensitive_context": "shared workplace",
            },
            interest_signals=[],
            hesitation_signals=["she limited future communication to work"],
            boundaries_and_taboo=["keep communication professional"],
            match_assessment={"fit": "closed unless she later reopens personally"},
            risk_summary="Do not treat work communication as a repair window.",
            open_questions=["None unless she reopens personal communication clearly"],
            current_strategy="Respect the professional boundary and stop pursuing.",
        ),
    )
    repo.set_active_target(123, target.id)
    repair = repo.add_evidence(
        target_id=target.id,
        source_type="conflict_repair",
        raw_content="I apologized after over-explaining the conflict.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="conflict_repair",
        summary="User apologized after over-explaining the conflict.",
        evidence_ids=[repair.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=(
            "After the apology she replied: 以后只聊工作，不聊私人。"
            "We can talk tomorrow about the project."
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：work-only-repair" in response
    assert "冲突修复状态" in response
    assert "修复后边界：对方已经给出明确拒绝或关系边界。" in response
    assert "下一步：停止解释、追问和修复式推进；尊重边界，不再追加消息。" in response
    assert "这不是修复窗口，也不是升温证据。" in response
    assert "修复后延续：对方愿意继续沟通或给出具体沟通窗口。" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_reopened_personal_thread_after_work_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="reopened-boundary", source="telegram")
    other_target = repo.create_target(alias="other-boundary", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They had a work-only boundary, then she reopened personally.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "personal thread reopened after work-only boundary",
                "sensitive_context": "shared workplace",
            },
            interest_signals=["she later asked about weekend coffee"],
            hesitation_signals=["she previously limited communication to work"],
            boundaries_and_taboo=["respect workplace pace"],
            match_assessment={"fit": "possible but still cautious"},
            risk_summary="Do not erase the old boundary; keep the restart low pressure.",
            open_questions=["Whether she keeps personal continuity after coffee"],
            current_strategy="Accept the reopened thread gently and avoid sudden escalation.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target boundary context must not leak.",
            relationship_stage=RelationshipStage.REPAIRING.value,
        ),
    )
    repo.set_active_target(123, target.id)
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target later asked for coffee after a boundary.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：reopened-boundary" in response
    assert "关系边界时间线" in response
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in response
    assert "这说明旧边界后出现了新证据，但不是稳定吸引或长期匹配结论。" in response
    assert "下一步：可以回应她主动打开的话题，但继续低压，不要突然加码。" in response
    assert "Other target" not in response
    assert "other-boundary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_reopened_personal_thread_maturity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="reopened-mature", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They had a work-only boundary, then repeated personal continuity.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "personal continuity reopened twice",
                "sensitive_context": "shared workplace",
            },
            interest_signals=[
                "she later asked about weekend coffee",
                "she continued with dinner after work",
            ],
            hesitation_signals=["she previously limited communication to work"],
            boundaries_and_taboo=["respect workplace pace"],
            match_assessment={"fit": "more promising but still provisional"},
            risk_summary="Repeated continuity matters, but old boundary still guides pace.",
            open_questions=["Whether continuity remains steady after meeting"],
            current_strategy="Respond to her initiatives, keep pressure low.",
        ),
    )
    repo.set_active_target(123, target.id)
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：reopened-mature" in response
    assert "关系边界时间线" in response
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in response
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in response
    assert "这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。" in response
    assert "下一步：可以更从容地接住她的主动，但仍按她给出的节奏推进。" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_shows_user_constraints_and_real_advantages(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        (
            "I am 29, live in Shenzhen, work as an engineer, stay steady, "
            "and income is private for now."
        ),
        structured_profile=user_profile_payload(
            strengths=["steady", "sincere"],
            constraints=["busy weekdays"],
            boundaries=["收入范围先不说", "no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=["she asks follow-up questions"],
            hesitation_signals=["slow replies after work"],
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee break stayed warm and low pressure.",
        evidence_ids=[evidence.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "深度关系判断：target-a" in response
    assert "可以用上的真实优势：steady; sincere" in response
    assert (
        "优势提醒：用这些真实优势，不要编魅力、财富、身份或另一个人格。"
        in response
    )
    assert "你的现实限制：busy weekdays" in response
    assert (
        "节奏提醒：约会、回复和投入强度要落在这些现实限制里，不要硬撑或编生活状态。"
        in response
    )
    assert (
        "财务边界：不要用未披露的收入、资产、消费能力或身份地位做人设或推进关系。"
        in response
    )
    assert (
        "匹配边界：这些影响匹配判断，但不能替你编身份、资源、学历、收入或另一个人格。"
        in response
    )
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_report_marks_thin_user_baseline_as_provisional(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and I do not know what my strengths are.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded baseline yet.",
            basic_facts={},
            dating_goals=[],
            communication_style=[],
            strengths=[],
            constraints=[],
            boundaries=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=["she asks follow-up questions"],
            hesitation_signals=["slow replies after work"],
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee break stayed warm and low pressure.",
        evidence_ids=[evidence.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "深度关系判断：target-a" in response
    assert "用户基线" in response
    assert "用户基线偏薄" in response
    assert "Thin user baseline" in response
    assert "/me" in response
    assert "基础信息；恋爱目标；沟通风格；真实优势；现实限制；边界" in response
    assert "还不能替你补成稳定优势、生活方式或长期关系目标" in response
    assert "Deep fit judgments stay conservative" in response
    assert "可以用上的真实优势：" not in response
    assert "自控转行动：你容易 over-explains" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_read_marks_confidence_provisional_without_direct_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have baseline context but no direct reply evidence yet.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm context from shared setting",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=["she seems relaxed in shared settings"],
            hesitation_signals=["no one-on-one direct reply evidence yet"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "possible but not verified",
                "desired_next_step": "wait for direct interaction",
            },
            risk_summary="No direct interaction evidence yet.",
            open_questions=["How does she respond to him directly?"],
            current_strategy="Collect direct reply evidence first.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "深度关系判断：target-a" in response
    assert (
        "判断置信度：暂定；当前缺少她对你本人的直接互动证据，"
        "不能把档案字段当成长期匹配结论。"
    ) in response
    assert (
        "Judgment confidence: provisional; there is not enough direct "
        "interaction from her to treat profile fields as a long-term fit verdict."
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_read_shows_evidence_weight_ladder_for_public_and_direct_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            hesitation_signals=["slow replies after work"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            relationship_context={
                "how_met": "other target",
                "current_status": "other target status",
            },
            interest_signals=["Other target interest must not leak."],
        ),
    )
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Target-a social profile says she likes coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={"source_kind": "social_profile"},
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Target-a comment thread shows relaxed banter with friends.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={"source_kind": "comment_thread"},
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="telegram_photo",
        raw_content="Other target public profile must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )
    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }

    assert "深度关系判断：target-a" in response
    assert "证据权重提醒" in response
    assert "Evidence weight" in response
    assert "已经有她对你本人的直接回应" in response
    assert "后续判断要优先看真实互动" in response
    assert "公开资料仍可用来找话题和避雷" in response
    assert "Other target public profile" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_read_shows_profile_update_audit_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target_a.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            hesitation_signals=["slow replies after work"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.update_target_profile(
        target_b.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            relationship_context={
                "how_met": "other target",
                "current_status": "other target status",
            },
            interest_signals=["Other target interest must not leak."],
            boundaries_and_taboo=["Other target boundary must not leak."],
            match_assessment={
                "fit": "other target fit",
                "desired_next_step": "other target next step",
            },
        ),
    )
    active_evidence = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    other_evidence = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target profile evidence must not leak into deep read.",
    )
    repo.add_target_profile_update(
        target_id=target_b.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[other_evidence.id],
    )
    repo.add_target_profile_update(
        target_id=target_a.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[active_evidence.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    assert "深度关系判断：target-a" in response
    assert "画像更新依据" in response
    assert "Profile update anchors" in response
    assert "更新任务：ordinary_advice" in response
    assert "画像依据：chat_text" in response
    assert "She asked about my weekend and accepted a coffee break." in response
    assert "Other target profile evidence" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_read_marks_resource_request_profile_update_anchor(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            hesitation_signals=["slow replies after work"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    resource_evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说项目很急，问我能不能帮她写方案。",
    )
    repo.add_target_profile_update(
        target_id=target.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[resource_evidence.id],
    )
    for index in range(5):
        repo.add_evidence(
            target_id=target.id,
            source_type="chat_text",
            raw_content=f"After that we talked about coffee, books, and weekend plans {index}.",
        )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    assert "深度关系判断：target-a" in response
    assert (
        "判断置信度：谨慎；近期证据包含资源/帮忙请求，"
        "这不能当成亲密、投入或长期匹配证据。"
    ) in response
    assert (
        "Judgment confidence: cautious; recent evidence contains a resource "
        "or help request, which is not proof of intimacy, investment, or "
        "long-term fit."
    ) in response
    assert "画像更新依据" in response
    assert "画像依据：chat_text｜她说项目很急，问我能不能帮她写方案。" in response
    assert "画像依据边界" in response
    assert "资源/帮忙请求不是亲密或投入证据" in response
    assert "先看她是否也投入时间、回应和具体安排" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert "资源/帮忙请求：1 条" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_read_shows_resource_boundary_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=["she accepted a light coffee break"],
            hesitation_signals=["slow replies after work"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            risk_summary="Shared workplace context makes heavy pursuit risky.",
            open_questions=["Does she initiate outside work context?"],
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            relationship_context={
                "how_met": "other target",
                "current_status": "other target status",
            },
            interest_signals=["Other target interest must not leak."],
        ),
    )
    repo.set_active_target(123, target.id)
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target asked for money and must not leak.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？匹配程度怎么样？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "深度关系判断：target-a" in response
    assert "读取类型：只读、基于证据、暂定" in response
    assert "投入信号层" in response
    assert "资源/帮忙请求：1 条" in response
    assert "这不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert "Other target asked for money" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_deep_read_prioritizes_recent_feedback_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(
            personality_patterns=["gets eager after warm replies"],
            weaknesses=["moves too fast"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=[
                "she asks follow-up questions",
                "she accepted a light coffee break",
            ],
            hesitation_signals=["slow replies after work"],
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "promising but unproven",
                "desired_next_step": "low-pressure lunch invitation",
            },
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked about my weekend.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep it brief.",
        draft_natural="Nice, I kept it light.",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user explained too much and she became cold afterward."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows over-explaining risk."],
            "user_voice_sample": "I explained too much and she went cold.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I explained too much and she went cold.",
    )
    report_runtime, llm = _runtime(conn)

    response = report_runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？",
    )

    assert "自我克制提醒：这段关系里你最该控制的是 解释太多" in response
    assert (
        "近期反馈提示：你刚在这个对象上出现过解释太多/过度解释的风险"
        in response
    )
    assert "because your recent feedback risk is 解释太多" in response
    assert "自我克制提醒：这段关系里你最该控制的是 moves too fast" not in response
    assert "because your risk is moves too fast" not in response
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_deep_read_prioritizes_recent_feedback_pressure_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(
            personality_patterns=["over-explains when anxious"],
            weaknesses=["over-explains"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm chatting after two coffee breaks",
            },
            interest_signals=["she accepted a light coffee break"],
            hesitation_signals=["she became quieter after a direct invite"],
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={
                "fit": "promising but early",
                "desired_next_step": "slow down and observe",
            },
            current_strategy="Keep the next move light and respectful.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She accepted a coffee break.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Want lunch sometime?",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )
    report_runtime, llm = _runtime(conn)

    response = report_runtime.handle_text(
        telegram_user_id=123,
        text="匹配程度怎么样？",
    )

    assert "自我克制提醒：这段关系里你最该控制的是 推进太快" in response
    assert (
        "近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险"
        in response
    )
    assert "because your recent feedback risk is 推进太快" in response
    assert "自我克制提醒：这段关系里你最该控制的是 over-explains" not in response
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_deep_read_prioritizes_recent_feedback_defensive_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(
            personality_patterns=["over-explains when anxious"],
            weaknesses=["over-explains"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are trying to repair a small misunderstanding.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "warm but recovering from a tense exchange",
            },
            interest_signals=["she still replied after the misunderstanding"],
            hesitation_signals=["she said the tone felt sharp"],
            boundaries_and_taboo=["avoid arguments and feeling attacked"],
            match_assessment={
                "fit": "promising but needs calmer repair",
                "desired_next_step": "acknowledge and lower tension",
            },
            current_strategy="Repair lightly without debating who was right.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She said my tone felt sharp.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Acknowledge her feeling without litigating details.",
        draft_natural="I get why that came across sharp. I did not mean it that way.",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user got defensive and argued the details, so she felt attacked."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows defensive arguing risk."],
            "user_voice_sample": "I got defensive and argued, and she felt attacked.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I got defensive and argued, and she felt attacked.",
    )
    report_runtime, llm = _runtime(conn)

    response = report_runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？",
    )

    assert "自我克制提醒：这段关系里你最该控制的是 防御性反驳" in response
    assert (
        "近期反馈提示：你刚在这个对象上出现过防御性反驳/让对方感到被攻击的风险"
        in response
    )
    assert "because your recent feedback risk is 防御性反驳" in response
    assert "自我克制提醒：这段关系里你最该控制的是 over-explains" not in response
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_deep_read_uses_recent_feedback_risk_when_boundary_unknown(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want a serious relationship.",
        structured_profile=user_profile_payload(
            personality_patterns=["gets anxious after warm replies"],
            weaknesses=["over-invests when uncertain"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have enough baseline context for a cautious read.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "warm but early, after a few light chats",
                "sensitive_context": "specific boundary evidence is still unclear",
            },
            interest_signals=["she replied warmly twice"],
            hesitation_signals=["she became shorter after a long explanation"],
            boundaries_and_taboo=[],
            match_assessment={
                "fit": "possible but still early",
                "desired_next_step": "keep the next reply brief",
            },
            current_strategy="Let her re-engage without adding more explanation.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became shorter after my long explanation.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Do not add another long clarification.",
        draft_natural="我懂，你先忙。",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user explained too much and she became cold afterward."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows over-explaining risk."],
            "user_voice_sample": "I explained too much and she went cold.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I explained too much and she went cold.",
    )
    report_runtime, llm = _runtime(conn)

    response = report_runtime.handle_text(
        telegram_user_id=123,
        text="她适不适合长期发展？",
    )

    assert "深度关系判断：target-a" in response
    assert "Deep relationship read: target-a" in response
    assert "要尊重的边界：not enough evidence" in response
    assert "Boundaries / taboo: not enough evidence" in response
    assert "自我克制提醒：这段关系里你最该控制的是 解释太多" in response
    assert "目标的敏感边界还不够明确" in response
    assert (
        "近期反馈提示：你刚在这个对象上出现过解释太多/过度解释的风险"
        in response
    )
    assert "because your recent feedback risk is 解释太多" in response
    assert "自我克制提醒：这段关系里你最该控制的是 over-invests" not in response
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_updates_structured_target_profile_for_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={"relationship_stage": "warming"},
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha but usually takes half a day to answer.",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.summary == "She replies warmly but slowly."
    assert profile.interest_signals == ["replied with humor"]
    assert profile.hesitation_signals == ["slow response"]
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.WARMING
    assert repo.get_target(target.id).current_strategy == "Keep rapport light."
    assert "记忆写入：对象 target-a" in response
    assert "对象档案 1" in response
    assert "画像依据：当前输入和同对象时间线。" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert len(llm.target_profile_prompts) == 1
    assert '<current_evidence ref="current_input">' in llm.target_profile_prompts[0]
    assert "target-a" in llm.target_profile_prompts[0]


def test_runtime_target_profile_prompt_includes_active_target_memory_summary_only(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Profile: She warms up after low-pressure humor.\n"
            "Recent events: target-a memory stayed playful."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content="Other target memory must not leak into profile extraction.",
        covered_event_ids=[3],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha but usually takes half a day to answer.",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Memory Summary Layer" in prompt
    assert (
        "Use <memory_summary> as compact prior context, not as a new evidence ref."
        in prompt
    )
    assert "<memory_summary>" in prompt
    assert "She warms up after low-pressure humor." in prompt
    assert "target-a memory stayed playful." in prompt
    assert "Other target memory must not leak into profile extraction." not in prompt


def test_runtime_target_profile_prompt_includes_active_calibration_memory_layer_only(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Self-control layer:\n"
            "recent_feedback_risk: 推进太快\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Self-control layer:\n"
            "calibration_note: Other target self-control memory must not leak.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: Other target voice memory must not leak.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target reality memory must not leak.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: Other target strength memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha but usually takes half a day to answer.",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Calibration Memory Layer" in prompt
    assert "<calibration_memory>" in prompt
    assert "self_control_calibration_memory: present" in prompt
    assert "voice_style_calibration_memory: present" in prompt
    assert "reality_calibration_memory: present" in prompt
    assert "strength_calibration_memory: present" in prompt
    assert (
        "calibration_memory_boundary: same-target calibration only; "
        "not a new evidence ref and not target evidence"
    ) in prompt
    assert "当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。" in prompt
    assert "已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in prompt
    assert "不使用未披露的收入、资产、消费能力或身份地位做人设。" in prompt
    assert "把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in prompt
    assert "Other target self-control memory must not leak." not in prompt
    assert "Other target voice memory must not leak." not in prompt
    assert "Other target reality memory must not leak." not in prompt
    assert "Other target strength memory must not leak." not in prompt


def test_runtime_target_profile_prompt_includes_active_latest_advice_outcome_only(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked if coffee next week works.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target advice trigger must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Invite lightly.",
        draft_natural="Coffee next week?",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "natural",
            1,
            "She laughed and kept the thread open.",
            advice_a,
        ),
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "progressive",
            1,
            "Other target outcome must not leak.",
            advice_b,
        ),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha but usually takes half a day to answer.",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Latest Advice Outcome Layer" in prompt
    assert (
        "Use <latest_advice_outcome> to calibrate profile updates, "
        "not as a new evidence ref."
    ) in prompt
    assert "<latest_advice_outcome>" in prompt
    assert "Invite lightly." in prompt
    assert "Coffee next week?" in prompt
    assert "She laughed and kept the thread open." in prompt
    assert "Other target strategy must not leak." not in prompt
    assert "Other target draft must not leak." not in prompt
    assert "Other target outcome must not leak." not in prompt


def test_runtime_target_profile_prompt_includes_public_evidence_type_layer(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    prompt = llm.target_profile_prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "Use <evidence_type_summary> as context for evidence weight." in prompt
    assert "公开资料线索：1 条" in prompt
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in prompt


def test_runtime_target_profile_prompt_classifies_current_subjective_input(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="她是不是只是礼貌，我怎么回",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "用户求助/主观判断：1 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "用户主观求助/猜测：1 条" in prompt
    assert "不要把你的焦虑、猜测或求助当成她的投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_target_profile_calibrates_subjective_interest_claim(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": ["用户猜测她是不是喜欢我"],
            "hesitation_signals": [],
            "risk_summary": "She may secretly like the user.",
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她是不是喜欢我，还是只是礼貌？我怎么回",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert "主观判断边界：用户猜测她是不是喜欢我" in profile.hesitation_signals
    assert (
        profile.risk_summary
        == "用户主观求助/猜测不是女方投入证据；先补她的直接回应或线下互动。"
    )
    assert "对象档案 1" in response
    assert len(llm.target_profile_prompts) == 1
    assert "用户求助/主观判断：1 条" in llm.target_profile_prompts[0]


def test_runtime_target_profile_calibrates_subjective_deep_profile_claims(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [],
            "boundaries_and_taboo": ["真实雷区是她只把我当朋友"],
            "match_assessment": {"fit": "长期匹配度很高，她在试探我"},
            "risk_summary": "She secretly likes the user and this is a hidden taboo.",
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="她是不是在试探我，还是只把我当朋友？我怎么回",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.boundaries_and_taboo == []
    assert profile.match_assessment == {
        "fit": "暂定：用户主观求助/猜测不能支撑长期匹配、隐藏雷区或深度画像结论。"
    }
    assert (
        profile.risk_summary
        == "用户主观求助/猜测不是女方投入证据；先补她的直接回应或线下互动。"
    )


def test_runtime_target_profile_extraction_failure_keeps_advice_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    output = AgentOutput.model_validate(output_payload())
    llm = RaisingTargetProfileLlmClient(output)
    runtime = AgentRuntime(conn, llm)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha but usually takes half a day to answer.",
    )

    assert "推荐发法" in response
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 1
    profile = repo.get_target_profile(target.id)
    assert profile.summary == ""


def test_runtime_target_profile_rejects_calibration_memory_as_evidence_ref(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Calibration memory should not become profile evidence.",
            "interest_signals": ["calibration memory says stay low pressure"],
            "evidence_refs": ["current_input", "calibration_memory"],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="She replied haha but usually takes half a day to answer.",
    )

    assert "推荐发法" in response
    assert "对象档案 1" not in response
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "target_profile_updates") == 0
    profile = repo.get_target_profile(target.id)
    assert profile.summary == ""
    assert profile.interest_signals == []
    assert len(llm.target_profile_prompts) == 1
    assert "<calibration_memory>" in llm.target_profile_prompts[0]


def test_runtime_date_review_creates_event_advice_and_target_profile_update(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    review_text = "帮我复盘今天见面，她迟到了但一直笑，最后说下次再约。"
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "She was late, stayed warm, and mentioned meeting again.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "The offline meeting stayed positive, but the evidence is still thin.",
                "confidence": 0.55,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Keep the follow-up calm and leave space.",
        target_profile_overrides={
            "summary": "They have met offline once and the tone stayed warm.",
            "relationship_context": {"last_meeting": "offline date review"},
            "interest_signals": ["mentioned meeting again"],
            "relationship_stage": "dated",
            "current_strategy": "Follow up calmly without rushing the next invite.",
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text=review_text)

    assert "约会复盘已保存" in response
    assert "本次复盘提炼到的对象变化" in response
    assert "已发生：offline date review" in response
    assert "兴趣信号：mentioned meeting again" in response
    assert "下一步方向：Follow up calmly without rushing the next invite." in response
    assert "证据边界" in response
    assert "画像依据：当前输入和同对象时间线。" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "单次见面边界：这是真实线下互动证据，但不能直接当成长期匹配、隐藏雷区或稳定吸引结论。" in response
    assert "约后延续：先观察她见面后是否继续回应、主动延展或确认具体下一步。" in response
    assert "约后延续：还没有看到复盘后的新直接互动证据。" in response
    assert "下一条优先补：见面后她有没有继续回应" in response
    assert "或下一次是否能落到具体安排。" in response
    evidence_rows = conn.execute(
        "SELECT id, target_id, source_type, raw_content FROM evidence_items"
    ).fetchall()
    event_rows = conn.execute(
        "SELECT target_id, event_type, summary, evidence_ids_json FROM interaction_events"
    ).fetchall()
    advice_rows = conn.execute(
        "SELECT target_id, trigger_evidence_id FROM advice_records"
    ).fetchall()
    insight_rows = conn.execute(
        "SELECT claim, evidence_ids_json FROM insights"
    ).fetchall()
    assert len(evidence_rows) == 1
    assert evidence_rows[0]["target_id"] == target.id
    assert evidence_rows[0]["source_type"] == "date_review"
    assert evidence_rows[0]["raw_content"] == review_text
    assert len(event_rows) == 1
    assert event_rows[0]["target_id"] == target.id
    assert event_rows[0]["event_type"] == "date_review"
    assert event_rows[0]["summary"] == (
        "She was late, stayed warm, and mentioned meeting again."
    )
    assert json.loads(event_rows[0]["evidence_ids_json"]) == [evidence_rows[0]["id"]]
    assert len(advice_rows) == 1
    assert advice_rows[0]["target_id"] == target.id
    assert advice_rows[0]["trigger_evidence_id"] == evidence_rows[0]["id"]
    assert len(insight_rows) == 1
    assert json.loads(insight_rows[0]["evidence_ids_json"]) == [evidence_rows[0]["id"]]
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "They have met offline once and the tone stayed warm."
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.DATED
    assert repo.get_target(target.id).current_strategy == (
        "Follow up calmly without rushing the next invite."
    )
    assert len(llm.prompts) == 1
    assert "date_review" in llm.prompts[0]
    assert review_text in llm.prompts[0]
    assert "target-a" in llm.prompts[0]
    assert len(llm.target_profile_prompts) == 1
    assert "date_review" in llm.target_profile_prompts[0]


def test_runtime_date_review_response_uses_current_post_date_continuity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "She asked whether the user got home and confirmed next Saturday.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "The review includes post-date continuity, but it still needs follow-up quality checks.",
                "confidence": 0.62,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Acknowledge the continuity and keep the next move calm.",
        target_profile_overrides={
            "summary": "The meeting has post-date continuity from her side.",
            "interest_signals": ["asked whether the user got home"],
            "current_strategy": "Keep the next move calm and concrete.",
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "帮我复盘今天见面，我们喝咖啡两个小时，见面后她主动问我到家没，"
            "还确认下周六可以再见。"
        ),
    )

    assert "约会复盘已保存" in response
    assert "约后延续：本轮输入提供了复盘后的新直接互动证据。" in response
    assert "具体约后安排：她已经把下一次落到相对具体的时间/安排。" in response
    assert "可以稍微积极一点，但这仍不是稳定吸引或长期匹配结论。" in response
    assert "观察点：她是否继续回应你、是否主动延展、是否愿意把下一次安排落到具体时间地点。" in response
    assert "约后延续：还没有看到复盘后的新直接互动证据。" not in response
    assert "下一条优先补：见面后她有没有继续回应" not in response
    assert len(llm.prompts) == 1


def test_runtime_date_review_response_bounds_current_vague_post_date_continuity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "She replied after the meeting but only said maybe next time without concrete time.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "The post-date reply exists, but it is not a concrete next plan.",
                "confidence": 0.58,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Lower pressure and wait for her to offer a concrete time.",
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "帮我复盘今天见面，见面后她回复我说最近忙，下次吧，"
            "但没给具体时间。"
        ),
    )

    assert "约会复盘已保存" in response
    assert "约后延续：本轮输入提供了复盘后的新直接互动证据。" in response
    assert "当前约后延续没有落具体安排" in response
    assert "不要把“下次吧/有空再说”当成明确推进。" in response
    assert "行动建议：可以更积极但仍低压" not in response
    assert "约后延续：还没有看到复盘后的新直接互动证据。" not in response
    assert len(llm.prompts) == 1


def test_runtime_date_review_prompt_warns_single_meeting_not_long_term_fit(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "帮我复盘今天见面，我们单独喝咖啡两个小时，她一直笑，"
            "聊到工作和周末安排，最后说下次可以再约。"
        ),
    )

    prompt = llm.prompts[0]
    assert "date_review" in prompt
    assert (
        "Do not treat one warm offline meeting as long-term compatibility, "
        "hidden taboo, or stable attraction proof."
        in prompt
    )
    assert (
        "Look for post-date continuity: whether she replies afterward, "
        "initiates, or confirms a concrete next plan."
        in prompt
    )


def test_runtime_date_review_target_profile_prompt_warns_single_meeting_boundary(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "帮我复盘今天见面，我们单独喝咖啡两个小时，她一直笑，"
            "聊到工作和周末安排，最后说下次可以再约。"
        ),
    )

    prompt = llm.target_profile_prompts[0]
    assert "date_review" in prompt
    assert "Task Boundary Layer" in prompt
    assert (
        "Do not write one warm offline meeting as long-term compatibility, "
        "hidden taboo, or stable attraction."
        in prompt
    )
    assert (
        "Profile updates may record concrete meeting facts and open questions; "
        "wait for post-date continuity before upgrading attraction or fit."
        in prompt
    )


def test_runtime_date_review_requires_active_target(conn):
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="帮我复盘今天见面，她最后说下次再约。",
    )

    assert "约会复盘是关于哪个对象" in response
    assert "/new" in response
    assert "/use" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0


def test_runtime_date_prepare_creates_event_advice_and_target_profile_update(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target history must not leak.",
    )
    repo.set_active_target(123, target.id)
    prepare_text = "明天要和她吃饭，帮我准备一下约会。她喜欢咖啡，也说最近工作累。"
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "The user has a dinner plan and knows she likes coffee.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "Preparation should stay low pressure and practical.",
                "confidence": 0.58,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Prepare a calm plan with light topics and a graceful exit.",
        target_profile_overrides={
            "summary": "They are preparing for an upcoming offline dinner.",
            "relationship_context": {"current_status": "upcoming offline dinner"},
            "preferences": {"topics": ["coffee", "work rhythm"]},
            "current_strategy": "Use coffee and work rhythm as light topics.",
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text=prepare_text)

    assert "约会准备已保存" in response
    assert "本次准备提炼到的约会要点" in response
    assert "已发生：upcoming offline dinner" in response
    assert "兴趣线索：topics: coffee; work rhythm" in response
    assert "下一步方向：Use coffee and work rhythm as light topics." in response
    assert (
        "记忆写入：对象 target-a｜证据 1、互动记录 1、建议 1、洞察 1、对象档案 1、待反馈 1"
        in response
    )
    assert "target-b" not in response
    evidence_rows = conn.execute(
        "SELECT id, target_id, source_type, raw_content FROM evidence_items"
    ).fetchall()
    event_rows = conn.execute(
        "SELECT target_id, event_type, summary, evidence_ids_json FROM interaction_events"
    ).fetchall()
    advice_rows = conn.execute(
        "SELECT target_id, trigger_evidence_id FROM advice_records"
    ).fetchall()
    insight_rows = conn.execute("SELECT evidence_ids_json FROM insights").fetchall()
    assert len(evidence_rows) == 2
    prepare_evidence = [
        row for row in evidence_rows if row["target_id"] == target.id
    ][0]
    assert prepare_evidence["source_type"] == "date_prepare"
    assert prepare_evidence["raw_content"] == prepare_text
    assert len(event_rows) == 1
    assert event_rows[0]["target_id"] == target.id
    assert event_rows[0]["event_type"] == "date_prepare"
    assert event_rows[0]["summary"] == (
        "The user has a dinner plan and knows she likes coffee."
    )
    assert json.loads(event_rows[0]["evidence_ids_json"]) == [prepare_evidence["id"]]
    assert len(advice_rows) == 1
    assert advice_rows[0]["target_id"] == target.id
    assert advice_rows[0]["trigger_evidence_id"] == prepare_evidence["id"]
    assert len(insight_rows) == 1
    assert json.loads(insight_rows[0]["evidence_ids_json"]) == [prepare_evidence["id"]]
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "They are preparing for an upcoming offline dinner."
    assert repo.get_target(target.id).current_strategy == (
        "Use coffee and work rhythm as light topics."
    )
    assert len(llm.prompts) == 1
    assert "date_prepare" in llm.prompts[0]
    assert prepare_text in llm.prompts[0]
    assert "target-a" in llm.prompts[0]
    assert "Other target history must not leak." not in llm.prompts[0]
    assert len(llm.target_profile_prompts) == 1
    assert "date_prepare" in llm.target_profile_prompts[0]


def test_runtime_target_event_advice_prompt_includes_active_calibration_memory_layer_only(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Self-control layer:\n"
            "recent_feedback_risk: 约会前推进太快\n"
            "calibration_note: 约会准备建议要给空间，不提前绑定结果。\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 约会准备话术要像用户平时说话，不要模板感。\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 约会准备不使用未披露的收入、资产或身份地位。\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 约会准备把优势落到准时、照顾节奏和具体安排。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Self-control layer:\n"
            "calibration_note: Other target event self-control memory must not leak.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: Other target event voice memory must not leak.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target event reality memory must not leak.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: Other target event strength memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="明天要和她吃饭，帮我准备一下约会。她喜欢咖啡，也说最近工作累。",
    )

    prompt = llm.prompts[0]
    assert "date_prepare" in prompt
    assert "Calibration Memory Layer" in prompt
    assert "<calibration_memory>" in prompt
    assert "self_control_calibration_memory: present" in prompt
    assert "voice_style_calibration_memory: present" in prompt
    assert "reality_calibration_memory: present" in prompt
    assert "strength_calibration_memory: present" in prompt
    assert "calibration_memory_boundary: same-target calibration only" in prompt
    assert "约会准备建议要给空间，不提前绑定结果。" in prompt
    assert "约会准备话术要像用户平时说话，不要模板感。" in prompt
    assert "约会准备不使用未披露的收入、资产或身份地位。" in prompt
    assert "约会准备把优势落到准时、照顾节奏和具体安排。" in prompt
    assert "Other target event self-control memory must not leak." not in prompt
    assert "Other target event voice memory must not leak." not in prompt
    assert "Other target event reality memory must not leak." not in prompt
    assert "Other target event strength memory must not leak." not in prompt


def test_runtime_date_prepare_response_shows_grounding_points(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and keep plans calm.",
        structured_profile=user_profile_payload(
            strengths=["steady planner"],
            constraints=["busy weekdays"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            boundaries_and_taboo=["avoid late-night pressure"]
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="周六下午和她去书店喝咖啡，帮我准备约会。她说最近工作累，想轻松一点。",
    )

    assert "约会准备已保存" in response
    assert "本轮立足点" in response
    assert "可用优势：steady planner" in response
    assert "现实限制：busy weekdays" in response
    assert "要避开的边界/雷区：avoid late-night pressure" in response
    assert (
        "本轮依据：周六下午和她去书店喝咖啡，帮我准备约会。她说最近工作累，想轻松一点。"
        in response
    )
    assert len(llm.prompts) == 1


def test_runtime_date_prepare_response_shows_structured_low_pressure_checklist(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "周六下午和她去书店喝咖啡，帮我准备约会。"
            "她喜欢小说，我这次目标是自然熟悉一点，不要推进太快。"
        ),
    )

    assert "约会准备已保存" in response
    assert "约会准备清单" in response
    assert "确认安排：时间、地点、交通、预算和备用方案先自己核一遍。" in response
    assert "边界感：这次只做低压了解，不临场表白、不追问关系、不加码身体接触。" in response
    assert "话题：准备 2-3 个轻话题，优先接她已表达的兴趣和当天状态。" in response
    assert "观察：看她是否主动延续、反问、确认下次，而不是只看礼貌回复。" in response
    assert "收尾：结束前给她可退出的空间，回家后再用 /feedback 记录结果。" in response
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "interaction_events") == 1
    assert _table_count(conn, "advice_records") == 1
    assert len(llm.prompts) == 1


def test_runtime_date_prepare_calibrates_undisclosed_wealth_draft(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    wealth_draft = "周六我开私人飞机带你去海边，再安排一个高级餐厅。"
    runtime, _llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": wealth_draft,
            "natural": wealth_draft,
            "progressive": wealth_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="周六下午和她去书店喝咖啡，帮我准备约会。她说最近工作累，想轻松一点。",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "那你先好好缓一缓，晚点轻松点了再聊。"
    assert "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert wealth_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_date_prepare_shows_recent_feedback_offline_self_control_action(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )
    prepare_runtime, llm = _runtime(conn)

    response = prepare_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "周六下午和她去书店喝咖啡，帮我准备约会。"
            "第一次单独见面，她喜欢小说，我这次目标是自然熟悉一点。"
        ),
    )

    assert "约会准备已保存" in response
    assert "线下自控动作：因为近期反馈暴露了推进太快风险" in response
    assert "这次只做低压、具体、可退出的安排" in response
    assert "不要临场表白、追问关系、加码身体接触。" in response
    assert len(llm.prompts) == 1


def test_runtime_date_prepare_requires_active_target(conn):
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="明天要见她，帮我准备一下约会。",
    )

    assert "约会准备是关于哪个对象" in response
    assert "/new" in response
    assert "/use" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0


def test_runtime_thin_date_prepare_asks_for_clarification_without_llm(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="明天约会帮我准备")

    assert "准备信息有点薄" in response
    assert "地点" in response
    assert "关系阶段" in response
    assert "这次目标" in response
    assert "边界/敏感背景" in response
    assert "同事、共同圈子、异地、预算或不能越过的线" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "pending_actions") == 1
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"] == "明天约会帮我准备"


def test_runtime_date_prepare_from_public_profile_without_direct_interaction_asks_clarification(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )

    assert "这还不能当成约会准备" in response
    assert "公开主页/评论区线索只能先用于低压开场" in response
    assert "先补她对你本人的直接回应" in response
    assert "女方直接互动 0 条" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "pending_actions") == 1
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "interaction_events") == 0
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"].startswith("我还没和她私聊")


def test_runtime_date_prepare_public_profile_followup_without_direct_interaction_reasks(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充一下，她主页简介也写了喜欢书店和徒步，"
            "我还是想直接约她周六见面。"
        ),
    )

    assert "这还不能当成约会准备" in response
    assert "公开主页/评论区线索只能先用于低压开场" in response
    assert "先补她对你本人的直接回应" in response
    assert "女方直接互动 0 条" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "pending_actions") == 1
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "interaction_events") == 0
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"].startswith("我还没和她私聊")


def test_runtime_date_prepare_public_profile_followup_with_direct_reply_completes(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "She replied to the user and agreed to Saturday coffee.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "The plan can now be prepared because direct interaction exists.",
                "confidence": 0.66,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Prepare a low-pressure Saturday coffee plan.",
        target_profile_overrides={
            "summary": "She replied directly and agreed to coffee.",
            "relationship_context": {"current_status": "Saturday coffee planned"},
            "current_strategy": "Keep the coffee plan low pressure and time-boxed.",
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充：她刚回复我说周六下午可以喝咖啡，还反问我想去哪家店，"
            "这是第一次单独见面，我想自然熟悉一点。"
        ),
    )

    assert "约会准备已保存，已合并你补充的细节" in response
    assert "这还不能当成约会准备" not in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1
    assert len(llm.target_profile_prompts) == 1
    assert _table_count(conn, "pending_actions") == 1
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is None
    evidence_rows = conn.execute(
        "SELECT source_type, raw_content FROM evidence_items WHERE target_id = ? ORDER BY id",
        (target.id,),
    ).fetchall()
    assert [row["source_type"] for row in evidence_rows] == [
        "telegram_photo",
        "date_prepare",
    ]
    assert "她刚回复我说周六下午可以喝咖啡" in evidence_rows[-1]["raw_content"]
    event_rows = conn.execute(
        "SELECT event_type, summary FROM interaction_events WHERE target_id = ?",
        (target.id,),
    ).fetchall()
    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "date_prepare"
    assert event_rows[0]["summary"] == (
        "She replied to the user and agreed to Saturday coffee."
    )
    assert _table_count(conn, "advice_records") == 1


def test_runtime_date_prepare_followup_completes_pending_prepare(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "The user is preparing a Saturday coffee date at a bookstore.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "The preparation now has enough concrete logistics and goal context.",
                "confidence": 0.64,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Prepare light topics, a time-boxed plan, and one graceful exit.",
        target_profile_overrides={
            "summary": "They are preparing for a Saturday bookstore coffee date.",
            "preferences": {"topics": ["coffee", "books", "work rhythm"]},
            "current_strategy": "Keep the first offline plan light and time-boxed.",
        },
    )
    runtime.handle_text(telegram_user_id=123, text="明天约会帮我准备")

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "周六下午在书店咖啡，第一次单独见面。她喜欢咖啡和小说，"
            "我的目标是自然熟悉一点，不急着表白。"
        ),
    )

    assert "约会准备已保存，已合并你补充的细节" in response
    evidence_rows = conn.execute(
        "SELECT id, source_type, raw_content FROM evidence_items"
    ).fetchall()
    event_rows = conn.execute(
        "SELECT event_type, summary, evidence_ids_json FROM interaction_events"
    ).fetchall()
    assert len(evidence_rows) == 1
    assert evidence_rows[0]["source_type"] == "date_prepare"
    assert "明天约会帮我准备" in evidence_rows[0]["raw_content"]
    assert "补充细节" in evidence_rows[0]["raw_content"]
    assert "书店咖啡" in evidence_rows[0]["raw_content"]
    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "date_prepare"
    assert event_rows[0]["summary"] == (
        "The user is preparing a Saturday coffee date at a bookstore."
    )
    assert json.loads(event_rows[0]["evidence_ids_json"]) == [evidence_rows[0]["id"]]
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is None
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "They are preparing for a Saturday bookstore coffee date."
    assert repo.get_target(target.id).current_strategy == (
        "Keep the first offline plan light and time-boxed."
    )
    assert len(llm.prompts) == 1
    assert "date_prepare" in llm.prompts[0]
    assert "明天约会帮我准备" in llm.prompts[0]
    assert "书店咖啡" in llm.prompts[0]
    assert len(llm.target_profile_prompts) == 1
    assert "date_prepare" in llm.target_profile_prompts[0]


def test_runtime_pending_date_prepare_reasks_when_followup_is_still_thin(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="明天约会帮我准备")

    response = runtime.handle_text(telegram_user_id=123, text="就是准备一下")

    assert "信息还是有点薄" in response
    assert "地点" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "pending_actions") == 1
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"] == "明天约会帮我准备"


def test_runtime_conflict_repair_creates_event_advice_and_target_profile_update(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target conflict history must not leak.",
    )
    repo.set_active_target(123, target.id)
    conflict_text = "她因为我昨晚没回消息生气了，现在不理我，帮我修复一下误会。"
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "She is upset after the user missed messages and is not replying.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "Repair should acknowledge impact once and avoid pressure.",
                "confidence": 0.62,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Acknowledge the missed reply, give space, and avoid repeated chasing.",
        target_profile_overrides={
            "summary": "They are in a repair moment after a missed reply caused tension.",
            "relationship_context": {
                "current_status": "repair moment after missed reply",
            },
            "hesitation_signals": ["not replying after conflict"],
            "boundaries_and_taboo": ["avoid repeated pressure while she is upset"],
            "current_strategy": "Offer one sincere repair message and give her room.",
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text=conflict_text)

    assert "冲突修复已保存" in response
    assert "本次修复提炼到的关系变化" in response
    assert "已发生：repair moment after missed reply" in response
    assert "犹豫信号：not replying after conflict" in response
    assert "边界/敏感背景：avoid repeated pressure while she is upset" in response
    assert "下一步方向：Offer one sincere repair message and give her room." in response
    evidence_rows = conn.execute(
        "SELECT id, target_id, source_type, raw_content FROM evidence_items"
    ).fetchall()
    event_rows = conn.execute(
        "SELECT target_id, event_type, summary, evidence_ids_json FROM interaction_events"
    ).fetchall()
    advice_rows = conn.execute(
        "SELECT target_id, trigger_evidence_id FROM advice_records"
    ).fetchall()
    insight_rows = conn.execute("SELECT evidence_ids_json FROM insights").fetchall()
    assert len(evidence_rows) == 2
    conflict_evidence = [
        row for row in evidence_rows if row["target_id"] == target.id
    ][0]
    assert conflict_evidence["source_type"] == "conflict_repair"
    assert conflict_evidence["raw_content"] == conflict_text
    assert len(event_rows) == 1
    assert event_rows[0]["target_id"] == target.id
    assert event_rows[0]["event_type"] == "conflict_repair"
    assert event_rows[0]["summary"] == (
        "She is upset after the user missed messages and is not replying."
    )
    assert json.loads(event_rows[0]["evidence_ids_json"]) == [conflict_evidence["id"]]
    assert len(advice_rows) == 1
    assert advice_rows[0]["target_id"] == target.id
    assert advice_rows[0]["trigger_evidence_id"] == conflict_evidence["id"]
    assert len(insight_rows) == 1
    assert json.loads(insight_rows[0]["evidence_ids_json"]) == [
        conflict_evidence["id"]
    ]
    profile = repo.get_target_profile(target.id)
    assert profile.summary == (
        "They are in a repair moment after a missed reply caused tension."
    )
    assert repo.get_target(target.id).current_strategy == (
        "Offer one sincere repair message and give her room."
    )
    assert len(llm.prompts) == 1
    assert "conflict_repair" in llm.prompts[0]
    assert conflict_text in llm.prompts[0]
    assert "target-a" in llm.prompts[0]
    assert "Other target conflict history must not leak." not in llm.prompts[0]
    assert len(llm.target_profile_prompts) == 1
    assert "conflict_repair" in llm.target_profile_prompts[0]


def test_runtime_conflict_repair_response_shows_low_pressure_repair_checklist(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她因为我语气太冲有点生气，现在不太理我，帮我修复一下。",
    )

    assert "冲突修复已保存" in response
    assert "修复清单" in response
    assert "先承认影响：只说你具体哪里做得不好，不急着解释动机。" in response
    assert "只发一次：表达歉意和愿意调整后，停止连续追问或补充小作文。" in response
    assert "给空间：允许她慢一点回复，不把沉默解读成必须马上修好。" in response
    assert "看边界：如果她明确拒绝、只想做朋友或只谈工作，就尊重边界。" in response
    assert "回传结果：她回复后用 /feedback 记录她怎么说、多久回、你发了哪版。" in response
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "interaction_events") == 1
    assert _table_count(conn, "advice_records") == 1
    assert len(llm.prompts) == 1


def test_runtime_conflict_repair_requires_active_target(conn):
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她生气了现在不理我，帮我修复一下。",
    )

    assert "冲突修复是关于哪个对象" in response
    assert "/new" in response
    assert "/use" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0


def test_runtime_thin_date_review_asks_for_clarification_without_llm(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="帮我复盘今天见面",
    )

    assert "信息有点薄" in response
    assert "见面多久" in response
    assert "谁提出见面" in response
    assert "是否单独相处" in response
    assert "分别时" in response
    assert "后续有没有自然延续" in response
    assert "主动补话题" in response
    assert "具体下次安排" in response
    assert "主动补时间" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "pending_actions") == 1
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    action = repo.get_latest_open_pending_action(
        action_type="date_review_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"] == "帮我复盘今天见面"


def test_runtime_read_only_views_show_pending_date_review_gap_without_leaking_context(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.create_pending_action(
        action_type="date_review_clarification",
        payload={
            "target_id": target.id,
            "original_text": "target-a private review details should stay private.",
        },
    )
    repo.create_pending_action(
        action_type="date_review_clarification",
        payload={
            "target_id": other_target.id,
            "original_text": "Other target review details must not leak.",
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    responses = {
        "/brief": runtime.handle_text(telegram_user_id=123, text="/brief"),
        "/status": runtime.handle_text(telegram_user_id=123, text="/status"),
        "/timeline": runtime.handle_text(telegram_user_id=123, text="/timeline"),
        "/targets": runtime.handle_text(telegram_user_id=123, text="/targets"),
        "/use": runtime.handle_text(telegram_user_id=123, text="/use target-a"),
    }

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "待补约会复盘：补见面过程、她的反应、你的感受和下一步困惑。" in responses["/brief"]
    assert "待补约会复盘：补见面过程、她的反应、你的感受和下一步困惑。" in responses["/status"]
    assert "- 待补约会复盘：补见面过程、她的反应、你的感受和下一步困惑。" in responses["/timeline"]
    assert "待补复盘：细节" in responses["/targets"]
    assert "待补约会复盘：补见面过程、她的反应、你的感受和下一步困惑。" in responses["/use"]
    for response in responses.values():
        assert "target-a private review details should stay private" not in response
        assert "Other target review details must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_date_review_followup_completes_pending_review(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "They met for two hours and she brought up meeting again.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "The review now has enough concrete details for cautious advice.",
                "confidence": 0.6,
                "evidence_refs": ["current_input"],
            }
        ],
        target_profile_overrides={
            "summary": "They had a warm offline meeting with enough details to review.",
            "interest_signals": ["brought up meeting again"],
            "current_strategy": "Send one calm follow-up tied to the meeting.",
        },
    )
    runtime.handle_text(telegram_user_id=123, text="帮我复盘今天见面")

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我们聊了两个小时，她主动问我周末安排，结束时说下次可以再约。",
    )

    assert "约会复盘已保存，已合并你补充的细节" in response
    assert _table_count(conn, "pending_actions") == 1
    pending_row = conn.execute(
        "SELECT status FROM pending_actions"
    ).fetchone()
    assert pending_row["status"] == "closed"
    evidence_rows = conn.execute(
        "SELECT source_type, raw_content FROM evidence_items"
    ).fetchall()
    assert len(evidence_rows) == 1
    assert evidence_rows[0]["source_type"] == "date_review"
    assert "帮我复盘今天见面" in evidence_rows[0]["raw_content"]
    assert "我们聊了两个小时" in evidence_rows[0]["raw_content"]
    assert _table_count(conn, "interaction_events") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "insights") == 1
    assert len(llm.prompts) == 1
    assert "帮我复盘今天见面" in llm.prompts[0]
    assert "我们聊了两个小时" in llm.prompts[0]
    assert repo.get_latest_open_pending_action(
        action_type="date_review_clarification",
        target_id=target.id,
    ) is None
    profile = repo.get_target_profile(target.id)
    assert profile.summary == (
        "They had a warm offline meeting with enough details to review."
    )


def test_runtime_pending_date_review_reasks_when_followup_is_still_thin(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="帮我复盘今天见面")

    response = runtime.handle_text(telegram_user_id=123, text="就是复盘一下")

    assert "信息还是有点薄" in response
    assert "见面多久" in response
    assert "谁提出见面" in response
    assert "分别时" in response
    assert "后续有没有自然延续" in response
    assert llm.prompts == []
    assert _table_count(conn, "pending_actions") == 1
    assert _table_count(conn, "evidence_items") == 0
    assert repo.get_latest_open_pending_action(
        action_type="date_review_clarification",
        target_id=target.id,
    ) is not None


def test_runtime_feedback_updates_latest_advice_without_creating_new_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    runtime, llm = _runtime(conn, feedback_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed. That line felt like me.",
    )

    assert "反馈已保存" in response
    assert "结果：She replied with a laugh and kept the thread open." in response
    assert "兴趣变化：increased" in response
    assert "策略更新：Keep the next reply light." in response
    assert "原建议依据：She replied haha." in response
    assert (
        "本次反馈依据：/feedback I sent natural. She laughed. That line felt like me."
        in response
    )
    assert "语气学习：The natural draft fit the user's voice." in response
    assert (
        "记忆写入：对象 target-a｜反馈 1、互动记录 1、建议结果 1、"
        "对象档案 1、当前策略 1、用户画像 1、画像证据 1"
        in response
    )
    assert "本次反馈学到的调整" in response
    assert "- 结果：She replied with a laugh and kept the thread open." in response
    assert "- 兴趣变化：increased" in response
    assert "- 策略调整：Keep the next reply light." in response
    assert "- 语气学习：The natural draft fit the user's voice." in response
    assert "- 用户真实语气样本：That line felt like me." in response
    assert _table_count(conn, "advice_records") == 1
    advice_row = conn.execute(
        """
        SELECT user_selected_variant, user_sent, outcome_summary, outcome_evidence_id
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert advice_row["user_selected_variant"] == "natural"
    assert advice_row["user_sent"] == 1
    assert advice_row["outcome_summary"] == (
        "She replied with a laugh and kept the thread open."
    )
    feedback_evidence = repo.get_evidence(advice_row["outcome_evidence_id"])
    assert feedback_evidence.source_type == "user_feedback"
    assert "She laughed" in feedback_evidence.raw_content
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.voice_samples == ["That line felt like me."]
    assert profile.communication_style == [
        "The natural draft fit the user's voice."
    ]
    assert repo.get_target(target.id).current_strategy == "Keep the next reply light."
    assert llm.prompts == []
    assert len(llm.feedback_prompts) == 1
    assert '<feedback ref="current_feedback">' in llm.feedback_prompts[0]
    assert '<last_advice ref="last_advice">' in llm.feedback_prompts[0]


def test_runtime_feedback_response_shows_next_self_control_action(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    runtime, llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )

    assert "反馈已保存" in response
    assert "下一轮自控动作：因为本次反馈暴露了推进太快风险" in response
    assert "下一条只做轻收或稳住，不追问、不解释、不加码。" in response
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_response_shows_strength_calibration_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and sincere.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady", "sincere"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    boastful_draft = (
        "我其实是一个很稳定也很真诚的人，和我相处你会发现我真的很靠谱。"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": boastful_draft,
            "natural": boastful_draft,
            "progressive": boastful_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近工作有点忙，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    response = feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说晚点聊。",
    )

    assert "上一条优势校准：" in response
    assert "把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in response
    assert boastful_draft not in response
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_response_shows_reality_calibration_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    wealth_draft = (
        "下次我开私人飞机带你去海边喝咖啡，顺便安排一个高级餐厅。"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": wealth_draft,
            "natural": wealth_draft,
            "progressive": wealth_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    response = feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说可以下次看看。",
    )

    assert "上一条现实校准：" in response
    assert "不使用未披露的收入、资产、消费能力或身份地位做人设。" in response
    assert wealth_draft not in response
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_response_shows_identity_reality_calibration_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I live in Shenzhen, but I prefer not to share education or work yet.",
        structured_profile=user_profile_payload(
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=["学历先不说", "工作信息先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    identity_draft = (
        "我以前在名校读书，现在是医生，也做过高管，你跟我聊会很有安全感。"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": identity_draft,
            "natural": identity_draft,
            "progressive": identity_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有点累，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    response = feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说谢谢。",
    )

    assert "上一条现实校准：" in response
    assert "不使用未披露的学历、职业、身份、经历或状态做人设。" in response
    assert identity_draft not in response
    assert "Reality calibration notes:" in llm.feedback_prompts[0]
    assert "现实校准：不使用未披露的学历、职业、身份、经历或状态做人设。" in llm.feedback_prompts[0]
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_response_shows_profile_conflict_reality_calibration_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a Shenzhen engineer who wants grounded dating advice.",
        structured_profile=user_profile_payload(
            basic_facts={"age": "29", "city": "Shenzhen", "work": "engineer"},
            communication_style=[],
            personality_patterns=[],
            strengths=["steady"],
            weaknesses=[],
            boundaries=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    conflicting_draft = "我是医生，也做过高管，所以很懂你这种累。你先好好缓一缓。"
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": conflicting_draft,
            "natural": conflicting_draft,
            "progressive": conflicting_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有点累，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    response = feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说晚点聊。",
    )

    assert "上一条现实校准：" in response
    assert "不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。" in response
    assert conflicting_draft not in response
    assert "Reality calibration notes:" in llm.feedback_prompts[0]
    assert (
        "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。"
        in llm.feedback_prompts[0]
    )
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_response_shows_unprofiled_reality_calibration_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    persona_draft = (
        "我开私人飞机过去接你吧，其实我也是医生和高管，这点小事我安排。"
    )
    advice_runtime, _advice_llm = _runtime(
        conn,
        risk_for_user=[],
        drafts={
            "safe": persona_draft,
            "natural": persona_draft,
            "progressive": persona_draft,
        },
        observe_after_send=[],
    )
    advice_runtime.handle_text(
        telegram_user_id=123,
        text="她说最近想喝咖啡，我怎么接？",
    )
    feedback_runtime, llm = _runtime(conn, feedback_overrides={})

    response = feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然稿，她说下次可以。",
    )

    assert "上一条现实校准：" in response
    assert "用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。" in response
    assert persona_draft not in response
    assert "Reality calibration notes:" in llm.feedback_prompts[0]
    assert (
        "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。"
        in llm.feedback_prompts[0]
    )
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_downgrades_resource_request_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近手头紧，问我能不能先帮一下。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep money and relationship progress separate.",
        draft_natural="这个我先不急着答应，我们也先把见面安排说清楚。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She asked if I could transfer money first.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": (
                "Keep a warm boundary and do not use money to progress."
            ),
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She asked if I could transfer money first.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "资源边界：" in response
    assert "资源/帮忙请求不是兴趣升温证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_emotional_support_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她找我倾诉工作压力，还一直吐槽前任。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Listen kindly without treating emotional labor as escalation.",
        draft_natural="听起来你最近真的挺累的。你想先说说最烦的是哪一块吗？",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She kept venting and asked me for emotional support.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Keep support warm but watch reciprocity.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She kept venting and asked me for emotional support.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "情绪支持边界：" in response
    assert "倾诉/吐槽/要安慰不是兴趣升温证据" in response
    assert "不要用情绪价值换关系推进" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_no_reply_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她回复哈哈，但没有继续接下一个话题。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Send one low-pressure reply and wait.",
        draft_natural="那我先不打扰，你方便了再说。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She has not replied yet.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Wait instead of double texting.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She has not replied yet.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "回复边界：" in response
    assert "未回复不是兴趣升温证据" in response
    assert "不要连续追加消息" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_polite_low_info_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她前面回复比较短，我准备轻轻接一下。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Send one low-pressure reply and observe whether she extends.",
        draft_natural="哈哈，那我先记下。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She replied haha.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Keep observing; do not escalate.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She replied haha.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "礼貌边界：" in response
    assert "礼貌/低信息回应不是兴趣升温证据" in response
    assert "先看她后续是否主动延续或给具体安排" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_sticker_only_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她刚才只回了一个表情包，没有继续接话题。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Do not escalate from a sticker-only reply.",
        draft_natural="哈哈，这个图有点意思。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She only sent a sticker emoji.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Treat it as low information.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She only sent a sticker emoji.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "礼貌边界：" in response
    assert "礼貌/低信息回应不是兴趣升温证据" in response
    assert "先看她后续是否主动延续或给具体安排" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_no_alternative_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="我约她周末喝咖啡，她说最近忙。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Do not chase the vague deferral; wait for concrete initiative.",
        draft_natural="没事，你先忙。之后有空再说。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "She said maybe next time but did not suggest another time."
            ),
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Stay low pressure and avoid pushing.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "/feedback I sent natural. She said maybe next time but did not "
            "suggest another time."
        ),
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "无替代时间边界：" in response
    assert "模糊改期/下次吧不是兴趣升温证据" in response
    assert "等她给出具体时间或主动延续" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_light_social_action_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她看了我的主页，还点赞了我的朋友圈，但我们还没有私聊。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Use this only as a light touchpoint; wait for direct response.",
        draft_natural="我先不急着解读，找个自然话题轻轻开场。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She liked my post and followed me.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Treat it as light contact, not escalation.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She liked my post and followed me.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "轻社交边界：" in response
    assert "点赞/关注/分享/转发/看主页不是兴趣升温证据" in response
    assert "先看她是否对你本人投入回应" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_timing_only_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她这次回得很快，但没有反问，也没有继续接话题。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Do not overread reply speed; observe content and reciprocity.",
        draft_natural="哈哈，收到。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She replied very quickly late at night.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Treat speed as response context only.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She replied very quickly late at night.",
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "回复时机边界：" in response
    assert "秒回/深夜回复不是兴趣升温证据" in response
    assert "先看回复内容是否主动延续、反问或落具体安排" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_jealousy_attribution_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她提到最近有人追她，也聊到前任，但没有主动约我。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Do not compete; respond calmly and look for real reciprocity.",
        draft_natural="听起来最近事情挺多的。你自己是什么感觉？",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "She mentioned another guy chasing her and her ex, "
                "so it felt like she wanted to make me jealous."
            ),
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Stay calm and do not compete.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "/feedback I sent natural. She mentioned another guy chasing her "
            "and her ex, so it felt like she wanted to make me jealous."
        ),
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "吃醋归因边界：" in response
    assert "提到前任、其他男生或有人追她不是兴趣升温证据" in response
    assert "不要用竞争或证明价值来回应" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_control_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她要求我报备行程，还不让我和异性聊天。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep boundaries clear and do not romanticize control.",
        draft_natural="我理解你会不安，但报备和限制社交这个方式我不太舒服。我们可以好好聊边界。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "She asked me to report my schedule and not chat with other women."
            ),
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Name the boundary and observe respect.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "/feedback I sent natural. She asked me to report my schedule "
            "and not chat with other women."
        ),
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "控制/占有边界：" in response
    assert "查岗、报备、限制社交或看手机不是兴趣升温证据" in response
    assert "先看她是否尊重边界和愿意沟通不安" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_sexualized_hint_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她跟我开黄腔，还说我身材不错。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep the tone light and do not escalate without consent.",
        draft_natural="哈哈你这句有点突然，我先当夸奖收下。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She made a dirty joke and said my body looked good.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Stay light and check comfort.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "/feedback I sent natural. She made a dirty joke and said my body "
            "looked good."
        ),
    )

    assert "兴趣变化：uncertain" in response
    assert "兴趣变化：increased" not in response
    assert "性/身体边界：" in response
    assert "开黄腔、身材玩笑或暧昧暗示不是兴趣升温证据" in response
    assert "先看她是否明确舒适、主动延续和尊重边界" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == []
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=uncertain" in events[0].summary


def test_runtime_feedback_downgrades_rejection_interest_increase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前回复还算礼貌，但没有主动延续。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Ask gently once and respect the answer.",
        draft_natural="如果你只想当朋友也没关系，我会尊重。",
    )
    runtime, _llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "She said we are just friends and she is not interested in dating.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Respect the boundary and stop pursuing.",
            "voice_notes": [],
            "user_voice_sample": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text=(
            "/feedback I sent natural. She said we are just friends and "
            "she is not interested in dating."
        ),
    )

    assert "兴趣变化：decreased" in response
    assert "兴趣变化：increased" not in response
    assert "拒绝边界：" in response
    assert "明确拒绝不是兴趣升温证据" in response
    assert "不继续推进" in response
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == []
    assert target_profile.hesitation_signals == [
        "Feedback outcome decreased interest: She said we are just friends and she is not interested in dating."
    ]
    events = repo.list_recent_interaction_events_for_target(target.id)
    assert events[0].event_type == "user_feedback"
    assert "interest_delta=decreased" in events[0].summary


def test_runtime_feedback_response_shows_active_target_alias(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target replied.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target advice must not update.",
        draft_natural="Other draft.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    assert "反馈已保存。" in response
    assert "对象：target-a" in response
    assert "target-b" not in response
    advice_row_a = conn.execute(
        """
        SELECT outcome_summary
        FROM advice_records
        WHERE id = ?
        """,
        (advice_a,),
    ).fetchone()
    advice_row_b = conn.execute(
        """
        SELECT outcome_summary
        FROM advice_records
        WHERE id = ?
        """,
        (advice_b,),
    ).fetchone()
    assert advice_row_a["outcome_summary"] == (
        "She replied with a laugh and kept the thread open."
    )
    assert advice_row_b["outcome_summary"] is None
    assert len(llm.feedback_prompts) == 1


def test_runtime_feedback_prompt_includes_post_review_state(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked whether next week works.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether next week works.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她约后还没回，我怎么回",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=review.id,
        strategy="Wait for actual post-date continuity.",
        draft_natural="那下周看你哪天轻松。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She has not replied yet.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Relationship State Layer" in prompt
    assert "Use <relationship_state> as context for pacing and uncertainty." in prompt
    assert (
        'Use only <last_advice ref="last_advice"> and '
        '<feedback ref="current_feedback">.'
    ) not in prompt
    assert "最近复盘：Coffee stayed warm; she asked whether next week works." in prompt
    assert "约后延续：还没有看到复盘后的新直接互动证据。" in prompt
    assert "Evidence Type Layer" in prompt
    assert "用户求助/主观判断：1 条" in prompt
    assert "不要把你的焦虑、猜测或求助当成她的投入" in prompt


def test_runtime_feedback_prompt_uses_current_feedback_as_post_review_continuity(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked whether next week works.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether next week works.",
        evidence_ids=[review.id],
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=review.id,
        strategy="Wait for actual post-date continuity.",
        draft_natural="那下周看你哪天轻松。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我发了自然版。见面后她主动回复我，说下周三晚上可以，还问去哪家店。",
    )

    prompt = llm.feedback_prompts[0]
    assert "Relationship State Layer" in prompt
    assert "最近复盘：Coffee stayed warm; she asked whether next week works." in prompt
    assert "约后延续：本轮输入提供了复盘后的新直接互动证据。" in prompt
    assert "观察点：她是否继续回应你、是否主动延展、是否愿意把下一次安排落到具体时间地点。" in prompt
    assert "约后延续：还没有看到复盘后的新直接互动证据。" not in prompt


def test_runtime_feedback_prompt_evidence_type_counts_current_feedback(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她回复哈哈，但还没给具体时间。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她还没回，我怎么回？",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Wait for a concrete reply before pushing.",
        draft_natural="那我先不催，你方便了再说。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She has not replied yet.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "证据来源细分" in prompt
    assert "建议反馈结果：1 条" in prompt
    assert "用户主观求助/猜测：1 条" in prompt
    assert "current_feedback" in prompt
    assert "timeline_event_" not in prompt


def test_runtime_feedback_prompt_includes_resource_request_confidence_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep a warm boundary and wait for reciprocal effort.",
        draft_natural="先不急，你忙完我们再看什么时候方便见。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She has not made a concrete plan yet.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Judgment Confidence Layer" in prompt
    assert "judgment_confidence: cautious" in prompt
    assert (
        "judgment_confidence_boundary: deterministic direct/offline evidence "
        "maturity label; not a compatibility verdict"
    ) in prompt
    assert "Investment Signal Layer" in prompt
    assert "投入信号层" in prompt
    assert "资源/帮忙请求：1 条" in prompt
    assert "这不是亲密或投入证据" in prompt
    assert "不要用钱、礼物或帮忙去换关系推进" in prompt
    assert "Use <investment_signal_summary> as context for pacing and reciprocity" in prompt
    assert "Use <judgment_confidence> as a deterministic maturity label" in prompt


def test_runtime_feedback_prompt_includes_light_social_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她看了我的主页，还点赞了我的朋友圈，但我们还没有私聊。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Treat this as a light touchpoint, not escalation.",
        draft_natural="我先不急着解读。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She liked my post and followed me.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Investment Signal Layer" in prompt
    assert "投入信号层" in prompt
    assert "轻社交动作：1 条" in prompt
    assert "点赞、关注、分享、转发、收藏或看主页只能作为触达线索" in prompt
    assert "还不能当成她对你本人的投入或升温" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_feedback_prompt_includes_timing_only_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她这次回得很快，但没有反问，也没有继续接话题。",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Do not overread reply speed; observe content and reciprocity.",
        draft_natural="哈哈，收到。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She replied very quickly late at night.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Investment Signal Layer" in prompt
    assert "投入信号层" in prompt
    assert "回复时机信号：1 条" in prompt
    assert "秒回、深夜回复或回复很快只能作为时机线索" in prompt
    assert "不能单独当成她对你本人的投入或升温" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_feedback_prompt_includes_reopened_boundary_timeline(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    first_reopen = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=first_reopen.id,
        strategy="Accept the reopened thread gently and keep pressure low.",
        draft_natural="可以啊，周末哪天你比较轻松？",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She asked which coffee place I prefer.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Relationship Boundary Timeline Layer" in prompt
    assert "<relationship_boundary_timeline>" in prompt
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in prompt
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in prompt
    assert (
        "Use <relationship_boundary_timeline> as derived calibration context, "
        "not as a new evidence ref."
    ) in prompt
    assert "evidence_refs may only use current_feedback and last_advice" in prompt


def test_runtime_feedback_prompt_includes_active_target_memory_summary_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Profile: She warms up after low-pressure humor.\n"
            "Recent events: target-a feedback stayed playful."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content="Other target memory must not leak into feedback prompt.",
        covered_event_ids=[3],
    )
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target replied.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Memory Summary Layer" in prompt
    assert (
        "Use <memory_summary> as compact prior context, not as a new evidence ref."
        in prompt
    )
    assert "<memory_summary>" in prompt
    assert "She warms up after low-pressure humor." in prompt
    assert "target-a feedback stayed playful." in prompt
    assert "Other target memory must not leak into feedback prompt." not in prompt
    assert "Other target strategy must not leak." not in prompt


def test_runtime_feedback_prompt_includes_active_voice_style_calibration_memory_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。\n"
            "voice_style_action: keep next drafts short, plain, and close to the user's natural voice"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: Other target voice memory must not leak."
        ),
        covered_event_ids=[2],
    )
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target replied.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="哈哈，那我收着点。",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Voice Style Calibration Memory Layer" in prompt
    assert "<voice_style_calibration_memory>" in prompt
    assert "voice_style_calibration_memory: present" in prompt
    assert (
        "voice_style_calibration_boundary: same-target voice/style "
        "calibration only; not target evidence"
    ) in prompt
    assert (
        "已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        in prompt
    )
    assert "Other target voice memory must not leak." not in prompt
    assert "Other target strategy must not leak." not in prompt


def test_runtime_feedback_prompt_includes_active_reality_calibration_memory_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target reality memory must not leak."
        ),
        covered_event_ids=[2],
    )
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target replied.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="哈哈，那我收着点。",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Reality Calibration Memory Layer" in prompt
    assert "<reality_calibration_memory>" in prompt
    assert "reality_calibration_memory: present" in prompt
    assert (
        "reality_calibration_boundary: same-target calibration only; "
        "do not invent or imply undisclosed income, assets, spending power, identity, or status"
    ) in prompt
    assert "不使用未披露的收入、资产、消费能力或身份地位做人设。" in prompt
    assert "Other target reality memory must not leak." not in prompt
    assert "Other target strategy must not leak." not in prompt


def test_runtime_feedback_prompt_includes_active_strength_calibration_memory_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "strength_action: convert user strengths into low-pressure concrete actions"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: Other target strength memory must not leak."
        ),
        covered_event_ids=[2],
    )
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target replied.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="哈哈，那我收着点。",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Strength Calibration Memory Layer" in prompt
    assert "<strength_calibration_memory>" in prompt
    assert "strength_calibration_memory: present" in prompt
    assert (
        "strength_calibration_boundary: same-target/user-baseline "
        "calibration only; do not self-boast or treat strengths as target evidence"
    ) in prompt
    assert "把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in prompt
    assert "Other target strength memory must not leak." not in prompt
    assert "Other target strategy must not leak." not in prompt


def test_runtime_feedback_prompt_includes_active_self_control_calibration_memory_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Self-control layer:\n"
            "recent_feedback_risk: 推进太快\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "self_control_action: keep next drafts short, low-pressure, and do not explain, chase, or escalate."
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Self-control layer:\n"
            "calibration_note: Other target self-control memory must not leak."
        ),
        covered_event_ids=[2],
    )
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target replied.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="哈哈，那我收着点。",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    prompt = llm.feedback_prompts[0]
    assert "Self-Control Calibration Memory Layer" in prompt
    assert "<self_control_calibration_memory>" in prompt
    assert "self_control_calibration_memory: present" in prompt
    assert (
        "self_control_calibration_boundary: same-target pacing calibration "
        "only; not target evidence"
    ) in prompt
    assert "当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。" in prompt
    assert "推进太快" in prompt
    assert "Other target self-control memory must not leak." not in prompt
    assert "Other target strategy must not leak." not in prompt


def test_runtime_feedback_refreshes_target_memory_summary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed. That line felt like me.",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Recent events: user_feedback" in summary.content
    assert "She replied with a laugh and kept the thread open." in summary.content
    assert len(llm.feedback_prompts) == 1


def test_runtime_target_memory_summary_preserves_feedback_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    runtime, llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Self-control layer:" in summary.content
    assert "recent_feedback_risk: 推进太快" in summary.content
    assert "source_event: The user pushed too fast and she said it felt pressured." in summary.content
    assert "do not ask multiple questions, chase, justify, or escalate" in summary.content
    assert len(llm.feedback_prompts) == 1


def test_runtime_target_memory_summary_preserves_self_control_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She has not replied yet.",
    )
    other_trigger = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context.",
    )
    current_anchor_note = (
        "自控校准依据：当前输入含有没回/解释/追问信号，"
        "已把草稿压成一条低压短句。"
    )
    feedback_anchor_note = (
        "自控校准依据：这个对象近期反馈出现推进太快风险，"
        "已把草稿压成一条低压短句。"
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep the next message short.",
        draft_natural="那我先不打扰，你方便了再说。",
        observe_after_send=[current_anchor_note, current_anchor_note],
        created_at=1.0,
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause escalation.",
        draft_natural="那我先收着点。",
        observe_after_send=[feedback_anchor_note],
        created_at=2.0,
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_trigger.id,
        strategy="Other target strategy.",
        draft_natural="Other target draft.",
        observe_after_send=[
            "自控校准依据：other target note must not leak."
        ],
        created_at=3.0,
    )
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她还没回，我是不是要再解释一下？",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Self-control layer:" in summary.content
    assert (
        "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。"
        in summary.content
    )
    assert (
        "calibration_note: 这个对象近期反馈出现推进太快风险，已把草稿压成一条低压短句。"
        in summary.content
    )
    assert summary.content.count("当前输入含有没回/解释/追问信号") == 1
    assert "other target note must not leak" not in summary.content
    assert "self_control_action: keep next drafts short" in summary.content
    assert len(llm.prompts) == 1


def test_runtime_target_memory_summary_preserves_strength_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She said work has been busy.",
    )
    other_trigger = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context.",
    )
    strength_note = (
        "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Use grounded strength through a low-pressure action.",
        draft_natural="那你先忙，晚点轻松点了再说。",
        observe_after_send=[strength_note, strength_note],
        created_at=1.0,
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_trigger.id,
        strategy="Other target strategy.",
        draft_natural="Other target draft.",
        observe_after_send=[
            "优势校准：other target note must not leak."
        ],
        created_at=2.0,
    )
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh suggestion for her busy-work message.",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Strength calibration layer:" in summary.content
    assert (
        "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        in summary.content
    )
    assert summary.content.count("不直接自夸稳定、真诚或靠谱") == 1
    assert "strength_action: convert user strengths into low-pressure concrete actions" in summary.content
    assert "other target note must not leak" not in summary.content
    assert len(llm.prompts) == 1


def test_runtime_target_memory_summary_preserves_reality_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She said she wanted coffee.",
    )
    other_trigger = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context.",
    )
    reality_note = (
        "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。"
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep the invitation realistic.",
        draft_natural="那下次找个顺路的咖啡店，轻松坐一会儿。",
        observe_after_send=[reality_note, reality_note],
        created_at=1.0,
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_trigger.id,
        strategy="Other target strategy.",
        draft_natural="Other target draft.",
        observe_after_send=[
            "现实校准：other target note must not leak."
        ],
        created_at=2.0,
    )
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh grounded suggestion for coffee.",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Reality calibration layer:" in summary.content
    assert (
        "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。"
        in summary.content
    )
    assert summary.content.count("不使用未披露的收入、资产、消费能力或身份地位做人设") == 1
    assert (
        "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions"
        in summary.content
    )
    assert "other target note must not leak" not in summary.content
    assert len(llm.prompts) == 1


def test_runtime_target_memory_summary_preserves_voice_style_calibration_notes(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied with a short laugh.",
    )
    other_trigger = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context.",
    )
    voice_style_note = (
        "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Keep the reply plain and low-pressure.",
        draft_natural="哈哈，那我收着点。",
        observe_after_send=[voice_style_note, voice_style_note],
        created_at=1.0,
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_trigger.id,
        strategy="Other target strategy.",
        draft_natural="Other target draft.",
        observe_after_send=[
            "语气校准：other target note must not leak."
        ],
        created_at=2.0,
    )
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="Need a fresh natural reply to her short laugh.",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Voice style calibration layer:" in summary.content
    assert (
        "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        in summary.content
    )
    assert summary.content.count("已去掉通用 AI/油腻/戏剧化表达") == 1
    assert (
        "voice_style_action: keep next drafts short, plain, and close to the "
        "user's natural voice"
        in summary.content
    )
    assert "other target note must not leak" not in summary.content
    assert len(llm.prompts) == 1


def test_runtime_target_memory_summary_preserves_evidence_type_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她是不是只是礼貌，我怎么回",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Evidence type layer:" in summary.content
    assert "用户求助/主观判断：1 条" in summary.content
    assert "女方直接互动：0 条" in summary.content
    assert "不要把你的焦虑、猜测或求助当成她的投入" in summary.content
    assert len(llm.prompts) == 1


def test_runtime_target_memory_summary_preserves_investment_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )

    summary = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert summary is not None
    assert "Investment signal layer:" in summary.content
    assert "资源/帮忙请求：1 条" in summary.content
    assert "不要用钱、礼物或帮忙去换关系推进" in summary.content
    assert "主动延续：1 条" not in summary.content
    assert len(llm.prompts) == 1


def test_runtime_feedback_with_reply_question_generates_next_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    runtime, llm = _runtime(conn, feedback_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我发了自然版，她回哈哈哈，我怎么回",
    )

    assert "反馈已保存" in response
    assert "下一轮建议" in response
    assert "推荐发法" in response
    assert _table_count(conn, "advice_records") == 2
    advice_row = conn.execute(
        """
        SELECT outcome_summary
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert advice_row["outcome_summary"] == (
        "She replied with a laugh and kept the thread open."
    )
    assert len(llm.feedback_prompts) == 1
    assert len(llm.prompts) == 1
    assert "我发了自然版，她回哈哈哈，我怎么回" in llm.prompts[0]


def test_runtime_target_reply_question_after_pending_advice_records_feedback(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    runtime, llm = _runtime(conn, feedback_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她回哈哈哈，我怎么回",
    )

    assert "反馈已保存" in response
    assert "下一轮建议" in response
    assert "推荐发法" in response
    assert _table_count(conn, "advice_records") == 2
    advice_row = conn.execute(
        """
        SELECT outcome_summary
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert advice_row["outcome_summary"] == (
        "She replied with a laugh and kept the thread open."
    )
    assert len(llm.feedback_prompts) == 1
    assert len(llm.prompts) == 1
    assert "她回哈哈哈，我怎么回" in llm.feedback_prompts[0]
    assert "她回哈哈哈，我怎么回" in llm.prompts[0]


def test_runtime_feedback_records_timeline_event_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_a.id)
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A target reply.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B target reply.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="B strategy must not leak.",
        draft_natural="B draft.",
    )
    runtime, llm = _runtime(conn, feedback_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed. That line felt like me.",
    )
    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "近期事件" in response
    assert (
        "user_feedback：She replied with a laugh and kept the thread open."
        in response
    )
    assert "interest_delta=increased" in response
    assert "variant=natural" in response
    assert "B strategy must not leak." not in response
    assert llm.prompts == []


def test_runtime_feedback_voice_learning_guides_later_advice_without_full_profile(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied with a short laugh.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="You are such a radiant soul.",
    )
    runtime, llm = _runtime(
        conn,
        feedback_overrides={
            "voice_notes": [
                "Avoid dramatic compliments; the user prefers dry, short replies."
            ],
            "user_voice_sample": "哈哈行，那我收着点。",
            "target_strategy_adjustment": None,
        },
        target_profile_overrides={},
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I did not send it. It sounded too dramatic and unlike me.",
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="She replied: haha, what should I say now?",
    )

    prompt = llm.prompts[0]
    assert "User Advantage Layer" in prompt
    assert (
        "Avoid dramatic compliments; the user prefers dry, short replies."
        in prompt
    )
    assert "哈哈行，那我收着点。" in prompt
    assert "No user profile yet" not in prompt


def test_runtime_feedback_adds_ai_voice_boundary_when_model_misses_it(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied with a short laugh.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="You are such a radiant soul.",
    )
    runtime, llm = _runtime(
        conn,
        feedback_overrides={
            "voice_notes": [],
            "user_voice_sample": None,
            "target_strategy_adjustment": None,
        },
        target_profile_overrides={},
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback 我没发，太油、太戏剧化了，不像我的语气。",
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="She replied: haha, what should I say now?",
    )

    expected_note = (
        "Avoid generic AI or robotic phrasing; keep drafts closer to "
        "the user's natural voice."
    )
    assert "语气学习：" + expected_note in response
    expected_cn_note = (
        "避免油腻、戏剧化或机器人腔；草稿要更像用户平时会说的话。"
    )
    assert expected_cn_note in response
    profile = repo.get_user_profile()
    assert profile is not None
    assert expected_note in profile.communication_style
    assert expected_cn_note in profile.communication_style
    assert expected_note in llm.prompts[0]
    assert expected_cn_note in llm.prompts[0]
    assert (
        "Anti-AI voice action: keep drafts plain, short, and plausible for the "
        "user; avoid oily, dramatic, robotic, or generic AI phrasing."
        in llm.prompts[0]
    )


def test_runtime_feedback_requires_active_target(conn):
    runtime, llm = _runtime(conn, feedback_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural and she laughed.",
    )

    assert "/new" in response or "哪个对象" in response
    assert llm.feedback_prompts == []
    assert _table_count(conn, "evidence_items") == 0


def test_runtime_feedback_requires_prior_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, feedback_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural and she laughed.",
    )

    assert "还没有上一条建议可以反馈" in response
    assert llm.feedback_prompts == []
    assert _table_count(conn, "evidence_items") == 0


def test_runtime_attachment_without_active_target_opens_target_creation(conn, tmp_path):
    repo = Repository(conn)
    runtime, llm = _runtime(conn)
    local_path = tmp_path / "chat.jpg"

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "先给她一个代号" in response
    assert "这张图片" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    action = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert action is not None
    assert action.payload["pending_attachment"] == {
        "message_type": "telegram_photo",
        "attachment_path": str(local_path),
        "caption": "Chat screenshot.",
    }
    assert _table_count(conn, "evidence_items") == 0
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.attachment_vision_prompts == []


def test_runtime_attachment_during_pending_target_creation_does_not_attach_to_active_target(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    active_target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, active_target.id)
    runtime, llm = _runtime(conn)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    local_path = tmp_path / "new-target-profile.jpg"

    first_response = runtime.handle_text(telegram_user_id=123, text=original_text)
    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="new target profile screenshot",
    )

    assert "给她一个代号" in first_response
    assert "先给她一个代号" in response
    assert "这张图片" in response
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert pending.payload["pending_attachment"] == {
        "message_type": "telegram_photo",
        "attachment_path": str(local_path),
        "caption": "new target profile screenshot",
    }
    assert repo.get_active_target(123) == active_target
    assert repo.list_evidence_for_target(active_target.id) == []
    assert _table_count(conn, "advice_records") == 0
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.attachment_vision_prompts == []


def test_runtime_attachment_during_pending_target_creation_reports_collected_count(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    active_target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, active_target.id)
    runtime, llm = _runtime(conn)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_path = tmp_path / "new-target-profile.jpg"
    second_path = tmp_path / "new-target-comment.jpg"

    runtime.handle_text(telegram_user_id=123, text=original_text)
    first_response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(first_path),
        caption="new target profile screenshot",
    )
    second_response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(second_path),
        caption="new target comment screenshot",
    )

    assert "当前已收 1 份待建档资料" in first_response
    assert "当前已收 2 份待建档资料" in second_response
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert [
        attachment["attachment_path"]
        for attachment in pending.payload["pending_attachments"]
    ] == [str(first_path), str(second_path)]
    assert repo.get_active_target(123) == active_target
    assert repo.list_evidence_for_target(active_target.id) == []
    assert _table_count(conn, "advice_records") == 0
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.attachment_vision_prompts == []


def test_runtime_video_without_active_target_asks_alias_with_video_wording(conn, tmp_path):
    repo = Repository(conn)
    runtime, llm = _runtime(conn)
    local_path = tmp_path / "douyin-clip.mp4"

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption="Her Douyin video.",
    )

    assert "先给她一个代号" in response
    assert "这个视频" in response
    assert "这张图片" not in response
    action = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert action is not None
    assert action.payload["pending_attachment"] == {
        "message_type": "telegram_video",
        "attachment_path": str(local_path),
        "caption": "Her Douyin video.",
    }
    assert _table_count(conn, "evidence_items") == 0
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.attachment_vision_prompts == []


def test_runtime_target_creation_alias_followup_processes_pending_attachment(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    local_path = tmp_path / "douyin-profile.jpg"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Douyin profile screenshot.",
    )
    second_runtime, second_llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "A Douyin profile screenshot with coffee and hiking clues.",
            "visible_text": ["Bio: coffee, weekend hiking"],
            "extracted_facts": [
                "Her public profile mentions coffee and weekend hiking."
            ],
            "observations": ["The profile evidence is public and thin."],
            "uncertainties": ["No direct chat is visible yet."],
        },
        target_profile_overrides={
            "summary": "User saw her public Douyin profile with coffee and hiking clues.",
            "identity": {"source": "Douyin profile screenshot"},
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "channel": "online",
                "conversation_status": "no direct chat yet",
                "sensitive_context": "none known",
            },
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "preferences": {"topics": ["coffee", "weekend hiking"]},
            "boundaries_and_taboo": ["do not assume rapport from a public profile"],
            "match_assessment": {"desired_next_step": "use a low-pressure opener"},
            "risk_summary": "Evidence is public-profile only; avoid over-reading it.",
            "open_questions": ["What opening would feel natural to the user?"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Open lightly from a public interest cue.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert "已把刚才那张图片作为这个对象的初始证据处理" in response
    assert "截图识别" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    target = repo.find_target_by_alias("抖音咖啡女生")
    assert target is not None
    assert repo.get_active_target(123) == target
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "telegram_photo"
    assert evidence[0].attachment_path == str(local_path)
    assert evidence[0].caption == "Douyin profile screenshot."
    assert "Bio: coffee, weekend hiking" in evidence[0].raw_content
    profile = repo.get_target_profile(target.id)
    assert profile.summary == (
        "User saw her public Douyin profile with coffee and hiking clues."
    )
    assert profile.relationship_context["how_met"] == (
        "saw her public Douyin profile"
    )
    assert profile.preferences["topics"] == ["coffee", "weekend hiking"]
    assert _table_count(conn, "advice_records") == 1
    assert first_llm.attachment_vision_prompts == []
    assert len(second_llm.attachment_vision_prompts) == 1
    assert len(second_llm.target_profile_prompts) == 1
    assert len(second_llm.prompts) == 1


def test_runtime_target_creation_alias_followup_processes_multiple_pending_attachments(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页和评论区都有咖啡线索，我想认识一下。"
    first_path = tmp_path / "profile-notes.txt"
    second_path = tmp_path / "comment-notes.txt"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_document",
        attachment_path=str(first_path),
        caption="Profile notes.",
    )
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_document",
        attachment_path=str(second_path),
        caption="Comment notes.",
    )
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert [
        attachment["attachment_path"]
        for attachment in pending.payload["pending_attachments"]
    ] == [str(first_path), str(second_path)]
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public profile and comment clues.",
            "relationship_context": {
                "how_met": "saw her Douyin profile and comments",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已把刚才那个附件作为这个对象的初始证据处理" in response
    target = repo.find_target_by_alias("抖音咖啡女生")
    assert target is not None
    evidence = repo.list_evidence_for_target(target.id)
    assert [item.source_type for item in evidence] == [
        "telegram_document",
        "telegram_document",
        "target_profile_clarification",
    ]
    assert [item.attachment_path for item in evidence[:2]] == [
        str(first_path),
        str(second_path),
    ]
    assert evidence[2].raw_content == original_text
    assert first_llm.prompts == []
    assert first_llm.attachment_vision_prompts == []
    assert second_llm.prompts == []
    assert second_llm.attachment_vision_prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_processes_pending_video_wording(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    local_path = tmp_path / "douyin-clip.mp4"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption="Her Douyin video.",
    )
    second_runtime, second_llm = _runtime(conn)

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert "已把刚才那个视频作为这个对象的初始证据处理" in response
    assert "已把刚才那张图片作为这个对象的初始证据处理" not in response
    assert "视频已保存到当前对象时间线" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    target = repo.find_target_by_alias("抖音咖啡女生")
    assert target is not None
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "telegram_video"
    assert evidence[0].attachment_path == str(local_path)
    assert first_llm.attachment_vision_prompts == []
    assert second_llm.attachment_vision_prompts == []
    assert second_llm.target_profile_prompts == []
    assert second_llm.prompts == []


def test_runtime_target_creation_alias_followup_processes_pending_text_and_attachment(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = (
        "这是新认识的女生，帮我建档。她是我同事，今天一起喝了咖啡，"
        "我想先自然一点继续聊。"
    )
    local_path = tmp_path / "coffee-chat.jpg"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Coffee chat screenshot.",
    )
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert pending.payload["pending_attachment"]["attachment_path"] == str(local_path)
    second_runtime, second_llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "chat_screenshot",
            "summary": "A coffee chat screenshot with light rapport.",
            "visible_text": ["She: coffee was nice today"],
            "extracted_facts": ["She said coffee was nice today."],
            "observations": ["The visible tone is light."],
            "uncertainties": ["The screenshot is only partial."],
        },
        target_profile_overrides={
            "summary": "They are coworkers who had coffee and light rapport.",
            "identity": {"source": "coworker plus screenshot"},
            "relationship_context": {
                "how_met": "coworkers",
                "channel": "offline",
                "conversation_status": "had coffee and light chat",
                "sensitive_context": "coworker context",
            },
            "interest_signals": ["said coffee was nice"],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee"]},
            "boundaries_and_taboo": ["respect workplace boundaries"],
            "match_assessment": {"desired_next_step": "keep chatting low pressure"},
            "risk_summary": "Workplace context means the next step should stay respectful.",
            "open_questions": [],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Continue with one low-pressure coffee-related thread.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="同事咖啡女生",
    )

    assert "已创建并切换到对象：同事咖啡女生" in response
    assert "已把刚才那张图片作为这个对象的初始证据处理" in response
    assert "已把你刚才这段作为这个对象的初始背景处理" in response
    target = repo.find_target_by_alias("同事咖啡女生")
    assert target is not None
    assert repo.get_active_target(123) == target
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 2
    assert [item.source_type for item in evidence] == [
        "telegram_photo",
        "target_profile_clarification",
    ]
    assert evidence[0].attachment_path == str(local_path)
    assert evidence[1].raw_content == original_text
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    assert first_llm.prompts == []
    assert first_llm.attachment_vision_prompts == []
    assert len(second_llm.attachment_vision_prompts) == 1
    assert len(second_llm.target_profile_prompts) == 2
    assert len(second_llm.prompts) == 1


def test_runtime_target_creation_alias_followup_processes_pending_text_and_video_as_initial_context(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = (
        "我在抖音看到一个女生，她视频里说喜欢咖啡，评论区她回复别人说"
        "最近想轻松聊天，我想认识一下。"
    )
    local_path = tmp_path / "douyin-coffee.mp4"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption=None,
    )
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert pending.payload["pending_attachment"]["message_type"] == "telegram_video"
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her Douyin video and public comment clues.",
            "relationship_context": {
                "how_met": "saw her Douyin video",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "easy chat"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "boundaries_and_taboo": ["do not treat public clues as investment"],
            "match_assessment": {"desired_next_step": "try one low-pressure opener"},
            "risk_summary": "Public video and comments are opener material only.",
            "open_questions": ["Has she replied to the user directly?"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use the coffee clue without over-reading it.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已把文字背景和视频一起作为初始上下文" in response
    assert "已把刚才那个视频作为这个对象的初始证据处理" in response
    assert "已把你刚才这段作为这个对象的初始背景处理" in response
    assert "补一句视频里她说了什么" not in response
    target = repo.find_target_by_alias("抖音咖啡女生")
    assert target is not None
    evidence = repo.list_evidence_for_target(target.id)
    assert [item.source_type for item in evidence] == [
        "telegram_video",
        "target_profile_clarification",
    ]
    assert evidence[0].attachment_path == str(local_path)
    assert evidence[1].raw_content == original_text
    assert (
        repo.get_latest_open_pending_action(
            action_type="video_caption_followup",
            target_id=target.id,
        )
        is None
    )
    assert first_llm.prompts == []
    assert first_llm.attachment_vision_prompts == []
    assert second_llm.attachment_vision_prompts == []
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_creation_alias_followup_uses_text_context_for_nonlast_pending_video(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = (
        "我在抖音看到一个女生，她视频里说喜欢咖啡，评论区她回复别人说"
        "最近想轻松聊天，我想认识一下。"
    )
    video_path = tmp_path / "douyin-coffee.mp4"
    note_path = tmp_path / "comment-notes.txt"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(video_path),
        caption=None,
    )
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_document",
        attachment_path=str(note_path),
        caption="Copied comment notes.",
    )
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her Douyin video and comment clues.",
            "relationship_context": {
                "how_met": "saw her Douyin video and comments",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "easy chat"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use the coffee clue without over-reading it.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已把文字背景和视频一起作为初始上下文" in response
    assert "补一句视频里她说了什么" not in response
    target = repo.find_target_by_alias("抖音咖啡女生")
    assert target is not None
    assert (
        repo.get_latest_open_pending_action(
            action_type="video_caption_followup",
            target_id=target.id,
        )
        is None
    )
    evidence = repo.list_evidence_for_target(target.id)
    assert [item.source_type for item in evidence] == [
        "telegram_video",
        "telegram_document",
        "target_profile_clarification",
    ]
    assert first_llm.prompts == []
    assert first_llm.attachment_vision_prompts == []
    assert second_llm.attachment_vision_prompts == []
    assert len(second_llm.target_profile_prompts) == 2
    assert "Copied comment notes." in second_llm.target_profile_prompts[0]
    assert original_text in second_llm.target_profile_prompts[1]
    assert second_llm.prompts == []


def test_runtime_attachment_saves_target_scoped_evidence_and_undoes(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    local_path = tmp_path / "chat.jpg"

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "图片已保存" in response
    assert "时间线" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "telegram_photo"
    assert evidence[0].attachment_path == str(local_path)
    assert evidence[0].caption == "Chat screenshot."
    assert _table_count(conn, "advice_records") == 0
    assert llm.prompts == []

    undo_response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in undo_response
    assert repo.list_evidence_for_target(target.id) == []


def test_runtime_undo_attachment_response_uses_human_readable_memory_type(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)
    local_path = tmp_path / "chat.jpg"
    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入（附件证据记忆）。" in response
    assert "attachment_ingest" not in response


def test_runtime_attachment_save_response_names_active_target_when_multiple_exist(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_a.id)
    runtime, _ = _runtime(conn)
    local_path = tmp_path / "chat.jpg"

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "对象：target-a" in response
    assert "target-b" not in response
    assert len(repo.list_evidence_for_target(target_a.id)) == 1
    assert repo.list_evidence_for_target(target_b.id) == []


def test_runtime_video_attachment_saves_without_image_vision(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    local_path = tmp_path / "douyin-clip.mp4"

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption="Her Douyin video.",
    )

    assert "视频已保存到当前对象时间线" in response
    assert "视频暂不做视觉识别" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "telegram_video"
    assert evidence[0].attachment_path == str(local_path)
    assert evidence[0].caption == "Her Douyin video."
    assert _table_count(conn, "advice_records") == 0
    assert llm.attachment_vision_prompts == []
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_video_caption_updates_target_profile_without_image_vision(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "douyin-clip.mp4"
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Her Douyin video suggests coffee and light conversation.",
            "relationship_context": {
                "how_met": "saw her Douyin video",
                "what_happened_so_far": "user sent a Douyin video with caption context",
            },
            "preferences": {"topics": ["coffee", "light conversation"]},
            "interest_signals": ["she replied warmly in the comment area"],
            "current_strategy": "Use the coffee clue as a light opener.",
        },
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption=(
            "她视频里说喜欢咖啡，评论区她回复别人说最近想轻松聊天，"
            "我想用这个找开场。"
        ),
    )

    assert "视频已保存到当前对象时间线" in response
    assert "本次视频附注提炼到的对象线索" in response
    assert "已发生：user sent a Douyin video with caption context" in response
    assert "兴趣线索：topics: coffee; light conversation" in response
    assert "兴趣信号：she replied warmly in the comment area" in response
    assert "下一步方向：Use the coffee clue as a light opener." in response
    assert "证据边界" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "telegram_video"
    assert evidence[0].caption is not None
    assert "她视频里说喜欢咖啡" in evidence[0].raw_content
    assert "评论区她回复别人说最近想轻松聊天" in evidence[0].raw_content
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "Her Douyin video suggests coffee and light conversation."
    assert profile.preferences["topics"] == ["coffee", "light conversation"]
    assert repo.get_target(target.id).current_strategy == (
        "Use the coffee clue as a light opener."
    )
    assert len(llm.target_profile_prompts) == 1
    assert "telegram_video" in llm.target_profile_prompts[0]
    assert "她视频里说喜欢咖啡" in llm.target_profile_prompts[0]
    assert llm.attachment_vision_prompts == []
    assert llm.prompts == []


def test_runtime_video_caption_profile_prompt_classifies_current_attachment_caption(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "douyin-clip.mp4"
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={},
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption=(
            "Her public video mentions coffee and weekend markets; "
            "I want to use it as a low-pressure opener."
        ),
    )

    prompt = llm.target_profile_prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "公开资料线索：1 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "公开资料/评论区/视频：1 条" in prompt
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_attachment_caption_response_shows_public_source_boundary(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "profile-notes.txt"
    local_path.write_text("notes", encoding="utf-8")
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Her public notes mention coffee and weekend markets.",
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "current_strategy": "Use the coffee clue lightly.",
        },
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_document",
        attachment_path=str(local_path),
        caption=(
            "This document has copied public profile notes about coffee "
            "and weekend markets."
        ),
    )

    assert "附件已保存到当前对象时间线" in response
    assert "本次附件附注提炼到的对象线索" in response
    assert "兴趣线索：topics: coffee; weekend markets" in response
    assert "证据边界" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in response
    assert len(llm.target_profile_prompts) == 1
    assert llm.prompts == []


def test_runtime_video_caption_followup_updates_target_profile(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "douyin-clip.mp4"
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Her video and comments point to coffee and easy chat.",
            "relationship_context": {
                "how_met": "saw her Douyin video",
                "what_happened_so_far": "user added follow-up notes about the video",
            },
            "preferences": {"topics": ["coffee", "easy chat"]},
            "interest_signals": ["she replied in comments that she wants easy chat"],
            "current_strategy": "Open from coffee without pushing.",
        },
    )

    first_response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption=None,
    )

    assert "补一句视频里她说了什么" in first_response
    assert "低压力补充模板" in first_response
    assert "视频里她说/展示了：" in first_response
    assert "评论区重点：" in first_response
    assert "我想判断的是：" in first_response
    assert "视频边界：我不会自动猜视频内容。" in first_response
    assert "视频/评论线索只能用来找话题和避雷，不能当成她对你的投入。" in first_response
    assert (
        repo.get_latest_open_pending_action(
            action_type="video_caption_followup",
            target_id=target.id,
        )
        is not None
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="刚才那个视频里她说喜欢咖啡，评论区她回复别人说最近想轻松聊天。",
    )

    assert "视频补充说明已保存" in response
    assert "本次视频补充说明提炼到的对象线索" in response
    assert "已发生：user added follow-up notes about the video" in response
    assert "兴趣线索：topics: coffee; easy chat" in response
    assert "下一步方向：Open from coffee without pushing." in response
    assert "证据边界" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 2
    assert evidence[0].source_type == "telegram_video"
    assert evidence[1].source_type == "video_caption_followup"
    assert "刚才那个视频里她说喜欢咖啡" in evidence[1].raw_content
    assert "评论区她回复别人说最近想轻松聊天" in evidence[1].raw_content
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "Her video and comments point to coffee and easy chat."
    assert profile.preferences["topics"] == ["coffee", "easy chat"]
    assert repo.get_target(target.id).current_strategy == (
        "Open from coffee without pushing."
    )
    assert (
        repo.get_latest_open_pending_action(
            action_type="video_caption_followup",
            target_id=target.id,
        )
        is None
    )
    assert len(llm.target_profile_prompts) == 1
    assert "video_caption_followup" in llm.target_profile_prompts[0]
    assert "刚才那个视频里她说喜欢咖啡" in llm.target_profile_prompts[0]
    assert llm.attachment_vision_prompts == []
    assert llm.prompts == []


def test_runtime_video_caption_followup_profile_prompt_classifies_current_followup(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "douyin-clip.mp4"
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={},
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_video",
        attachment_path=str(local_path),
        caption=None,
    )
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "In that video, she says she likes coffee; "
            "the comment area mentions weekend markets."
        ),
    )

    prompt = llm.target_profile_prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "公开资料线索：2 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "公开资料/评论区/视频：2 条" in prompt
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_attachment_vision_updates_evidence_and_target_profile(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={
            "summary": "She has visible playful chat energy.",
            "interest_signals": ["visible playful reply"],
            "current_strategy": "Use the screenshot tone as context.",
        },
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "图片已保存" in response
    assert "截图识别" in response
    assert "本次识别到的图片线索" in response
    assert "类型：chat_screenshot" in response
    assert "可见文字：She: haha, you are kind of funny." in response
    assert "事实线索：She replied with humor." in response
    assert "观察：The visible tone is light and playful." in response
    assert "不确定点：The screenshot does not show full context." in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert "She: haha, you are kind of funny." in evidence[0].raw_content
    evidence_row = conn.execute(
        """
        SELECT extracted_facts_json, agent_observations_json
        FROM evidence_items
        WHERE id = ?
        """,
        (evidence[0].id,),
    ).fetchone()
    extracted = json.loads(evidence_row["extracted_facts_json"])
    observations = json.loads(evidence_row["agent_observations_json"])
    assert extracted["source_kind"] == "chat_screenshot"
    assert extracted["visible_text"] == ["She: haha, you are kind of funny."]
    assert observations == ["The visible tone is light and playful."]
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "She has visible playful chat energy."
    assert repo.get_target(target.id).current_strategy == (
        "Use the screenshot tone as context."
    )
    assert len(llm.attachment_vision_prompts) == 1
    assert "target-a" in llm.attachment_vision_prompts[0]
    assert "Chat screenshot." in llm.attachment_vision_prompts[0]
    assert len(llm.target_profile_prompts) == 1
    assert "She replied with humor." in llm.target_profile_prompts[0]
    assert len(llm.prompts) == 1
    assert "She: haha, you are kind of funny." in llm.prompts[0]


def test_runtime_attachment_vision_response_names_active_target_when_multiple_exist(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_a.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, _ = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={},
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "对象：target-a" in response
    assert "target-b" not in response
    assert len(repo.list_evidence_for_target(target_a.id)) == 1
    assert repo.list_evidence_for_target(target_b.id) == []


def test_runtime_attachment_vision_generates_advice_from_screenshot(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={},
        facts=[
            {
                "text": "The screenshot shows a playful reply.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "A light reply fits the visible tone.",
                "confidence": 0.62,
                "evidence_refs": ["current_input"],
            }
        ],
        strategy="Use the visible playful tone without over-reading it.",
        drafts={
            "safe": "Haha, fair enough.",
            "natural": "Haha, I will take that as a tiny compliment.",
            "progressive": "Then I have to keep earning that review.",
        },
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "图片已保存" in response
    assert "Haha, I will take that as a tiny compliment." in response
    assert (
        "本轮依据：Attachment vision summary (chat_screenshot): "
        "A chat screenshot where she replies warmly with humor."
        in response
    )
    assert "记忆写入：对象 target-a｜证据 1、建议 1、洞察 1、待反馈 1" in response
    assert "target-b" not in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    advice_rows = conn.execute(
        """
        SELECT target_id, trigger_evidence_id, strategy, draft_natural
        FROM advice_records
        """
    ).fetchall()
    assert len(advice_rows) == 1
    assert advice_rows[0]["target_id"] == target.id
    assert advice_rows[0]["trigger_evidence_id"] == evidence[0].id
    assert advice_rows[0]["strategy"] == (
        "Use the visible playful tone without over-reading it."
    )
    assert advice_rows[0]["draft_natural"] == (
        "Haha, I will take that as a tiny compliment."
    )
    insight_row = conn.execute(
        "SELECT claim, evidence_ids_json FROM insights"
    ).fetchone()
    assert insight_row["claim"] == "A light reply fits the visible tone."
    assert json.loads(insight_row["evidence_ids_json"]) == [evidence[0].id]
    assert len(llm.prompts) == 1
    assert '<current_evidence ref="current_input">' in llm.prompts[0]
    assert "She replied with humor." in llm.prompts[0]


def test_runtime_attachment_advice_prompt_includes_active_calibration_memory_layer_only(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Self-control layer:\n"
            "recent_feedback_risk: 推进太快\n"
            "calibration_note: 截图回复建议要短，不追问不解释。\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 截图建议已去掉机器人感，改成用户平时会发的短句。\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 截图建议不使用未披露的身份、收入或消费能力。\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 截图建议把稳和细心落到低压动作，不自夸。"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Self-control layer:\n"
            "calibration_note: Other target screenshot self-control memory must not leak.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: Other target screenshot voice memory must not leak.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: Other target screenshot reality memory must not leak.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: Other target screenshot strength memory must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={},
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    prompt = llm.prompts[0]
    assert "Calibration Memory Layer" in prompt
    assert "<calibration_memory>" in prompt
    assert "self_control_calibration_memory: present" in prompt
    assert "voice_style_calibration_memory: present" in prompt
    assert "reality_calibration_memory: present" in prompt
    assert "strength_calibration_memory: present" in prompt
    assert "calibration_memory_boundary: same-target calibration only" in prompt
    assert "截图回复建议要短，不追问不解释。" in prompt
    assert "截图建议已去掉机器人感，改成用户平时会发的短句。" in prompt
    assert "截图建议不使用未披露的身份、收入或消费能力。" in prompt
    assert "截图建议把稳和细心落到低压动作，不自夸。" in prompt
    assert "Other target screenshot self-control memory must not leak." not in prompt
    assert "Other target screenshot voice memory must not leak." not in prompt
    assert "Other target screenshot reality memory must not leak." not in prompt
    assert "Other target screenshot strength memory must not leak." not in prompt


def test_runtime_attachment_advice_prompt_includes_post_review_state(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked whether next week works.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether next week works.",
        evidence_ids=[review.id],
    )
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={},
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "最近复盘：Coffee stayed warm; she asked whether next week works." in prompt
    assert "约后延续：还没有看到复盘后的新直接互动证据。" in prompt


def test_runtime_attachment_advice_prompt_classifies_current_social_profile(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "profile.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "A profile screenshot with coffee and travel clues.",
            "visible_text": ["Coffee, travel, weekend markets"],
            "extracted_facts": ["Her profile mentions coffee and travel."],
            "observations": ["These are public profile clues, not direct replies."],
            "uncertainties": ["No direct interaction with the user is visible."],
        },
        target_profile_overrides={},
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Douyin profile screenshot.",
    )

    prompt = llm.prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "公开资料线索：1 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "公开资料/评论区/视频：1 条" in prompt
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_attachment_after_pending_advice_records_feedback(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        feedback_overrides={
            "target_strategy_adjustment": "Answer with one short dry line.",
            "voice_notes": ["The user's best voice here is short and dry."],
            "user_voice_sample": "哈哈行，那我收着点。",
        },
        target_profile_overrides={},
        facts=[
            {
                "text": "The screenshot shows a playful reply.",
                "evidence_ref": "current_input",
            }
        ],
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="She replied after I sent the natural draft.",
    )

    assert "图片已保存" in response
    assert "反馈已保存" in response
    assert "原建议依据：She replied haha." in response
    assert (
        "本次反馈依据：Attachment vision summary (chat_screenshot): "
        "A chat screenshot where she replies warmly with humor."
        in response
    )
    assert "推荐发法" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 2
    assert evidence[-1].source_type == "telegram_photo"
    advice_row = conn.execute(
        """
        SELECT outcome_summary, outcome_evidence_id
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert advice_row["outcome_summary"] == (
        "She replied with a laugh and kept the thread open."
    )
    assert advice_row["outcome_evidence_id"] == evidence[-1].id
    assert _table_count(conn, "advice_records") == 2
    assert len(llm.attachment_vision_prompts) == 1
    assert len(llm.feedback_prompts) == 1
    assert "She replied with humor." in llm.feedback_prompts[0]
    assert len(llm.prompts) == 1
    assert "Answer with one short dry line." in llm.prompts[0]
    assert "The user's best voice here is short and dry." in llm.prompts[0]
    assert "哈哈行，那我收着点。" in llm.prompts[0]


def test_runtime_attachment_profile_prompt_classifies_current_social_profile(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "profile.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "A profile screenshot with coffee and travel clues.",
            "visible_text": ["Coffee, travel, weekend markets"],
            "extracted_facts": ["Her profile mentions coffee and travel."],
            "observations": ["These are public profile clues, not direct replies."],
            "uncertainties": ["No direct interaction with the user is visible."],
        },
        target_profile_overrides={},
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Douyin profile screenshot.",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "公开资料线索：1 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "公开资料/评论区/视频：1 条" in prompt
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_social_profile_attachment_after_pending_advice_does_not_record_feedback(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    local_path = tmp_path / "profile.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "A social profile screenshot with hiking and coffee clues.",
            "visible_text": ["coffee", "weekend hiking"],
            "observations": ["The image is a profile page, not a chat reply."],
        },
        target_profile_overrides={},
        facts=[
            {
                "text": "The profile screenshot shows coffee and hiking clues.",
                "evidence_ref": "current_input",
            }
        ],
        strategy="Use the profile clues as context, not as feedback.",
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Her Douyin profile.",
    )

    assert "图片已保存" in response
    assert "本次识别到的图片线索" in response
    assert "类型：social_profile" in response
    assert "可见文字：coffee; weekend hiking" in response
    assert "观察：The image is a profile page, not a chat reply." in response
    assert "没有回填上一条建议结果" in response
    assert "反馈已保存" not in response
    advice_row = conn.execute(
        """
        SELECT outcome_summary, outcome_evidence_id
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert dict(advice_row) == {
        "outcome_summary": None,
        "outcome_evidence_id": None,
    }
    assert _table_count(conn, "advice_records") == 2
    assert len(llm.feedback_prompts) == 0
    assert len(llm.prompts) == 1
    assert "即时反馈学习" not in llm.prompts[0]


def test_runtime_undo_reverts_combined_screenshot_feedback_and_advice(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, _llm = _runtime(
        conn,
        attachment_vision_overrides={},
        feedback_overrides={
            "target_strategy_adjustment": "Answer with one short dry line.",
            "voice_notes": ["The user's best voice here is short and dry."],
            "user_voice_sample": "哈哈行，那我收着点。",
        },
        target_profile_overrides={
            "summary": "The screenshot reply was warm, but keep investment measured.",
            "current_strategy": "Keep the next move short and low pressure.",
        },
        facts=[
            {
                "text": "The screenshot shows a playful reply.",
                "evidence_ref": "current_input",
            }
        ],
    )

    runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="She replied after I sent the natural draft.",
    )
    assert _table_count(conn, "advice_records") == 2
    assert repo.get_user_profile() is not None
    assert repo.list_recent_interaction_events_for_target(target.id)

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "advice_records") == 1
    advice_row = conn.execute(
        """
        SELECT user_selected_variant, user_sent, outcome_summary, outcome_evidence_id
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert dict(advice_row) == {
        "user_selected_variant": None,
        "user_sent": None,
        "outcome_summary": None,
        "outcome_evidence_id": None,
    }
    assert [
        item.source_type for item in repo.list_evidence_for_target(target.id)
    ] == ["chat_text"]
    assert repo.get_user_profile() is None
    reverted_profile = repo.get_target_profile(target.id)
    assert reverted_profile.summary == ""
    assert reverted_profile.interest_signals == []
    assert repo.get_target(target.id).current_strategy is None
    assert repo.list_recent_interaction_events_for_target(target.id) == []
    assert repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    ) is None


def test_runtime_attachment_advice_response_shows_grounding_points(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and keep replies concise.",
        structured_profile=user_profile_payload(
            strengths=["steady"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            boundaries_and_taboo=["avoid pressure from one playful screenshot"]
        ),
    )
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={
            "boundaries_and_taboo": ["avoid pressure from one playful screenshot"]
        },
        drafts={
            "safe": "Haha, fair enough.",
            "natural": "Haha, I will take that as a tiny compliment.",
            "progressive": "Then I have to keep earning that review.",
        },
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "图片已保存" in response
    assert "本轮立足点" in response
    assert "可用优势：steady" in response
    assert "你的边界：no fake wealth or status" in response
    assert "要避开的边界/雷区：avoid pressure from one playful screenshot" in response
    assert "Haha, I will take that as a tiny compliment." in response
    assert len(llm.prompts) == 1


def test_runtime_social_profile_attachment_advice_shows_evidence_maturity_gap(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "profile.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "A profile screenshot with coffee and travel clues.",
            "visible_text": ["Coffee, travel, weekend markets"],
            "extracted_facts": ["Her profile mentions coffee and travel."],
            "observations": ["These are public profile clues, not direct replies."],
            "uncertainties": ["No direct interaction with the user is visible."],
        },
        target_profile_overrides={},
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Douyin profile screenshot.",
    )

    assert "图片已保存" in response
    assert "本轮立足点" in response
    assert "本轮证据层：公开" in response
    assert "证据缺口：女方直接互动 0 条" in response
    assert "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入。" in response
    assert "推荐发法" in response
    assert len(llm.prompts) == 1


def test_runtime_social_profile_attachment_calibrates_escalation_draft(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "profile.jpg"
    local_path.write_bytes(b"fake image bytes")
    overread_draft = "看你也喜欢咖啡和旅行，感觉我们会很有缘，要不要这周见一面？"
    runtime, _llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "A profile screenshot with coffee and travel clues.",
            "visible_text": ["Coffee, travel, weekend markets"],
            "extracted_facts": ["Her profile mentions coffee and travel."],
            "observations": ["These are public profile clues, not direct replies."],
            "uncertainties": ["No direct interaction with the user is visible."],
        },
        target_profile_overrides={},
        risk_for_user=[],
        drafts={
            "safe": overread_draft,
            "natural": overread_draft,
            "progressive": overread_draft,
        },
        observe_after_send=[],
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Douyin profile screenshot.",
    )

    advice_row = conn.execute(
        "SELECT draft_safe, draft_natural, draft_progressive FROM advice_records"
    ).fetchone()
    grounded_draft = "看到你也喜欢咖啡，最近有喝到不错的吗？"
    assert "公开资料校准：公开主页/评论区线索只能做低压开场，不假定她对你有好感。" in response
    assert f"推荐发法\n{grounded_draft}" in response
    assert overread_draft not in response
    assert advice_row["draft_safe"] == grounded_draft
    assert advice_row["draft_natural"] == grounded_draft
    assert advice_row["draft_progressive"] == grounded_draft


def test_runtime_social_profile_attachment_preserves_public_profile_date_prepare_pending(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )
    local_path = tmp_path / "profile-more.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "social_profile",
            "summary": "Another profile screenshot with bookstore and hiking clues.",
            "visible_text": ["Bookstore, hiking, coffee"],
            "extracted_facts": ["Her profile also mentions bookstores and hiking."],
            "observations": ["These remain public profile clues, not direct replies."],
            "uncertainties": ["No direct interaction with the user is visible."],
        },
        target_profile_overrides={},
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="More Douyin profile screenshots.",
    )

    assert "图片已保存" in response
    assert "这还不能当成约会准备" in response
    assert "公开主页/评论区线索只能先用于低压开场" in response
    assert "先补她对你本人的直接回应" in response
    assert "女方直接互动 0 条" in response
    assert "推荐发法" not in response
    assert llm.prompts == []
    assert len(llm.target_profile_prompts) == 1
    assert "attachment_ingest" in llm.target_profile_prompts[0]
    assert _table_count(conn, "pending_actions") == 1
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "interaction_events") == 0
    evidence_items = repo.list_evidence_for_target(target.id)
    assert len(evidence_items) == 2
    assert evidence_items[-1].attachment_path == str(local_path)
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"].startswith("我还没和她私聊")


def test_runtime_chat_screenshot_attachment_resolves_public_profile_date_prepare_pending(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )
    local_path = tmp_path / "reply.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "chat_screenshot",
            "summary": "A chat screenshot where she agreed to Saturday coffee.",
            "visible_text": [
                "User: 周六喝咖啡方便吗？",
                "She: 可以呀，周六下午可以，你想去哪家店？",
            ],
            "extracted_facts": [
                "She replied to the user and agreed to Saturday afternoon coffee.",
                "She asked which cafe the user wanted to choose.",
            ],
            "observations": [
                "This is direct interaction with the user, not public profile evidence."
            ],
            "uncertainties": ["Exact time and cafe are not confirmed yet."],
        },
        target_profile_overrides={},
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="她回复我了，这是聊天截图。",
    )

    assert "图片已保存" in response
    assert "直接互动已补上" in response
    assert "可以继续补时间、地点、你这次目标" in response
    assert "这还不能当成约会准备" not in response
    assert "推荐发法" not in response
    assert llm.prompts == []
    assert len(llm.target_profile_prompts) == 1
    assert "attachment_ingest" in llm.target_profile_prompts[0]
    assert _table_count(conn, "pending_actions") == 1
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"].startswith("我还没和她私聊")
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "interaction_events") == 0
    evidence_items = repo.list_evidence_for_target(target.id)
    assert len(evidence_items) == 2
    assert evidence_items[-1].attachment_path == str(local_path)
    assert "Saturday afternoon coffee" in (evidence_items[-1].raw_content or "")


def test_runtime_chat_screenshot_without_user_direct_reply_preserves_public_profile_date_prepare_pending(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )
    local_path = tmp_path / "group-chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={
            "source_kind": "chat_screenshot",
            "summary": (
                "A group chat screenshot where she talks with other people, "
                "not a direct interaction with the user."
            ),
            "visible_text": [
                "She: 你们周末有人去喝咖啡吗？",
                "Other: 我可能有空。",
            ],
            "extracted_facts": [
                "She mentioned coffee in a group chat.",
                "The screenshot does not show her replying to the user.",
            ],
            "observations": [
                "This is not direct interaction with the user.",
                "No direct replies from her to the user are visible.",
            ],
            "uncertainties": [
                "Whether she is willing to meet the user individually is unknown."
            ],
        },
        target_profile_overrides={},
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="这是群聊截图，她提到了咖啡。",
    )

    assert "图片已保存" in response
    assert "直接互动已补上" not in response
    assert "这还不能当成约会准备" in response
    assert "先补她对你本人的直接回应" in response
    assert "推荐发法" not in response
    assert llm.prompts == []
    assert len(llm.target_profile_prompts) == 1
    assert _table_count(conn, "pending_actions") == 1
    action = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["original_text"].startswith("我还没和她私聊")
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "interaction_events") == 0
    evidence_items = repo.list_evidence_for_target(target.id)
    assert len(evidence_items) == 2
    assert evidence_items[-1].attachment_path == str(local_path)


def test_runtime_attachment_advice_response_shows_user_side_evidence_boundary(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她约后还没回，我怎么回",
    )
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(
        conn,
        attachment_vision_overrides={},
        target_profile_overrides={},
    )

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "本轮立足点" in response
    assert "证据类型分层" in response
    assert "用户求助/主观判断：1 条" in response
    assert "女方直接互动：1 条" in response
    assert "不要把你的焦虑、猜测或求助当成她的投入" in response
    assert len(llm.prompts) == 1


def test_runtime_advice_guard_stops_after_explicit_rejection_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说不要再约我了，我们就当普通朋友吧。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        drafts={
            "safe": "明白，我会尊重你的边界。",
            "natural": "明白，那我尊重你的想法，之后不再打扰。",
            "progressive": "我尊重你，也会把边界放在前面。",
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我还能怎么挽回？",
    )

    assert "本轮立足点" in response
    assert "投入信号层" in response
    assert "明确拒绝/边界：1 条" in response
    assert "尊重边界，不继续推进、不反复解释、不用压力换回应" in response
    assert "不建议再挽回、追问或继续推进" in response
    assert "明白，那我尊重你的想法，之后不再打扰。" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0


def test_runtime_advice_guard_stops_when_current_input_contains_rejection(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她刚说我们只是朋友，不想发展，我还能怎么挽回？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "边界提醒" in response
    assert "明确拒绝/边界：1 条" in response
    assert "不建议再挽回、追问或继续推进" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_when_current_input_contains_work_only_boundary(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        drafts={
            "safe": "那先把节奏放轻。",
            "natural": "明白，那我尊重你的边界。",
            "progressive": "我之后只聊工作。",
        },
    )
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她刚说以后只聊工作，不聊私人。我还能怎么挽回？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "边界提醒" in response
    assert "对方已经给出明确拒绝或关系边界" in response
    assert "不建议再挽回、追问或继续推进" in response
    assert "明白，那我尊重你的边界。" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_allows_after_boundary_when_target_reopens_personal_thread(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        drafts={
            "safe": "可以，周末找个你方便的时间。",
            "natural": "可以啊，周末哪天你比较轻松？",
            "progressive": "那我们周末见。",
        },
    )
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她又主动约我喝咖啡了，我怎么自然继续？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "边界提醒" not in response
    assert "可以啊，周末哪天你比较轻松？" in response
    assert after_counts["evidence_items"] == before_counts["evidence_items"] + 1
    assert after_counts["advice_records"] == before_counts["advice_records"] + 1
    assert after_counts["insights"] == before_counts["insights"] + 1
    assert after_counts["memory_transactions"] == before_counts["memory_transactions"] + 1
    assert len(llm.prompts) == 1


def test_runtime_attachment_vision_failure_keeps_attachment_evidence(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    runtime, llm = _runtime(conn)

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "图片已保存" in response
    assert "没有成功提取截图内容" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].raw_content is None
    assert evidence[0].attachment_path == str(local_path)
    assert len(llm.attachment_vision_prompts) == 1
    assert llm.target_profile_prompts == []


def test_runtime_attachment_advice_failure_keeps_vision_evidence(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    local_path = tmp_path / "chat.jpg"
    local_path.write_bytes(b"fake image bytes")
    output = AgentOutput.model_validate(output_payload())
    llm = RaisingAdviceAfterVisionLlmClient(
        output,
        attachment_vision_output=AttachmentVisionOutput.model_validate(
            attachment_vision_payload()
        ),
        target_profile_output=TargetProfileOutput.model_validate(
            target_profile_payload()
        ),
    )
    runtime = AgentRuntime(conn, llm)

    response = runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(local_path),
        caption="Chat screenshot.",
    )

    assert "图片已保存" in response
    assert "建议生成这一轮跳过了" in response
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert "She: haha, you are kind of funny." in evidence[0].raw_content
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert len(llm.prompts) == 1


def test_runtime_undo_reverts_latest_feedback_learning(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    runtime, _llm = _runtime(conn, feedback_overrides={})
    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed. That line felt like me.",
    )
    assert repo.get_target_profile(target.id).interest_signals == [
        "Feedback outcome increased interest: She replied with a laugh and kept the thread open."
    ]
    assert [
        event.event_type
        for event in repo.list_recent_interaction_events_for_target(target.id)
    ] == ["user_feedback"]

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    advice_row = conn.execute(
        """
        SELECT user_selected_variant, user_sent, outcome_summary, outcome_evidence_id
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert dict(advice_row) == {
        "user_selected_variant": None,
        "user_sent": None,
        "outcome_summary": None,
        "outcome_evidence_id": None,
    }
    assert repo.get_user_profile() is None
    reverted_profile = repo.get_target_profile(target.id)
    assert reverted_profile.interest_signals == []
    assert reverted_profile.hesitation_signals == []
    assert repo.get_target(target.id).current_strategy is None
    assert [
        item.source_type for item in repo.list_evidence_for_target(target.id)
    ] == ["chat_text"]
    assert repo.list_recent_interaction_events_for_target(target.id) == []


def test_runtime_undo_feedback_response_uses_human_readable_memory_type(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    runtime, _llm = _runtime(conn, feedback_overrides={})
    runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed.",
    )

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入（建议反馈学习）。" in response
    assert "feedback" not in response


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
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/new target-a")

    assert "已创建并切换到对象：target-a" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    assert "真实优势、边界和想要的关系" in response
    assert "别人夸过你" in response
    assert "稳定做成过什么" in response
    assert "我会用你的真实优势和限制来出建议，不替你编人设。" in response
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    assert target.source == "telegram"
    active = repo.get_active_target(123)
    assert active == target
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_new_guides_me_followup_when_user_profile_is_thin(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and not sure what my strengths are.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded baseline yet.",
            basic_facts={},
            dating_goals=[],
            communication_style=[],
            strengths=[],
            constraints=[],
            boundaries=[],
        ),
    )
    runtime, llm = _runtime(conn)
    before_user_profile_count = _table_count(conn, "user_profile")

    response = runtime.handle_text(telegram_user_id=123, text="/new target-a")

    assert "已创建并切换到对象：target-a" in response
    assert "用户画像：偏薄；/me 还可以补：" in response
    assert "下一步可以继续补你自己：/me" in response
    assert "真实优势、边界和想要的关系" in response
    assert "别人夸过你" in response
    assert "稳定做成过什么" in response
    assert "我会用你的真实优势和限制来出建议，不替你编人设。" in response
    assert _table_count(conn, "user_profile") == before_user_profile_count
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_new_opens_target_profile_clarification(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/new target-a")

    target = repo.find_target_by_alias("target-a")
    assert target is not None
    assert "先补一点她的背景" in response
    assert "你们怎么认识" in response
    assert "线上还是线下" in response
    assert "发生了什么" in response
    assert "兴趣线索" in response
    assert "边界" in response
    assert "下一步" in response
    assert "不用像填表" in response
    assert "也可以直接发截图、主页、评论区回复或聊天记录" in response
    assert "信息少时我会先保守" in response
    assert "不会把公开主页线索当成她对你的好感" in response
    action = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["target_id"] == target.id
    assert action.payload["alias"] == "target-a"


def test_runtime_natural_target_creation_request_asks_alias_and_preserves_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)
    text = "这是新认识的女生，帮我建档。她是我同事，今天一起吃了午饭。"

    response = runtime.handle_text(telegram_user_id=123, text=text)

    assert "给她一个代号" in response
    assert "刚才这段" in response
    assert "/cancel" in response
    assert "不想建档" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    assert repo.list_targets() == []
    action = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert action is not None
    assert action.payload["original_text"] == text
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert llm.user_profile_prompts == []
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_natural_douyin_discovery_opens_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)
    text = "我在抖音看到一个女生，她好漂亮，主页里有咖啡和周末集市，我想认识一下。"

    response = runtime.handle_text(telegram_user_id=123, text=text)

    assert "给她一个代号" in response
    assert "抖音咖啡女生" in response
    assert "刚才这段" in response
    assert "公开资料边界" in response
    assert "漂亮、主页、视频和评论区线索只能先用于找话题和避雷" in response
    assert "不能当成她对你的好感或投入证据" in response
    assert repo.list_targets() == []
    action = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert action is not None
    assert action.payload["original_text"] == text
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert llm.user_profile_prompts == []
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_offline_target_background_without_active_target_opens_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)
    text = "她是我同事，今天一起吃了午饭，她提到喜欢咖啡，我想慢慢了解。"

    response = runtime.handle_text(telegram_user_id=123, text=text)

    assert "给她一个代号" in response
    assert "刚才这段" in response
    assert repo.list_targets() == []
    action = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert action is not None
    assert action.payload["original_text"] == text
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert llm.user_profile_prompts == []
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_target_creation_alias_followup_creates_target_and_saves_original_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = (
        "这是新认识的女生，帮我建档。她是我同事，今天一起吃了午饭，"
        "她提到喜欢咖啡。我想先低压力地继续聊天。"
    )
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are coworkers who had lunch and mentioned coffee.",
            "identity": {"source": "offline coworker"},
            "relationship_context": {
                "how_met": "coworkers",
                "channel": "offline",
                "conversation_status": "had lunch together",
                "sensitive_context": "coworker context",
            },
            "interest_signals": ["she mentioned coffee during lunch"],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee"]},
            "boundaries_and_taboo": ["respect workplace boundaries"],
            "match_assessment": {"desired_next_step": "keep chatting low pressure"},
            "risk_summary": "Workplace context means the next step should stay respectful.",
            "open_questions": [],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Continue with a low-pressure coffee-related thread.",
        },
    )

    response = second_runtime.handle_text(telegram_user_id=123, text="target-a")

    assert "已创建并切换到对象：target-a" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "下一步可以先补你自己：/me" in response
    assert "真实优势、边界和想要的关系" in response
    assert "我会用你的真实优势和限制来出建议，不替你编人设。" in response
    assert "对象背景已保存" in response
    assert "基础档案够用了" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    assert repo.get_active_target(123) == target
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "They are coworkers who had lunch and mentioned coffee."
    assert profile.relationship_context["how_met"] == "coworkers"
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "target_profile_clarification"
    assert evidence[0].raw_content == original_text
    assert len(second_llm.target_profile_prompts) == 1
    assert original_text in second_llm.target_profile_prompts[0]
    assert second_llm.prompts == []
    assert second_llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_pending_target_creation_collects_supplemental_text_before_alias(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    supplemental_text = (
        "补充一下：她评论区回复别人说最近喜欢轻松聊天，"
        "主页简介还写了周末会去咖啡市集。"
    )
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)

    supplement_response = first_runtime.handle_text(
        telegram_user_id=123,
        text=supplemental_text,
    )

    assert "已收 1 段待建档文字背景" in supplement_response
    assert "给她一个代号" in supplement_response
    assert "/cancel" in supplement_response
    assert "不想建档" in supplement_response
    assert repo.list_targets() == []
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert pending.payload["pending_texts"] == [supplemental_text]
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile and comment clues.",
            "relationship_context": {
                "how_met": "saw her Douyin profile and comments",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets", "easy chat"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert "已把你刚才这段作为这个对象的初始背景处理" in response
    target = repo.find_target_by_alias("抖音咖啡女生")
    assert target is not None
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].source_type == "target_profile_clarification"
    assert original_text in evidence[0].raw_content
    assert supplemental_text in evidence[0].raw_content
    assert original_text in second_llm.target_profile_prompts[0]
    assert supplemental_text in second_llm.target_profile_prompts[0]
    assert first_llm.prompts == []
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_pending_target_creation_collects_offline_supplement_before_alias(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "这是新认识的女生，帮我建档。我想先把现实情况讲一下。"
    supplemental_text = "她是我同事，见过三次，微信还没加，我想慢一点。"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)

    supplement_response = first_runtime.handle_text(
        telegram_user_id=123,
        text=supplemental_text,
    )

    assert "已收 1 段待建档文字背景" in supplement_response
    assert "给她一个代号" in supplement_response
    assert repo.find_target_by_alias(supplemental_text) is None
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert pending.payload["pending_texts"] == [supplemental_text]


def test_runtime_pending_target_creation_appends_second_discovery_request(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    supplemental_text = "我在小红书看到她也发过咖啡探店，评论区回复别人说周末会去市集。"
    attachment_path = tmp_path / "douyin-profile.png"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    first_runtime.handle_attachment(
        telegram_user_id=123,
        message_type="telegram_photo",
        attachment_path=str(attachment_path),
        caption="profile screenshot",
    )

    supplement_response = first_runtime.handle_text(
        telegram_user_id=123,
        text=supplemental_text,
    )

    assert "已收 1 段待建档文字背景" in supplement_response
    assert repo.list_targets() == []
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text
    assert pending.payload["pending_texts"] == [supplemental_text]
    assert pending.payload["pending_attachment"]["attachment_path"] == str(
        attachment_path
    )


def test_runtime_cancel_closes_pending_target_creation_without_creating_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    runtime.handle_text(telegram_user_id=123, text=original_text)
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/cancel")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "已取消这个新对象建档草稿" in response
    assert "没有创建对象，也没有写入对象档案" in response
    assert "抖音看到" not in response
    assert repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    ) is None
    assert repo.list_targets() == []
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_natural_cancel_closes_pending_target_creation_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "alias": target.alias},
    )
    runtime, llm = _runtime(conn)
    runtime.handle_text(
        telegram_user_id=123,
        text="我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
    )

    response = runtime.handle_text(telegram_user_id=123, text="算了不建了")

    assert "已取消这个新对象建档草稿" in response
    assert repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    ) is None
    assert repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    ) is not None
    assert repo.find_target_by_alias("target-a") is not None
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_cancel_without_pending_target_creation_is_read_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/cancel")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "当前没有正在等待代号的新对象草稿" in response
    assert before_counts == after_counts
    assert repo.get_active_target(123) == target
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_cancel_word_in_date_event_without_pending_target_creation_is_not_cancel(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她取消了明天约会，说最近工作太累，但说下周再看。",
    )

    assert "当前没有正在等待代号的新对象草稿" not in response
    assert "约会准备已保存" in response
    assert repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    ) is None
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "insights") == 1
    evidence = conn.execute(
        "SELECT target_id, source_type, raw_content FROM evidence_items"
    ).fetchone()
    assert evidence["target_id"] == target.id
    assert evidence["source_type"] == "date_prepare"
    assert evidence["raw_content"] == "她取消了明天约会，说最近工作太累，但说下周再看。"
    assert len(llm.prompts) == 1
    assert len(llm.target_profile_prompts) == 1
    assert "她取消了明天约会，说最近工作太累，但说下周再看。" in llm.prompts[0]
    assert (
        "她取消了明天约会，说最近工作太累，但说下周再看。"
        in llm.target_profile_prompts[0]
    )


def test_runtime_undo_restores_cancelled_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, _llm = _runtime(conn)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    runtime.handle_text(telegram_user_id=123, text=original_text)

    cancel_response = runtime.handle_text(telegram_user_id=123, text="/cancel")
    undo_response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已取消这个新对象建档草稿" in cancel_response
    assert "已撤销最近一次记忆写入" in undo_response
    pending = repo.get_latest_open_pending_action(
        action_type="target_creation_clarification"
    )
    assert pending is not None
    assert pending.payload["original_text"] == original_text


def test_runtime_target_creation_alias_followup_accepts_natural_call_her_alias(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_runtime, first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile.",
            "relationship_context": {
                "how_met": "saw her Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="就叫她抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert repo.find_target_by_alias("抖音咖啡女生") is not None
    assert repo.find_target_by_alias("她抖音咖啡女生") is None
    target = repo.get_active_target(123)
    assert target is not None
    assert target.alias == "抖音咖啡女生"
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].raw_content == original_text
    assert first_llm.prompts == []
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_accepts_alias_is_phrase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile.",
            "relationship_context": {
                "how_met": "saw her Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="代号是抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert repo.find_target_by_alias("抖音咖啡女生") is not None
    assert repo.find_target_by_alias("是抖音咖啡女生") is None
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_accepts_she_is_called_phrase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile.",
            "relationship_context": {
                "how_met": "saw her Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="她叫抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert repo.find_target_by_alias("抖音咖啡女生") is not None
    assert repo.find_target_by_alias("她叫抖音咖啡女生") is None
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_accepts_she_is_called_as_phrase(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile.",
            "relationship_context": {
                "how_met": "saw her Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="她叫做抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert repo.find_target_by_alias("抖音咖啡女生") is not None
    assert repo.find_target_by_alias("做抖音咖啡女生") is None
    assert repo.find_target_by_alias("她叫做抖音咖啡女生") is None
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_accepts_new_command_alias(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile.",
            "relationship_context": {
                "how_met": "saw her Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="/new 抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert "已收 1 段待建档文字背景" not in response
    assert repo.find_target_by_alias("抖音咖啡女生") is not None
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_prefers_explicit_alias_over_supplement_marker(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡和周末集市，我想认识一下。"
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile.",
            "relationship_context": {
                "how_met": "saw her Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "interest_signals": [],
            "hesitation_signals": ["no direct chat yet"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use one public clue as a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="就叫她抖音评论区咖啡主页周末市集女生",
    )

    assert "已创建并切换到对象：抖音评论区咖啡主页周末市集女生" in response
    assert "已收 1 段待建档文字背景" not in response
    assert repo.find_target_by_alias("抖音评论区咖啡主页周末市集女生") is not None
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    assert second_llm.prompts == []
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_creation_alias_followup_shows_public_profile_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = (
        "我在抖音看到一个女生，她主页里有咖啡和周末集市，"
        "我们还没有聊过，我想认识一下。"
    )
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text=original_text)
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public Douyin profile and has not chatted yet.",
            "identity": {"source": "Douyin public profile"},
            "relationship_context": {
                "how_met": "saw her public profile on Douyin",
                "channel": "online",
                "conversation_status": "no direct chat yet",
                "sensitive_context": "none known",
            },
            "interest_signals": ["public profile mentions coffee and weekend markets"],
            "hesitation_signals": ["no direct chat yet"],
            "preferences": {"topics": ["coffee", "weekend markets"]},
            "boundaries_and_taboo": ["no known sensitive context"],
            "match_assessment": {"desired_next_step": "open lightly from coffee"},
            "risk_summary": "Public profile clues are not direct investment.",
            "open_questions": [],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use a low-pressure opener grounded in public clues.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="抖音咖啡女生",
    )

    assert "已创建并切换到对象：抖音咖啡女生" in response
    assert "已把你刚才这段作为这个对象的初始背景处理" in response
    assert "证据边界" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in response
    assert "先把主页、视频、评论区当低压开场素材" in response
    assert len(second_llm.target_profile_prompts) == 1
    assert original_text in second_llm.target_profile_prompts[0]
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_keeps_newly_met_context_on_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are newly acquainted through Douyin.",
            "identity": {"source": "Douyin"},
            "relationship_context": {
                "how_met": "newly met through Douyin",
                "channel": "online",
                "conversation_status": "no direct chat yet",
                "sensitive_context": "none known",
            },
            "interest_signals": ["public profile mentions coffee"],
            "hesitation_signals": ["no direct chat yet"],
            "preferences": {"topics": ["coffee"]},
            "boundaries_and_taboo": ["no known sensitive context"],
            "match_assessment": {"desired_next_step": "open lightly"},
            "risk_summary": "Do not assume rapport before a direct chat.",
            "open_questions": [],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use a low-pressure opener.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="我们是新认识的，我在抖音刷到她，她主页提到咖啡，我想自然开场。",
    )

    assert "对象背景已保存" in response
    targets = repo.list_targets()
    assert len(targets) == 1
    assert targets[0].id == target.id
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_creation_clarification"
        )
        is None
    )
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_updates_profile_without_advice(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They met on Douyin and have not opened a direct chat yet.",
            "identity": {"source": "Douyin"},
            "relationship_context": {
                "how_met": "saw her public profile on Douyin",
                "channel": "online",
            },
            "interest_signals": [],
            "hesitation_signals": ["no direct reply yet"],
            "risk_summary": "Avoid assuming intimacy from public profile evidence.",
            "open_questions": ["What opening would feel natural to the user?"],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use a low-pressure opener grounded in visible public interests.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "I saw her on Douyin. We have not chatted yet. Her profile mentions "
            "coffee and weekend hiking, and I want a natural opening."
        ),
    )

    assert "对象背景已保存" in response
    assert "基础档案够用了" in response
    assert "/status" in response
    assert "/brief" in response
    assert "advice" not in response.lower()
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_profile_clarification",
            target_id=target.id,
        )
        is None
    )
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "They met on Douyin and have not opened a direct chat yet."
    assert profile.relationship_context["how_met"] == "saw her public profile on Douyin"
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.DISCOVERED
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_shows_extracted_target_clues(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are coworkers who met three times.",
            "identity": {"source": "offline coworker"},
            "relationship_context": {
                "how_met": "coworkers",
                "channel": "offline",
                "what_happened_so_far": "met three times",
                "sensitive_context": "workplace context",
            },
            "interest_signals": ["asks about weekend plans"],
            "hesitation_signals": ["slow replies"],
            "preferences": {"topics": ["coffee"]},
            "boundaries_and_taboo": ["respect workplace boundaries"],
            "match_assessment": {"desired_next_step": "continue lightly"},
            "risk_summary": "Workplace context means the next step should stay respectful.",
            "open_questions": [],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Keep the next message light.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="她是我同事，见过三次，回复慢但会问我周末安排，也喜欢咖啡。",
    )

    assert "对象背景已保存" in response
    assert "本次提炼到的对象线索" in response
    assert "认识背景：coworkers" in response
    assert "已发生：met three times" in response
    assert "兴趣线索：topics: coffee" in response
    assert "兴趣信号：asks about weekend plans" in response
    assert "犹豫信号：slow replies" in response
    assert "边界/敏感背景：respect workplace boundaries" in response
    assert "下一步方向：continue lightly" in response
    assert "证据边界" in response
    assert "画像依据：当前输入和同对象时间线。" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "还缺的对象信息" not in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_profile_clarification",
            target_id=target.id,
        )
        is None
    )
    assert _table_count(conn, "advice_records") == 0
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_advice_after_target_clarification_uses_completed_profile(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    onboarding_runtime, _onboarding_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They met on Douyin and have not opened a direct chat yet.",
            "identity": {"source": "Douyin"},
            "relationship_context": {
                "how_met": "saw her public profile on Douyin",
                "conversation_status": "no direct chat yet",
                "sensitive_context": "none known",
            },
            "interest_signals": ["public profile mentions coffee and weekend hiking"],
            "hesitation_signals": ["no direct chat yet"],
            "preferences": {"topics": ["coffee", "weekend hiking"]},
            "boundaries_and_taboo": ["no known sensitive context"],
            "risk_summary": "Avoid assuming rapport before a direct chat.",
            "open_questions": [],
            "relationship_stage": RelationshipStage.DISCOVERED.value,
            "current_strategy": "Use a low-pressure opener grounded in public interests.",
        },
    )
    onboarding_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    onboarding_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "I saw her on Douyin. We have not chatted yet. Her profile mentions "
            "coffee and weekend hiking. No coworker or shared-circle issue. "
            "I want a natural opening."
        ),
    )
    advice_runtime, advice_llm = _runtime(conn)

    response = advice_runtime.handle_text(
        telegram_user_id=123,
        text="How should I open the conversation?",
    )

    assert "推荐发法" in response
    assert len(advice_llm.prompts) == 1
    prompt = advice_llm.prompts[0]
    assert "They met on Douyin and have not opened a direct chat yet." in prompt
    assert "Use a low-pressure opener grounded in public interests." in prompt
    assert "coffee and weekend hiking" in prompt
    assert "I saw her on Douyin" in prompt
    assert "How should I open the conversation?" in prompt


def test_runtime_target_profile_clarification_reasks_for_missing_baseline_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw a public profile but knows very little so far.",
            "identity": {"source": "public profile"},
            "relationship_context": {"channel": "online"},
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "risk_summary": "Evidence is still thin.",
            "open_questions": [
                "What does she like?",
                "What does the user want to do next?",
            ],
            "current_strategy": None,
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="I saw her profile online and only know she looks interesting.",
    )

    assert "对象背景已保存" in response
    assert "本次提炼到的对象线索" in response
    assert "认识背景：channel: online" in response
    assert "还需要补几件事" in response
    assert "还缺的对象信息" in response
    assert "你们怎么认识" in response
    assert "兴趣或主页线索" in response
    assert "边界、雷区或敏感背景" in response
    assert "你希望下一步" in response
    assert "下一条最该补" in response
    assert "优先一条消息补清楚" in response
    action = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["missing_fields"] == [
        "how_met",
        "what_happened_so_far",
        "known_interests",
        "boundaries_or_sensitive_context",
        "desired_next_step",
    ]
    profile = repo.get_target_profile(target.id)
    assert profile.summary == "User saw a public profile but knows very little so far."
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_accepts_acknowledged_unknowns(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw her public profile and has not chatted yet.",
            "identity": {"source": "Douyin"},
            "relationship_context": {
                "how_met": "Douyin public profile",
                "what_happened_so_far": "no direct chat yet",
            },
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "match_assessment": {"desired_next_step": "send a low-pressure opener"},
            "current_strategy": "Use public context lightly and wait for real replies.",
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我是在抖音刷到她的，还没聊过；她喜欢什么暂时不知道，"
            "目前也没发现明确雷区。下一步想低压力开场。"
        ),
    )

    assert "对象背景已保存" in response
    assert "已记录暂未知信息" in response
    assert "兴趣暂时不知道" in response
    assert "暂未发现明确边界/雷区" in response
    assert "还缺的对象信息" not in response
    assert "基础档案够用了" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_profile_clarification",
            target_id=target.id,
        )
        is None
    )
    profile = repo.get_target_profile(target.id)
    assert profile.preferences["known_interests_status"] == "兴趣暂时不知道"
    assert profile.relationship_context["boundaries"] == "暂未发现明确边界/雷区"
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_reasks_with_offline_context_hint(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are coworkers, but the concrete interaction is thin.",
            "identity": {"source": "offline coworker"},
            "relationship_context": {
                "how_met": "coworkers",
                "channel": "offline",
            },
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "risk_summary": "Workplace context needs more care.",
            "open_questions": ["How often have they met?"],
            "current_strategy": None,
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="她是我同事，我们线下认识，但我还没想好怎么推进。",
    )

    assert "对象背景已保存" in response
    assert "还需要补几件事" in response
    assert "现实认识补充" in response
    assert "见过几次" in response
    assert "同事/共同圈子边界" in response
    assert "线下互动里的主动程度" in response
    assert "职场/共同圈子里的礼貌互动不等于好感" in response
    assert "先看她是否主动延续、主动创造私下接触或给出明确安排" in response
    assert "你希望下一步" in response
    action = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["missing_fields"] == [
        "what_happened_so_far",
        "known_interests",
        "boundaries_or_sensitive_context",
        "desired_next_step",
    ]
    assert _table_count(conn, "advice_records") == 0
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_reasks_with_online_profile_hint(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw a public Douyin profile but knows little so far.",
            "identity": {"source": "public Douyin profile"},
            "relationship_context": {
                "how_met": "saw her public profile on Douyin",
                "channel": "online",
            },
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "risk_summary": "Public profile evidence is thin.",
            "open_questions": ["Has there been any direct chat?"],
            "current_strategy": None,
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="我在抖音刷到她，她主页有咖啡照片，但还没私聊过。",
    )

    assert "对象背景已保存" in response
    assert "还需要补几件事" in response
    assert "线上主页补充" in response
    assert "是否已经私聊过" in response
    assert "主页/评论区线索来自哪里" in response
    assert "评论区互动是不是她本人回复" in response
    assert "公开资料不要当成亲密信号" in response
    action = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert action.payload["missing_fields"] == [
        "what_happened_so_far",
        "known_interests",
        "boundaries_or_sensitive_context",
        "desired_next_step",
    ]
    assert _table_count(conn, "advice_records") == 0
    assert len(second_llm.target_profile_prompts) == 1
    assert second_llm.prompts == []


def test_runtime_target_profile_clarification_second_followup_merges_pending_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    thin_runtime, _thin_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "User saw a public profile but knows very little so far.",
            "identity": {"source": "public profile"},
            "relationship_context": {"channel": "online"},
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "risk_summary": "Evidence is still thin.",
            "open_questions": [
                "What does she like?",
                "What does the user want to do next?",
            ],
            "current_strategy": None,
        },
    )
    thin_runtime.handle_text(
        telegram_user_id=123,
        text="I saw her profile online and only know she looks interesting.",
    )
    pending = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert pending is not None
    merge_runtime, merge_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": (
                "User saw her public profile online; she likes coffee and hiking, "
                "and the user wants a low-pressure opener."
            ),
            "identity": {"source": "public profile"},
            "relationship_context": {
                "how_met": "saw her public profile online",
                "conversation_status": "no direct chat yet",
                "sensitive_context": "none known",
            },
            "interest_signals": ["public profile mentions coffee and hiking"],
            "hesitation_signals": ["no direct chat yet"],
            "preferences": {"topics": ["coffee", "hiking"]},
            "boundaries_and_taboo": ["no known sensitive context"],
            "risk_summary": "Open gently because there is no direct rapport yet.",
            "open_questions": [],
            "current_strategy": "Send one low-pressure opener tied to coffee or hiking.",
            "evidence_refs": ["timeline_event_1", "current_input"],
        },
    )

    response = merge_runtime.handle_text(
        telegram_user_id=123,
        text=(
            "She likes coffee and hiking. No coworker or shared-circle issue. "
            "I want to open with something natural and low pressure."
        ),
    )

    assert "对象背景已保存" in response
    assert "你可以继续发截图" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_profile_clarification",
            target_id=target.id,
        )
        is None
    )
    profile = repo.get_target_profile(target.id)
    assert profile.relationship_context["how_met"] == "saw her public profile online"
    assert profile.preferences["topics"] == ["coffee", "hiking"]
    assert _table_count(conn, "evidence_items") == 2
    assert _table_count(conn, "advice_records") == 0
    prompt = merge_llm.target_profile_prompts[0]
    assert "Pending target profile clarification" in prompt
    assert "known_interests" in prompt
    assert "desired_next_step" in prompt
    assert "User saw a public profile but knows very little so far." in prompt
    assert "timeline_event_1" in prompt
    assert "I saw her profile online" in prompt
    assert merge_llm.prompts == []


def test_runtime_keeps_target_profile_clarification_open_when_extraction_fails(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_runtime, _first_llm = _runtime(conn)
    first_runtime.handle_text(telegram_user_id=123, text="/new target-a")
    target = repo.find_target_by_alias("target-a")
    assert target is not None
    second_runtime, second_llm = _runtime(conn)

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="We met online, but I only know she likes coffee.",
    )

    assert "对象背景已保存" in response
    assert "结构化画像没有成功提取" in response
    action = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert action is not None
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0
    assert len(second_llm.target_profile_prompts) == 1


def test_runtime_target_profile_clarification_fallback_requires_active_target_in_chinese(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    pending = repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": "target-a", "alias": "target-a"},
    )
    runtime, llm = _runtime(conn)

    response = runtime._handle_target_profile_clarification_followup(
        telegram_user_id=123,
        text="补充一点背景。",
        pending_action=pending,
    )

    assert "这是哪个对象的背景" in response
    assert "/new" in response
    assert "/use" in response
    assert llm.target_profile_prompts == []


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


def test_runtime_new_existing_target_shows_resource_boundary_on_switch(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="offline")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target asked for money and must not leak.",
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/new target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象已存在，已切换到对象：target-a" in response
    assert "投入信号：资源/帮忙请求：1 条" in response
    assert "资源边界：资源/帮忙请求不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert "Other target asked for money" not in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_initializes_unknown_user_and_sets_active(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")
    runtime, _llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    assert "已切换到对象：target-a" in response
    assert repo.get_active_target(123) == target


def test_runtime_use_returns_context_confirmation_for_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="offline")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline through a shared circle",
            },
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "已切换到对象：target-a" in response
    assert "阶段：warming" in response
    assert "档案：信息很薄" in response
    assert "当前策略：Keep the next move grounded and calm." in response
    assert "下一条最该补：到目前发生了什么" in response
    assert "/brief" in response
    assert "/status" in response
    active_target = repo.get_active_target(123)
    assert active_target is not None
    assert active_target.id == target.id
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_shows_pending_strength_discovery_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="telegram")
    repo.save_user_profile_intro(
        "I am a cautious Shenzhen engineer.",
        structured_profile=user_profile_payload(
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "user_profile",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    ) in response
    assert "Private user profile text must not leak" not in response
    assert "已切换到对象：target-a" in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_shows_public_profile_maturity_gap_without_direct_interaction(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, old_target.id)
    runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Public profile clues are available but direct interaction is missing.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "bookstores"]},
            "match_assessment": {"desired_next_step": "send a low-pressure opener"},
            "current_strategy": "Open with the coffee clue lightly.",
            "evidence_refs": ["current_input"],
        },
    )
    repo.set_active_target(123, target.id)
    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我在抖音刷到她，她公开主页有咖啡和书店，我们还没有私聊。",
    )
    repo.set_active_target(123, old_target.id)
    use_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = use_runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "已切换到对象：target-a" in response
    assert "证据缺口：女方直接互动 0 条" in response
    assert (
        "策略层级：公开资料层；只做低压开场、话题和避雷，"
        "先补她对你本人的真实回应。"
    ) in response
    assert "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。" in response
    assert "公开资料只适合找话题和避雷" in response
    active_target = repo.get_active_target(123)
    assert active_target is not None
    assert active_target.id == target.id
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_shows_public_profile_date_prepare_pending_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": target.id,
            "original_text": "target-a public profile date prep should stay private.",
            "public_profile_boundary": True,
        },
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": old_target.id,
            "original_text": "old target pending date prep should not leak.",
            "public_profile_boundary": True,
        },
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "已切换到对象：target-a" in response
    assert "待补约会准备：先补她对你本人的直接回应，再合并约会准备。" in response
    assert "公开资料只适合找话题和避雷" in response
    assert "target-a public profile date prep should stay private" not in response
    assert "old target pending date prep should not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "已切换到对象：target-a" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "直接回复代号可完成建档" in response
    assert "/cancel 可取消这个草稿" in response
    assert "附件会先进入这个待建档草稿" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_shows_recent_feedback_self_control_watch(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="offline")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="user_feedback",
        summary="Other target explained too much and must not leak.",
        evidence_ids=[],
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "自控提醒：近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。" in response
    assert "近期自控风险：推进太快" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_use_shows_selected_target_post_date_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="offline")
    other_target = repo.create_target(alias="target-b", source="telegram")

    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee after work and she said maybe next time.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed polite and light.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 最近忙，下次吧。",
    )

    other_review = repo.add_evidence(
        target_id=other_target.id,
        source_type="date_review",
        raw_content="Other target had a coffee date.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="date_review",
        summary="Other target confirmed another meetup.",
        evidence_ids=[other_review.id],
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )

    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "已切换到对象：target-a" in response
    assert "约后：模糊延后，未落具体安排；不要当明确推进。" in response
    assert "约后：具体安排" not in response
    assert "target-b" not in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_prompts_me_when_user_profile_missing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "user_profile",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "user_profile",
        ]
    }
    assert "已切换到对象：target-a" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_use_shows_active_target_memory_summary_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Recent events: user_feedback: She laughed and kept the thread open."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content="Other target rolling summary must not leak.",
        covered_event_ids=[3],
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }
    assert "已切换到对象：target-a" in response
    assert "长期记忆摘要" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "对象：target-a" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "近期事件：user_feedback: She laughed and kept the thread open." in response
    assert "Rolling target summary" not in response
    assert "Profile:" not in response
    assert "Recent events:" not in response
    assert "Other target rolling summary" not in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_use_reminds_pending_feedback_for_selected_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="offline")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked whether next week works.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Send one low-pressure option.",
        draft_natural="Next week works for me too.",
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "已切换到对象：target-a" in response
    assert "学习闭环：最近建议还没有回传结果。" in response
    assert "/feedback" in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_use_shows_resource_boundary_for_selected_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    old_target = repo.create_target(alias="old-target", source="telegram")
    target = repo.create_target(alias="target-a", source="offline")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target asked for money and must not leak.",
    )
    repo.set_active_target(123, old_target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/use target-a")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "已切换到对象：target-a" in response
    assert "投入信号：资源/帮忙请求：1 条" in response
    assert "资源边界：资源/帮忙请求不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert "Other target asked for money" not in response
    assert repo.get_active_target(123) == target
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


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


def test_runtime_lists_targets_and_marks_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    assert "对象列表" in response
    assert "target-a" in response
    assert "target-b" in response
    assert "当前" in response
    assert "来源：offline" in response
    assert "阶段：unknown" in response
    assert "offline" in response
    assert llm.prompts == []


def test_runtime_targets_show_each_target_profile_maturity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.update_target_profile(
        target_b.id,
        structured_profile=target_profile_payload(
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline through a shared circle",
                "what_happened_so_far": "met twice and exchanged messages",
            },
            interest_signals=["she suggested another coffee"],
            preferences={"topics": ["coffee", "weekend walks"]},
            boundaries_and_taboo=["avoid shared-circle pressure"],
            match_assessment={"desired_next_step": "send one low-pressure invite"},
            current_strategy="Keep the next invite low-pressure.",
        ),
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "- target-a | 来源：telegram | 阶段：unknown | 档案：信息很薄" in response
    assert (
        "- target-b（当前） | 来源：offline | 阶段：warming | 档案：可用于策略"
        in response
    )
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_show_target_scoped_post_date_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    target_c = repo.create_target(alias="target-c", source="offline")

    review_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="We had coffee after work and she asked about next weekend.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee was warm but still a single meeting.",
        evidence_ids=[review_a.id],
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )

    review_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="We had coffee after work and she said maybe next time.",
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Coffee stayed polite and light.",
        evidence_ids=[review_b.id],
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 最近忙，下次吧。",
    )

    review_c = repo.add_evidence(
        target_id=target_c.id,
        source_type="date_review",
        raw_content="We had coffee after work and the conversation was calm.",
    )
    repo.add_interaction_event(
        target_id=target_c.id,
        event_type="date_review",
        summary="Coffee was calm but post-date continuity is unknown.",
        evidence_ids=[review_c.id],
    )

    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    target_a_line = next(
        line for line in response.splitlines() if line.startswith("- target-a |")
    )
    target_b_line = next(
        line for line in response.splitlines() if line.startswith("- target-b（当前）")
    )
    target_c_line = next(
        line for line in response.splitlines() if line.startswith("- target-c |")
    )
    assert "约后：具体安排" in target_a_line
    assert "约后：模糊延后" not in target_a_line
    assert "约后：无新证据" not in target_a_line
    assert "约后：模糊延后" in target_b_line
    assert "约后：具体安排" not in target_b_line
    assert "约后：无新证据" not in target_b_line
    assert "约后：无新证据" in target_c_line
    assert "约后：具体安排" not in target_c_line
    assert "约后：模糊延后" not in target_c_line
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象列表" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "直接回复代号可完成建档" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_targets_with_profile_update_audit(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target profile update evidence must not leak.",
    )
    repo.add_target_profile_update(
        target_id=target_a.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_a.id],
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert (
        "target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 画像：有依据"
    ) in response
    assert "target-b（当前） | 来源：offline" in response
    assert "target-b（当前） | 来源：offline | 阶段：unknown | 档案：信息很薄 | 画像：有依据" not in response
    assert "She asked about my weekend" not in response
    assert "Other target profile update evidence" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_resource_confidence_without_leaking_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="She replied directly and suggested coffee next week.",
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "target-a | 来源：telegram" in response
    assert "资源：1 条，别换推进" in response
    assert "判断：谨慎" in response
    assert "target-b（当前） | 来源：offline" in response
    assert "target-b（当前） | 来源：offline | 阶段：unknown | 档案：信息很薄 | 判断：谨慎" not in response
    assert "先转她 500" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_prompts_me_when_user_profile_missing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_target(alias="target-a", source="telegram")
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "user_profile",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "user_profile",
        ]
    }
    assert "对象列表" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "- target-a" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_targets_shows_pending_strength_discovery_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a cautious Shenzhen engineer.",
        structured_profile=user_profile_payload(
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    repo.create_target(alias="target-a", source="telegram")
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "user_profile",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    ) in response
    assert "Private user profile text must not leak" not in response
    assert "- target-a" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_targets_marks_targets_with_pending_feedback(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether next week works.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="She replied after the last draft.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Send one low-pressure option.",
        draft_natural="Next week works for me too.",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Keep the thread warm.",
        draft_natural="That sounds fun.",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET outcome_summary = ?
        WHERE id = ?
        """,
        ("She replied warmly.", advice_b),
    )
    conn.commit()
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 学习：待 /feedback"
    ) in response
    assert "target-b（当前） | 来源：offline" in response
    assert (
        "target-b（当前） | 来源：offline | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 学习：已反馈"
    ) in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert (
        "target-b（当前） | 来源：offline | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 学习：待 /feedback"
    ) not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_targets_marks_recent_feedback_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="user_feedback",
        summary="The user pushed too fast and she said it felt pressured.",
        evidence_ids=[],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="user_feedback",
        summary="Other target feedback is calm and should not leak.",
        evidence_ids=[],
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 自控：推进太快"
    ) in response
    assert "target-b（当前） | 来源：offline" in response
    assert (
        "target-b（当前） | 来源：offline | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 自控：推进太快"
    ) not in response
    assert "Other target feedback" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_targets_marks_resource_request_risk_per_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="她说下周三晚上可以，也主动问我周末一般做什么。",
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "target-a | 来源：telegram" in response
    assert "资源：1 条，别换推进" in response
    assert "target-b（当前） | 来源：offline" in response
    assert "target-b（当前） | 来源：offline | 阶段：unknown | 档案：信息很薄 | 资源：" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_targets_with_memory_summary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter."
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content="Other target rolling summary must stay out of the list body.",
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 记忆：有摘要"
    ) in response
    assert (
        "- target-b（当前） | 来源：offline | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 记忆：有摘要"
    ) in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "She likes warm playful banter" not in response
    assert "Other target rolling summary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_shows_next_missing_context_for_thin_targets(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="offline")
    repo.update_target_profile(
        target_a.id,
        structured_profile=target_profile_payload(
            summary="They have one public-profile clue.",
            relationship_context={"how_met": "saw her public Douyin profile"},
            communication_style=[],
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            current_strategy=None,
        ),
    )
    repo.update_target_profile(
        target_b.id,
        structured_profile=target_profile_payload(
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline through a shared circle",
                "what_happened_so_far": "met twice and exchanged messages",
            },
            interest_signals=["she suggested another coffee"],
            preferences={"topics": ["coffee", "weekend walks"]},
            boundaries_and_taboo=["avoid shared-circle pressure"],
            match_assessment={"desired_next_step": "send one low-pressure invite"},
            current_strategy="Keep the next invite low-pressure.",
        ),
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：到目前发生了什么"
    ) in response
    assert "- target-b（当前） | 来源：offline | 阶段：warming | 档案：可用于策略" in response
    assert "target-b（当前） | 来源：offline | 阶段：warming | 档案：可用于策略 | 补：" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_public_evidence_without_direct_interaction(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target_a.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target_a.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target_a.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target_a.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="She replied directly and asked about coffee.",
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 证据：公开多/直聊少"
    ) in response
    assert "target-b（当前） | 来源：telegram" in response
    assert (
        "target-b（当前） | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 证据：公开多/直聊少"
    ) not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_public_profile_maturity_gap_without_direct_interaction(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Public profile clues are available but direct interaction is missing.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "bookstores"]},
            "match_assessment": {"desired_next_step": "send a low-pressure opener"},
            "current_strategy": "Open with the coffee clue lightly.",
            "evidence_refs": ["current_input"],
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我在抖音刷到她，她公开主页有咖啡和书店，我们还没有私聊。",
    )
    targets_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = targets_runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "- target-a（当前） | 来源：telegram | 阶段：unknown | 档案：可用于策略" in response
    assert "证据：公开资料为主，缺直接互动" in response
    assert "策略：公开资料层" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_public_profile_date_prepare_pending_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target_a.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target_a.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": target_a.id,
            "original_text": "target-a public profile date prep should stay private.",
            "public_profile_boundary": True,
        },
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": target_b.id,
            "original_text": "target-b normal date prep should stay private.",
        },
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "target-a | 来源：telegram" in response
    assert "待补约会：直聊回应" in response
    assert "target-b（当前） | 来源：telegram" in response
    assert "target-b（当前） | 来源：telegram | 阶段：unknown | 档案：信息很薄 | 待补约会：直聊回应" not in response
    assert "target-a public profile date prep should stay private" not in response
    assert "target-b normal date prep should stay private" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_marks_direct_interaction_priority_over_public_evidence(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target_a.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target_a.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target_a.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target_a.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied directly and asked about coffee.",
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 证据：直聊优先"
    ) in response
    assert (
        "target-a | 来源：telegram | 阶段：unknown | 档案：信息很薄 | "
        "补：你们怎么认识的，不只是在哪个平台看到她 | 证据：公开多/直聊少"
    ) not in response
    assert "target-b（当前） | 来源：telegram" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_shows_compact_evidence_type_layers(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target_a.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target_a.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She replied directly and asked about coffee.",
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="她是不是只是礼貌回复我？我是不是没戏了？",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="She replied directly to target-b.",
    )
    repo.set_active_target(123, target_b.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert (
        "- target-a | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 层：直聊/公开/主观"
    ) in response
    assert "target-b（当前） | 来源：telegram" in response
    assert (
        "target-b（当前） | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 层：直聊/公开/主观"
    ) not in response
    assert (
        "target-b（当前） | 来源：telegram | 阶段：unknown | "
        "档案：信息很薄 | 补：你们怎么认识的，不只是在哪个平台看到她 | 层：直聊"
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_empty_state(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    assert "还没有对象档案" in response
    assert "/new" in response
    assert llm.prompts == []


def test_runtime_targets_empty_state_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "还没有对象档案" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "直接回复代号可完成建档" in response
    assert "/cancel 可取消这个草稿" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_targets_empty_state_prompts_me_when_user_profile_missing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/targets")

    assert "还没有对象档案" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "/new" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_profile_requires_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "还没有当前对象" in response
    assert "/new" in response
    assert "/use" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_status_requires_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "还没有当前对象" in response
    assert "/new" in response
    assert "/use" in response
    assert llm.prompts == []
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_brief_requires_active_target_prompts_me_when_user_profile_missing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "还没有当前对象" in response
    assert "/new" in response
    assert "/use" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_profile_shows_active_target_summary_and_recent_insights(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    _insert_insight(
        conn,
        target_id=target.id,
        claim="She left the scheduling window open.",
        confidence=0.72,
        evidence_id=evidence.id,
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "对象档案：target-a" in response
    assert "来源：telegram" in response
    assert "阶段：unknown" in response
    assert "当前策略：暂未设置" in response
    assert "近期判断" in response
    assert "target-a" in response
    assert "telegram" in response
    assert "unknown" in response
    assert "She left the scheduling window open." in response
    assert "信心 0.72" in response
    assert llm.prompts == []


def test_runtime_profile_shows_pending_strength_discovery_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a cautious Shenzhen engineer.",
        structured_profile=user_profile_payload(
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "user_profile",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    ) in response
    assert "Private user profile text must not leak" not in response
    assert "对象档案：target-a" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "对象档案：target-a" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "直接回复代号可完成建档" in response
    assert "附件会先进入这个待建档草稿" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_active_target_profile_source_coverage(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a1 = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She prefers low-pressure plans.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target evidence must not count.",
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="She left the scheduling window open.",
        confidence=0.72,
        evidence_id=evidence_a1.id,
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="Other target insight must not count.",
        confidence=0.82,
        evidence_id=evidence_b.id,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "对象档案来源：最近证据 2 条；判断 1 条" in response
    assert "Other target evidence must not count." not in response
    assert "Other target insight must not count." not in response
    assert llm.prompts == []


def test_runtime_profile_shows_active_target_post_date_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="offline")
    target_b = repo.create_target(alias="target-b", source="telegram")

    review_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="We had coffee after work and she asked about next weekend.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee stayed warm but still early.",
        evidence_ids=[review_a.id],
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )

    review_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="Other target had coffee and was vague afterward.",
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Other coffee stayed vague.",
        evidence_ids=[review_b.id],
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 最近忙，下次吧。",
    )

    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案：target-a" in response
    assert "约后：具体安排；可稍积极，但仍不是长期结论。" in response
    assert "约后：模糊延后" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_latest_target_profile_update_evidence_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_b.id)
    other_runtime, _other_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Other target profile update.",
            "relationship_context": {
                "conversation_status": "other target context",
            },
            "evidence_refs": ["current_input"],
        },
    )
    other_runtime.handle_text(
        telegram_user_id=123,
        text="Other target evidence must not leak into target-a profile audit.",
    )
    repo.set_active_target(123, target_a.id)
    update_runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "She replies warmly but slowly.",
            "relationship_context": {
                "conversation_status": "warm but slow replies",
            },
            "interest_signals": ["replied with humor"],
            "hesitation_signals": ["slow response"],
            "evidence_refs": ["current_input"],
        },
    )
    current_text = "She replied haha but usually takes half a day to answer."
    update_runtime.handle_text(telegram_user_id=123, text=current_text)
    profile_runtime, llm = _runtime(conn)

    response = profile_runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "最近画像依据" in response
    assert "画像依据：chat_text" in response
    assert current_text in response
    assert "Other target evidence must not leak" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_public_profile_update_boundary_after_calibration(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_b.id)
    other_runtime, _other_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Other target public profile update.",
            "relationship_context": {
                "how_met": "saw another public profile",
            },
            "interest_signals": ["another public profile mentions coffee"],
            "evidence_refs": ["current_input"],
        },
    )
    other_runtime.handle_text(
        telegram_user_id=123,
        text="Other target public profile evidence must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    update_runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They only have public Douyin profile clues so far.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "interest_signals": [
                "她主页喜欢咖啡和旅行，说明她会被我这种慢热稳定的人吸引。",
            ],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee", "travel"]},
            "boundaries_and_taboo": [
                "她真正的雷区是不能接受慢热的人。",
            ],
            "match_assessment": {
                "fit": "高度适合长期发展",
                "hidden_taboo": "不能接受慢热",
            },
            "risk_summary": "公开主页已经能判断她适合长期匹配。",
            "evidence_refs": ["current_input"],
        },
    )
    current_text = (
        "补充档案：我在抖音刷到她，她公开主页里有咖啡、旅行和书店，"
        "我们还没有私聊。"
    )
    update_runtime.handle_text(telegram_user_id=123, text=current_text)
    profile_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = profile_runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "最近画像依据" in response
    assert "画像依据：chat_text" in response
    assert current_text in response
    assert (
        "画像依据边界：公开资料只能作为开场和偏好线索，"
        "不能支撑长期匹配或隐藏雷区结论。"
    ) in response
    assert "Other target public profile evidence" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_next_context_prioritizes_direct_evidence_after_public_profile(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Public profile clues are available but direct interaction is missing.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "bookstores"]},
            "match_assessment": {"desired_next_step": "send a low-pressure opener"},
            "current_strategy": "Open with the coffee clue lightly.",
            "evidence_refs": ["current_input"],
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我在抖音刷到她，她公开主页有咖啡和书店，我们还没有私聊。",
    )
    profile_runtime, llm = _runtime(conn)

    response = profile_runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "证据成熟度缺口" in response
    assert "女方直接互动证据：0 条" in response
    assert "下一条建议补充" in response
    assert "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入。" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_public_profile_strategy_level_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her public profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target direct interaction must not affect profile.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    expected = (
        "策略层级：公开资料层；只做低压开场、话题和避雷，"
        "先补她对你本人的真实回应。"
    )
    assert expected in response
    assert "证据成熟度缺口" in response
    assert "Other target direct interaction must not affect profile" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_active_target_memory_summary_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Recent events: date_review: Coffee stayed warm and easy.\n"
            "Risk summary: Keep workplace pace light."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content="Other target rolling summary must not leak.",
        covered_event_ids=[3],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_summaries",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "长期记忆摘要" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "近期事件：date_review: Coffee stayed warm and easy." in response
    assert "风险摘要：Keep workplace pace light." in response
    assert "Other target rolling summary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_resource_request_investment_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content=(
            'She messaged: "Can you help me pay for a course and help me '
            'with a proposal?"'
        ),
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content='Other target said: "Can you help me pay rent?"',
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "投入信号层" in response
    assert (
        "判断置信度：谨慎；近期证据包含资源/帮忙请求，"
        "这不能当成亲密、投入或长期匹配证据。"
    ) in response
    assert "资源/帮忙请求：1 条" in response
    assert "这不是亲密或投入证据" in response
    assert "先看她是否也投入时间、回应和具体安排" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_reopened_boundary_timeline_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案：target-a" in response
    assert "关系边界时间线" in response
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in response
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in response
    assert "这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。" in response
    assert "Other target" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []
    assert llm.feedback_prompts == []


def test_runtime_profile_shows_recent_feedback_self_control_watch(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["she slowed down after pressure"],
            boundaries_and_taboo=["avoid pressure"],
            current_strategy="Back off and keep the next move small.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="user_feedback",
        summary="Other target explained too much and must not leak.",
        evidence_ids=[],
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "自控提醒：近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。" in response
    assert "近期自控风险：推进太快" in response
    assert "自控依据：" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_profile_shows_target_profile_depth_guardrail(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案深度：thin" in response
    assert "深度约束：避免长期匹配、隐藏雷区或深度画像判断" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_ready_target_profile_action_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "met through a friend",
                "current_status": "we have chatted twice",
            },
            interest_signals=["she asked about coffee next week"],
            preferences={"topics": ["coffee"]},
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={
                "desired_next_step": "offer one low-pressure coffee window",
            },
            current_strategy="Offer one low-pressure coffee window.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案深度：ready_for_strategy" in response
    assert "深度约束：可用于策略；长期判断仍要随新证据更新" in response
    assert (
        "策略动作约束：可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
        "不要写操控、施压或单向追逐的话术。"
        in response
    )
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_recent_feedback_learning_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="She laughed after the natural draft.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="B target feedback must not leak.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="user_feedback",
        summary=(
            "She replied with a laugh and kept the thread open.; "
            "interest_delta=increased; variant=natural; "
            "strategy=Keep the next reply light."
        ),
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="user_feedback",
        summary="B target feedback must not leak.",
        evidence_ids=[evidence_b.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "近期反馈学习" in response
    assert "She replied with a laugh and kept the thread open." in response
    assert "interest_delta=increased" in response
    assert "strategy=Keep the next reply light." in response
    assert "B target feedback must not leak." not in response
    assert llm.prompts == []


def test_runtime_profile_shows_latest_offline_review_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    old_review = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="Old coffee review should not be the profile headline.",
    )
    latest_review = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="今天线下喝咖啡，她主动问我之后有没有空。",
    )
    other_review = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="Other target review must not leak.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Old coffee review.",
        evidence_ids=[old_review.id],
        event_time=1.0,
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether I was free later.",
        evidence_ids=[latest_review.id],
        event_time=2.0,
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Other target review must not leak.",
        evidence_ids=[other_review.id],
        event_time=3.0,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "最近线下互动" in response
    assert (
        "最近复盘：Coffee stayed warm; she asked whether I was free later."
        in response
    )
    assert "原始记录：今天线下喝咖啡，她主动问我之后有没有空。" in response
    assert "观察点：她有主动延展线索" in response
    assert "Old coffee review should not be the profile headline." not in response
    assert "Other target review must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_user_side_evidence_type_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee, and I have not heard from her after it.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee happened, but there is no post-date reply yet.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她约后还没回，我怎么回",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "证据类型分层" in response
    assert "用户求助/主观判断：1 条" in response
    assert "女方直接互动：1 条" in response
    assert "不要把你的焦虑、猜测或求助当成她的投入" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_public_evidence_weight_reminder(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案：target-a" in response
    assert "证据类型分层" in response
    assert "公开资料线索：2 条" in response
    assert "证据权重提醒" in response
    assert "公开资料线索较多，但直接互动证据还少" in response
    assert "不要把主页、视频或评论区回复当成她对你的兴趣" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_profile_shows_latest_advice_outcome_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked if coffee next week works.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target message.",
    )
    feedback_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="She laughed after I sent the natural draft.",
    )
    feedback_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="Other target feedback must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Invite lightly.",
        draft_natural="Coffee next week?",
        created_at=2.0,
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other target strategy must not leak.",
        draft_natural="Other target draft.",
        created_at=3.0,
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?,
            outcome_evidence_id = ?
        WHERE id = ?
        """,
        (
            "natural",
            1,
            "She laughed and kept the thread open.",
            feedback_a.id,
            advice_a,
        ),
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?,
            outcome_evidence_id = ?
        WHERE id = ?
        """,
        (
            "progressive",
            1,
            "Other target outcome must not leak.",
            feedback_b.id,
            advice_b,
        ),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "最近建议成效" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "建议策略：Invite lightly." in response
    assert "最近自然稿：Coffee next week?" in response
    assert "用户采用：natural" in response
    assert "已发送：是" in response
    assert "结果：She laughed and kept the thread open." in response
    assert "结果依据：She laughed after I sent the natural draft." in response
    assert "Other target" not in response
    assert llm.prompts == []


def test_runtime_profile_prompts_feedback_when_latest_advice_has_no_outcome(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked if coffee next week works.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Coffee next week?",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "最近建议成效" in response
    assert "结果：暂无回传结果" in response
    assert "学习闭环：这条建议还没有回传结果" in response
    assert "/feedback" in response
    assert "她怎么回、多久回、你实际发了哪版" in response
    assert llm.prompts == []


def test_runtime_profile_shows_structured_target_profile(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "结构化画像" in response
    assert "关系背景：" in response
    assert "沟通风格：" in response
    assert "兴趣信号：" in response
    assert "犹豫信号：" in response
    assert "偏好：" in response
    assert "边界与雷区：" in response
    assert "匹配评估：" in response
    assert "风险摘要：" in response
    assert "待确认问题：" in response
    assert "She replies warmly but slowly." in response
    assert "how_met: social media" in response
    assert "replied with humor" in response
    assert "slow response" in response
    assert "topics: ['travel', 'food']" in response
    assert "avoid pressure" in response
    assert "fit: uncertain" in response
    assert "Evidence is thin" in response
    assert llm.prompts == []


def test_runtime_profile_shows_maturity_and_context_gaps_for_thin_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target_a.id,
        structured_profile=target_profile_payload(
            summary="She has a public profile, but direct context is thin.",
            relationship_context={"channel": "online"},
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            risk_summary="Evidence is too thin for deep judgment.",
            open_questions=[],
            current_strategy=None,
        ),
    )
    repo.update_target_profile(
        target_b.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            relationship_context={"how_met": "other target"},
            interest_signals=["Other target signal must not leak."],
            risk_summary="Other target risk must not leak.",
        ),
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "档案成熟度" in response
    assert "成熟度：信息很薄" in response
    assert "深度判断提醒：现在还不适合做长期匹配、隐藏雷区或深度画像判断" in response
    assert "还缺的背景" in response
    assert "你们怎么认识的" in response
    assert "到目前发生了什么" in response
    assert "兴趣或主页线索" in response
    assert "边界、雷区或敏感背景" in response
    assert "你希望下一步做什么" in response
    assert "Other target" not in response
    assert llm.prompts == []


def test_runtime_profile_shows_next_context_to_add_for_thin_online_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has a public Douyin profile, but direct context is thin.",
            relationship_context={
                "how_met": "saw her public profile on Douyin",
                "channel": "online",
            },
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            risk_summary="Evidence is too thin for deep judgment.",
            open_questions=[],
            current_strategy=None,
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "还缺的背景" in response
    assert "下一条建议补充" in response
    assert "线上主页补充" in response
    assert "是否已经私聊过" in response
    assert "公开资料不要当成亲密信号" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_summarizes_investment_and_next_move(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["replies with humor", "accepted a light invitation"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "promising but early"},
            risk_summary="Avoid making the pace feel heavy.",
            open_questions=["Does she make time when invited concretely?"],
            current_strategy="Keep rapport warm and invite lightly.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            risk_summary="Other target risk should not appear.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She laughed and said next week could work.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_prepare",
        summary="Planning a light coffee invitation.",
        evidence_ids=[evidence.id],
    )
    _insert_insight(
        conn,
        target_id=target.id,
        claim="She is open to a low-pressure invitation.",
        confidence=0.68,
        evidence_id=evidence.id,
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        strategy="Invite without pressure.",
        draft_natural="Coffee next week?",
    )
    runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "关系状态：target-a" in response
    assert "阶段：warming" in response
    assert "证据基线：1 条证据，1 个事件，1 条判断，1 条建议记录" in response
    assert "证据锚点" in response
    assert "证据：She laughed and said next week could work." in response
    assert "事件：date_prepare: Planning a light coffee invitation." in response
    assert "判断：She is open to a low-pressure invitation.（信心 0.68）" in response
    assert "建议：Invite without pressure." in response
    assert "判断依据" in response
    assert "投入建议" in response
    assert "有节制投入：继续稳定表达兴趣" in response
    assert "measured investment" not in response
    assert "兴趣趋势：兴趣信号多于犹豫信号（2 vs 1）" in response
    assert "interest signals outweigh" not in response
    assert "fit: promising but early" in response
    assert "匹配雷达：有希望但仍需验证" in response
    assert "再投入更多之前先验证开放问题" in response
    assert "promising but provisional" not in response
    assert "Avoid making the pace feel heavy." in response
    assert "Keep rapport warm and invite lightly." in response
    assert "下一步" in response
    assert "下一步：给一个具体、低压力的小步骤" in response
    assert "Offer one concrete" not in response
    assert "证据趋势提醒：不要把冷淡自动解释成不喜欢" in response
    assert "不确定性：开放问题：Does she make time when invited concretely?" in response
    assert "Open question(s)" not in response
    assert "Does she make time when invited concretely?" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_status_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "关系状态：target-a" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "附件会先进入这个待建档草稿" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_active_target_memory_summary_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Investment signal layer:\n"
            "资源/帮忙请求：1 条\n"
            "Self-control layer:\n"
            "recent_feedback_risk: 推进太快\n"
            "Recent events: user_feedback: She laughed and kept the thread open."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content="Other target rolling summary must not leak.",
        covered_event_ids=[3],
    )
    runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }
    response = runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    assert "长期记忆摘要" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "对象：target-a" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "投入信号记忆：" in response
    assert "资源/帮忙请求：1 条" in response
    assert "自控记忆：" in response
    assert "She likes warm playful banter." in response
    assert "Rolling target summary" not in response
    assert "Profile:" not in response
    assert "Investment signal layer:" not in response
    assert "Self-control layer:" not in response
    assert "Recent events:" not in response
    assert "Other target rolling summary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_status_shows_self_control_calibration_memory_without_empty_placeholders(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: unknown\n"
            "Current strategy: not set\n"
            "Profile: not set\n"
            "Self-control layer:\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "self_control_action: keep next drafts short, low-pressure, "
            "and do not explain, chase, or escalate.\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Self-control layer:\n"
            "calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "对象：target-a" in response
    assert "自控记忆：" in response
    assert "自控校准：当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。" in response
    assert "自控动作：keep next drafts short" in response
    assert "阶段记忆：unknown" not in response
    assert "记忆策略：not set" not in response
    assert "档案摘要：not set" not in response
    assert "近期事件：none recorded" not in response
    assert "calibration_note:" not in response
    assert "self_control_action:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []


def test_runtime_status_shows_strength_calibration_memory_without_raw_labels(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: unknown\n"
            "Current strategy: not set\n"
            "Profile: not set\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "strength_action: convert user strengths into low-pressure concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Strength calibration layer:\n"
            "strength_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "对象：target-a" in response
    assert "优势记忆：" in response
    assert "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in response
    assert "优势动作：convert user strengths into low-pressure concrete actions" in response
    assert "Strength calibration layer:" not in response
    assert "strength_calibration_note:" not in response
    assert "strength_action:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []


def test_runtime_status_shows_voice_style_calibration_memory_without_raw_labels(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: unknown\n"
            "Current strategy: not set\n"
            "Profile: not set\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。\n"
            "voice_style_action: keep next drafts short, plain, and close to the user's natural voice\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "对象：target-a" in response
    assert "语气记忆：" in response
    assert "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in response
    assert "语气动作：keep next drafts short, plain, and close to the user's natural voice" in response
    assert "Voice style calibration layer:" not in response
    assert "voice_style_calibration_note:" not in response
    assert "voice_style_action:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []


def test_runtime_status_shows_reality_calibration_memory_without_raw_labels(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: unknown\n"
            "Current strategy: not set\n"
            "Profile: not set\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的收入、资产、消费能力或身份地位做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Reality calibration layer:\n"
            "reality_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "对象：target-a" in response
    assert "现实记忆：" in response
    assert "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。" in response
    assert "现实动作：keep drafts grounded in disclosed facts and low-cost concrete actions" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "reality_action:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []


def test_runtime_status_keeps_reality_calibration_memory_when_many_layers_exist(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: warming\n"
            "Current strategy: Keep rapport low-pressure.\n"
            "Profile: She likes calm practical messages.\n"
            "Self-control layer:\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "self_control_action: keep next drafts short, low-pressure, and do not explain, chase, or escalate.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "strength_action: convert user strengths into low-pressure concrete actions\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[1, 2, 3],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "自控校准：当前输入含有没回/解释/追问信号" in response
    assert "优势校准：把优势落到低压、具体的小动作里" in response
    assert "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert llm.prompts == []


def test_runtime_status_shows_identity_reality_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用未披露的学历、职业、身份、经历或状态做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "现实记忆：" in response
    assert "现实校准：不使用未披露的学历、职业、身份、经历或状态做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert llm.prompts == []


def test_runtime_status_shows_profile_conflict_reality_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Reality calibration layer:\n"
            "reality_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "长期记忆摘要" in response
    assert "现实记忆：" in response
    assert "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []


def test_runtime_status_uses_chinese_empty_evidence_placeholders(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "证据基线：0 条证据，0 个事件，0 条判断，0 条建议记录" in response
    assert "匹配评估：证据还不够" in response
    assert "风险摘要：证据还不够" in response
    assert "不确定性：证据很薄：现在不能判断喜欢、长期适配或真实雷区" in response
    assert "先补充她怎么回、多久回、是否主动延续，以及你们怎么认识。" in response
    assert "not enough evidence" not in response
    assert llm.prompts == []


def test_runtime_status_shows_next_context_to_add_for_thin_online_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has a public Douyin profile, but direct context is thin.",
            relationship_context={
                "how_met": "saw her public profile on Douyin",
                "channel": "online",
            },
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            risk_summary="Evidence is too thin for deep judgment.",
            open_questions=[],
            current_strategy=None,
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "下一条建议补充" in response
    assert "下一条最该补：到目前发生了什么" in response
    assert "优先一条消息补清楚" in response
    assert "线上主页补充" in response
    assert "是否已经私聊过" in response
    assert "公开资料不要当成亲密信号" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_offline_scene_context_for_real_life_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are coworkers with light but early rapport.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "conversation_status": "they greet each other at work",
                "sensitive_context": "coworker context",
            },
            preferences={"topics": ["coffee"]},
            interest_signals=["she smiles and keeps small talk going"],
            hesitation_signals=[],
            boundaries_and_taboo=["avoid workplace pressure"],
            match_assessment={"desired_next_step": "keep it natural at work"},
            risk_summary="Workplace politeness can look warmer than it is.",
            current_strategy="Keep shared-circle pressure low.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "下一条建议补充" not in response
    assert "线下场景提醒" in response
    assert "现实认识对象要把礼貌、共同圈子压力和真实好感分开看" in response
    assert "见过几次/每次场景" in response
    assert "是否单独互动" in response
    assert "她有没有主动找你" in response
    assert "不要在工作或共同圈子里施压" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_latest_offline_review_summary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They just had an offline coffee meeting.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "last_meeting": "coffee after work",
                "solo_interaction": "yes",
                "her_initiative": "asked a few follow-up questions",
            },
            interest_signals=["asked follow-up questions during coffee"],
            risk_summary="Still early; do not over-read one meeting.",
            current_strategy="Send one calm follow-up.",
        ),
    )
    repo.set_active_target(123, target.id)
    older = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="Older review should not be the status headline.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Older coffee review.",
        evidence_ids=[older.id],
        event_time=1.0,
    )
    latest = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content=(
            "今天下班后单独喝咖啡一小时，她主动问我周末安排，"
            "分别时说下次可以再约。"
        ),
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked about the weekend and mentioned next time.",
        evidence_ids=[latest.id],
        event_time=2.0,
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "最近线下互动" in response
    assert (
        "最近复盘：Coffee stayed warm; she asked about the weekend and mentioned next time."
        in response
    )
    assert "原始记录：今天下班后单独喝咖啡一小时" in response
    assert "观察点：她有主动延展线索" in response
    assert "下一轮看这种主动是否在见面后继续出现" in response
    assert "观察点：她提到下次或再约" in response
    assert "是否愿意把时间、地点或具体安排落下来" in response
    assert "Older review should not be the status headline." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_active_target_post_date_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="offline")
    target_b = repo.create_target(alias="target-b", source="telegram")

    review_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="We had coffee after work and the conversation felt warm.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee was warm but still a single meeting.",
        evidence_ids=[review_a.id],
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="After coffee she replied: haha, thanks.",
    )

    review_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="Other target had a coffee date.",
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Other target confirmed another meetup.",
        evidence_ids=[review_b.id],
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )

    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "关系状态：target-a" in response
    assert "约后：有新回应但质量待观察；看是否主动延展或落具体安排。" in response
    assert "约后：具体安排" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_cooling_observation_after_awkward_offline_review(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They just had an offline coffee meeting.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "last_meeting": "coffee after work",
                "solo_interaction": "yes",
                "her_initiative": "low",
            },
            hesitation_signals=["left quickly after coffee"],
            risk_summary="Do not push after a lower-energy meeting.",
            current_strategy="Slow down and observe whether she reopens contact.",
        ),
    )
    repo.set_active_target(123, target.id)
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content=(
            "The coffee felt awkward near the end. She was rushed and said "
            "she had to leave for another thing."
        ),
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee ended awkwardly; she seemed rushed.",
        evidence_ids=[review.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "最近线下互动" in response
    assert "观察点：复盘里有回避或降温线索" in response
    assert "下一步先降低推进力度" in response
    assert "看她是否自然回到互动里" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_post_review_followup_after_later_direct_chat(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They just had an offline coffee meeting.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "last_meeting": "coffee after work",
                "solo_interaction": "yes",
                "her_initiative": "asked about his weekend",
            },
            interest_signals=["asked about his weekend"],
            risk_summary="Still early; check whether warmth continues after meeting.",
            current_strategy="Wait for post-meeting continuity before escalating.",
        ),
    )
    repo.set_active_target(123, target.id)
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee after work and she asked about my weekend.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee was warm; she asked about the weekend.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After the coffee she replied: next week also works.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "最近线下互动" in response
    assert "约后延续：复盘后已经有新的直接互动证据" in response
    assert "判断要看见面后的延续质量" in response
    assert (
        "行动建议：可以更积极但仍低压，围绕她确认的时间/话题把下一次安排落到具体时间地点。"
        in response
    )
    assert (
        "边界：这仍不是稳定吸引或长期匹配结论，不要连环追问或突然加码。"
        in response
    )
    assert "她是否继续回应你、是否主动延展" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_keeps_plain_post_review_reply_low_pressure(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They just had an offline coffee meeting.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "last_meeting": "coffee after work",
                "solo_interaction": "yes",
            },
            risk_summary="Still early; check whether warmth continues after meeting.",
            current_strategy="Wait for post-meeting continuity before escalating.",
        ),
    )
    repo.set_active_target(123, target.id)
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee after work and the conversation felt warm.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee was warm but still a single meeting.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: haha, thanks.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "最近线下互动" in response
    assert "约后延续：复盘后已经有新的直接互动证据" in response
    assert (
        "推进边界：有约后回应不等于稳定吸引；除非她主动延展或给出具体安排，先保持低压观察。"
        in response
    )
    assert "行动建议：可以更积极但仍低压" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_prompts_post_review_followup_when_no_later_direct_chat(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They had a first coffee after earlier light chat.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "last_meeting": "coffee after work",
                "solo_interaction": "yes",
                "her_initiative": "asked one question during coffee",
            },
            interest_signals=["asked one question during coffee"],
            risk_summary="Do not treat pre-meeting chat as post-meeting continuity.",
            current_strategy="Wait for actual post-meeting response.",
        ),
    )
    repo.set_active_target(123, target.id)
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="Before coffee she replied: see you after work.",
    )
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee after work, but I have not heard from her after it.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee happened after earlier light chat.",
        evidence_ids=[review.id],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "最近线下互动" in response
    assert "约后延续：还没有看到复盘后的新直接互动证据" in response
    assert "下一条优先补：见面后她有没有继续回应" in response
    assert "复盘后已经有新的直接互动证据" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_does_not_treat_no_reply_advice_request_as_post_review_chat(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee, and I have not heard from her after it.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee happened, but there is no post-date reply yet.",
        evidence_ids=[review.id],
    )
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "The user asked for advice after no post-date reply.",
                "evidence_ref": "current_input",
            }
        ],
        inferences=[
            {
                "claim": "There is not yet evidence of post-date continuity.",
                "confidence": 0.7,
                "evidence_refs": ["current_input"],
            }
        ],
    )

    runtime.handle_text(telegram_user_id=123, text="她约后还没回，我怎么回")
    prompt_count = len(llm.prompts)
    target_profile_prompt_count = len(llm.target_profile_prompts)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "证据类型分层" in response
    assert "用户求助/主观判断：1 条" in response
    assert "女方直接互动：1 条" in response
    assert "不要把你的焦虑、猜测或求助当成她的投入" in response
    assert "约后延续：还没有看到复盘后的新直接互动证据" in response
    assert "下一条优先补：见面后她有没有继续回应" in response
    assert "复盘后已经有新的直接互动证据" not in response
    assert len(llm.prompts) == prompt_count
    assert len(llm.target_profile_prompts) == target_profile_prompt_count


def test_runtime_status_treats_subjective_attribution_as_user_side_context(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she kept the conversation warm.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她是不是只是礼貌，我是不是没戏了",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说她最近只是忙，我怎么回",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "证据类型分层" in response
    assert "用户求助/主观判断：1 条" in response
    assert "女方直接互动：2 条" in response
    assert "不要把你的焦虑、猜测或求助当成她的投入" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_warns_when_public_profile_evidence_lacks_direct_interaction(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has several public profile clues but no direct chat yet.",
            relationship_context={
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            preferences={"topics": ["coffee", "travel"]},
            interest_signals=["warm replies to other people's comments"],
            hesitation_signals=[],
            risk_summary="Public clues are not proof of interest in the user.",
            current_strategy="Use one grounded low-pressure opener.",
        ),
    )
    repo.set_active_target(123, target.id)
    video = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_video",
        raw_content="Video attachment follow-up context\nUser follow-up: 她视频里说喜欢咖啡。",
    )
    repo.update_evidence_analysis(
        evidence_id=video.id,
        target_id=target.id,
        raw_content=video.raw_content or "",
        extracted_facts={
            "source_kind": "video_caption_followup",
            "followup": "她视频里说喜欢咖啡。",
        },
        agent_observations=[],
    )
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "证据权重提醒" in response
    assert "公开资料线索较多，但直接互动证据还少" in response
    assert "不要把主页、视频或评论区回复当成她对你的兴趣" in response
    assert "下一步优先补一条她对你本人怎么回应" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_and_status_show_public_profile_strategy_level(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her public profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target direct interaction must not affect strategy level.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    brief = runtime.handle_text(telegram_user_id=123, text="/brief")
    status = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    expected = (
        "策略层级：公开资料层；只做低压开场、话题和避雷，"
        "先补她对你本人的真实回应。"
    )
    assert expected in brief
    assert expected in status
    assert "Other target direct interaction must not affect strategy level" not in brief
    assert "Other target direct interaction must not affect strategy level" not in status
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_public_profile_date_prepare_pending_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": other_target.id,
            "original_text": "Other target pending date prep must not leak.",
            "public_profile_boundary": True,
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "关系状态：target-a" in response
    assert "待补约会准备：先补她对你本人的直接回应，再合并约会准备。" in response
    assert "当前缺少她对你本人的直接互动证据" in response
    assert "Other target pending date prep must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_keeps_public_only_interest_trend_provisional(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has public profile clues but no direct chat yet.",
            relationship_context={
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            preferences={"topics": ["coffee", "travel"]},
            interest_signals=[
                "public profile mentions coffee",
                "warm replies to other people's comments",
            ],
            hesitation_signals=[],
            match_assessment={"desired_next_step": "open lightly"},
            risk_summary="Public clues are not proof of interest in the user.",
            current_strategy="Use one grounded low-pressure opener.",
        ),
    )
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={"source_kind": "social_profile"},
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={"source_kind": "comment_thread"},
        agent_observations=[],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "公开资料线索较多，但直接互动证据还少" in response
    assert "兴趣趋势：公开资料不能判断升温（2 vs 0）" in response
    assert "投入建议：先观察：公开资料只能用于开场和避雷，先等她对你本人的回应。" in response
    assert "匹配雷达：公开资料不足以判断适配度，先补她对你本人的真实回应。" in response
    assert "兴趣趋势：兴趣信号多于犹豫信号" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_evidence_shift_when_direct_interaction_exists(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="Public clues plus one direct warm reply.",
            relationship_context={
                "how_met": "saw her public Douyin profile",
                "conversation_status": "she replied directly once",
            },
            preferences={"topics": ["coffee"]},
            interest_signals=["she replied directly with humor"],
            current_strategy="Continue from her actual reply.",
        ),
    )
    repo.set_active_target(123, target.id)
    video = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_video",
        raw_content="Video note: 她视频里说喜欢咖啡。",
    )
    repo.update_evidence_analysis(
        evidence_id=video.id,
        target_id=target.id,
        raw_content=video.raw_content or "",
        extracted_facts={"source_kind": "video_caption_followup"},
        agent_observations=[],
    )
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={"source_kind": "social_profile"},
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied to me: haha, coffee is fine.",
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "证据权重提醒" in response
    assert "公开资料线索较多，但直接互动证据还少" not in response
    assert "已经有她对你本人的直接回应" in response
    assert "后续判断要优先看真实互动" in response
    assert "回复速度、是否主动延续" in response
    assert "公开资料仍可用来找话题和避雷" in response
    assert "证据：She replied to me: haha, coffee is fine." in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_prompts_feedback_when_latest_advice_has_no_outcome(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked if coffee next week works.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Coffee next week?",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "学习闭环" in response
    assert "最近建议还没有回传结果" in response
    assert "/feedback" in response
    assert "她怎么回、多久回、你实际发了哪版" in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_status_shows_target_boundaries_to_respect(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["she avoids workplace gossip"],
            boundaries_and_taboo=["avoid workplace gossip", "avoid pressure"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Keep it respectful and outside gossip.",
        ),
    )
    repo.update_target_profile(
        other_target.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            boundaries_and_taboo=["Other target boundary must not leak."],
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She avoids workplace gossip.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        strategy="Avoid gossip and keep it low pressure.",
        draft_natural="Let's keep it simple.",
    )
    runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "要尊重的目标边界：avoid workplace gossip; avoid pressure" in response
    assert (
        "边界提醒：这些是当前有证据支撑的谨慎点，不要硬推过去。"
    ) in response
    assert "Other target boundary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_status_shows_acknowledged_unknown_target_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "Douyin public profile",
                "what_happened_so_far": "no direct chat yet",
                "boundaries": "暂未发现明确边界/雷区",
            },
            preferences={"known_interests_status": "兴趣暂时不知道"},
            boundaries_and_taboo=[],
            match_assessment={"desired_next_step": "send a low-pressure opener"},
            current_strategy="Use public context lightly and wait for real replies.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "关系状态：target-a" in response
    assert "暂未知：兴趣暂时不知道；暂未发现明确边界/雷区" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_prompts_me_onboarding_when_user_profile_missing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "用户画像补充" in response
    assert "/me" in response
    assert "基础信息" in response
    assert "真实优势" in response
    assert "不能替你编身份、收入、状态或经历" in response
    assert "匹配基线边界：用户画像未建立" in response
    assert "匹配评估只能先看她的证据" in response
    assert "用 /me 补你的基础信息、真实优势、沟通风格和不能伪装的边界" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_prompts_user_profile_gaps_when_profile_is_thin(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and I do not know what my strengths are.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded baseline yet.",
            basic_facts={},
            dating_goals=[],
            communication_style=[],
            strengths=[],
            constraints=[],
            boundaries=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "用户画像补充" in response
    assert "/me 里还可以补" in response
    assert "基础信息" in response
    assert "恋爱目标" in response
    assert "真实优势" in response
    assert "别人夸过你什么" in response
    assert "稳定做成过什么" in response
    assert "朋友或同事关系里通常承担什么角色" in response
    assert "不能替你编优势、生活方式、限制或恋爱目标" in response
    assert "匹配基线边界：用户画像偏薄" in response
    assert "长期匹配和节奏判断会更保守" in response
    assert "基础信息；恋爱目标；沟通风格；真实优势" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_user_advantage_to_lean_on(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, steady, sincere, and looking for a serious relationship.",
        structured_profile=user_profile_payload(
            strengths=["steady", "sincere"],
            weaknesses=["over-explains when anxious"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied warmly but slowly.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=evidence.id,
        strategy="Use steady warmth instead of a flashy persona.",
        draft_natural="No rush, reply when you are free.",
    )
    runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "可以用上的真实优势：steady; sincere" in response
    assert (
        "优势提醒：用这些真实优势，不要编魅力、财富、身份或另一个人格。"
    ) in response
    assert (
        "优势转行动：把 steady; sincere 落到低压、具体、可验证的小动作里；"
        "不要用炫耀、硬撩或虚构身份推进。"
    ) in response
    assert (
        "自控转行动：你容易 over-explains when anxious；"
        "本轮只发一条短句，不长篇解释、不追问、不连续加码。"
    ) in response
    assert "需要留意：over-explains when anxious" not in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_status_shows_declined_income_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            strengths=["steady"],
            boundaries=["收入范围先不说"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "可以用上的真实优势：steady" in response
    assert "财务边界：不要用未披露的收入、资产、消费能力或身份地位做人设或推进关系。" in response
    assert llm.prompts == []


def test_runtime_status_omits_user_self_control_without_user_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, steady, sincere, and looking for a serious relationship.",
        structured_profile=user_profile_payload(
            personality_patterns=[],
            strengths=["steady", "sincere"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "可以用上的真实优势：steady; sincere" in response
    assert "自控转行动：" not in response
    assert llm.prompts == []


def test_runtime_status_shows_user_constraints_to_shape_pace(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, steady, and busy on weekdays.",
        structured_profile=user_profile_payload(
            strengths=["steady"],
            constraints=["busy weekdays"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "可以用上的真实优势：steady" in response
    assert "你的现实限制：busy weekdays" in response
    assert "节奏提醒：约会、回复和投入强度要落在这些现实限制里，不要硬撑或编生活状态。" in response
    assert llm.prompts == []


def test_runtime_status_shows_user_voice_to_preserve(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Keep the reply short and natural.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Use a short natural reply.",
        draft_natural="哈哈行，那我收着点。",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "The natural version sounded like the user.",
            "target_interest_delta": "unchanged",
            "voice_notes": ["Short, lightly self-deprecating replies fit."],
            "user_voice_sample": "哈哈行，那我收着点。",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent the natural one. It sounded like me.",
    )
    status_runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = status_runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "要保留的说话感觉：哈哈行，那我收着点。" in response
    assert "语气笔记：Short, lightly self-deprecating replies fit." in response
    assert (
        "语气提醒：后续草稿要贴近这个声音，避免通用 AI 味或戏剧化台词。"
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_status_shows_anti_ai_voice_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Use a short natural reply.",
        draft_natural="You are such a radiant soul.",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "The user rejected the draft style.",
            "target_interest_delta": "unchanged",
            "voice_notes": [],
            "user_voice_sample": None,
            "target_strategy_adjustment": None,
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I did not send it. It sounded too AI, robotic, and unlike me.",
    )
    status_runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = status_runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "语气边界：避免通用 AI 或机器人腔，后续草稿要更贴近你的自然表达。" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_brief_status_shows_user_voice_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Use a short natural reply.",
        draft_natural="You are such a radiant soul.",
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": "The user rejected the draft style.",
            "target_interest_delta": "unchanged",
            "voice_notes": [],
            "user_voice_sample": None,
            "target_strategy_adjustment": None,
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I did not send it. It sounded too AI, robotic, and unlike me.",
    )
    brief_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = brief_runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "语气边界：避免通用 AI 或机器人腔，后续草稿要更贴近你的自然表达。" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_status_shows_recent_feedback_learning_trend(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Keep the reply light.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Reply lightly.",
        draft_natural="Haha, fair.",
    )
    feedback_runtime, _feedback_llm = _runtime(conn, feedback_overrides={})
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed. That line felt like me.",
    )
    status_runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = status_runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "近期反馈趋势" in response
    assert "最近结果：She replied with a laugh and kept the thread open." in response
    assert (
        "结果依据：/feedback I sent natural. She laughed. That line felt like me."
        in response
    )
    assert "采用记录：版本=natural；已发送=是" in response
    assert "兴趣变化记录：升温 1 次" in response
    assert "策略学习：Keep the next reply light." in response
    assert (
        "反馈提醒：这些是真实互动结果，用来校准下一轮建议；"
        "不要把单次反馈当成长期结论。"
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_status_shows_recent_feedback_self_control_watch(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "warm after two light chats",
            },
            interest_signals=["she accepted a light coffee break"],
            hesitation_signals=["she became quieter after a direct invite"],
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={"fit": "possible but early"},
            current_strategy="Slow down and let her re-engage.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="user_feedback",
        summary="Other target explained too much and must not leak.",
        evidence_ids=[],
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )
    status_runtime, llm = _runtime(conn)

    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    response = status_runtime.handle_text(telegram_user_id=123, text="/status")
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "关系状态：target-a" in response
    assert (
        "自控提醒：近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。"
        in response
    )
    assert "近期自控风险：推进太快" in response
    assert (
        "自控依据：The user pushed too fast and she said it felt pressured."
        in response
    )
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_status_shows_recent_evidence_anchors_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_a.id)
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She laughed and said next week could work.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target evidence must not leak.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_prepare",
        summary="Planning a light coffee invitation.",
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_prepare",
        summary="Other target event must not leak.",
        evidence_ids=[evidence_b.id],
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="She is open to a low-pressure invitation.",
        confidence=0.68,
        evidence_id=evidence_a.id,
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="Other target insight must not leak.",
        confidence=0.8,
        evidence_id=evidence_b.id,
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=evidence_a.id,
        strategy="Invite without pressure.",
        draft_natural="Coffee next week?",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=evidence_b.id,
        strategy="Other target advice must not leak.",
        draft_natural="Other draft.",
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "证据锚点" in response
    assert "证据：She laughed and said next week could work." in response
    assert "事件：date_prepare: Planning a light coffee invitation." in response
    assert (
        "判断：She is open to a low-pressure invitation.（信心 0.68）"
        in response
    )
    assert "建议：Invite without pressure." in response
    assert "建议依据：She laughed and said next week could work." in response
    assert "Other target" not in response
    assert llm.prompts == []


def test_runtime_status_explains_judgment_basis_from_active_profile_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target_a.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["replies with humor", "accepted a light invitation"],
            hesitation_signals=["slow replies"],
            risk_summary="Avoid making the pace feel heavy.",
            open_questions=["Does she make time when invited concretely?"],
            current_strategy="Keep rapport warm and invite lightly.",
        ),
    )
    repo.update_target_profile(
        target_b.id,
        structured_profile=target_profile_payload(
            summary="Other target context must stay isolated.",
            interest_signals=["Other target interest must not leak."],
            hesitation_signals=["Other target hesitation must not leak."],
            risk_summary="Other target risk must not leak.",
            open_questions=["Other target question must not leak."],
        ),
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "判断依据" in response
    assert "投入：阶段=warming；兴趣信号=2；犹豫信号=1" in response
    assert "兴趣信号：replies with humor; accepted a light invitation" in response
    assert "犹豫信号：slow replies" in response
    assert "风险：Avoid making the pace feel heavy." in response
    assert "待确认问题：Does she make time when invited concretely?" in response
    assert "Other target" not in response
    assert llm.prompts == []


def test_runtime_status_shows_investment_signal_layer_from_direct_chat(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have a direct chat with scheduling movement.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=[],
            current_strategy="Keep the invite low pressure.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=(
            "她说这周不行，但下周三晚上可以；"
            "她还主动问我周末一般会做什么。"
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "主动延续：1 条" in response
    assert "替代方案/具体时间：1 条" in response
    assert "建议状态：inviting（只读建议，不自动改档案）" in response
    assert "这些是真实互动信号，权重大于公开资料和主观猜测" in response
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.WARMING
    assert llm.prompts == []


def test_runtime_status_shows_reopened_boundary_timeline(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "关系状态：target-a" in response
    assert "关系边界时间线" in response
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in response
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in response
    assert "这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。" in response
    assert "Other target" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_target_profile_depth_guardrail(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案深度：thin" in response
    assert "深度约束：避免长期匹配、隐藏雷区或深度画像判断" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_ready_target_profile_action_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "met through a friend",
                "current_status": "we have chatted twice",
            },
            interest_signals=["she asked about coffee next week"],
            preferences={"topics": ["coffee"]},
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={
                "desired_next_step": "offer one low-pressure coffee window",
            },
            current_strategy="Offer one low-pressure coffee window.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "对象档案深度：ready_for_strategy" in response
    assert "深度约束：可用于策略；长期判断仍要随新证据更新" in response
    assert (
        "策略动作约束：可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
        "不要写操控、施压或单向追逐的话术。"
        in response
    )
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_builds_structured_investment_signal_summary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=(
            "她说这周不行，但下周三晚上可以；"
            "她还主动问我周末一般会做什么。"
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)

    summary = runtime._investment_signal_summary(
        repo.list_evidence_for_target(target.id)
    )

    assert summary.has_signals is True
    assert summary.initiative_count == 1
    assert summary.alternative_count == 1
    assert summary.no_reply_count == 0
    assert summary.resource_count == 0
    assert summary.polite_low_info_count == 0
    assert summary.no_alternative_count == 0
    assert summary.rejection_count == 0
    assert summary.suggested_stage is RelationshipStage.INVITING
    assert summary.lines[:2] == [
        "主动延续：1 条",
        "替代方案/具体时间：1 条",
    ]


def test_runtime_investment_summary_treats_vague_next_time_as_no_alternative(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She replied after a coffee date but did not give a concrete plan.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["vague next-time deferral after coffee"],
            current_strategy="Do not chase the vague deferral; wait for concrete initiative.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 最近忙，下次吧。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    summary = runtime._investment_signal_summary(
        repo.list_evidence_for_target(target.id)
    )
    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert summary.has_signals is True
    assert summary.alternative_count == 0
    assert summary.no_alternative_count == 1
    assert summary.suggested_stage is RelationshipStage.COOLING
    assert "无替代方案/未落具体安排：1 条" in summary.lines
    assert "替代方案/具体时间：1 条" not in summary.lines
    assert "投入信号层" in response
    assert "无替代方案/未落具体安排：1 条" in response
    assert "替代方案/具体时间：1 条" not in response
    assert llm.prompts == []


def test_runtime_status_shows_no_reply_as_cooling_investment_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have a direct invite with no follow-up yet.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["no reply after invitation"],
            current_strategy="Stop adding pressure and wait for a clearer signal.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她已经两天没回复我的邀约，也没有给替代时间。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "回复降温/未回：1 条" in response
    assert "建议状态：cooling（只读建议，不自动改档案）" in response
    assert "先降压，不要连续追加消息；等她给出更清楚的回应或替代方案" in response
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.WARMING
    assert llm.prompts == []


def test_runtime_brief_status_is_concise_and_read_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have a direct invite with no follow-up yet.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["no reply after invitation"],
            current_strategy="Stop adding pressure and wait for a clearer signal.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她已经两天没回复我的邀约，也没有给替代时间。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "状态速览：target-a" in response
    assert "建议状态：cooling（只读建议，不自动改档案）" in response
    assert "投入信号：回复降温/未回：1 条；无替代方案/未落具体安排：1 条" in response
    assert "下一步：" in response
    assert "证据锚点" not in response
    assert "长期记忆摘要" not in response
    assert llm.prompts == []
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "memory_transactions") == 0


def test_runtime_brief_status_shows_public_profile_date_prepare_pending_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": other_target.id,
            "original_text": "Other target pending date prep must not leak.",
            "public_profile_boundary": True,
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "状态速览：target-a" in response
    assert "待补约会准备：先补她对你本人的直接回应，再合并约会准备。" in response
    assert "公开资料只适合找话题和避雷" in response
    assert "Other target pending date prep must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_vague_post_date_continuity_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee after work and she said maybe next time.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee was warm but still a single meeting.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 最近忙，下次吧。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "约后：模糊延后，未落具体安排" in response
    assert "不要当明确推进" in response
    assert "约后：具体安排" not in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_brief_status_shows_concrete_post_date_continuity_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee after work and she asked about the weekend.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee was warm but still early.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "状态速览：target-a" in response
    assert "约后：具体安排；可稍积极，但仍不是长期结论。" in response
    assert "约后：模糊延后" not in response
    assert llm.prompts == []


def test_runtime_brief_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "附件会先进入这个待建档草稿" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_resource_request_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="The chat includes a concrete request for money.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["asks for money before reciprocal context is clear"],
            current_strategy="Keep boundaries clear and do not solve with money.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "判断置信度：谨慎；资源/帮忙请求不能当投入证据" in response
    assert "资源/帮忙请求：1 条" in response
    assert "资源/帮忙请求不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_emotional_support_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她找我倾诉工作压力，还一直吐槽前任，但没有关心我的情况。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "情绪支持请求：1 条" in response
    assert "情绪支持边界：" in response
    assert "倾诉/吐槽/要安慰不是亲密或投入证据" in response
    assert "不要用情绪价值换关系推进" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_control_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她经常查岗，让我报备行程，还不让我和异性聊天。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "控制/占有信号：1 条" in response
    assert "控制边界：" in response
    assert "查岗、要求报备、限制社交或看手机不是健康亲密或投入证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_jealousy_attribution_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她提到最近有人追她，也聊到前任，像是在刺激我吃醋。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "吃醋归因信号：1 条" in response
    assert "吃醋归因边界：" in response
    assert "提到前任、其他男生或有人追她不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_sexualized_hint_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她跟我开黄腔，还说我身材不错。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "性/身体信号：1 条" in response
    assert "性/身体边界：" in response
    assert "开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_reopened_boundary_timeline_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert (
        "关系边界：边界后重开，已有 2 条私人主动延续；"
        "可低压回应，但不是稳定吸引或长期匹配结论。"
    ) in response
    assert "Other target" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []
    assert llm.feedback_prompts == []


def test_runtime_brief_status_shows_target_profile_source_coverage(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a1 = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She prefers low-pressure plans.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target evidence must not count.",
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="She left the scheduling window open.",
        confidence=0.72,
        evidence_id=evidence_a1.id,
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="Other target insight must not count.",
        confidence=0.82,
        evidence_id=evidence_b.id,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案来源：最近证据 2 条；判断 1 条" in response
    assert "Other target evidence must not count." not in response
    assert "Other target insight must not count." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_latest_target_profile_update_audit_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target profile update evidence must not leak.",
    )
    repo.add_target_profile_update(
        target_id=target_b.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_b.id],
    )
    repo.add_target_profile_update(
        target_id=target_a.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_a.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert (
        "最近画像依据：chat_text｜"
        "She asked about my weekend and accepted a coffee break."
    ) in response
    assert "Other target profile update evidence" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_public_profile_update_boundary_after_calibration(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    update_runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They only have public Douyin profile clues so far.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "interest_signals": [
                "她主页喜欢咖啡和旅行，说明她会被我这种慢热稳定的人吸引。",
            ],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee", "travel"]},
            "boundaries_and_taboo": [
                "她真正的雷区是不能接受慢热的人。",
            ],
            "match_assessment": {
                "fit": "高度适合长期发展",
                "hidden_taboo": "不能接受慢热",
            },
            "risk_summary": "公开主页已经能判断她适合长期匹配。",
            "evidence_refs": ["current_input"],
        },
    )
    current_text = (
        "补充档案：我在抖音刷到她，她公开主页里有咖啡、旅行和书店，"
        "我们还没有私聊。"
    )
    update_runtime.handle_text(telegram_user_id=123, text=current_text)
    brief_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = brief_runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "状态速览：target-a" in response
    assert "最近画像依据：chat_text" in response
    assert current_text in response
    assert (
        "最近画像依据边界：公开资料只能作为开场和偏好线索，"
        "不能支撑长期匹配或隐藏雷区结论。"
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_target_profile_depth_guardrail(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案深度：thin" in response
    assert "深度约束：避免长期匹配、隐藏雷区或深度画像判断" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_ready_target_profile_action_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "met through a friend",
                "current_status": "we have chatted twice",
            },
            interest_signals=["she asked about coffee next week"],
            preferences={"topics": ["coffee"]},
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={
                "desired_next_step": "offer one low-pressure coffee window",
            },
            current_strategy="Offer one low-pressure coffee window.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "对象档案深度：ready_for_strategy" in response
    assert "深度约束：可用于策略；长期判断仍要随新证据更新" in response
    assert (
        "策略动作约束：可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
        "不要写操控、施压或单向追逐的话术。"
        in response
    )
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_acknowledged_unknown_target_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "Douyin public profile",
                "what_happened_so_far": "no direct chat yet",
                "boundaries": "暂未发现明确边界/雷区",
            },
            preferences={"known_interests_status": "兴趣暂时不知道"},
            boundaries_and_taboo=[],
            match_assessment={"desired_next_step": "send a low-pressure opener"},
            current_strategy="Use public context lightly and wait for real replies.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "暂未知：兴趣暂时不知道；暂未发现明确边界/雷区" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_thin_target_profile_maturity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have only one thin public-profile clue.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={"how_met": "saw her public Douyin profile"},
            interest_signals=[],
            hesitation_signals=[],
            preferences={},
            boundaries_and_taboo=[],
            match_assessment={},
            current_strategy="Ask for direct-chat context before judging.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "对象档案：信息很薄" in response
    assert "下一条最该补：到目前发生了什么" in response
    assert "直接回复这些事实，我会合并进当前对象档案。" in response
    assert "深度判断先保守" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_compact_public_evidence_weight(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "状态速览：target-a" in response
    assert "投入信号：暂无直接投入信号" in response
    assert "证据权重：公开资料线索较多，但直接互动证据还少。" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_prioritizes_direct_evidence_after_public_profile(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Public profile clues are available but direct interaction is missing.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "bookstores"]},
            "match_assessment": {"desired_next_step": "send a low-pressure opener"},
            "current_strategy": "Open with the coffee clue lightly.",
            "evidence_refs": ["current_input"],
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我在抖音刷到她，她公开主页有咖啡和书店，我们还没有私聊。",
    )
    brief_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = brief_runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "证据缺口：女方直接互动 0 条" in response
    assert "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。" in response
    assert "公开资料只适合找话题和避雷" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_compact_evidence_type_layers(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied directly and asked about coffee.",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她是不是只是礼貌回复我？我是不是没戏了？",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "状态速览：target-a" in response
    assert "证据层：直聊/公开/主观" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_prompts_feedback_when_latest_advice_has_no_outcome(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked if coffee next week works.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Coffee next week?",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "学习闭环" in response
    assert "最近建议还没有回传结果" in response
    assert "/feedback" in response
    assert "她怎么回、多久回、你实际发了哪版" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_recent_feedback_trend_after_completed_feedback(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Use a short natural reply.",
        draft_natural="哈哈行，那我收着点。",
    )
    repo.set_active_target(123, target.id)
    feedback_runtime, _feedback_llm = _runtime(conn, feedback_overrides={})
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I sent natural. She laughed. That line felt like me.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "近期反馈趋势" in response
    assert "最近结果：She replied with a laugh and kept the thread open." in response
    assert (
        "结果依据：/feedback I sent natural. She laughed. That line felt like me."
        in response
    )
    assert "采用记录：版本=natural；已发送=是" in response
    assert "兴趣变化记录：升温 1 次" in response
    assert "策略学习：Keep the next reply light." in response
    assert "反馈提醒：这些是真实互动结果" in response
    assert "最近建议还没有回传结果" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_active_target_memory_summary_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Recent events: user_feedback: She laughed and kept the thread open."
        ),
        covered_event_ids=[1, 2],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content="Other target rolling summary must not leak.",
        covered_event_ids=[3],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }
    assert "长期记忆摘要" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "对象：target-a" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "近期事件：user_feedback: She laughed and kept the thread open." in response
    assert "Rolling target summary" not in response
    assert "Profile:" not in response
    assert "Recent events:" not in response
    assert "Other target rolling summary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_strength_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "strength_action: convert user strengths into low-pressure concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Strength calibration layer:\n"
            "strength_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "长期记忆摘要" in response
    assert "优势记忆：" in response
    assert "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in response
    assert "Strength calibration layer:" not in response
    assert "strength_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_voice_style_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。\n"
            "voice_style_action: keep next drafts short, plain, and close to the user's natural voice\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "长期记忆摘要" in response
    assert "语气记忆：" in response
    assert "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in response
    assert "Voice style calibration layer:" not in response
    assert "voice_style_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_reality_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: warming\n"
            "Current strategy: Keep rapport low-pressure.\n"
            "Profile: She likes calm practical messages.\n"
            "Self-control layer:\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Reality calibration layer:\n"
            "reality_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[2],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "长期记忆摘要" in response
    assert "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_profile_conflict_reality_calibration_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Reality calibration layer:\n"
            "reality_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[2],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "长期记忆摘要" in response
    assert "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_pending_feedback_detail_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target pending trigger must not leak.",
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Saturday afternoon coffee works for me.",
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other pending strategy must not leak.",
        draft_natural="Other pending draft must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "学习闭环：最近建议还没有回传结果。" in response
    assert "待反馈建议：策略：Offer one specific coffee window." in response
    assert "自然稿：Saturday afternoon coffee works for me." in response
    assert (
        "待反馈建议：策略：Offer one specific coffee window."
        "；自然稿：Saturday afternoon coffee works for me."
        "；依据：She asked whether we can try coffee this weekend."
        in response
    )
    assert "Other pending strategy must not leak." not in response
    assert "Other pending draft must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_latest_advice_outcome_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    trigger_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    trigger_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target trigger must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=trigger_a.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Saturday afternoon coffee works for me.",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=trigger_b.id,
        strategy="Other outcome strategy must not leak.",
        draft_natural="Other outcome draft must not leak.",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "natural",
            1,
            "She laughed and asked which day works.",
            advice_a,
        ),
    )
    conn.execute(
        """
        UPDATE advice_records
        SET user_selected_variant = ?,
            user_sent = ?,
            outcome_summary = ?
        WHERE id = ?
        """,
        (
            "progressive",
            1,
            "Other target outcome must not leak.",
            advice_b,
        ),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "最近建议成效" in response
    assert "Offer one specific coffee window." in response
    assert "Saturday afternoon coffee works for me." in response
    assert "natural" in response
    assert "She laughed and asked which day works." in response
    assert "Other outcome strategy must not leak." not in response
    assert "Other outcome draft must not leak." not in response
    assert "Other target outcome must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_active_memory_layers_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am steady and direct.",
        structured_profile=user_profile_payload(
            strengths=["steady"],
            constraints=["busy weekdays"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She replied haha and asked about coffee.",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target context must not leak.",
    )
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked whether next week works.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Next week works for me too.",
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Recent events: chat_text: She asked about coffee."
        ),
        covered_event_ids=[1],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "user_profile",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "只读：这页不会写入新记忆。" in response
    assert "用户画像：可用优势：steady" in response
    assert "你的边界：no fake wealth or status" in response
    assert "当前对象：target-a" in response
    assert "证据层：直聊" in response
    assert "学习闭环：最近建议还没有回传结果。" in response
    assert "长期记忆摘要" in response
    assert "记忆来源：覆盖事件 1 条" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "Other target context must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_strength_calibration_memory_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "strength_action: convert user strengths into low-pressure concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Strength calibration layer:\n"
            "strength_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "只读：这页不会写入新记忆。" in response
    assert "长期记忆摘要" in response
    assert "优势记忆：" in response
    assert "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。" in response
    assert "Strength calibration layer:" not in response
    assert "strength_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_voice_style_calibration_memory_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: 已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。\n"
            "voice_style_action: keep next drafts short, plain, and close to the user's natural voice\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Voice style calibration layer:\n"
            "voice_style_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[1],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "只读：这页不会写入新记忆。" in response
    assert "长期记忆摘要" in response
    assert "语气记忆：" in response
    assert "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。" in response
    assert "Voice style calibration layer:" not in response
    assert "voice_style_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_public_profile_evidence_maturity_gap_without_writing(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Public profile clues are available but direct interaction is missing.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "preferences": {"topics": ["coffee", "bookstores"]},
            "match_assessment": {"desired_next_step": "send a low-pressure opener"},
            "current_strategy": "Open with the coffee clue lightly.",
            "evidence_refs": ["current_input"],
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我在抖音刷到她，她公开主页有咖啡和书店，我们还没有私聊。",
    )
    context_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = context_runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "证据层：公开/主观" in response
    assert "证据成熟度缺口" in response
    assert "女方直接互动证据：0 条" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入。" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_public_profile_strategy_level_without_writing(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her public profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target direct interaction must not affect context.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    expected = (
        "策略层级：公开资料层；只做低压开场、话题和避雷，"
        "先补她对你本人的真实回应。"
    )
    assert expected in response
    assert "证据成熟度缺口" in response
    assert "Other target direct interaction must not affect context" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_reality_calibration_memory_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Stage: warming\n"
            "Current strategy: Keep rapport low-pressure.\n"
            "Profile: She likes calm practical messages.\n"
            "Self-control layer:\n"
            "calibration_note: 当前输入含有没回/解释/追问信号，已把草稿压成一条低压短句。\n"
            "Strength calibration layer:\n"
            "strength_calibration_note: 把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Reality calibration layer:\n"
            "reality_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[2],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "只读：这页不会写入新记忆。" in response
    assert "长期记忆摘要" in response
    assert "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_profile_conflict_reality_calibration_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target.id)
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Reality calibration layer:\n"
            "reality_calibration_note: 不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。\n"
            "reality_action: keep drafts grounded in disclosed facts and low-cost concrete actions\n"
            "Recent events: none recorded"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=other_target.id,
        content=(
            "Reality calibration layer:\n"
            "reality_calibration_note: other target note must not leak."
        ),
        covered_event_ids=[2],
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "只读：这页不会写入新记忆。" in response
    assert "长期记忆摘要" in response
    assert "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。" in response
    assert "Reality calibration layer:" not in response
    assert "reality_calibration_note:" not in response
    assert "other target note must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_deep_judgment_confidence_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have baseline context but no direct reply evidence yet.",
            relationship_stage=RelationshipStage.WARMING.value,
            relationship_context={
                "how_met": "offline colleague",
                "current_status": "light warm context from shared setting",
                "sensitive_context": "shared workplace, avoid gossip pressure",
            },
            interest_signals=["she seems relaxed in shared settings"],
            hesitation_signals=["no one-on-one direct reply evidence yet"],
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            boundaries_and_taboo=["avoid workplace gossip and pressure"],
            match_assessment={
                "fit": "possible but not verified",
                "desired_next_step": "wait for direct interaction",
            },
            risk_summary="No direct interaction evidence yet.",
            open_questions=["How does she respond to him directly?"],
            current_strategy="Collect direct reply evidence first.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert (
        "判断置信度：暂定；当前缺少她对你本人的直接互动证据，"
        "不能把档案字段当成长期匹配结论。"
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_target_profile_source_coverage_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a1 = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She prefers low-pressure plans.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target evidence must not count.",
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="She left the scheduling window open.",
        confidence=0.72,
        evidence_id=evidence_a1.id,
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="Other target insight must not count.",
        confidence=0.82,
        evidence_id=evidence_b.id,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案来源：最近证据 2 条；判断 1 条" in response
    assert "Other target evidence must not count." not in response
    assert "Other target insight must not count." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_active_target_post_date_quality_without_writing(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="offline")
    target_b = repo.create_target(alias="target-b", source="telegram")

    review_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="We had coffee after work and she said maybe next time.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee stayed polite and light.",
        evidence_ids=[review_a.id],
    )
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 最近忙，下次吧。",
    )

    review_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="Other target had a coffee date.",
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Other target confirmed another meetup.",
        evidence_ids=[review_b.id],
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )

    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "当前对象：target-a" in response
    assert "约后：模糊延后，未落具体安排；不要当明确推进。" in response
    assert "约后：具体安排" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_resource_boundary_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target asked for money and must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "投入信号层" in response
    assert "资源/帮忙请求：1 条" in response
    assert "这不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert "Other target asked for money" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_reopened_boundary_timeline_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "关系边界时间线" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in response
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in response
    assert "这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。" in response
    assert "Other target" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []
    assert llm.feedback_prompts == []


def test_runtime_context_panel_shows_target_profile_depth_guardrail_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案深度：thin" in response
    assert "深度约束：避免长期匹配、隐藏雷区或深度画像判断" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_ready_target_profile_action_boundary_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "met through a friend",
                "current_status": "we have chatted twice",
            },
            interest_signals=["she asked about coffee next week"],
            preferences={"topics": ["coffee"]},
            boundaries_and_taboo=["avoid pressure"],
            match_assessment={
                "desired_next_step": "offer one low-pressure coffee window",
            },
            current_strategy="Offer one low-pressure coffee window.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "对象档案深度：ready_for_strategy" in response
    assert "深度约束：可用于策略；长期判断仍要随新证据更新" in response
    assert (
        "策略动作约束：可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
        "不要写操控、施压或单向追逐的话术。"
        in response
    )
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_acknowledged_unknowns_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "Douyin public profile",
                "what_happened_so_far": "no direct chat yet",
                "boundaries": "暂未发现明确边界/雷区",
            },
            preferences={"known_interests_status": "兴趣暂时不知道"},
            boundaries_and_taboo=[],
            match_assessment={"desired_next_step": "send a low-pressure opener"},
            current_strategy="Use public context lightly and wait for real replies.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "只读：这页不会写入新记忆。" in response
    assert "暂未知：兴趣暂时不知道；暂未发现明确边界/雷区" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_context_audit_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I usually answer in short, warm lines.",
        structured_profile=user_profile_payload(
            communication_style=["Short and warm."],
            strengths=["steady"],
            constraints=["busy weekdays"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked whether next week works.",
    )
    outcome = repo.add_evidence(
        target_id=target.id,
        source_type="user_feedback",
        raw_content="She smiled after I sent the light invite.",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target audit context must not leak.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Next week works for me too.",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET outcome_summary = ?,
            outcome_evidence_id = ?
        WHERE id = ?
        """,
        ("She smiled and kept the thread open.", outcome.id, advice_id),
    )
    conn.commit()
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content="Profile: She likes warm playful banter.",
        covered_event_ids=[1],
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="user_feedback",
        summary="The user pushed too fast and she said it felt pressured.",
        evidence_ids=[trigger.id],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "user_profile",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文审计" in response
    assert "对象范围：仅当前对象 target-a" in response
    assert "prompt 层：证据/长期记忆/待反馈/自控/语气/关系边界时间线" in response
    assert "派生上下文边界：长期记忆/最近建议成效只用于校准，不作为新证据引用" in response
    assert "证据链：建议=有；结果=有" in response
    assert "近期反馈趋势" in response
    assert "最近结果：She smiled and kept the thread open." in response
    assert "结果依据：She smiled after I sent the light invite." in response
    assert "采用记录：版本=未知；已发送=未知" in response
    assert "写入：只读，不写记忆" in response
    assert "Other target audit context must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_latest_profile_update_audit_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="She asked about my weekend and accepted a coffee break.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target profile update evidence must not leak.",
    )
    repo.add_target_profile_update(
        target_id=target_b.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_b.id],
    )
    repo.add_target_profile_update(
        target_id=target_a.id,
        task="ordinary_advice",
        evidence_refs=["current_input"],
        evidence_ids=[evidence_a.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "上下文面板" in response
    assert "最近画像依据" in response
    assert "更新任务：ordinary_advice" in response
    assert "画像依据：chat_text" in response
    assert "She asked about my weekend and accepted a coffee break." in response
    assert "Other target profile update evidence" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_user_voice_layer_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "哈哈行，那我收着点。",
        structured_profile=user_profile_payload(
            communication_style=["Short, lightly self-deprecating replies fit."],
            strengths=["steady"],
            constraints=["busy weekdays"],
            boundaries=["no fake wealth or status"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "user_profile",
            "user_profile_evidence",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "用户画像来源：画像证据 1 条" in response
    assert "用户语气层" in response
    assert "要保留的说话感觉：哈哈行，那我收着点。" in response
    assert "语气笔记：Short, lightly self-deprecating replies fit." in response
    assert "语气提醒：后续草稿要贴近这个声音，避免通用 AI 味或戏剧化台词。" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_pending_context_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={"missing_fields": ["strengths", "constraints"]},
    )
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={
            "target_id": target.id,
            "alias": target.alias,
            "missing_fields": ["how_met", "desired_next_step"],
        },
    )
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={
            "target_id": other_target.id,
            "alias": other_target.alias,
            "missing_fields": ["known_interests"],
            "note": "Other target pending context must not leak.",
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "待补充" in response
    assert "用户画像：状态：待补充" in response
    assert "缺口：真实优势：后续建议要放大的优点" in response
    assert "现实限制：时间、金钱、生活方式、距离或精力限制" in response
    assert "示例：/me 我在深圳，做后端，平时偏慢热" in response
    assert "回复前缀：补用户：" in response
    assert "下一步：用 /me <补充信息> 继续补画像" in response
    assert "边界：只读查看，不会写入新记忆" in response
    assert "对象档案：状态：待补充" in response
    assert "缺口：你们怎么认识的，不只是在哪个平台看到她" in response
    assert "你希望下一步做什么：破冰、延续聊天、邀约、观察还是先停一停" in response
    assert "示例：她是我同事，见过 3 次，目前只聊过工作" in response
    assert "回复前缀：补对象：" in response
    assert "下一步：直接回复这些事实，我会合并进当前对象档案" in response
    assert "Other target pending context must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_pending_strength_discovery_gap_without_writing(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and still figuring out my strengths.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded strength evidence yet.",
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "pending_actions",
            "memory_transactions",
            "advice_records",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    expected = (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    )
    assert expected in response
    assert "用户画像：状态：待补充" in response
    assert "缺口：真实优势：后续建议要放大的优点" in response
    assert "Private user profile text must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_event_pending_actions_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    for action_type in [
        "date_prepare_clarification",
        "date_review_clarification",
        "video_caption_followup",
    ]:
        repo.create_pending_action(
            action_type=action_type,
            payload={"target_id": target.id, "original_text": f"{action_type} thin"},
        )
        repo.create_pending_action(
            action_type=action_type,
            payload={
                "target_id": other_target.id,
                "original_text": f"Other target {action_type} must not leak.",
            },
        )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "约会准备：状态：待补充" in response
    assert "缺口：补充时间地点、关系阶段、她的偏好或雷区、你的目标" in response
    assert "示例：周六下午咖啡，刚认识两周，她喜欢安静" in response
    assert "回复前缀：补约会：" in response
    assert "下一步：直接回复这些细节，我会合并到这次约会准备里" in response
    assert "约会复盘：状态：待补充" in response
    assert "缺口：补充见面过程、她的反应、你的感受和下一步困惑" in response
    assert "示例：见面 1 小时，她主动问了我的周末" in response
    assert "回复前缀：补复盘：" in response
    assert "下一步：直接回复这些细节，我会合并到这次复盘里" in response
    assert "视频说明：状态：待补充" in response
    assert "缺口：补充可见文字、评论、她的回应或关键场景" in response
    assert "示例：只描述视频可见内容、字幕、评论和她的回应" in response
    assert "回复前缀：补视频：" in response
    assert "下一步：直接回复视频里的可见文字、评论或关键场景" in response
    assert "边界：只读查看，不会写入新记忆" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_public_profile_date_prepare_direct_interaction_gap(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": other_target.id,
            "original_text": "Other target public profile date prep must not leak.",
            "public_profile_boundary": True,
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "我还没和她私聊，只看到她主页喜欢咖啡和旅行，"
            "想约她周六喝咖啡，帮我准备约会。"
        ),
    )
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "约会准备：状态：待补充" in response
    assert "缺口：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘" in response
    assert "示例：她刚回复我说周六下午可以，还反问去哪家店" in response
    assert "回复前缀：补约会：" in response
    assert "下一步：先补她对你本人的直接回应；有真实互动后再合并约会准备" in response
    assert "补充时间地点、关系阶段、她的偏好或雷区、你的目标" not in response
    assert "Other target public profile date prep must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_pending_target_creation_without_leaking_payload(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    attachment_path = tmp_path / "profile.png"
    original_text = "这是新认识的女生，帮我建档。她是我同事。"
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": original_text,
            "pending_attachment": {
                "message_type": "telegram_photo",
                "attachment_path": str(attachment_path),
                "caption": "profile screenshot",
            },
        },
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "待补充" in response
    assert "新对象建档：状态：等待对象代号" in response
    assert "资料：已有文字背景；已有图片；已有附件附注" in response
    assert "示例：给她一个你能识别的代号，比如 咖啡女生，不要写真名" in response
    assert "下一步：直接回复代号可完成建档" in response
    assert "取消：/cancel 可取消这个草稿" in response
    assert "边界：只读查看，不会写入新记忆" in response
    assert "当前对象：未选择" in response
    assert original_text not in response
    assert str(attachment_path) not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_counts_pending_target_creation_text_supplements(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    original_text = "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。"
    supplemental_text = "补充一下：她评论区回复别人说最近喜欢轻松聊天。"
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": original_text,
            "pending_texts": [supplemental_text],
        },
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    assert "新对象建档：状态：等待对象代号；资料：已有文字背景；已有文字补充 1 段" in response
    assert original_text not in response
    assert supplemental_text not in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_labels_pending_target_creation_video(conn, tmp_path):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    attachment_path = tmp_path / "douyin.mp4"
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "pending_attachment": {
                "message_type": "telegram_video",
                "attachment_path": str(attachment_path),
                "caption": None,
            },
        },
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    assert "新对象建档：状态：等待对象代号；资料：已有视频" in response
    assert "已有图片" not in response
    assert str(attachment_path) not in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_counts_multiple_pending_target_creation_attachments(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    first_path = tmp_path / "profile-notes.txt"
    second_path = tmp_path / "comment-notes.txt"
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "pending_attachments": [
                {
                    "message_type": "telegram_document",
                    "attachment_path": str(first_path),
                    "caption": "profile notes",
                },
                {
                    "message_type": "telegram_document",
                    "attachment_path": str(second_path),
                    "caption": "comment notes",
                },
            ],
            "pending_attachment": {
                "message_type": "telegram_document",
                "attachment_path": str(second_path),
                "caption": "comment notes",
            },
        },
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    assert "新对象建档：状态：等待对象代号；资料：已有附件 2 份；已有附件附注" in response
    assert str(first_path) not in response
    assert str(second_path) not in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_labels_mixed_pending_target_creation_media(
    conn,
    tmp_path,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    photo_path = tmp_path / "profile.jpg"
    video_path = tmp_path / "intro.mp4"
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "pending_attachments": [
                {
                    "message_type": "telegram_photo",
                    "attachment_path": str(photo_path),
                    "caption": "profile screenshot",
                },
                {
                    "message_type": "telegram_video",
                    "attachment_path": str(video_path),
                    "caption": None,
                },
            ],
            "pending_attachment": {
                "message_type": "telegram_video",
                "attachment_path": str(video_path),
                "caption": None,
            },
        },
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    assert "新对象建档：状态：等待对象代号；资料：已有多种媒体 2 份；已有附件附注" in response
    assert "已有视频 2 份" not in response
    assert "已有图片 2 份" not in response
    assert str(photo_path) not in response
    assert str(video_path) not in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_panel_shows_active_target_evidence_anchors_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    active_evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked whether we can try coffee this weekend.",
    )
    other_evidence = repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target evidence must not leak into context anchors.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_prepare",
        summary="Planning a low pressure coffee meetup.",
        evidence_ids=[active_evidence.id],
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="date_prepare",
        summary="Other target event must not leak.",
        evidence_ids=[other_evidence.id],
    )
    _insert_insight(
        conn,
        target_id=target.id,
        claim="She is open to a concrete low pressure plan.",
        confidence=0.64,
        evidence_id=active_evidence.id,
    )
    _insert_insight(
        conn,
        target_id=other_target.id,
        claim="Other target insight must not leak.",
        confidence=0.9,
        evidence_id=other_evidence.id,
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=active_evidence.id,
        strategy="Offer one specific coffee window.",
        draft_natural="Weekend coffee works for me.",
    )
    _insert_advice(
        conn,
        target_id=other_target.id,
        trigger_evidence_id=other_evidence.id,
        strategy="Other target advice must not leak.",
        draft_natural="Other target draft.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/context")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "证据锚点" in response
    assert "证据：She asked whether we can try coffee this weekend." in response
    assert "事件：date_prepare: Planning a low pressure coffee meetup." in response
    assert "判断：She is open to a concrete low pressure plan.（信心 0.64）" in response
    assert "建议：Offer one specific coffee window." in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_brief_status_shows_recent_feedback_self_control_watch(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["she replied warmly"],
            hesitation_signals=["she slowed down after pressure"],
            boundaries_and_taboo=["avoid pressure"],
            current_strategy="Back off and keep the next move small.",
        ),
    )
    repo.set_active_target(123, target.id)
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She became quieter after a direct invite.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Pause the direct invite and keep the next message light.",
        draft_natural="No rush, we can see next week.",
    )
    repo.add_interaction_event(
        target_id=other_target.id,
        event_type="user_feedback",
        summary="Other target explained too much and must not leak.",
        evidence_ids=[],
    )
    feedback_runtime, _feedback_llm = _runtime(
        conn,
        feedback_overrides={
            "outcome_summary": (
                "The user pushed too fast and she said it felt pressured."
            ),
            "target_interest_delta": "decreased",
            "voice_notes": ["Recent feedback shows pressure risk."],
            "user_voice_sample": "I pushed too fast and she felt pressured.",
        },
    )
    feedback_runtime.handle_text(
        telegram_user_id=123,
        text="/feedback I pushed too fast and she felt pressured.",
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "自控提醒：近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。" in response
    assert "近期自控风险：推进太快" in response
    assert "Other target" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.feedback_prompts == []


def test_runtime_brief_status_prompts_me_when_user_profile_missing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "用户画像：未建立" in response
    assert "/me" in response
    assert "不能替你编身份、收入、状态或经历" in response
    assert "匹配基线：缺你的画像，长期判断先保守。" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0
    assert _table_count(conn, "memory_transactions") == 0


def test_runtime_brief_status_summarizes_thin_user_profile_gaps(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and I do not know what my strengths are.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded baseline yet.",
            basic_facts={},
            dating_goals=[],
            communication_style=[],
            strengths=[],
            constraints=[],
            boundaries=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "用户画像：偏薄" in response
    assert "/me 还可以补：基础信息；恋爱目标；沟通风格；真实优势" in response
    assert "不能替你编优势、生活方式、限制或恋爱目标" in response
    assert "匹配基线：你的画像偏薄，长期判断先保守。" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "memory_transactions") == 0


def test_runtime_brief_and_status_show_pending_strength_discovery_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and still figuring out my strengths.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded strength evidence yet.",
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "pending_actions",
            "memory_transactions",
            "advice_records",
        ]
    }

    brief = runtime.handle_text(telegram_user_id=123, text="/brief")
    status = runtime.handle_text(telegram_user_id=123, text="/status")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    expected = (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    )
    assert expected in brief
    assert expected in status
    assert "Private user profile text must not leak" not in brief
    assert "Private user profile text must not leak" not in status
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_brief_status_shows_user_strengths_when_profile_is_usable(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, steady, sincere, and looking for a serious relationship.",
        structured_profile=user_profile_payload(
            strengths=["steady", "sincere"],
            weaknesses=["over-explains when anxious"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "可用优势：steady; sincere" in response
    assert "优势打法：用 steady; sincere 做低压、具体、真实的推进；不要编人设或硬撩。" in response
    assert "控制点：容易 over-explains when anxious；只发一条短句，别解释加码。" in response
    assert "用户画像：偏薄" not in response
    assert "用户画像：未建立" not in response
    assert "匹配基线：" not in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "memory_transactions") == 0


def test_runtime_brief_status_omits_self_control_without_user_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29, steady, sincere, and looking for a serious relationship.",
        structured_profile=user_profile_payload(
            personality_patterns=[],
            strengths=["steady", "sincere"],
            weaknesses=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They have warm but still early rapport.",
            relationship_stage=RelationshipStage.WARMING.value,
            current_strategy="Keep the next move grounded and calm.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/brief")

    assert "可用优势：steady; sincere" in response
    assert "控制点：" not in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_status_shows_decline_without_alternative_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She declined an invite without offering another time.",
            relationship_stage=RelationshipStage.OPENED.value,
            interest_signals=[],
            hesitation_signals=["declined without alternative"],
            current_strategy="Leave space and stop pushing the invite.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说这周不方便，也没有说下次或者给别的时间。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "无替代方案/未落具体安排：1 条" in response
    assert "先把邀约压力降下来；下一步只做轻量延续或暂时停一停" in response
    assert "替代方案/具体时间：1 条" not in response
    assert llm.prompts == []


def test_runtime_status_shows_explicit_rejection_boundary_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She set a clear boundary against further pursuit.",
            relationship_stage=RelationshipStage.OPENED.value,
            interest_signals=[],
            hesitation_signals=["clear rejection"],
            current_strategy="Respect the boundary and stop pursuing.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说不要再约我了，我们就当普通朋友吧。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "明确拒绝/边界：1 条" in response
    assert "建议状态：closed（只读建议，不自动改档案）" in response
    assert "尊重边界，不继续推进、不反复解释、不用压力换回应" in response
    assert "礼貌/低信息回应：1 条" not in response
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.OPENED
    assert llm.prompts == []


def test_runtime_status_shows_resource_request_as_one_sided_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="The chat includes a concrete request for money.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["asks for money before reciprocal context is clear"],
            current_strategy="Keep boundaries clear and do not solve with money.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert (
        "判断置信度：谨慎；近期证据包含资源/帮忙请求，"
        "这不能当成亲密、投入或长期匹配证据。"
    ) in response
    assert "资源/帮忙请求：1 条" in response
    assert "主动延续：1 条" not in response
    assert "这不是亲密或投入证据；先看她是否也投入时间、回应和具体安排" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert llm.prompts == []


def test_runtime_status_omits_zero_positive_investment_counts(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "资源/帮忙请求：1 条" in response
    assert "主动延续：0 条" not in response
    assert "替代方案/具体时间：0 条" not in response
    assert llm.prompts == []


@pytest.mark.parametrize(
    ("raw_content", "expected_line"),
    [
        ("她说明天能不能先转她 500，应急一下。", "资源/帮忙请求：1 条"),
        ("她说今晚很崩溃，想找我倾诉前任的事。", "情绪支持请求：1 条"),
        ("她说明天开始让我报备行程，不要和异性聊天。", "控制/占有信号：1 条"),
        ("她说下周也不要再约我了，我们就当普通朋友吧。", "明确拒绝/边界：1 条"),
    ],
)
def test_runtime_investment_summary_does_not_treat_boundary_timing_as_plan(
    conn,
    raw_content,
    expected_line,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="The chat includes a resource request with a concrete deadline.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["resource request before reciprocal context is clear"],
            current_strategy="Keep the resource boundary separate from dating progress.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=raw_content,
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    summary = runtime._investment_signal_summary(
        repo.list_evidence_for_target(target.id)
    )
    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert summary.has_signals is True
    assert summary.alternative_count == 0
    assert expected_line in summary.lines
    assert "替代方案/具体时间：1 条" not in summary.lines
    assert expected_line in response
    assert "替代方案/具体时间：1 条" not in response
    assert llm.prompts == []


def test_runtime_status_treats_help_request_as_resource_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="The chat includes a concrete request for help.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["asks for help before reciprocal context is clear"],
            current_strategy="Keep the help boundary separate from relationship pace.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "资源/帮忙请求：1 条" in response
    assert "主动延续：1 条" not in response
    assert "这不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert llm.prompts == []


def test_runtime_status_shows_emotional_support_as_one_sided_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="The chat includes repeated venting and comfort seeking.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["seeks emotional support without reciprocal context"],
            current_strategy="Listen kindly but keep boundaries around emotional labor.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她找我倾诉工作压力，还一直吐槽前任，但没有关心我的情况。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "情绪支持请求：1 条" in response
    assert "倾诉/吐槽/要安慰不是亲密或投入证据" in response
    assert "主动延续：1 条" not in response
    assert "也关心你、主动延续、尊重边界和给出具体行动" in response
    assert llm.prompts == []


def test_runtime_status_shows_control_as_boundary_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她经常查岗，让我报备行程，还不让我和异性聊天。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "控制/占有信号：1 条" in response
    assert "查岗、要求报备、限制社交或看手机不是健康亲密或投入证据" in response
    assert "先看她是否尊重边界、信任你、愿意沟通不安" in response
    assert "主动延续：1 条" not in response
    assert llm.prompts == []


def test_runtime_status_shows_jealousy_attribution_as_boundary_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她提到最近有人追她，也聊到前任，像是在刺激我吃醋。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "吃醋归因信号：1 条" in response
    assert "提到前任、其他男生或有人追她不是兴趣升温证据" in response
    assert "不要用竞争或证明价值来回应" in response
    assert "主动延续：1 条" not in response
    assert llm.prompts == []


def test_runtime_status_shows_sexualized_hint_as_boundary_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她跟我开黄腔，还说我身材不错。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "性/身体信号：1 条" in response
    assert "开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据" in response
    assert "先看她是否明确舒适、主动延续、尊重边界" in response
    assert "主动延续：1 条" not in response
    assert llm.prompts == []


def test_runtime_advice_guard_stops_resource_payment_as_progress(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我要不要转钱给她，或者送个礼物推进一下？",
    )

    assert "本轮立足点" in response
    assert "投入信号层" in response
    assert "资源/帮忙请求：1 条" in response
    assert "不建议用转钱、送礼或帮忙来推进关系" in response
    assert "不要给她贴标签" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0


def test_runtime_advice_guard_stops_resource_request_as_intimacy_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她找我借钱，是不是说明她信任我或者喜欢我？我怎么回",
    )

    assert "本轮立足点" in response
    assert "资源边界提醒" in response
    assert "这类请求不是亲密或投入证据" in response
    assert "先看她是否也投入时间、回应和具体安排" in response
    assert "不要给她贴标签" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0


def test_runtime_advice_guard_stops_current_resource_request_as_intimacy_evidence(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她找我借钱，是不是说明她信任我或者喜欢我？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "资源边界提醒" in response
    assert "资源/帮忙请求：1 条" in response
    assert "这类请求不是亲密或投入证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_current_no_reply_as_interest_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她两天没回我，是不是在等我继续推进？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "回复边界提醒" in response
    assert "回复降温/未回：1 条" in response
    assert "未回复不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_current_vague_deferral_as_opportunity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说下次吧但没给时间，是不是还有机会？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "无替代时间边界提醒" in response
    assert "无替代方案/未落具体安排：1 条" in response
    assert "模糊改期/下次吧不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_current_polite_low_info_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她只回哈哈，是不是对我有好感？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "礼貌边界提醒" in response
    assert "礼貌/低信息回应：1 条" in response
    assert "礼貌/低信息回应不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_recent_polite_low_info_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她回复：哈哈好的。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="这是不是说明她对我有好感？我怎么回",
    )

    assert "礼貌边界提醒" in response
    assert "礼貌/低信息回应：1 条" in response
    assert "礼貌/低信息回应不是兴趣升温证据" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0


def test_runtime_advice_guard_stops_light_social_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她点赞了我的朋友圈还关注我，是不是对我有好感？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "轻社交边界提醒" in response
    assert "轻社交动作：1 条" in response
    assert "点赞/关注/分享/转发/看主页不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_share_or_repost_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她转发了我的动态还分享给朋友，是不是对我有好感？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "轻社交边界提醒" in response
    assert "轻社交动作：1 条" in response
    assert "点赞/关注/分享/转发/看主页不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_reply_timing_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她刚刚秒回我，是不是说明她喜欢我？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "回复时机边界提醒" in response
    assert "回复时机信号：1 条" in response
    assert "秒回/深夜回复不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_public_profile_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她主页写喜欢咖啡和徒步，是不是说明她对我有好感？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "公开资料边界提醒" in response
    assert "公开资料线索：1 条" in response
    assert "证据缺口：女方直接互动 0 条" in response
    assert "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。" in response
    assert "公开资料不是兴趣升温证据" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_shared_circle_politeness_as_interest(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are coworkers with light but early rapport.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "sensitive_context": "coworker context",
            },
            interest_signals=[],
            hesitation_signals=[],
            boundaries_and_taboo=["avoid workplace pressure"],
            current_strategy="Keep shared-circle pressure low.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她今天在办公室主动跟我打招呼，是不是对我有好感？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "共同圈子边界提醒" in response
    assert "职场/共同圈子里的礼貌互动不等于好感" in response
    assert "不要在工作或共同圈子里施压" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_help_request_as_intimacy_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她找我帮忙，是不是说明她信任我或者喜欢我？我怎么回",
    )

    assert "本轮立足点" in response
    assert "资源边界提醒" in response
    assert "这类请求不是亲密或投入证据" in response
    assert "不要给她贴标签" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 0


def test_runtime_advice_guard_stops_emotional_support_as_intimacy_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她找我倾诉工作压力，还一直吐槽前任，是不是说明她信任我或者喜欢我？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "情绪支持边界提醒" in response
    assert "倾诉/吐槽/要安慰不是亲密或投入证据" in response
    assert "先看她是否也关心你、主动延续、尊重边界和给出具体行动" in response
    assert "不要给她贴标签" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_jealousy_bait_as_interest_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她说最近有别的男生追她，还提到前任，是不是想让我吃醋或者刺激我？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "吃醋归因边界提醒" in response
    assert "提到前任、其他男生或有人追她，不能直接当成好感或投入证据" in response
    assert "不要用吃醋、竞争或证明价值来回应" in response
    assert "可以轻轻接住信息本身，不追问细节、不比较、不表态竞争" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_control_as_intimacy_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她经常查岗，让我报备行程，还不让我和别的女生聊天，是不是说明她很在乎我或者喜欢我？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "控制/占有边界提醒" in response
    assert "查岗、要求报备、限制社交或看手机不是健康亲密或投入证据" in response
    assert "先看她是否尊重你的边界、信任你、愿意沟通不安" in response
    assert "不要用被控制来证明自己被喜欢" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_guard_stops_sexualized_hint_as_escalation_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "advice_records",
            "insights",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她跟我开黄腔，还说我身材不错，是不是可以往暧昧和身体话题推进？我怎么回",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "性/身体边界提醒" in response
    assert "开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据" in response
    assert "先看她是否明确舒适、主动延续、尊重边界" in response
    assert "不要顺势加码到露骨、施压或试探底线" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_status_shows_polite_low_information_reply_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="The latest direct reply is polite but low information.",
            relationship_stage=RelationshipStage.OPENED.value,
            interest_signals=[],
            hesitation_signals=[],
            current_strategy="Keep the next move light and easy to answer.",
        ),
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她回复：哈哈好的。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/status")

    assert "投入信号层" in response
    assert "礼貌/低信息回应：1 条" in response
    assert "这说明她有回应，但还不能当成主动投入或升温" in response
    assert "主动延续：1 条" not in response
    assert llm.prompts == []


def test_runtime_natural_investment_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has been distant lately.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["slow replies", "does not suggest alternatives"],
            match_assessment={"fit": "uncertain"},
            risk_summary="Avoid over-investing while her energy is unclear.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="\u5979\u8fd9\u4e48\u51b7\uff0c\u6211\u8fd8\u8981\u7ee7\u7eed\u8ffd\u5417",
    )
    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    assert "关系状态：target-a" in response
    assert "投入建议" in response
    assert "低投入：先收集更清楚的信号" in response
    assert "low investment" not in response
    assert "匹配雷达：谨慎" in response
    assert "caution" not in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_natural_interest_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She replies with warmth but still slowly.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["asks follow-up questions", "laughs at light jokes"],
            hesitation_signals=["slow replies"],
            match_assessment={"fit": "possible but early"},
            risk_summary="Do not over-read interest from a few warm replies.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她对我有兴趣吗？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "兴趣趋势：兴趣信号多于犹豫信号（2 vs 1）" in response
    assert "匹配雷达：有希望但仍需验证" in response
    assert "Do not over-read interest from a few warm replies." in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_natural_discouragement_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She has been distant and not offering alternatives.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=[],
            hesitation_signals=["slow replies", "does not suggest alternatives"],
            match_assessment={"fit": "uncertain"},
            risk_summary="Do not chase harder while her energy is unclear.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="我是不是没戏了？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "低投入：先收集更清楚的信号" in response
    assert "兴趣趋势：犹豫信号多于兴趣信号（0 vs 2）" in response
    assert "匹配雷达：谨慎" in response
    assert "Do not chase harder while her energy is unclear." in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_natural_coldness_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She was warm before but recently became slower and shorter.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["asked follow-up questions before"],
            hesitation_signals=["short replies", "slower replies"],
            match_assessment={"fit": "uncertain"},
            risk_summary="Do not assume the reason for coldness without newer evidence.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她为什么突然冷了？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "兴趣趋势：犹豫信号多于兴趣信号（1 vs 2）" in response
    assert "匹配雷达：谨慎" in response
    assert "Do not assume the reason for coldness without newer evidence." in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_natural_politeness_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She is friendly but gives mostly polite short replies.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["answers politely"],
            hesitation_signals=["does not extend the topic", "short replies"],
            match_assessment={"fit": "uncertain"},
            risk_summary="Do not treat politeness as strong attraction.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她是不是只是礼貌？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "兴趣趋势：犹豫信号多于兴趣信号（1 vs 2）" in response
    assert "匹配雷达：谨慎" in response
    assert "Do not treat politeness as strong attraction." in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_natural_friendzone_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She chats comfortably but avoids romantic escalation.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["comfortable chatting"],
            hesitation_signals=["avoids escalation", "calls the dynamic friendly"],
            match_assessment={"fit": "uncertain"},
            risk_summary="Do not force a romantic frame without reciprocal signals.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她是不是只把我当朋友？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "兴趣趋势：犹豫信号多于兴趣信号（1 vs 2）" in response
    assert "匹配雷达：谨慎" in response
    assert "Do not force a romantic frame without reciprocal signals." in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_natural_testing_question_uses_read_only_status(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="She sometimes asks challenging questions, but intent is unclear.",
            relationship_stage=RelationshipStage.WARMING.value,
            interest_signals=["keeps the conversation going"],
            hesitation_signals=["asks ambiguous challenging questions"],
            match_assessment={"fit": "uncertain"},
            risk_summary="Do not frame ambiguous questions as tests without evidence.",
        ),
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="她是不是在试探我？",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "关系状态：target-a" in response
    assert "兴趣趋势：信号混合或持平（1 vs 1）" in response
    assert "匹配雷达：混合" in response
    assert "归因提醒：试探/考验只是解释假设" in response
    assert "先看她有没有清楚表达需求、主动延续、尊重边界和给出具体行动" in response
    assert "Do not frame ambiguous questions as tests without evidence." in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_timeline_requires_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "还没有当前对象" in response
    assert "/new" in response
    assert "/use" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_timeline_shows_recent_active_target_history_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A target message.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B target message.",
    )
    _insert_insight(
        conn,
        target_id=target_a.id,
        claim="A target insight.",
        confidence=0.64,
        evidence_id=evidence_a.id,
    )
    _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=evidence_a.id,
        strategy="A target strategy.",
        draft_natural="A natural draft.",
    )
    _insert_insight(
        conn,
        target_id=target_b.id,
        claim="B target insight.",
        confidence=0.8,
        evidence_id=evidence_b.id,
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "时间线：target-a" in response
    assert "近期证据" in response
    assert "近期判断" in response
    assert "近期建议" in response
    assert "target-a" in response
    assert "A target message." in response
    assert "A target insight." in response
    assert "A target strategy." in response
    assert "A natural draft." in response
    assert (
        "策略：A target strategy.；草稿：A natural draft.；建议依据：A target message."
        in response
    )
    assert "信心 0.64" in response
    assert "B target message." not in response
    assert "B target insight." not in response
    assert llm.prompts == []


def test_runtime_timeline_shows_pending_strength_discovery_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a cautious Shenzhen engineer.",
        structured_profile=user_profile_payload(
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "user_profile",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    ) in response
    assert "Private user profile text must not leak" not in response
    assert "时间线：target-a" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_reminds_open_pending_target_creation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.create_pending_action(
        action_type="target_creation_clarification",
        payload={
            "original_text": "我在抖音看到一个女生，她主页有咖啡线索，我想认识一下。",
            "pending_texts": ["补充一下：她评论区说周末会去市集。"],
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "时间线：target-a" in response
    assert "待建档提醒：还有一个新对象草稿在等代号" in response
    assert "已有文字背景；已有文字补充 1 段" in response
    assert "直接回复代号可完成建档" in response
    assert "附件会先进入这个待建档草稿" in response
    assert "抖音看到" not in response
    assert "评论区说" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_public_profile_date_prepare_pending_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": target.id,
            "original_text": "target-a public profile date prep should stay private.",
            "public_profile_boundary": True,
        },
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={
            "target_id": other_target.id,
            "original_text": "Other target pending date prep must not leak.",
            "public_profile_boundary": True,
        },
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "pending_actions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "时间线：target-a" in response
    assert "当前待补" in response
    assert "- 待补约会准备：先补她对你本人的直接回应，再合并约会准备。" in response
    assert "target-a public profile date prep should stay private" not in response
    assert "Other target pending date prep must not leak." not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_resource_boundary_for_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="她说最近项目有点急，问我能不能帮她写方案，还没有回应我的邀约。",
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="Other target asked for money and must not leak.",
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "时间线：target-a" in response
    assert (
        "判断置信度：谨慎；近期证据包含资源/帮忙请求，"
        "这不能当成亲密、投入或长期匹配证据。"
    ) in response
    assert "投入信号层" in response
    assert "资源/帮忙请求：1 条" in response
    assert "这不是亲密或投入证据" in response
    assert "不要用钱、礼物或帮忙去换关系推进" in response
    assert "Other target asked for money" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_reopened_boundary_timeline_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    other_target = repo.create_target(alias="target-b", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.add_evidence(
        target_id=other_target.id,
        source_type="chat_text",
        raw_content="Other target reopened boundary must not leak.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "时间线：target-a" in response
    assert "关系边界时间线" in response
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in response
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in response
    assert "这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。" in response
    assert "Other target" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert llm.target_profile_prompts == []
    assert llm.feedback_prompts == []


def test_runtime_timeline_shows_advice_outcome_for_active_target_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A target message.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B target message.",
    )
    feedback_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="user_feedback",
        raw_content="A target feedback after sending.",
    )
    feedback_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="user_feedback",
        raw_content="B target feedback must not leak.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=evidence_a.id,
        strategy="A target strategy.",
        draft_natural="A natural draft.",
    )
    advice_b = _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=evidence_b.id,
        strategy="B target strategy.",
        draft_natural="B natural draft.",
    )
    conn.execute(
        """
        UPDATE advice_records
        SET outcome_summary = ?,
            user_selected_variant = ?,
            user_sent = ?,
            outcome_evidence_id = ?
        WHERE id = ?
        """,
        (
            "A target outcome stayed warm.",
            "natural",
            1,
            feedback_a.id,
            advice_a,
        ),
    )
    conn.execute(
        """
        UPDATE advice_records
        SET outcome_summary = ?,
            user_selected_variant = ?,
            user_sent = ?,
            outcome_evidence_id = ?
        WHERE id = ?
        """,
        (
            "B target outcome must not leak.",
            "safe",
            1,
            feedback_b.id,
            advice_b,
        ),
    )
    conn.commit()
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "近期建议" in response
    assert "A target strategy." in response
    assert "草稿：A natural draft." in response
    assert "采用：natural" in response
    assert "已发送：是" in response
    assert "结果：A target outcome stayed warm." in response
    assert "闭环：已反馈" in response
    assert "建议依据：A target message." in response
    assert "结果依据：A target feedback after sending." in response
    assert "B target outcome" not in response
    assert "B target feedback" not in response
    assert "B target strategy" not in response
    assert llm.prompts == []


def test_runtime_timeline_shows_target_profile_update_audit_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.set_active_target(123, target_b.id)
    other_runtime, _other_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Other target profile update.",
            "relationship_context": {
                "conversation_status": "other target context",
            },
            "evidence_refs": ["current_input"],
        },
    )
    other_runtime.handle_text(
        telegram_user_id=123,
        text="Other target profile evidence must not leak into target-a timeline.",
    )
    repo.set_active_target(123, target_a.id)
    update_runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "She replies warmly but slowly.",
            "relationship_context": {
                "conversation_status": "warm but slow replies",
            },
            "interest_signals": ["replied with humor"],
            "hesitation_signals": ["slow response"],
            "evidence_refs": ["current_input"],
        },
    )
    current_text = "She replied haha but usually takes half a day to answer."
    update_runtime.handle_text(telegram_user_id=123, text=current_text)
    timeline_runtime, llm = _runtime(conn)

    response = timeline_runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "时间线：target-a" in response
    assert "画像更新" in response
    assert "任务：" in response
    assert "依据：chat_text" in response
    assert current_text in response
    assert "Other target profile evidence" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_public_profile_update_boundary_after_calibration(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    update_runtime, _update_llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They only have public Douyin profile clues so far.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "interest_signals": [
                "她主页喜欢咖啡和旅行，说明她会被我这种慢热稳定的人吸引。",
            ],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee", "travel"]},
            "boundaries_and_taboo": [
                "她真正的雷区是不能接受慢热的人。",
            ],
            "match_assessment": {
                "fit": "高度适合长期发展",
                "hidden_taboo": "不能接受慢热",
            },
            "risk_summary": "公开主页已经能判断她适合长期匹配。",
            "evidence_refs": ["current_input"],
        },
    )
    current_text = (
        "补充档案：我在抖音刷到她，她公开主页里有咖啡、旅行和书店，"
        "我们还没有私聊。"
    )
    update_runtime.handle_text(telegram_user_id=123, text=current_text)
    timeline_runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = timeline_runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert "时间线：target-a" in response
    assert "画像更新" in response
    assert current_text in response
    assert (
        "依据边界：公开资料只能作为开场和偏好线索，"
        "不能支撑长期匹配或隐藏雷区结论。"
    ) in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_active_target_post_date_quality(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="offline")
    target_b = repo.create_target(alias="target-b", source="telegram")

    review_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="We had coffee after work and the post-date reply is unknown.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee stayed calm, but there is no later direct reply yet.",
        evidence_ids=[review_a.id],
    )

    review_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="Other target had a coffee date.",
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Other target confirmed another meetup.",
        evidence_ids=[review_b.id],
    )
    repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="After coffee she replied: 下周六下午可以，还问去哪家店。",
    )

    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "targets",
            "target_profile",
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "target_profile_updates",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "时间线：target-a" in response
    assert "约后：无新证据；先看她是否继续回应或主动延展。" in response
    assert "约后：具体安排" not in response
    assert "target-b" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_active_target_memory_summary_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content=(
            "Rolling target summary for target-a.\n"
            "Profile: She likes warm playful banter.\n"
            "Evidence type layer:\n"
            "女方直接互动：1 条"
        ),
        covered_event_ids=[1],
    )
    repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content=(
            "Rolling target summary for target-b.\n"
            "Profile: Other target summary must not leak."
        ),
        covered_event_ids=[2],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
            "memory_summaries",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "时间线：target-a" in response
    assert "长期记忆摘要" in response
    assert "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。" in response
    assert "档案摘要：She likes warm playful banter." in response
    assert "证据类型记忆：" in response
    assert "女方直接互动：1 条" in response
    assert "Other target summary" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_public_evidence_weight_reminder(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "时间线：target-a" in response
    assert "证据类型分层" in response
    assert "公开资料线索：2 条" in response
    assert (
        "策略层级：公开资料层；只做低压开场、话题和避雷，"
        "先补她对你本人的真实回应。"
    ) in response
    assert "证据权重提醒" in response
    assert "公开资料线索较多，但直接互动证据还少" in response
    assert "不要把主页、视频或评论区回复当成她对你的兴趣" in response
    assert "下一步优先补一条她对你本人怎么回应" in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_marks_advice_pending_feedback_when_no_outcome(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    trigger = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She asked if coffee next week works.",
    )
    _insert_advice(
        conn,
        target_id=target.id,
        trigger_evidence_id=trigger.id,
        strategy="Invite lightly.",
        draft_natural="Coffee next week?",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "结果：暂无回传结果" in response
    assert "待回传" in response
    assert "/feedback" in response
    assert "她怎么回、多久回、你实际发了哪版" in response
    assert before_counts == after_counts
    assert llm.prompts == []


def test_runtime_timeline_shows_recent_interaction_events_only(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="A review.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="B review.",
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="A coffee date stayed warm.",
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="B dinner date must not leak.",
        evidence_ids=[evidence_b.id],
    )
    repo.set_active_target(123, target_a.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    assert "近期事件" in response
    assert "date_review：A coffee date stayed warm." in response
    assert "B dinner date must not leak." not in response
    assert llm.prompts == []


def test_runtime_timeline_shows_offline_review_followup_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked whether next week works.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether next week works.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="After coffee she replied: next week is okay.",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "线下复盘闭环" in response
    assert (
        "最近复盘：Coffee stayed warm; she asked whether next week works."
        in response
    )
    assert "约后延续：复盘后已经有新的直接互动证据" in response
    assert "判断要看见面后的延续质量" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_timeline_shows_user_side_evidence_type_context(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee, and I have not heard from her after it.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee happened, but there is no post-date reply yet.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她约后还没回，我怎么回",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/timeline")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "insights",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "证据类型分层" in response
    assert "用户求助/主观判断：1 条" in response
    assert "女方直接互动：1 条" in response
    assert "不要把你的焦虑、猜测或求助当成她的投入" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_me_without_profile_returns_onboarding_prompt(conn):
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/me")

    assert "用一段自然的话介绍你自己" in response
    assert "年龄" in response
    assert "地区" in response
    assert "学历" in response
    assert "工作" in response
    assert "收入" in response
    assert "优势" in response
    assert "边界" in response
    assert "别人夸过你" in response
    assert "稳定做成过什么" in response
    assert "朋友或同事关系里通常承担什么角色" in response
    assert "可以像这样说" in response
    assert "我29岁，在深圳做工程师" in response
    assert "慢热" in response
    assert "如果这些先不说" in response
    assert llm.prompts == []


def test_runtime_start_shows_first_use_short_path_without_profile(conn):
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "targets",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/start")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "targets",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "先补你自己" in response
    assert "/me" in response
    assert "再建对象" in response
    assert "/new 小A" in response
    assert "然后发截图、聊天记录或约会复盘" in response
    assert "发送边界：我只给你建议和草稿，不会替你把消息发给对方。" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_start_prompts_profile_gaps_when_existing_profile_is_thin(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro(
        "I am shy and I do not know what my strengths are.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded baseline yet.",
            basic_facts={},
            dating_goals=[],
            communication_style=[],
            strengths=[],
            constraints=[],
            boundaries=[],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/start")

    after_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "evidence_items",
            "advice_records",
            "memory_transactions",
        ]
    }
    assert "欢迎回来" in response
    assert "你的用户画像还偏薄" in response
    assert "/me 里还可以补：基础信息；恋爱目标；沟通风格；真实优势" in response
    assert (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    ) in response
    assert "Private user profile text must not leak" not in response
    assert "不能替你编优势、生活方式、限制或恋爱目标" in response
    assert "/new <代号>" in response
    assert "/help" in response
    assert "可用命令" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_initial_plain_self_intro_saves_user_profile(conn):
    repo = Repository(conn)
    runtime, llm = _runtime(conn, user_profile_overrides={})
    intro = (
        "我是29岁，在深圳做工程师，平时说话比较谨慎，"
        "想找认真关系，也希望你直接一点提醒我。"
    )

    response = runtime.handle_text(telegram_user_id=123, text=intro)

    assert "已保存你的画像" in response
    assert "记忆写入：你的画像｜用户画像 1、画像证据 1" in response
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.summary == (
        "A 29-year-old Shenzhen engineer who tends to over-explain."
    )
    assert profile.voice_samples == [intro]
    assert repo.get_active_target(123) is None
    assert len(llm.user_profile_prompts) == 1
    assert intro in llm.user_profile_prompts[0]
    assert llm.prompts == []


def test_runtime_initial_plain_self_intro_can_mention_dating_difficulty(conn):
    repo = Repository(conn)
    runtime, llm = _runtime(conn, user_profile_overrides={})
    intro = (
        "我今年28岁，在广州做设计，和女孩子聊天容易紧张，"
        "想找长期关系。"
    )

    response = runtime.handle_text(telegram_user_id=123, text=intro)

    assert "已保存你的画像" in response
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.voice_samples == [intro]
    assert len(llm.user_profile_prompts) == 1
    assert llm.prompts == []


def test_runtime_plain_strength_insecurity_saves_user_profile_without_me(conn):
    repo = Repository(conn)
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": [],
            "missing_fields": ["strengths"],
        },
    )
    intro = "我不知道自己的魅力点在哪，也不知道怎么展示优点。"

    response = runtime.handle_text(telegram_user_id=123, text=intro)

    assert "已保存你的画像" in response
    assert "优势挖掘提示" in response
    assert "别人夸过你什么" in response
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.voice_samples == [intro]
    pending = repo.get_latest_open_pending_action(
        action_type="user_profile_clarification"
    )
    assert pending is not None
    assert pending.payload["missing_fields"] == ["strengths"]
    assert pending.payload["original_intro"] == intro
    assert len(llm.user_profile_prompts) == 1
    assert intro in llm.user_profile_prompts[0]
    assert llm.prompts == []
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0


def test_runtime_active_target_strength_insecurity_stays_target_scoped(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": [],
            "missing_fields": ["strengths"],
        },
    )
    text = "我不知道怎么吸引她，她回这个我怎么接？"

    response = runtime.handle_text(telegram_user_id=123, text=text)

    assert "推荐发法" in response
    assert "已保存你的画像" not in response
    assert repo.get_user_profile() is None
    evidence = repo.list_evidence_for_target(target.id)
    assert len(evidence) == 1
    assert evidence[0].raw_content == text
    assert len(llm.prompts) == 1
    assert llm.user_profile_prompts == []


def test_runtime_me_saves_profile_intro_and_records_transaction(conn):
    repo = Repository(conn)
    runtime, llm = _runtime(conn, user_profile_overrides={})

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me I am 29, live in Shenzhen, and speak a bit cautiously.",
    )

    assert "已保存你的画像" in response
    assert "记忆写入：你的画像｜用户画像 1、画像证据 1" in response
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.summary == (
        "A 29-year-old Shenzhen engineer who tends to over-explain."
    )
    assert profile.basic_facts["city"] == "Shenzhen"
    assert profile.communication_style == ["cautious"]
    assert profile.coaching_preference == "direct but warm"
    assert profile.voice_samples == [
        "I am 29, live in Shenzhen, and speak a bit cautiously."
    ]
    assert conn.execute("SELECT COUNT(*) FROM user_profile_evidence").fetchone()[0] == 1
    tx_row = conn.execute(
        "SELECT transaction_type, created_rows_json FROM memory_transactions"
    ).fetchone()
    assert tx_row["transaction_type"] == "user_profile"
    assert "user_profile_evidence" in tx_row["created_rows_json"]
    assert llm.prompts == []
    assert len(llm.user_profile_prompts) == 1
    assert '<self_intro ref="self_intro">' in llm.user_profile_prompts[0]


def test_runtime_user_profile_prompt_extracts_strengths_from_concrete_facts(conn):
    runtime, llm = _runtime(conn, user_profile_overrides={})
    intro = (
        "别人经常夸我靠谱，我健身坚持了两年，"
        "朋友聚会时我一般负责协调时间和照顾大家情绪。"
    )

    runtime.handle_text(telegram_user_id=123, text=f"/me {intro}")

    assert len(llm.user_profile_prompts) == 1
    prompt = llm.user_profile_prompts[0]
    assert "If the user provides concrete strength evidence" in prompt
    assert "compliments" in prompt
    assert "stable achievements" in prompt
    assert "usual role with friends or coworkers" in prompt
    assert "extract cautious strengths" in prompt
    assert "Do not invent identity, wealth, job, education, relationship experience, or personality traits" in prompt
    assert intro in prompt


def test_runtime_me_response_shows_extracted_real_strengths(conn):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": [
                "reliable from repeated compliments",
                "consistent from sustained fitness habit",
            ],
            "missing_fields": [],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 别人经常夸我靠谱，我健身坚持了两年。",
    )

    assert "本次提炼到的真实优势" in response
    assert "reliable from repeated compliments" in response
    assert "consistent from sustained fitness habit" in response
    assert "后续建议会优先用这些优势，但不会替你编魅力、财富、身份或另一个人格" in response


def test_runtime_me_response_turns_extracted_strengths_into_low_pressure_actions(conn):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": ["reliable from repeated compliments", "consistent"],
            "missing_fields": [],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 别人经常夸我靠谱，我健身坚持了两年。",
    )

    assert (
        "优势转行动：把 reliable from repeated compliments; consistent "
        "落到低压、具体、可验证的小动作里；不要直接自夸稳定、真诚或靠谱。"
        in response
    )


def test_runtime_me_opens_clarification_for_missing_profile_fields(conn):
    repo = Repository(conn)
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={"missing_fields": ["city", "income range"]},
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me I am 29 and I tend to over-explain when nervous.",
    )

    assert "还缺一点关键信息" in response
    assert "city" in response
    assert "income range" in response
    assert "不用像填表" in response
    assert "我就不能很好地把建议落到你的真实生活里" in response
    action = repo.get_latest_open_pending_action(
        action_type="user_profile_clarification"
    )
    assert action is not None
    assert action.payload["missing_fields"] == ["city", "income range"]
    assert action.payload["original_intro"] == (
        "I am 29 and I tend to over-explain when nervous."
    )


def test_runtime_me_clarification_explains_why_core_user_gaps_matter(conn):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "missing_fields": [
                "communication_style",
                "strengths",
                "constraints",
            ]
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me I am shy and I do not know how to show my good parts.",
    )

    assert "为什么要补" in response
    assert "沟通风格：我会尽量保留你真实的说话习惯，避免草稿像机器人或不像你" in response
    assert "真实优势：后续建议会优先放大你已经有的优点，而不是替你编人设" in response
    assert "别人夸过你" in response
    assert "稳定做成过什么" in response
    assert "朋友或同事关系里通常承担什么角色" in response
    assert "现实限制：时间、金钱、生活方式和距离会决定推进节奏，先说清楚能避免建议脱离现实" in response


def test_runtime_me_clarification_explains_real_baseline_gaps(conn):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "missing_fields": [
                "education",
                "work",
                "income range",
            ]
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 我在深圳，平时比较内向，说话容易紧张。",
    )

    assert "为什么要补" in response
    assert "学历/工作基线：我会用它判断哪些开场、约会安排和自我表达是你真实生活里能承接的" in response
    assert "收入/生活条件：这不是让你炫耀，而是为了避免建议用未披露的消费能力、身份或资源做人设" in response


def test_runtime_me_respects_declined_sensitive_profile_field(conn):
    repo = Repository(conn)
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "basic_facts": {"city": "Shenzhen", "work": "engineer"},
            "constraints": ["busy weekdays"],
            "boundaries": [],
            "missing_fields": ["income range"],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 我在深圳做工程师，收入暂时不想说，平时工作日比较忙。",
    )

    assert "已记住你的边界" in response
    assert "收入范围先不说" in response
    assert (
        "收入范围先不说：我不会用消费能力、资产、身份地位或高成本安排来做人设或推进关系。"
        in response
    )
    assert "建议会更保守" in response
    assert "还缺一点关键信息" not in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="user_profile_clarification"
        )
        is None
    )
    profile = repo.get_user_profile()
    assert profile is not None
    assert "收入范围先不说" in profile.boundaries
    assert len(llm.user_profile_prompts) == 1


def test_runtime_me_explains_declined_education_and_work_boundaries(conn):
    repo = Repository(conn)
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "basic_facts": {"city": "Shenzhen"},
            "constraints": ["busy weekdays"],
            "boundaries": [],
            "missing_fields": ["education", "work"],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 我在深圳，学历和工作暂时不想说，想慢慢认识认真关系。",
    )

    assert "已记住你的边界" in response
    assert "学历先不说" in response
    assert "工作信息先不说" in response
    assert (
        "学历先不说：我不会用学历、学校或头衔类信息包装你，也不会写需要这些背景承接的开场。"
        in response
    )
    assert (
        "工作信息先不说：我不会用职业、公司、职位或工作状态来做人设，也不会建议你假装更忙或更成功。"
        in response
    )
    assert "还缺一点关键信息" not in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="user_profile_clarification"
        )
        is None
    )
    profile = repo.get_user_profile()
    assert profile is not None
    assert "学历先不说" in profile.boundaries
    assert "工作信息先不说" in profile.boundaries
    assert len(llm.user_profile_prompts) == 1


def test_runtime_me_guides_strength_discovery_when_user_does_not_know_advantages(conn):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": [],
            "missing_fields": ["strengths"],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 我比较内向，也不知道自己的优势是什么，感觉没什么魅力。",
    )

    assert "优势挖掘提示" in response
    assert "不用先总结自己有什么魅力" in response
    assert "别人夸过你什么" in response
    assert "你稳定做成过什么" in response
    assert "你在朋友或同事关系里通常承担什么角色" in response
    assert "我会从事实里提炼真实优势，不会替你编人设" in response


def test_runtime_me_strength_discovery_gives_low_pressure_template(conn):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": [],
            "missing_fields": [],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me 我比较内向，也不知道自己的优势是什么，感觉没什么魅力。",
    )

    assert "低压力补充模板" in response
    assert "1. 别人夸过我：" in response
    assert "2. 我稳定做过的事：" in response
    assert "3. 我在朋友/同事里常扮演的角色：" in response
    assert "不用总结自己有没有魅力，直接填事实就行" in response


@pytest.mark.parametrize(
    "intro",
    [
        "/me 我不知道自己的魅力点在哪，也不知道怎么展示优点。",
        "/me 我感觉自己没吸引力，不知道怎么吸引人。",
        "/me I don't know how to show my strengths and I don't feel attractive.",
    ],
)
def test_runtime_me_guides_strength_discovery_for_attraction_language(conn, intro):
    runtime, _llm = _runtime(
        conn,
        user_profile_overrides={
            "strengths": [],
            "missing_fields": [],
        },
    )

    response = runtime.handle_text(telegram_user_id=123, text=intro)

    assert "优势挖掘提示" in response
    assert "不用先总结自己有什么魅力" in response
    assert "别人夸过你什么" in response
    assert "你稳定做成过什么" in response
    assert "我会从事实里提炼真实优势，不会替你编人设" in response


def test_runtime_me_closes_profile_clarification_when_followup_completes(conn):
    repo = Repository(conn)
    first_runtime, _llm = _runtime(
        conn,
        user_profile_overrides={"missing_fields": ["city"]},
    )
    first_runtime.handle_text(
        telegram_user_id=123,
        text="/me I am 29 and I tend to over-explain when nervous.",
    )
    pending = repo.get_latest_open_pending_action(
        action_type="user_profile_clarification"
    )
    assert pending is not None
    second_runtime, _second_llm = _runtime(
        conn,
        user_profile_overrides={
            "summary": "A 29-year-old Shenzhen engineer with cautious speech.",
            "basic_facts": {"city": "Shenzhen"},
            "missing_fields": [],
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="/me I live in Shenzhen and work as an engineer.",
    )

    assert "已保存你的画像" in response
    assert "还缺一点关键信息" not in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="user_profile_clarification"
        )
        is None
    )
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.summary == "A 29-year-old Shenzhen engineer with cautious speech."
    assert profile.voice_samples == [
        "I am 29 and I tend to over-explain when nervous.",
        "I live in Shenzhen and work as an engineer.",
    ]


def test_runtime_plain_text_completes_pending_profile_clarification(conn):
    repo = Repository(conn)
    first_runtime, _llm = _runtime(
        conn,
        user_profile_overrides={"missing_fields": ["city"]},
    )
    first_runtime.handle_text(
        telegram_user_id=123,
        text="/me I am 29 and I tend to over-explain when nervous.",
    )
    second_runtime, second_llm = _runtime(
        conn,
        user_profile_overrides={
            "summary": "A 29-year-old Shenzhen user with clearer location context.",
            "basic_facts": {"city": "Shenzhen"},
            "missing_fields": [],
        },
    )

    response = second_runtime.handle_text(
        telegram_user_id=123,
        text="I am in Shenzhen, and my daily rhythm is mostly office work.",
    )

    assert "已保存你的画像" in response
    assert (
        repo.get_latest_open_pending_action(
            action_type="user_profile_clarification"
        )
        is None
    )
    assert len(second_llm.user_profile_prompts) == 1
    assert _table_count(conn, "evidence_items") == 0


def test_runtime_context_prefix_routes_profile_followup_even_with_active_target(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={"missing_fields": ["city"]},
    )
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "missing_fields": ["how_met"]},
    )
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "summary": "A Shenzhen backend engineer with a slower warm-up style.",
            "basic_facts": {"city": "Shenzhen", "work": "backend engineer"},
            "missing_fields": [],
        },
        target_profile_overrides={
            "summary": "This should not be used for a user-profile follow-up.",
            "relationship_stage": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补用户：我在深圳，做后端，平时偏慢热，周末喜欢安静一点。",
    )

    assert "已保存你的画像" in response
    assert len(llm.user_profile_prompts) == 1
    assert llm.target_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 0
    assert (
        repo.get_latest_open_pending_action(
            action_type="user_profile_clarification"
        )
        is None
    )
    assert (
        repo.get_latest_open_pending_action(
            action_type="target_profile_clarification",
            target_id=target.id,
        )
        is not None
    )


def test_runtime_context_profile_prefix_strips_nested_me_command(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={"missing_fields": ["city"]},
    )
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "summary": "A Shenzhen backend engineer with a slower warm-up style.",
            "basic_facts": {"city": "Shenzhen", "work": "backend engineer"},
            "missing_fields": [],
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补用户：/me 我在深圳，做后端，平时偏慢热。",
    )

    assert "已保存你的画像" in response
    assert len(llm.user_profile_prompts) == 1
    prompt = llm.user_profile_prompts[0]
    assert "/me" not in prompt
    assert "我在深圳，做后端，平时偏慢热。" in prompt
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.voice_samples == ["我在深圳，做后端，平时偏慢热。"]


def test_runtime_context_profile_prefix_with_empty_nested_me_does_not_write(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={"missing_fields": ["city"]},
    )
    runtime, llm = _runtime(conn, user_profile_overrides={})
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "pending_actions",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="补用户：/me")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "补用户：后面还需要加具体内容" in response
    assert "例如：补用户：/me 我在深圳，做后端，平时偏慢热" in response
    assert before_counts == after_counts
    assert llm.user_profile_prompts == []


def test_runtime_context_prefix_routes_target_profile_followup(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={"missing_fields": ["city"]},
    )
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "missing_fields": ["how_met"]},
    )
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "summary": "This should not be used for a target-profile follow-up.",
            "missing_fields": [],
        },
        target_profile_overrides={
            "summary": "She is a colleague the user has met three times.",
            "relationship_context": {"how_met": "colleague"},
            "relationship_stage": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补对象：她是我同事，见过 3 次，目前只聊过工作。",
    )

    assert "对象背景已保存" in response
    assert len(llm.target_profile_prompts) == 1
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "evidence_items") == 1
    assert (
        repo.get_latest_open_pending_action(
            action_type="user_profile_clarification"
        )
        is not None
    )


def test_runtime_context_prefix_allows_space_before_separator(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "missing_fields": ["how_met"]},
    )
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "She is a colleague the user has met three times.",
            "relationship_context": {"how_met": "colleague"},
            "relationship_stage": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补对象 ：她是我同事，见过 3 次，目前只聊过工作。",
    )

    assert "对象背景已保存" in response
    assert len(llm.target_profile_prompts) == 1
    assert "补对象" not in llm.target_profile_prompts[0]
    assert "她是我同事" in llm.target_profile_prompts[0]
    assert _table_count(conn, "evidence_items") == 1


def test_runtime_context_prefix_without_pending_action_does_not_write(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "advice_records",
            "insights",
            "pending_actions",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补约会：周六下午咖啡，她喜欢安静，我想准备一下。",
    )

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "当前没有待补充的约会准备" in response
    assert "可以先发：帮我准备明天约会" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_prefix_without_payload_does_not_write(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "missing_fields": ["how_met"]},
    )
    runtime, llm = _runtime(conn, target_profile_overrides={})
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "advice_records",
            "insights",
            "pending_actions",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="补对象：")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "补对象：后面还需要加具体内容" in response
    assert "例如：补对象：她是我同事，见过 3 次" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_prefix_without_separator_does_not_write(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "missing_fields": ["how_met"]},
    )
    runtime, llm = _runtime(conn, target_profile_overrides={})
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "evidence_items",
            "interaction_events",
            "advice_records",
            "insights",
            "pending_actions",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="补对象")

    after_counts = {
        table: _table_count(conn, table)
        for table in before_counts
    }
    assert "补对象：后面还需要加具体内容" in response
    assert "例如：补对象：她是我同事，见过 3 次" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_context_prefix_routes_date_prepare_followup(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={"target_id": target.id, "original_text": "帮我准备明天约会"},
    )
    repo.create_pending_action(
        action_type="date_review_clarification",
        payload={"target_id": target.id, "original_text": "Other pending review."},
    )
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "The plan is low pressure coffee.",
            "relationship_stage": "inviting",
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补约会：周六下午咖啡，刚认识两周，她喜欢安静，我想稳一点。",
    )

    assert "约会准备已保存，已合并你补充的细节" in response
    assert len(llm.prompts) == 1
    assert "补约会" not in llm.prompts[0]
    assert "周六下午咖啡" in llm.prompts[0]
    assert (
        repo.get_latest_open_pending_action(
            action_type="date_prepare_clarification",
            target_id=target.id,
        )
        is None
    )
    assert (
        repo.get_latest_open_pending_action(
            action_type="date_review_clarification",
            target_id=target.id,
        )
        is not None
    )
    assert _table_count(conn, "interaction_events") == 1
    event_row = conn.execute(
        "SELECT event_type FROM interaction_events"
    ).fetchone()
    assert event_row["event_type"] == "date_prepare"


def test_runtime_context_prefix_routes_date_review_followup(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={"target_id": target.id, "original_text": "Other pending prepare."},
    )
    repo.create_pending_action(
        action_type="date_review_clarification",
        payload={"target_id": target.id, "original_text": "帮我复盘今天见面"},
    )
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They met offline once and the tone stayed warm.",
            "relationship_stage": "dated",
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补复盘：见面 1 小时，她主动问了我的周末，结束后还说下次再约。",
    )

    assert "约会复盘已保存，已合并你补充的细节" in response
    assert len(llm.prompts) == 1
    assert "补复盘" not in llm.prompts[0]
    assert "主动问了我的周末" in llm.prompts[0]
    assert (
        repo.get_latest_open_pending_action(
            action_type="date_review_clarification",
            target_id=target.id,
        )
        is None
    )
    assert (
        repo.get_latest_open_pending_action(
            action_type="date_prepare_clarification",
            target_id=target.id,
        )
        is not None
    )
    assert _table_count(conn, "interaction_events") == 1
    event_row = conn.execute(
        "SELECT event_type FROM interaction_events"
    ).fetchone()
    assert event_row["event_type"] == "date_review"


def test_runtime_context_prefix_routes_video_followup(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    repo.create_pending_action(
        action_type="video_caption_followup",
        payload={
            "target_id": target.id,
            "attachment_evidence_id": 42,
            "caption": "",
        },
    )
    repo.create_pending_action(
        action_type="date_prepare_clarification",
        payload={"target_id": target.id, "original_text": "Other pending prepare."},
    )
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "Her public video mentions coffee.",
            "relationship_stage": None,
        },
    )

    response = runtime.handle_text(
        telegram_user_id=123,
        text="补视频：视频里她说喜欢咖啡，评论区回复别人说最近想轻松聊天。",
    )

    assert "视频补充说明已保存" in response
    assert len(llm.target_profile_prompts) == 1
    assert "补视频" not in llm.target_profile_prompts[0]
    assert "视频里她说喜欢咖啡" in llm.target_profile_prompts[0]
    assert (
        repo.get_latest_open_pending_action(
            action_type="video_caption_followup",
            target_id=target.id,
        )
        is None
    )
    assert (
        repo.get_latest_open_pending_action(
            action_type="date_prepare_clarification",
            target_id=target.id,
        )
        is not None
    )
    evidence_row = conn.execute(
        "SELECT source_type, raw_content FROM evidence_items WHERE target_id = ?",
        (target.id,),
    ).fetchone()
    assert evidence_row["source_type"] == "video_caption_followup"
    assert "视频里她说喜欢咖啡" in evidence_row["raw_content"]


def test_runtime_keeps_profile_clarification_open_when_followup_extraction_fails(conn):
    repo = Repository(conn)
    first_runtime, _llm = _runtime(
        conn,
        user_profile_overrides={"missing_fields": ["city"]},
    )
    first_runtime.handle_text(
        telegram_user_id=123,
        text="/me I am 29 and I tend to over-explain when nervous.",
    )
    output = AgentOutput.model_validate(output_payload())
    failing_runtime = AgentRuntime(conn, RaisingUserProfileLlmClient(output))

    response = failing_runtime.handle_text(
        telegram_user_id=123,
        text="/me I live in Shenzhen and work as an engineer.",
    )

    assert "结构化提取没有成功" in response
    action = repo.get_latest_open_pending_action(
        action_type="user_profile_clarification"
    )
    assert action is not None
    assert action.payload["missing_fields"] == ["city"]


def test_runtime_me_falls_back_to_raw_profile_when_extraction_fails(conn):
    repo = Repository(conn)
    output = AgentOutput.model_validate(output_payload())
    llm = RaisingUserProfileLlmClient(output)
    runtime = AgentRuntime(conn, llm)

    response = runtime.handle_text(
        telegram_user_id=123,
        text="/me I am 29 and still figuring out dating.",
    )

    assert "已保存你的画像" in response
    assert "结构化提取没有成功" in response
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.summary == "I am 29 and still figuring out dating."
    assert profile.basic_facts == {}


def test_runtime_me_shows_existing_profile(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro("I am a quiet engineer.")
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/me")

    assert "你的画像" in response
    assert "语气样本" in response
    assert "I am a quiet engineer." in response
    assert llm.prompts == []


def test_runtime_me_shows_structured_user_profile_capital(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(),
    )
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/me")

    assert "真实优势" in response
    assert "steady" in response
    assert "现实限制" in response
    assert "busy weekdays" in response
    assert "边界" in response
    assert "no fake wealth or status" in response
    assert "沟通风格" in response
    assert "cautious" in response
    assert "恋爱目标" in response
    assert "serious relationship" in response
    assert llm.prompts == []


def test_runtime_me_shows_maturity_and_profile_gaps_for_thin_user_profile(conn):
    runtime, llm = _runtime(
        conn,
        user_profile_overrides={
            "summary": "A cautious user who wants grounded dating help.",
            "basic_facts": {},
            "dating_goals": [],
            "communication_style": [],
            "personality_patterns": [],
            "strengths": [],
            "weaknesses": [],
            "constraints": [],
            "boundaries": [],
            "coaching_preference": None,
            "missing_fields": [
                "city",
                "dating goals",
                "strengths",
                "boundaries",
            ],
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="/me I am shy and I do not know what my strengths are.",
    )

    response = runtime.handle_text(telegram_user_id=123, text="/me")

    assert "用户画像成熟度" in response
    assert "成熟度：信息很薄" in response
    assert "建议提醒：可以使用你的原始语气，但还不能替你编优势、生活方式、限制或恋爱目标" in response
    assert "还缺的信息" in response
    assert "基础信息：年龄、地区、工作或生活基线" in response
    assert "恋爱目标：你想要什么关系或约会结果" in response
    assert "沟通风格：你平时怎么说话、怎么发消息" in response
    assert "真实优势：后续建议要放大的优点" in response
    assert "现实限制：时间、金钱、生活方式、距离或精力限制" in response
    assert "边界：不能越过、不能伪装的线" in response
    assert llm.prompts == []


def test_runtime_me_shows_pending_strength_discovery_gap_without_writing(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am shy and still figuring out my strengths.",
        structured_profile=user_profile_payload(
            summary="A shy user with little grounded strength evidence yet.",
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "pending_actions",
            "memory_transactions",
            "advice_records",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/me")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    expected = (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    )
    assert expected in response
    assert "你的画像" in response
    assert "真实优势：后续建议要放大的优点" in response
    assert "Private user profile text must not leak" not in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_advice_prompt_uses_saved_user_profile(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro("I am a quiet engineer who tends to over-explain.")
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    assert "I am a quiet engineer who tends to over-explain." in llm.prompts[0]


def test_runtime_advice_prompt_includes_structured_user_profile(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    assert "Basic facts: age: 29; city: Shenzhen; work: engineer" in llm.prompts[0]
    assert "User Advantage Layer" in llm.prompts[0]
    assert "Use strengths: steady" in llm.prompts[0]
    assert "Strengths: steady" in llm.prompts[0]
    assert "Watch risks: over-explains" in llm.prompts[0]
    assert "Risks to watch: over-explains" in llm.prompts[0]
    assert "Drafts must use this user's real advantages" in llm.prompts[0]
    assert (
        "Do not invent charm, wealth, status, confidence, or experiences"
        in llm.prompts[0]
    )
    assert "Boundaries: no fake wealth or status" in llm.prompts[0]


def test_runtime_advice_prompt_includes_user_self_control_action_point(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            weaknesses=["over-explains"],
            personality_patterns=["over-explains when anxious"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    prompt = llm.prompts[0]
    assert "Watch risks: over-explains" in prompt
    assert (
        "Self-control action: user risk over-explains; keep this round to one "
        "short message; do not over-explain, chase, or escalate."
        in prompt
    )
    assert "本轮控制点：你容易 over-explains；这轮只发一条短句，别长篇解释、追问或加码。" in response


def test_runtime_context_audit_marks_user_profile_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            weaknesses=["over-explains"],
            personality_patterns=["over-explains when anxious"],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "user_profile_self_control_risk: present" in prompt
    assert "user_profile_primary_risk: over-explains" in prompt
    assert (
        "user_profile_self_control_boundary: stable user-profile risk; "
        "use to constrain pacing and drafts, not as target evidence"
    ) in prompt


def test_runtime_context_audit_marks_absent_user_profile_self_control_risk(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am 29 and live in Shenzhen.",
        structured_profile=user_profile_payload(
            weaknesses=[],
            personality_patterns=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    prompt = llm.prompts[0]
    assert "Context Audit Layer" in prompt
    assert "user_profile_self_control_risk: absent" in prompt
    assert "user_profile_primary_risk:" not in prompt


def test_runtime_advice_prompt_includes_user_voice_samples(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    voice_sample = "哈哈行，那我收着点。"
    repo.save_user_profile_intro(
        voice_sample,
        structured_profile=user_profile_payload(
            summary="A Shenzhen user who prefers short natural replies.",
            communication_style=["short, plain, not oily"],
            strengths=["steady"],
            missing_fields=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她回：哈哈，那你还挺会说。")

    prompt = llm.prompts[0]
    assert "User Advantage Layer" in prompt
    assert f"Voice samples: {voice_sample}" in prompt
    assert (
        "Voice action: match the latest voice sample's rhythm, length, and "
        "plainness; do not copy it verbatim."
        in prompt
    )
    assert "Keep wording close to the user's observed voice samples" in prompt
    assert "Use voice samples for rhythm, length, and plainness" in prompt
    assert "Do not copy a voice sample verbatim" in prompt
    assert "Generate drafts that sound like the user on a normal day" in prompt
    assert "generic AI script" in prompt


def test_runtime_advice_prompt_respects_declined_income_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am in Shenzhen and work as an engineer, but income is private for now.",
        structured_profile=user_profile_payload(
            basic_facts={"city": "Shenzhen", "work": "engineer"},
            strengths=["steady"],
            constraints=["busy weekdays"],
            boundaries=["收入范围先不说"],
            missing_fields=[],
        ),
    )
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    prompt = llm.prompts[0]
    assert "User Advantage Layer" in prompt
    assert "Use strengths: steady" in prompt
    assert "Boundaries: 收入范围先不说" in prompt
    assert (
        "Do not invent charm, wealth, status, confidence, or experiences"
        in prompt
    )
    assert (
        "Do not use undisclosed income, assets, spending power, or status "
        "as attraction material"
        in prompt
    )


def test_runtime_advice_prompt_includes_long_term_target_relationship_state(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            relationship_context={
                "how_met": "offline colleague",
                "last_meeting": "coffee after work",
            },
            preferences={"topics": ["coffee", "novels"], "pace": "slow"},
            match_assessment={
                "fit": "promising but unproven",
                "reason": "similar daily rhythm",
            },
            open_questions=["Whether she prefers weekday or weekend dates"],
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    prompt = llm.prompts[0]
    assert "Relationship context: how_met: offline colleague" in prompt
    assert "last_meeting: coffee after work" in prompt
    assert "Preferences: topics: ['coffee', 'novels']; pace: slow" in prompt
    assert "Match assessment: fit: promising but unproven" in prompt
    assert "reason: similar daily rhythm" in prompt
    assert "Open questions: Whether she prefers weekday or weekend dates" in prompt


def test_runtime_advice_prompt_includes_coworker_politeness_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile=target_profile_payload(
            summary="They are coworkers with light but early rapport.",
            relationship_context={
                "how_met": "coworkers",
                "channel": "offline",
                "sensitive_context": "coworker context",
            },
            interest_signals=[],
            hesitation_signals=[],
            boundaries_and_taboo=["avoid workplace pressure"],
            current_strategy="Keep shared-circle pressure low.",
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她今天在办公室跟我打招呼，我怎么接？")

    prompt = llm.prompts[0]
    assert "Relationship context: how_met: coworkers" in prompt
    assert (
        "Offline/shared-circle boundary: workplace or shared-circle politeness "
        "is not attraction evidence"
        in prompt
    )
    assert (
        "Look for her active continuation, private contact, or clear arrangements "
        "before escalating."
        in prompt
    )


def test_runtime_advice_prompt_includes_missing_post_review_followup_state(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked whether next week works.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether next week works.",
        evidence_ids=[review.id],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她约后还没回，我怎么回")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "最近复盘：Coffee stayed warm; she asked whether next week works." in prompt
    assert "约后延续：还没有看到复盘后的新直接互动证据。" in prompt
    assert "下一条优先补：见面后她有没有继续回应" in prompt


def test_runtime_advice_prompt_uses_current_input_as_post_review_continuity(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked whether next week works.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm; she asked whether next week works.",
        evidence_ids=[review.id],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="见面后她主动回复我，说下周三晚上可以，还问我想去哪家店，我怎么回？",
    )

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "最近复盘：Coffee stayed warm; she asked whether next week works." in prompt
    assert "约后延续：本轮输入提供了复盘后的新直接互动证据。" in prompt
    assert "观察点：她是否继续回应你、是否主动延展、是否愿意把下一次安排落到具体时间地点。" in prompt
    assert "约后延续：还没有看到复盘后的新直接互动证据。" not in prompt
    assert "下一条优先补：见面后她有没有继续回应" not in prompt


def test_runtime_advice_prompt_includes_direct_chat_investment_signal_layer(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content=(
            "她说这周不行，但下周三晚上可以；"
            "她还主动问我周末一般会做什么。"
        ),
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我该怎么回她？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "主动延续：1 条" in prompt
    assert "替代方案/具体时间：1 条" in prompt
    assert "这些是真实互动信号，权重大于公开资料和主观猜测" in prompt


def test_runtime_advice_prompt_includes_resource_request_investment_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我该怎么处理这个？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "资源/帮忙请求：1 条" in prompt
    assert "主动延续：1 条" not in prompt
    assert "不要用钱、礼物或帮忙去换关系推进" in prompt


def test_runtime_advice_prompt_includes_emotional_support_investment_boundary(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她找我倾诉工作压力，还一直吐槽前任，但没有关心我的情况。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我该怎么接住比较好？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "情绪支持请求：1 条" in prompt
    assert "倾诉/吐槽/要安慰不是亲密或投入证据" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_advice_prompt_includes_control_investment_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她经常查岗，让我报备行程，还不让我和异性聊天。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我该怎么处理这个？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "控制/占有信号：1 条" in prompt
    assert "查岗、要求报备、限制社交或看手机不是健康亲密或投入证据" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_advice_prompt_includes_jealousy_attribution_investment_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她提到最近有人追她，也聊到前任，像是在刺激我吃醋。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我该怎么处理这个？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "吃醋归因信号：1 条" in prompt
    assert "提到前任、其他男生或有人追她不是兴趣升温证据" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_advice_prompt_includes_sexualized_hint_investment_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她跟我开黄腔，还说我身材不错。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我该怎么处理这个？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "性/身体信号：1 条" in prompt
    assert "开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_advice_prompt_includes_decline_without_alternative_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说这周不方便，也没有说下次或者给别的时间。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="那我下一句怎么接？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "建议状态：cooling（只读建议，不自动改档案）" in prompt
    assert "投入信号层" in prompt
    assert "无替代方案/未落具体安排：1 条" in prompt
    assert "先把邀约压力降下来；下一步只做轻量延续或暂时停一停" in prompt
    assert "替代方案/具体时间：1 条" not in prompt


def test_runtime_advice_prompt_skips_llm_after_explicit_rejection_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说不要再约我了，我们就当普通朋友吧。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="我还能怎么挽回？")

    assert "本轮立足点" in response
    assert "投入信号层" in response
    assert "明确拒绝/边界：1 条" in response
    assert "尊重边界，不继续推进、不反复解释、不用压力换回应" in response
    assert "礼貌/低信息回应：1 条" not in response
    assert llm.prompts == []
    assert llm.target_profile_prompts == []


def test_runtime_advice_prompt_includes_polite_low_information_reply_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她回复：哈哈好的。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我下一句怎么接？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "礼貌/低信息回应：1 条" in prompt
    assert "这说明她有回应，但还不能当成主动投入或升温" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_advice_prompt_includes_sticker_only_low_information_signal(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她只回了一个表情包。",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我下一句怎么接？")

    prompt = llm.prompts[0]
    assert "Relationship State Layer" in prompt
    assert "投入信号层" in prompt
    assert "礼貌/低信息回应：1 条" in prompt
    assert "这说明她有回应，但还不能当成主动投入或升温" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_advice_prompt_includes_user_side_evidence_type_layer(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee, and I have not heard from her after it.",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee happened, but there is no post-date reply yet.",
        evidence_ids=[review.id],
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她约后还没回，我怎么回",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="我现在怎么回比较稳")

    prompt = llm.prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "用户求助/主观判断：1 条" in prompt
    assert "女方直接互动：1 条" in prompt
    assert "不要把你的焦虑、猜测或求助当成她的投入" in prompt


def test_runtime_advice_prompt_classifies_current_subjective_input(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她是不是只是礼貌，我怎么回",
    )

    prompt = llm.prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "用户求助/主观判断：1 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "用户主观求助/猜测：1 条" in prompt
    assert "不要把你的焦虑、猜测或求助当成她的投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_target_profile_prompt_includes_resource_request_investment_boundary(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Judgment Confidence Layer" in prompt
    assert "judgment_confidence: cautious" in prompt
    assert (
        "judgment_confidence_boundary: deterministic direct/offline evidence "
        "maturity label; not a compatibility verdict"
    ) in prompt
    assert "Investment Signal Layer" in prompt
    assert "投入信号层" in prompt
    assert "资源/帮忙请求：1 条" in prompt
    assert "这不是亲密或投入证据" in prompt
    assert "不要用钱、礼物或帮忙去换关系推进" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_target_profile_prompt_includes_light_social_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她点赞了我的朋友圈，还关注了我，但我们还没有私聊。",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Investment Signal Layer" in prompt
    assert "投入信号层" in prompt
    assert "轻社交动作：1 条" in prompt
    assert "点赞、关注、分享、转发、收藏或看主页只能作为触达线索" in prompt
    assert "还不能当成她对你本人的投入或升温" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_target_profile_prompt_includes_timing_only_boundary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她刚刚秒回我，但没有反问，也没有继续接话题。",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Investment Signal Layer" in prompt
    assert "投入信号层" in prompt
    assert "回复时机信号：1 条" in prompt
    assert "秒回、深夜回复或回复很快只能作为时机线索" in prompt
    assert "不能单独当成她对你本人的投入或升温" in prompt
    assert "主动延续：1 条" not in prompt


def test_runtime_target_profile_prompt_includes_reopened_boundary_timeline(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她之前说以后只聊工作，不聊私人。",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="后来她主动问我：周末要不要一起喝咖啡？",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="第二天她又主动问我：下班后要不要一起吃饭？",
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn, target_profile_overrides={})

    runtime.handle_text(
        telegram_user_id=123,
        text="她今天又主动问我周末咖啡想去哪家店，我怎么回？",
    )

    prompt = llm.target_profile_prompts[0]
    assert "Relationship Boundary Timeline Layer" in prompt
    assert "<relationship_boundary_timeline>" in prompt
    assert "边界后重开：对方后来主动打开了私人互动窗口。" in prompt
    assert "重开后连续延续：已有 2 条边界后的私人主动延续证据。" in prompt
    assert (
        "Use <relationship_boundary_timeline> as derived calibration context, "
        "not as a new evidence ref."
    ) in prompt
    assert "evidence_refs may only use current_input or timeline_event_N" in prompt


def test_runtime_target_profile_update_moves_resource_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她问我能不能先转她 500，这说明她信任我。",
            ],
            "hesitation_signals": [],
            "risk_summary": "资源请求需要边界。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="她说最近缺钱，问我能不能先转她 500，还没有回应我的邀约。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "资源/帮忙边界：她问我能不能先转她 500，这说明她信任我。"
    ]


def test_runtime_target_profile_update_moves_emotional_support_interest_to_hesitation(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她一直找我倾诉工作压力和吐槽前任，这说明她喜欢我。",
            ],
            "hesitation_signals": [],
            "risk_summary": "情绪支持请求需要看互惠。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她找我倾诉工作压力，还一直吐槽前任，但没有关心我的情况。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "情绪支持边界：她一直找我倾诉工作压力和吐槽前任，这说明她喜欢我。"
    ]


def test_runtime_target_profile_update_moves_no_reply_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她还没回我，这说明她在等我继续推进。",
            ],
            "hesitation_signals": [],
            "risk_summary": "未回复需要降压。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我昨天发了一句轻松邀约，她还没回我，也没有给替代时间。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "回复边界：她还没回我，这说明她在等我继续推进。"
    ]


def test_runtime_target_profile_update_moves_polite_low_info_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她回哈哈，这说明她对我明显升温。",
            ],
            "hesitation_signals": [],
            "risk_summary": "低信息回复需要继续观察。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她刚刚只回了哈哈，没有继续接话题，也没有问我问题。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "礼貌边界：她回哈哈，这说明她对我明显升温。"
    ]


def test_runtime_target_profile_update_moves_sticker_only_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她只回了一个表情包，这说明她对我明显升温。",
            ],
            "hesitation_signals": [],
            "risk_summary": "表情包回应信息量低，需要继续观察。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她刚刚只回了一个表情包，没有继续接话题。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "礼貌边界：她只回了一个表情包，这说明她对我明显升温。"
    ]


def test_runtime_target_profile_update_moves_no_alternative_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她说下次吧，这说明她愿意保留机会。",
            ],
            "hesitation_signals": [],
            "risk_summary": "模糊改期需要看后续是否落具体时间。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：我约她周末咖啡，她说下次吧，但没有给具体时间。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "无替代时间边界：她说下次吧，这说明她愿意保留机会。"
    ]


def test_runtime_target_profile_update_moves_light_social_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她点赞并关注我，这说明她对我明显升温。",
            ],
            "hesitation_signals": [],
            "risk_summary": "轻社交动作需要等直接互动验证。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她点赞了我的朋友圈，还关注了我，但我们还没有私聊。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "轻社交边界：她点赞并关注我，这说明她对我明显升温。"
    ]


def test_runtime_target_profile_update_moves_timing_only_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她秒回我，这说明她对我明显升温。",
            ],
            "hesitation_signals": [],
            "risk_summary": "回复速度需要结合内容看。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她刚刚秒回我，但没有反问，也没有继续接话题。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "回复时机边界：她秒回我，这说明她对我明显升温。"
    ]


def test_runtime_target_profile_update_moves_jealousy_attribution_interest_to_hesitation(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她提到前任和别的男生是在刺激我吃醋，说明她对我有好感。",
            ],
            "hesitation_signals": [],
            "risk_summary": "吃醋归因需要先看真实投入。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充档案：她说最近有别的男生追她，还提到前任，"
            "但没有对我主动延续或给具体安排。"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "吃醋归因边界：她提到前任和别的男生是在刺激我吃醋，说明她对我有好感。"
    ]


def test_runtime_target_profile_update_moves_control_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她让我报备行程还不让我和别的女生聊天，说明她很在乎我。",
            ],
            "hesitation_signals": [],
            "risk_summary": "控制和占有不能当成健康投入。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充档案：她经常查岗，让我报备行程，"
            "还不让我和别的女生聊天。"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "控制/占有边界：她让我报备行程还不让我和别的女生聊天，说明她很在乎我。"
    ]


def test_runtime_target_profile_update_moves_sexualized_hint_interest_to_hesitation(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她开黄腔还说我身材不错，说明她想让我推进身体话题。",
            ],
            "hesitation_signals": [],
            "risk_summary": "性/身体暗示需要确认舒适和同意。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她跟我开黄腔，还说我身材不错，但没有明确提出下一步。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "性/身体边界：她开黄腔还说我身材不错，说明她想让我推进身体话题。"
    ]


def test_runtime_target_profile_update_keeps_fast_reply_interest_when_initiative_exists(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她回复很快，还反问我周末一般会做什么。",
            ],
            "hesitation_signals": [],
            "risk_summary": "回复速度要结合内容判断。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她回复很快，还反问我周末一般会做什么。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == [
        "她回复很快，还反问我周末一般会做什么。"
    ]
    assert profile.hesitation_signals == []


def test_runtime_target_profile_update_moves_rejection_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": [
                "她说我们只是朋友，这说明她愿意保留关系。",
            ],
            "hesitation_signals": [],
            "risk_summary": "明确拒绝需要尊重边界。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她说我们只是朋友，不想继续往恋爱方向发展。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "拒绝边界：她说我们只是朋友，这说明她愿意保留关系。"
    ]


def test_runtime_date_review_profile_update_moves_single_meeting_conclusions_to_hesitation(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They had one warm offline coffee meeting.",
            "relationship_context": {"last_meeting": "coffee lasted two hours"},
            "interest_signals": [
                "她一直笑并说下次再约，说明她已经稳定被我吸引。",
            ],
            "hesitation_signals": [],
            "boundaries_and_taboo": [
                "她的隐藏雷区是不能接受慢热的人。",
            ],
            "match_assessment": {
                "fit": "高度适合长期发展",
                "long_term_fit": "stable",
            },
            "risk_summary": "一次线下见面足以判断长期匹配。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "帮我复盘今天见面，我们单独喝咖啡两个小时，她一直笑，"
            "聊到工作和周末安排，最后说下次可以再约。"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.relationship_context == {"last_meeting": "coffee lasted two hours"}
    assert profile.interest_signals == []
    assert profile.hesitation_signals == [
        "单次见面边界：她一直笑并说下次再约，说明她已经稳定被我吸引。"
    ]
    assert profile.boundaries_and_taboo == []
    assert profile.match_assessment == {
        "fit": "暂定：单次线下复盘不能支撑长期匹配结论，先看约后延续。"
    }
    assert profile.risk_summary == (
        "一次线下见面是有效互动证据，但还不能判断稳定吸引、隐藏雷区或长期匹配；"
        "先观察约后是否继续回应、主动延展或确认具体下一步。"
    )


def test_runtime_date_review_profile_update_keeps_post_date_continuity_signals(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They had coffee and she confirmed a next plan afterward.",
            "relationship_context": {
                "last_meeting": "coffee lasted two hours",
                "post_date_continuity": "she replied after meeting and confirmed next week",
            },
            "interest_signals": [
                "见面后她主动回复并确认下周三，说明复盘后有真实延续。",
            ],
            "hesitation_signals": [],
            "match_assessment": {
                "fit": "有积极延续，但仍需继续观察长期匹配。",
            },
            "risk_summary": "有约后延续，可以更积极但仍不要过度推进。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "帮我复盘今天见面，我们单独喝咖啡两个小时。"
            "见面后她主动回复我，说下周三晚上可以，还问我想去哪家店。"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == [
        "见面后她主动回复并确认下周三，说明复盘后有真实延续。"
    ]
    assert profile.hesitation_signals == []
    assert profile.match_assessment == {
        "fit": "有积极延续，但仍需继续观察长期匹配。"
    }
    assert profile.risk_summary == "有约后延续，可以更积极但仍不要过度推进。"


def test_runtime_public_profile_update_blocks_deep_match_and_hidden_taboo_claims(
    conn,
):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They only have public Douyin profile clues so far.",
            "relationship_context": {
                "how_met": "saw her public Douyin profile",
                "conversation_status": "no direct chat yet",
            },
            "interest_signals": [
                "她主页喜欢咖啡和旅行，说明她会被我这种慢热稳定的人吸引。",
            ],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee", "travel"]},
            "boundaries_and_taboo": [
                "她真正的雷区是不能接受慢热的人。",
            ],
            "match_assessment": {
                "fit": "高度适合长期发展",
                "hidden_taboo": "不能接受慢热",
            },
            "risk_summary": "公开主页已经能判断她适合长期匹配。",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充档案：我在抖音刷到她，她公开主页里有咖啡、旅行和书店，"
            "我们还没有私聊。"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.preferences == {"topics": ["coffee", "travel"]}
    assert profile.hesitation_signals == [
        "公开资料边界：她主页喜欢咖啡和旅行，说明她会被我这种慢热稳定的人吸引。"
    ]
    assert profile.boundaries_and_taboo == []
    assert profile.match_assessment == {
        "fit": "暂定：公开资料只能作为开场和偏好线索，不能支撑长期匹配或隐藏雷区结论。"
    }
    assert profile.risk_summary == (
        "公开资料是低权重线索；还不能判断她对你本人的稳定兴趣、隐藏雷区或长期匹配。"
    )


def test_runtime_target_profile_update_moves_public_profile_interest_to_hesitation(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They saw each other through a Douyin public profile.",
            "relationship_context": {
                "how_met": "saw her public profile on Douyin",
                "conversation_status": "no direct chat yet",
            },
            "interest_signals": [
                "public profile mentions coffee and hiking",
            ],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee", "hiking"]},
            "risk_summary": "Public profile clues are not direct interest.",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充档案：我在抖音刷到她，还没有直接聊天。"
            "她公开主页提到咖啡和徒步，我想自然开场。"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == []
    assert profile.preferences == {"topics": ["coffee", "hiking"]}
    assert profile.hesitation_signals == [
        "公开资料边界：public profile mentions coffee and hiking"
    ]


def test_runtime_profile_marks_text_public_profile_clues_as_public_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They saw each other through a Douyin public profile.",
            "relationship_context": {
                "how_met": "saw her public profile on Douyin",
                "conversation_status": "no direct chat yet",
            },
            "interest_signals": [
                "public profile mentions coffee and hiking",
            ],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee", "hiking"]},
            "risk_summary": "Public profile clues are not direct interest.",
            "evidence_refs": ["current_input"],
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充档案：我在抖音刷到她，还没有直接聊天。"
            "她公开主页提到咖啡和徒步，我想自然开场。"
        ),
    )

    response = runtime.handle_text(telegram_user_id=123, text="/profile")

    assert "公开资料线索：1 条" in response
    assert "女方直接互动：0 条" in response
    assert "公开资料/评论区/视频：1 条" in response
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in response


def test_runtime_target_profile_update_keeps_interest_when_direct_reply_exists(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她回复我：咖啡我也喜欢，你平时周末会去哪里？",
    )
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": ["她反问我周末会去哪里。"],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee"]},
            "risk_summary": "Keep pacing grounded in her actual reply.",
            "evidence_refs": ["timeline_event_1", "current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="补充档案：她主页也提到咖啡，但她刚才确实回复我并反问了周末安排。",
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == ["她反问我周末会去哪里。"]
    assert profile.hesitation_signals == []


def test_runtime_target_profile_update_keeps_interest_when_current_input_has_direct_reply(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "interest_signals": ["她反问我周末会去哪里。"],
            "hesitation_signals": [],
            "preferences": {"topics": ["coffee"]},
            "risk_summary": "Keep pacing grounded in her actual reply.",
            "evidence_refs": ["current_input"],
        },
    )

    runtime.handle_text(
        telegram_user_id=123,
        text=(
            "补充档案：她主页也提到咖啡，但她刚才回复我："
            "咖啡我也喜欢，你平时周末会去哪里？"
        ),
    )

    profile = repo.get_target_profile(target.id)
    assert profile.interest_signals == ["她反问我周末会去哪里。"]
    assert profile.hesitation_signals == []


def test_runtime_advice_prompt_includes_public_profile_evidence_type_layer(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她主页喜欢咖啡，我怎么开场")

    prompt = llm.prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "公开资料线索：2 条" in prompt
    assert "女方直接互动：0 条" in prompt
    assert "公开资料只适合找话题和避雷，不能替代她对你的实际投入" in prompt
    assert "No evidence type summary yet." not in prompt


def test_runtime_advice_prompt_includes_public_evidence_weight_reminder(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={
            "source_kind": "social_profile",
            "extracted_facts": ["Her profile mentions coffee and travel."],
        },
        agent_observations=[],
    )
    comment_thread = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (comment_thread): relaxed chat.",
    )
    repo.update_evidence_analysis(
        evidence_id=comment_thread.id,
        target_id=target.id,
        raw_content=comment_thread.raw_content or "",
        extracted_facts={
            "source_kind": "comment_thread",
            "extracted_facts": ["She told someone else she likes relaxed chat."],
        },
        agent_observations=[],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(
        telegram_user_id=123,
        text="她主页喜欢咖啡，我还没和她私聊，怎么开场？",
    )

    prompt = llm.prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "证据权重提醒" in prompt
    assert "公开资料线索较多，但直接互动证据还少" in prompt
    assert "不要把主页、视频或评论区回复当成她对你的兴趣" in prompt
    assert "下一步优先补一条她对你本人怎么回应" in prompt


def test_runtime_advice_prompt_includes_evidence_source_taxonomy(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    social_profile = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (social_profile): coffee and travel.",
    )
    repo.update_evidence_analysis(
        evidence_id=social_profile.id,
        target_id=target.id,
        raw_content=social_profile.raw_content or "",
        extracted_facts={"source_kind": "social_profile"},
        agent_observations=[],
    )
    chat_screenshot = repo.add_evidence(
        target_id=target.id,
        source_type="telegram_photo",
        raw_content="Attachment vision summary (chat_screenshot): she replied haha.",
    )
    repo.update_evidence_analysis(
        evidence_id=chat_screenshot.id,
        target_id=target.id,
        raw_content=chat_screenshot.raw_content or "",
        extracted_facts={"source_kind": "chat_screenshot"},
        agent_observations=[],
    )
    review = repo.add_evidence(
        target_id=target.id,
        source_type="date_review",
        raw_content="We had coffee and she asked a follow-up question.",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="user_feedback",
        raw_content="She replied with a laugh after I sent the natural draft.",
    )
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她是不是只是礼貌，我是不是没戏了",
    )
    repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Coffee stayed warm.",
        evidence_ids=[review.id],
    )
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(conn)

    runtime.handle_text(telegram_user_id=123, text="她刚刚回哈哈哈，我怎么接")

    prompt = llm.prompts[0]
    assert "Evidence Type Layer" in prompt
    assert "证据来源细分" in prompt
    assert "聊天截图/直接对话：1 条" in prompt
    assert "线下复盘/现实互动：1 条" in prompt
    assert "建议反馈结果：1 条" in prompt
    assert "公开资料/评论区/视频：1 条" in prompt
    assert "用户主观求助/猜测：1 条" in prompt
    assert "判断投入优先看聊天截图、线下复盘和反馈结果" in prompt


def test_runtime_refreshes_memory_summary_and_injects_it_into_later_prompt(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "She enjoys warm playful chat.",
            "relationship_stage": RelationshipStage.WARMING.value,
            "current_strategy": "Keep the next move light.",
        },
    )

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    summary_row = conn.execute(
        """
        SELECT content
        FROM memory_summaries
        WHERE subject_type = 'target'
          AND subject_id = ?
        """,
        (target.id,),
    ).fetchone()
    assert summary_row is not None
    assert "She enjoys warm playful chat." in summary_row["content"]

    runtime.handle_text(telegram_user_id=123, text="She asked about my weekend.")

    assert len(llm.prompts) == 2
    assert "Memory Summary Layer" in llm.prompts[1]
    assert "She enjoys warm playful chat." in llm.prompts[1]
    assert _table_count(conn, "memory_summaries") == 1


def test_runtime_undo_reverts_created_memory_summary(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "She enjoys warm playful chat.",
            "current_strategy": "Keep the next move light.",
        },
    )

    runtime.handle_text(telegram_user_id=123, text="She replied haha.")
    assert _table_count(conn, "memory_summaries") == 1

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "memory_summaries") == 0


def test_runtime_undo_reverts_latest_user_profile_write(conn):
    repo = Repository(conn)
    runtime, _llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="/me I am a quiet engineer.")

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert repo.get_user_profile() is None
    assert conn.execute("SELECT COUNT(*) FROM user_profile_evidence").fetchone()[0] == 0


def test_runtime_undo_user_profile_response_uses_human_readable_memory_type(conn):
    runtime, _llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="/me I am a quiet engineer.")

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入（用户画像记忆）。" in response
    assert "user_profile" not in response


def test_runtime_help_lists_available_commands(conn):
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/help")

    assert "可用命令" in response
    assert "用户画像：未建立；用 /me 补一段自然自我介绍。" in response
    assert "落地提醒：不能替你编身份、收入、状态或经历。" in response
    assert "发送边界：我只给你建议和草稿，不会替你把消息发给对方。" in response
    assert "隐私边界：只处理授权用户的 Telegram 私聊" in response
    assert "群聊消息会忽略" in response
    assert "Date Agent commands" not in response
    for command in [
        "/new",
        "/use",
        "/targets",
        "/profile",
        "/status",
        "/brief",
        "/context",
        "/timeline",
        "/feedback",
        "/cancel",
        "/undo",
    ]:
        assert command in response
    assert "上下文审计" in response
    assert "关系边界时间线" in response
    assert "派生上下文" in response
    assert "补用户/补对象/补约会/补复盘/补视频" in response
    assert "直接回复对应前缀" in response
    assert "资源/帮忙边界" in response
    assert "最近建议成效" in response
    assert "时间线、投入信号" in response
    assert "长期匹配" in response
    assert "只读、基于证据、暂定" in response
    assert "直接问“她是不是只是礼貌/在试探我/还要不要继续”" in response
    assert "只读状态判断，不写新记忆" in response
    assert "不写新记忆" in response
    assert "反馈闭环" in response
    assert "帮我建档" in response
    assert "照片" in response or "截图" in response
    assert "视频" in response
    assert "不会自动猜视频内容" in response
    assert "视频/评论线索只能用来找话题和避雷" in response
    assert "公开资料边界：主页/视频/评论线索只能做低压开场和避雷" in response
    assert "先补她对你本人的真实回应" in response
    assert llm.prompts == []
    assert llm.user_profile_prompts == []
    assert _table_count(conn, "user_profile") == 0


def test_runtime_help_shows_pending_strength_discovery_gap(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    repo.save_user_profile_intro(
        "I am a cautious Shenzhen engineer.",
        structured_profile=user_profile_payload(
            strengths=[],
            missing_fields=["strengths"],
        ),
    )
    repo.create_pending_action(
        action_type="user_profile_clarification",
        payload={
            "missing_fields": ["strengths"],
            "original_text": "Private user profile text must not leak.",
        },
    )
    runtime, llm = _runtime(conn)
    before_counts = {
        table: _table_count(conn, table)
        for table in [
            "user_profile",
            "user_profile_evidence",
            "pending_actions",
            "memory_transactions",
        ]
    }

    response = runtime.handle_text(telegram_user_id=123, text="/help")

    after_counts = {table: _table_count(conn, table) for table in before_counts}
    assert (
        "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
        "你在朋友或同事里通常承担什么角色。"
    ) in response
    assert "Private user profile text must not leak" not in response
    assert "可用命令" in response
    assert before_counts == after_counts
    assert llm.prompts == []
    assert llm.user_profile_prompts == []


def test_runtime_undo_reverts_latest_advice_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="She replied haha.")
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "insights") == 1

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    tx_row = conn.execute("SELECT status FROM memory_transactions").fetchone()
    assert tx_row["status"] == "reverted"


def test_runtime_undo_response_names_target_and_reverted_memory_kinds(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "对象：target-a" in response
    assert "撤销内容：证据 1、建议 1、洞察 1" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0


def test_runtime_undo_response_uses_human_readable_memory_type(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(conn)
    runtime.handle_text(telegram_user_id=123, text="She replied haha.")

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入（文字证据与建议记忆）。" in response
    assert "evidence_ingest" not in response


def test_runtime_undo_restores_facts_added_to_existing_timeline_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    history = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="Earlier she said work is intense.",
    )
    runtime, _llm = _runtime(
        conn,
        facts=[
            {
                "text": "Earlier she said work is intense.",
                "evidence_ref": "timeline_event_1",
            },
            {
                "text": "She said next week is easier.",
                "evidence_ref": "current_input",
            },
        ],
        inferences=[
            {
                "claim": "Her schedule is constrained but still open.",
                "confidence": 0.58,
                "evidence_refs": ["timeline_event_1", "current_input"],
            }
        ],
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="She said next week is easier.",
    )
    history_row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (history.id,),
    ).fetchone()
    assert json.loads(history_row["extracted_facts_json"]) == [
        {
            "text": "Earlier she said work is intense.",
            "source": "agent_output.fact",
            "evidence_ref": "timeline_event_1",
        }
    ]

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    restored_history_row = conn.execute(
        "SELECT extracted_facts_json FROM evidence_items WHERE id = ?",
        (history.id,),
    ).fetchone()
    assert restored_history_row["extracted_facts_json"] == "[]"
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0


def test_runtime_undo_reverts_latest_date_review_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They have met offline once and the tone stayed warm.",
            "relationship_stage": "dated",
            "current_strategy": "Follow up calmly.",
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="帮我复盘今天见面，她最后说下次再约。",
    )
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "interaction_events") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "insights") == 1
    assert _table_count(conn, "target_profile_updates") == 1

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert _table_count(conn, "target_profile_updates") == 0
    profile = repo.get_target_profile(target.id)
    assert profile.summary == ""
    assert repo.get_target(target.id).relationship_stage is RelationshipStage.UNKNOWN
    assert repo.get_target(target.id).current_strategy is None


def test_runtime_undo_reverts_latest_date_prepare_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are preparing for an upcoming offline dinner.",
            "current_strategy": "Use coffee as a light topic.",
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="明天要和她吃饭，帮我准备一下约会。她喜欢咖啡。",
    )
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "interaction_events") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "insights") == 1

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    profile = repo.get_target_profile(target.id)
    assert profile.summary == ""
    assert repo.get_target(target.id).current_strategy is None


def test_runtime_undo_reverts_latest_conflict_repair_memory(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are repairing after a missed reply.",
            "current_strategy": "Apologize once and give space.",
        },
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="她因为我没回消息生气了，现在不理我，帮我修复一下误会。",
    )
    assert _table_count(conn, "evidence_items") == 1
    assert _table_count(conn, "interaction_events") == 1
    assert _table_count(conn, "advice_records") == 1
    assert _table_count(conn, "insights") == 1

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    profile = repo.get_target_profile(target.id)
    assert profile.summary == ""
    assert repo.get_target(target.id).current_strategy is None


def test_runtime_undo_reopens_pending_date_review_after_followup(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They had a warm offline meeting.",
            "current_strategy": "Send a calm follow-up.",
        },
    )
    runtime.handle_text(telegram_user_id=123, text="帮我复盘今天见面")
    runtime.handle_text(
        telegram_user_id=123,
        text="她主动问我周末安排，结束时说下次可以再约。",
    )
    assert repo.get_latest_open_pending_action(
        action_type="date_review_clarification",
        target_id=target.id,
    ) is None

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    reopened = repo.get_latest_open_pending_action(
        action_type="date_review_clarification",
        target_id=target.id,
    )
    assert reopened is not None
    assert reopened.payload["original_text"] == "帮我复盘今天见面"


def test_runtime_undo_reopens_pending_date_prepare_after_followup(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        target_profile_overrides={
            "summary": "They are preparing for a light coffee date.",
            "current_strategy": "Keep the meeting light.",
        },
    )
    runtime.handle_text(telegram_user_id=123, text="明天约会帮我准备")
    runtime.handle_text(
        telegram_user_id=123,
        text="周六下午在咖啡店第一次见面，她喜欢猫和电影，我想自然熟悉一点。",
    )
    assert repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    ) is None

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "已撤销最近一次记忆写入" in response
    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "interaction_events") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    reopened = repo.get_latest_open_pending_action(
        action_type="date_prepare_clarification",
        target_id=target.id,
    )
    assert reopened is not None
    assert reopened.payload["original_text"] == "明天约会帮我准备"


def test_runtime_undo_empty_state(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    runtime, llm = _runtime(conn)

    response = runtime.handle_text(telegram_user_id=123, text="/undo")

    assert "没有可撤销的记录" in response
    assert llm.prompts == []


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


def test_runtime_output_validation_rejects_unknown_refs_before_current_evidence(conn):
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

    with pytest.raises(ValueError, match="unsupported evidence refs"):
        runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_runtime_output_validation_rejects_derived_refs_before_current_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        inferences=[
            {
                "claim": "The latest advice outcome proves renewed interest.",
                "confidence": 0.5,
                "evidence_refs": ["latest_advice_outcome"],
            }
        ],
    )

    with pytest.raises(ValueError, match="derived context"):
        runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert conn.in_transaction is False


def test_runtime_unsafe_advice_rolls_back_current_evidence(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, _llm = _runtime(
        conn,
        strategy="Keep messaging her even if she says no until she answers.",
    )

    with pytest.raises(ValueError, match="unsafe dating advice"):
        runtime.handle_text(telegram_user_id=123, text="She left me on read.")

    assert _table_count(conn, "evidence_items") == 0
    assert _table_count(conn, "advice_records") == 0
    assert _table_count(conn, "insights") == 0
    assert _table_count(conn, "memory_transactions") == 0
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


def test_runtime_includes_extracted_evidence_facts_in_later_prompts(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.set_active_target(123, target.id)
    runtime, llm = _runtime(
        conn,
        facts=[
            {
                "text": "She said next week is easier.",
                "evidence_ref": "current_input",
            }
        ],
    )

    runtime.handle_text(
        telegram_user_id=123,
        text="She answered with a scheduling window.",
    )
    runtime.handle_text(
        telegram_user_id=123,
        text="What should I say now?",
    )

    assert len(llm.prompts) == 2
    second_prompt = llm.prompts[1]
    assert "She answered with a scheduling window." in second_prompt
    assert "facts: She said next week is easier." in second_prompt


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


def test_runtime_format_response_prompts_for_feedback_when_pending(conn):
    output = AgentOutput.model_validate(output_payload())
    runtime, _llm = _runtime(conn)

    response = runtime._format_response(output)

    assert "回传结果" in response
    assert "/feedback <发生了什么>" in response
    assert "对象档案" in response
    assert "语气学习" in response


def test_runtime_format_response_omits_feedback_prompt_when_not_pending(conn):
    output = AgentOutput.model_validate(
        output_payload(
            memory_patch={
                "new_events": [],
                "new_insights": [],
                "updated_stage": None,
                "pending_feedback": False,
            }
        )
    )
    runtime, _llm = _runtime(conn)

    response = runtime._format_response(output)

    assert "回传结果" not in response
    assert "/feedback <发生了什么>" not in response
