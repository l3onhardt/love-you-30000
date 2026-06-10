import json
import sqlite3

import pytest

from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.domain.models import (
    EvidenceItem,
    InteractionEvent,
    MemorySummary,
    PendingAction,
    Target,
    TargetProfile,
    UserProfile,
)
from date_agent.domain.stages import RelationshipStage


@pytest.fixture
def conn(tmp_path):
    db_conn = connect(tmp_path / "state.db")
    migrate(db_conn)
    try:
        yield db_conn
    finally:
        db_conn.close()


def _insert_advice(
    conn: sqlite3.Connection,
    *,
    target_id: str,
    trigger_evidence_id: int,
    strategy: str,
    draft_natural: str,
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
          created_at,
          updated_at
        )
        VALUES (?, ?, ?, 'safe', ?, 'progressive', ?, ?)
        """,
        (target_id, trigger_evidence_id, strategy, draft_natural, created_at, created_at),
    )
    conn.commit()
    return cur.lastrowid


def test_create_and_switch_targets(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    try:
        repo = Repository(conn)
        user_id = 123

        repo.upsert_telegram_user(user_id, allowed=True)
        target = repo.create_target(alias="target-a", source="telegram")
        repo.set_active_target(user_id, target.id)

        loaded = repo.get_active_target(user_id)

        assert loaded is not None
        assert isinstance(loaded, Target)
        assert loaded.alias == "target-a"
        assert loaded.source == "telegram"
        assert loaded.relationship_stage is RelationshipStage.UNKNOWN
        assert loaded.status == "active"
    finally:
        conn.close()


def test_create_target_creates_profile_row(conn):
    repo = Repository(conn)

    target = repo.create_target(alias="target-a", source="telegram")

    row = conn.execute(
        """
        SELECT updated_at
        FROM target_profile
        WHERE target_id = ?
        """,
        (target.id,),
    ).fetchone()
    assert row is not None
    assert isinstance(row["updated_at"], float)


def test_get_target_profile_returns_empty_profile_for_new_target(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")

    profile = repo.get_target_profile(target.id)

    assert isinstance(profile, TargetProfile)
    assert profile.target_id == target.id
    assert profile.summary == ""
    assert profile.identity == {}
    assert profile.interest_signals == []


def test_create_target_rejects_duplicate_alias_without_extra_rows(conn):
    repo = Repository(conn)
    repo.create_target(alias="target-a", source="telegram")

    with pytest.raises(sqlite3.IntegrityError):
        repo.create_target(alias="target-a", source="telegram")

    assert conn.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM target_profile").fetchone()[0] == 1


def test_update_target_profile_persists_structured_fields(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")

    profile = repo.update_target_profile(
        target.id,
        structured_profile={
            "summary": "She replies warmly but slowly.",
            "identity": {"source": "Douyin"},
            "relationship_context": {"how_met": "social media"},
            "communication_style": ["warm", "short replies"],
            "interest_signals": ["replied with humor"],
            "hesitation_signals": ["slow response"],
            "preferences": {"topics": ["travel", "food"]},
            "boundaries_and_taboo": ["avoid pressure"],
            "match_assessment": {"fit": "uncertain"},
            "risk_summary": "Evidence is thin.",
            "open_questions": ["What pace is comfortable for her?"],
            "relationship_stage": "warming",
            "current_strategy": "Keep rapport light.",
            "evidence_refs": ["current_input"],
        },
    )

    assert profile.summary == "She replies warmly but slowly."
    assert profile.identity == {"source": "Douyin"}
    assert profile.communication_style == ["warm", "short replies"]
    assert profile.interest_signals == ["replied with humor"]
    assert profile.hesitation_signals == ["slow response"]
    assert profile.preferences == {"topics": ["travel", "food"]}
    assert profile.boundaries_and_taboo == ["avoid pressure"]
    assert profile.match_assessment == {"fit": "uncertain"}
    assert profile.risk_summary == "Evidence is thin."
    assert profile.open_questions == ["What pace is comfortable for her?"]

    loaded_target = repo.get_target(target.id)
    assert loaded_target.relationship_stage is RelationshipStage.WARMING
    assert loaded_target.current_strategy == "Keep rapport light."


def test_update_target_profile_preserves_stage_when_no_stage_update(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")
    repo.update_target_profile(
        target.id,
        structured_profile={
            "summary": "They have started warming up.",
            "identity": {},
            "relationship_context": {},
            "communication_style": [],
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "match_assessment": {},
            "risk_summary": "",
            "open_questions": [],
            "relationship_stage": "warming",
            "current_strategy": "Keep it light.",
            "evidence_refs": ["current_input"],
        },
    )

    repo.update_target_profile(
        target.id,
        structured_profile={
            "summary": "Strategy changed but stage was not reclassified.",
            "identity": {},
            "relationship_context": {},
            "communication_style": [],
            "interest_signals": [],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "match_assessment": {},
            "risk_summary": "",
            "open_questions": [],
            "relationship_stage": None,
            "current_strategy": "Ask one calm follow-up.",
            "evidence_refs": ["current_input"],
        },
    )

    loaded_target = repo.get_target(target.id)
    assert loaded_target.relationship_stage is RelationshipStage.WARMING
    assert loaded_target.current_strategy == "Ask one calm follow-up."


def test_update_target_profile_is_target_scoped(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")

    repo.update_target_profile(
        target_a.id,
        structured_profile={
            "summary": "A-only summary.",
            "identity": {"source": "offline"},
            "relationship_context": {},
            "communication_style": [],
            "interest_signals": ["A signal"],
            "hesitation_signals": [],
            "preferences": {},
            "boundaries_and_taboo": [],
            "match_assessment": {},
            "risk_summary": "",
            "open_questions": [],
            "current_strategy": "A strategy.",
            "evidence_refs": ["current_input"],
        },
    )

    profile_a = repo.get_target_profile(target_a.id)
    profile_b = repo.get_target_profile(target_b.id)

    assert profile_a.summary == "A-only summary."
    assert profile_a.interest_signals == ["A signal"]
    assert profile_b.summary == ""
    assert profile_b.interest_signals == []


def test_upsert_memory_summary_creates_and_updates_target_summary(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a")

    created = repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content="Stage: warming. Recent events: first warm chat.",
        covered_event_ids=[1, 2],
    )

    assert created.created is True
    assert isinstance(created.summary, MemorySummary)
    assert created.summary.content == "Stage: warming. Recent events: first warm chat."
    assert created.summary.covered_event_ids == [1, 2]
    loaded = repo.get_latest_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
    )
    assert loaded is not None
    assert loaded.id == created.summary.id

    updated = repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target.id,
        content="Stage: flirting. Recent events: invitation accepted.",
        covered_event_ids=[3],
    )

    assert updated.created is False
    assert updated.summary.id == created.summary.id
    assert updated.summary.content == "Stage: flirting. Recent events: invitation accepted."
    assert updated.summary.covered_event_ids == [3]
    assert updated.previous_snapshot is not None
    assert updated.previous_snapshot["content"] == (
        "Stage: warming. Recent events: first warm chat."
    )
    assert json.loads(updated.previous_snapshot["covered_event_ids_json"]) == [1, 2]


def test_latest_memory_summary_refresh_source_is_scoped_to_summary(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a")
    target_b = repo.create_target(alias="target-b")
    summary_a = repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_a.id,
        content="Target A summary.",
        covered_event_ids=[1],
    ).summary
    summary_b = repo.upsert_memory_summary(
        summary_type="target_rollup",
        subject_type="target",
        subject_id=target_b.id,
        content="Target B summary.",
        covered_event_ids=[2],
    ).summary
    conn.execute(
        """
        INSERT INTO memory_transactions(
          target_id, transaction_type, created_rows_json, updated_rows_json,
          status, created_at
        )
        VALUES (?, ?, ?, '[]', 'active', ?)
        """,
        (
            target_a.id,
            "evidence_ingest",
            json.dumps([{"table": "memory_summaries", "id": summary_a.id}]),
            1.0,
        ),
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
            target_b.id,
            "feedback",
            json.dumps([{"table": "memory_summaries", "id": summary_b.id}]),
            2.0,
        ),
    )
    conn.execute(
        """
        INSERT INTO memory_transactions(
          target_id, transaction_type, created_rows_json, updated_rows_json,
          status, created_at
        )
        VALUES (?, ?, '[]', ?, 'active', ?)
        """,
        (
            target_a.id,
            "feedback",
            json.dumps(
                [
                    {
                        "table": "memory_summaries",
                        "id": summary_a.id,
                        "before": {"content": "Earlier summary."},
                    }
                ]
            ),
            3.0,
        ),
    )
    conn.commit()

    source = repo.get_latest_memory_summary_refresh_source(summary_a.id)

    assert source is not None
    assert source.transaction_type == "feedback"
    assert source.operation == "updated"
    assert source.created_at == 3.0


def test_apply_feedback_updates_latest_advice_and_user_voice(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")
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
    feedback = repo.add_evidence(
        target_id=target.id,
        source_type="user_feedback",
        raw_content="I sent the natural version and she replied haha.",
    )

    repo.apply_feedback_to_latest_advice(
        target_id=target.id,
        feedback_evidence_id=feedback.id,
        feedback={
            "user_selected_variant": "natural",
            "user_sent": True,
            "outcome_summary": "She replied with a laugh.",
            "target_interest_delta": "increased",
            "target_strategy_adjustment": "Keep the next reply light.",
            "voice_notes": ["The natural draft felt like the user."],
            "user_voice_sample": "That line felt like me.",
            "evidence_refs": ["current_feedback", "last_advice"],
        },
    )

    advice_row = conn.execute(
        """
        SELECT user_selected_variant, user_sent, outcome_summary, outcome_evidence_id
        FROM advice_records
        WHERE id = ?
        """,
        (advice_id,),
    ).fetchone()
    assert dict(advice_row) == {
        "user_selected_variant": "natural",
        "user_sent": 1,
        "outcome_summary": "She replied with a laugh.",
        "outcome_evidence_id": feedback.id,
    }
    assert repo.get_target(target.id).current_strategy == "Keep the next reply light."
    target_profile = repo.get_target_profile(target.id)
    assert target_profile.interest_signals == [
        "Feedback outcome increased interest: She replied with a laugh."
    ]
    assert target_profile.hesitation_signals == []
    profile = repo.get_user_profile()
    assert profile is not None
    assert profile.voice_samples == ["That line felt like me."]
    assert profile.communication_style == ["The natural draft felt like the user."]


def test_remove_user_voice_memory_removes_matching_samples_and_style_notes(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro(
        "I prefer short replies.",
        structured_profile={
            "summary": "Short reply user.",
            "communication_style": [
                "Short, lightly self-deprecating replies fit.",
                "Keep a warm but plain tone.",
            ],
            "evidence_refs": ["self_intro"],
        },
    )
    conn.execute(
        """
        UPDATE user_profile
        SET voice_samples_json = ?
        WHERE id = ?
        """,
        (json.dumps(["哈哈行，那我收着点。", "我先不急，慢慢来。"]), "default"),
    )

    removed = repo.remove_user_voice_memory(["哈哈行", "self-deprecating"])

    profile = repo.get_user_profile()
    assert profile is not None
    assert removed == {
        "voice_samples": ["哈哈行，那我收着点。"],
        "communication_style": ["Short, lightly self-deprecating replies fit."],
    }
    assert profile.voice_samples == ["我先不急，慢慢来。"]
    assert profile.communication_style == ["Keep a warm but plain tone."]


def test_remove_user_self_control_memory_removes_matching_risks_and_patterns(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro(
        "I sometimes over-explain when anxious.",
        structured_profile={
            "summary": "Steady user with a calibration risk.",
            "personality_patterns": [
                "over-explains when anxious",
                "slow to initiate",
            ],
            "weaknesses": ["over-explains", "hesitates too long"],
            "evidence_refs": ["self_intro"],
        },
    )

    removed = repo.remove_user_self_control_memory(["over-explains"])

    profile = repo.get_user_profile()
    assert profile is not None
    assert removed == {
        "weaknesses": ["over-explains"],
        "personality_patterns": ["over-explains when anxious"],
    }
    assert profile.weaknesses == ["hesitates too long"]
    assert profile.personality_patterns == ["slow to initiate"]


def test_get_latest_advice_for_target_is_target_scoped(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A message.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B message.",
    )
    advice_a = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=evidence_a.id,
        strategy="A strategy.",
        draft_natural="A draft.",
        created_at=1.0,
    )
    _insert_advice(
        conn,
        target_id=target_b.id,
        trigger_evidence_id=evidence_b.id,
        strategy="B strategy.",
        draft_natural="B draft.",
        created_at=2.0,
    )

    latest = repo.get_latest_advice_for_target(target_a.id)

    assert latest is not None
    assert latest.id == advice_a
    assert latest.trigger_evidence_id == evidence_a.id
    assert latest.strategy == "A strategy."


def test_get_latest_interaction_event_after_advice_is_target_and_type_scoped(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="A message.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="B message.",
    )
    advice_id = _insert_advice(
        conn,
        target_id=target_a.id,
        trigger_evidence_id=evidence_a.id,
        strategy="A strategy.",
        draft_natural="A draft.",
        created_at=10.0,
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="chat_reply",
        summary="A older reply before advice.",
        evidence_ids=[evidence_a.id],
        event_time=5.0,
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="chat_reply",
        summary="B later reply must not leak.",
        evidence_ids=[evidence_b.id],
        event_time=30.0,
    )
    repo.add_interaction_event(
        target_id=target_a.id,
        event_type="profile_update",
        summary="A later non-candidate event must not count.",
        evidence_ids=[evidence_a.id],
        event_time=40.0,
    )
    expected = repo.add_interaction_event(
        target_id=target_a.id,
        event_type="chat_reply",
        summary="A later reply after advice.",
        evidence_ids=[evidence_a.id],
        event_time=20.0,
    )

    event = repo.get_latest_interaction_event_after_advice(
        target_id=target_a.id,
        advice_record_id=advice_id,
        event_types={"chat_reply", "date_review"},
    )

    assert event is not None
    assert event.id == expected.id
    assert event.summary == "A later reply after advice."


def test_add_evidence_is_target_scoped(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")

    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="chat_text",
        raw_content="hello from a",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="chat_text",
        raw_content="hello from b",
    )

    list_a = repo.list_evidence_for_target(target_a.id)
    list_b = repo.list_evidence_for_target(target_b.id)

    assert [item.id for item in list_a] == [evidence_a.id]
    assert [item.raw_content for item in list_a] == ["hello from a"]
    assert [item.id for item in list_b] == [evidence_b.id]
    assert [item.raw_content for item in list_b] == ["hello from b"]


def test_add_interaction_event_is_target_scoped(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    evidence_a = repo.add_evidence(
        target_id=target_a.id,
        source_type="date_review",
        raw_content="We met for coffee and she suggested next time.",
    )
    evidence_b = repo.add_evidence(
        target_id=target_b.id,
        source_type="date_review",
        raw_content="Different target event.",
    )

    event_a = repo.add_interaction_event(
        target_id=target_a.id,
        event_type="date_review",
        summary="Coffee meetup; she left the door open for another date.",
        evidence_ids=[evidence_a.id],
    )
    repo.add_interaction_event(
        target_id=target_b.id,
        event_type="date_review",
        summary="Other target event.",
        evidence_ids=[evidence_b.id],
    )

    events_a = repo.list_recent_interaction_events_for_target(target_a.id)

    assert events_a == [
        InteractionEvent(
            id=event_a.id,
            target_id=target_a.id,
            event_type="date_review",
            summary="Coffee meetup; she left the door open for another date.",
            evidence_ids=[evidence_a.id],
        )
    ]


def test_list_recent_interaction_events_for_target_orders_newest_first(
    conn, monkeypatch
):
    import date_agent.db.repositories as repositories

    timestamps = iter([100.0, 1.0, 2.0, 3.0])
    monkeypatch.setattr(repositories.time, "time", lambda: next(timestamps))
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")

    first = repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="First date review.",
        evidence_ids=[],
    )
    second = repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Second date review.",
        evidence_ids=[],
    )
    third = repo.add_interaction_event(
        target_id=target.id,
        event_type="date_review",
        summary="Third date review.",
        evidence_ids=[],
    )

    events = repo.list_recent_interaction_events_for_target(target.id, limit=2)

    assert [event.id for event in events] == [third.id, second.id]
    assert events[0].summary == "Third date review."
    assert events[1].summary == "Second date review."
    assert first.id not in [event.id for event in events]


def test_create_pending_action_and_find_latest_open_for_target(conn):
    repo = Repository(conn)
    target_a = repo.create_target(alias="target-a", source="telegram")
    target_b = repo.create_target(alias="target-b", source="telegram")
    repo.create_pending_action(
        action_type="date_review_clarification",
        payload={"target_id": target_b.id, "original_text": "B review"},
    )
    action_a = repo.create_pending_action(
        action_type="date_review_clarification",
        payload={"target_id": target_a.id, "original_text": "A review"},
    )

    latest = repo.get_latest_open_pending_action(
        action_type="date_review_clarification",
        target_id=target_a.id,
    )

    assert latest == PendingAction(
        id=action_a.id,
        action_type="date_review_clarification",
        payload={"target_id": target_a.id, "original_text": "A review"},
        status="open",
    )


def test_close_pending_action_hides_it_from_open_lookup(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")
    action = repo.create_pending_action(
        action_type="date_review_clarification",
        payload={"target_id": target.id, "original_text": "A review"},
    )

    repo.close_pending_action(action.id)

    assert (
        repo.get_latest_open_pending_action(
            action_type="date_review_clarification",
            target_id=target.id,
        )
        is None
    )


def test_update_pending_action_payload_preserves_open_status(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a", source="telegram")
    action = repo.create_pending_action(
        action_type="target_profile_clarification",
        payload={"target_id": target.id, "alias": "target-a"},
    )

    updated = repo.update_pending_action_payload(
        action.id,
        {
            "target_id": target.id,
            "alias": "target-a",
            "missing_fields": ["known_interests", "desired_next_step"],
        },
    )

    assert updated == PendingAction(
        id=action.id,
        action_type="target_profile_clarification",
        payload={
            "target_id": target.id,
            "alias": "target-a",
            "missing_fields": ["known_interests", "desired_next_step"],
        },
        status="open",
    )
    latest = repo.get_latest_open_pending_action(
        action_type="target_profile_clarification",
        target_id=target.id,
    )
    assert latest == updated


def test_find_target_by_alias(conn):
    repo = Repository(conn)
    created = repo.create_target(alias="target-a", source="telegram")

    found = repo.find_target_by_alias("target-a")
    missing = repo.find_target_by_alias("missing-target")

    assert found == created
    assert missing is None


def test_upsert_telegram_user_preserves_created_at_and_updates_allowed(conn, monkeypatch):
    import date_agent.db.repositories as repositories

    timestamps = iter([10.0, 25.0])
    monkeypatch.setattr(repositories.time, "time", lambda: next(timestamps))
    repo = Repository(conn)

    repo.upsert_telegram_user(123, allowed=False)
    repo.upsert_telegram_user(123, allowed=True)

    row = conn.execute(
        """
        SELECT allowed, created_at, updated_at
        FROM telegram_users
        WHERE telegram_user_id = 123
        """
    ).fetchone()
    assert dict(row) == {"allowed": 1, "created_at": 10.0, "updated_at": 25.0}


def test_upsert_telegram_user_is_noop_when_allowed_is_unchanged(conn, monkeypatch):
    import date_agent.db.repositories as repositories

    timestamps = iter([10.0, 25.0])
    monkeypatch.setattr(repositories.time, "time", lambda: next(timestamps))
    repo = Repository(conn)

    repo.upsert_telegram_user(123, allowed=True)
    repo.upsert_telegram_user(123, allowed=True)

    row = conn.execute(
        """
        SELECT allowed, created_at, updated_at
        FROM telegram_users
        WHERE telegram_user_id = 123
        """
    ).fetchone()
    assert dict(row) == {"allowed": 1, "created_at": 10.0, "updated_at": 10.0}


def test_try_record_telegram_update_records_once_and_can_mark_processed(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)

    first = repo.try_record_telegram_update(
        update_id=77,
        telegram_user_id=123,
        chat_id=456,
        message_id=789,
        message_type="text",
        raw_update={"text": "hi"},
    )
    second = repo.try_record_telegram_update(
        update_id=77,
        telegram_user_id=123,
        chat_id=456,
        message_id=789,
        message_type="text",
        raw_update={"text": "hi again"},
    )
    repo.mark_telegram_update_processed(77)

    row = conn.execute(
        """
        SELECT telegram_user_id, chat_id, message_id, message_type,
               raw_update_json, processing_status, processed_at
        FROM telegram_updates
        WHERE update_id = 77
        """
    ).fetchone()
    assert first is True
    assert second is False
    assert row["telegram_user_id"] == 123
    assert row["chat_id"] == 456
    assert row["message_id"] == 789
    assert row["message_type"] == "text"
    assert json.loads(row["raw_update_json"]) == {"text": "hi"}
    assert row["processing_status"] == "processed"
    assert row["processed_at"] is not None


def test_try_record_telegram_update_retries_failed_update(conn):
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)

    first = repo.try_record_telegram_update(
        update_id=77,
        telegram_user_id=123,
        chat_id=456,
        message_id=789,
        message_type="text",
        raw_update={"text": "hi"},
    )
    repo.mark_telegram_update_failed(77, "runtime failed")
    retried = repo.try_record_telegram_update(
        update_id=77,
        telegram_user_id=123,
        chat_id=456,
        message_id=789,
        message_type="text",
        raw_update={"text": "hi retry"},
    )

    row = conn.execute(
        """
        SELECT raw_update_json, processing_status, error_message, processed_at
        FROM telegram_updates
        WHERE update_id = 77
        """
    ).fetchone()
    assert first is True
    assert retried is True
    assert json.loads(row["raw_update_json"]) == {"text": "hi retry"}
    assert row["processing_status"] == "processing"
    assert row["error_message"] is None
    assert row["processed_at"] is None


def test_try_record_telegram_update_creates_authorized_user_row(conn):
    repo = Repository(conn)

    recorded = repo.try_record_telegram_update(
        update_id=88,
        telegram_user_id=123,
        chat_id=456,
        message_id=789,
        message_type="text",
        raw_update={"text": "/start"},
    )

    user_row = conn.execute(
        """
        SELECT allowed
        FROM telegram_users
        WHERE telegram_user_id = 123
        """
    ).fetchone()
    update_row = conn.execute(
        """
        SELECT telegram_user_id
        FROM telegram_updates
        WHERE update_id = 88
        """
    ).fetchone()
    assert recorded is True
    assert user_row["allowed"] == 1
    assert update_row["telegram_user_id"] == 123


def test_set_active_target_can_clear_active_target(conn):
    repo = Repository(conn)
    user_id = 123
    repo.upsert_telegram_user(user_id, allowed=True)
    target = repo.create_target(alias="target-a")
    repo.set_active_target(user_id, target.id)

    repo.set_active_target(user_id, None)

    assert repo.get_active_target(user_id) is None


def test_set_active_target_raises_key_error_for_missing_telegram_user(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a")

    with pytest.raises(KeyError) as exc_info:
        repo.set_active_target(123, target.id)

    assert exc_info.value.args == (123,)


def test_get_target_raises_key_error_for_missing_target(conn):
    repo = Repository(conn)

    with pytest.raises(KeyError) as exc_info:
        repo.get_target("missing-target")

    assert exc_info.value.args == ("missing-target",)


def test_add_and_get_evidence(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a")

    created = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="hello",
        attachment_path="/tmp/example.txt",
        caption="Example",
    )
    loaded = repo.get_evidence(created.id)

    assert isinstance(loaded, EvidenceItem)
    assert loaded == EvidenceItem(
        id=created.id,
        target_id=target.id,
        source_type="chat_text",
        raw_content="hello",
        attachment_path="/tmp/example.txt",
        caption="Example",
        extracted_facts=[],
    )


def test_get_evidence_returns_extracted_facts(conn):
    repo = Repository(conn)
    target = repo.create_target(alias="target-a")
    evidence = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="She said next week is easier.",
    )
    conn.execute(
        """
        UPDATE evidence_items
        SET extracted_facts_json = ?
        WHERE id = ?
        """,
        (
            json.dumps(
                [
                    {
                        "text": "She said next week is easier.",
                        "source": "agent_output.fact",
                        "evidence_ref": "current_input",
                    }
                ]
            ),
            evidence.id,
        ),
    )
    conn.commit()

    loaded = repo.get_evidence(evidence.id)

    assert loaded.extracted_facts == [
        {
            "text": "She said next week is easier.",
            "source": "agent_output.fact",
            "evidence_ref": "current_input",
        }
    ]


def test_get_evidence_raises_key_error_for_missing_evidence(conn):
    repo = Repository(conn)

    with pytest.raises(KeyError) as exc_info:
        repo.get_evidence(999)

    assert exc_info.value.args == (999,)


def test_list_evidence_for_target_is_ordered_by_created_at_then_id(conn, monkeypatch):
    import date_agent.db.repositories as repositories

    timestamps = iter([100.0, 2.0, 1.0, 1.0])
    monkeypatch.setattr(repositories.time, "time", lambda: next(timestamps))
    repo = Repository(conn)
    target = repo.create_target(alias="target-a")

    second = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="second",
    )
    first = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="first",
    )
    first_tie_breaker = repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="first-tie-breaker",
    )

    items = repo.list_evidence_for_target(target.id)

    assert [item.id for item in items] == [
        first.id,
        first_tie_breaker.id,
        second.id,
    ]


def test_get_user_profile_returns_none_before_onboarding(conn):
    repo = Repository(conn)

    profile = repo.get_user_profile()

    assert profile is None


def test_save_user_profile_intro_creates_profile_and_evidence(conn):
    repo = Repository(conn)

    result = repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, and want calmer dating advice."
    )

    assert isinstance(result.profile, UserProfile)
    assert result.profile.summary == (
        "I am 29, live in Shenzhen, and want calmer dating advice."
    )
    assert result.profile.voice_samples == [
        "I am 29, live in Shenzhen, and want calmer dating advice."
    ]
    assert result.profile_created is True
    assert result.previous_profile_snapshot is None

    evidence_row = conn.execute(
        """
        SELECT source_type, raw_content, extracted_facts_json, linked_profile_fields_json
        FROM user_profile_evidence
        WHERE id = ?
        """,
        (result.evidence_id,),
    ).fetchone()
    assert dict(evidence_row) == {
        "source_type": "self_intro",
        "raw_content": "I am 29, live in Shenzhen, and want calmer dating advice.",
        "extracted_facts_json": "[]",
        "linked_profile_fields_json": '["summary", "voice_samples"]',
    }


def test_save_user_profile_intro_appends_to_existing_profile(conn):
    repo = Repository(conn)
    repo.save_user_profile_intro("I am a quiet engineer.")

    result = repo.save_user_profile_intro("I prefer direct but warm coaching.")

    assert result.profile_created is False
    assert result.previous_profile_snapshot is not None
    assert result.previous_profile_snapshot["summary"] == "I am a quiet engineer."
    assert result.profile.summary == (
        "I am a quiet engineer.\n\n"
        "Additional self-introduction:\n"
        "I prefer direct but warm coaching."
    )
    assert result.profile.voice_samples == [
        "I am a quiet engineer.",
        "I prefer direct but warm coaching.",
    ]
    evidence_rows = conn.execute(
        """
        SELECT raw_content
        FROM user_profile_evidence
        ORDER BY id
        """
    ).fetchall()
    assert [row["raw_content"] for row in evidence_rows] == [
        "I am a quiet engineer.",
        "I prefer direct but warm coaching.",
    ]
    assert repo.count_user_profile_evidence() == 2


def test_save_user_profile_intro_persists_structured_profile_fields(conn):
    repo = Repository(conn)

    result = repo.save_user_profile_intro(
        "I am 29, live in Shenzhen, work as an engineer, and tend to over-explain.",
        structured_profile={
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
        },
    )

    profile = result.profile
    assert profile.summary == (
        "A 29-year-old Shenzhen engineer who tends to over-explain."
    )
    assert profile.basic_facts == {
        "age": "29",
        "city": "Shenzhen",
        "work": "engineer",
    }
    assert profile.dating_goals == ["serious relationship"]
    assert profile.communication_style == ["cautious"]
    assert profile.personality_patterns == ["over-explains when anxious"]
    assert profile.strengths == ["steady"]
    assert profile.weaknesses == ["over-explains"]
    assert profile.constraints == ["busy weekdays"]
    assert profile.boundaries == ["no fake wealth or status"]
    assert profile.coaching_preference == "direct but warm"

    evidence_row = conn.execute(
        """
        SELECT extracted_facts_json, linked_profile_fields_json
        FROM user_profile_evidence
        WHERE id = ?
        """,
        (result.evidence_id,),
    ).fetchone()
    extracted = json.loads(evidence_row["extracted_facts_json"])
    linked_fields = json.loads(evidence_row["linked_profile_fields_json"])
    assert extracted["basic_facts"]["city"] == "Shenzhen"
    assert extracted["missing_fields"] == ["income range"]
    assert "basic_facts" in linked_fields
    assert "voice_samples" in linked_fields
