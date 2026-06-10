import json
import sqlite3
import time
import uuid

from date_agent.domain.models import (
    AdviceRecord,
    EvidenceItem,
    FeedbackApplyResult,
    Insight,
    InteractionEvent,
    MemorySummary,
    MemorySummaryRefreshSource,
    MemorySummarySaveResult,
    PendingAction,
    Target,
    TargetProfile,
    TargetProfileUpdate,
    UserProfile,
    UserProfileSaveResult,
)
from date_agent.domain.stages import RelationshipStage


DEFAULT_USER_PROFILE_ID = "default"
USER_PROFILE_SNAPSHOT_COLUMNS = (
    "basic_facts_json",
    "dating_goals_json",
    "communication_style_json",
    "personality_patterns_json",
    "strengths_json",
    "weaknesses_json",
    "constraints_json",
    "boundaries_json",
    "voice_samples_json",
    "coaching_preference",
    "summary",
    "created_at",
    "updated_at",
)

TARGET_PROFILE_SNAPSHOT_COLUMNS = (
    "identity_json",
    "relationship_context_json",
    "communication_style_json",
    "interest_signals_json",
    "hesitation_signals_json",
    "preferences_json",
    "boundaries_and_taboo_json",
    "match_assessment_json",
    "risk_summary",
    "open_questions_json",
    "summary",
    "updated_at",
)

TARGET_SNAPSHOT_COLUMNS = (
    "source",
    "relationship_stage",
    "current_strategy",
    "status",
    "created_at",
    "last_active_at",
)

ADVICE_RECORD_SNAPSHOT_COLUMNS = (
    "user_selected_variant",
    "user_sent",
    "outcome_summary",
    "outcome_evidence_id",
    "updated_at",
)

PENDING_ACTION_SNAPSHOT_COLUMNS = (
    "payload_json",
    "status",
    "updated_at",
)

MEMORY_SUMMARY_SNAPSHOT_COLUMNS = (
    "content",
    "covered_event_ids_json",
    "updated_at",
)


class Repository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert_telegram_user(self, telegram_user_id: int, allowed: bool) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO telegram_users(
              telegram_user_id,
              allowed,
              created_at,
              updated_at
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(telegram_user_id) DO UPDATE SET
              allowed = excluded.allowed,
              updated_at = excluded.updated_at
            WHERE telegram_users.allowed != excluded.allowed
            """,
            (telegram_user_id, int(allowed), now, now),
        )
        self.conn.commit()

    def try_record_telegram_update(
        self,
        *,
        update_id: int,
        telegram_user_id: int,
        chat_id: int,
        message_id: int,
        message_type: str,
        raw_update: dict[str, object],
    ) -> bool:
        now = time.time()
        try:
            self.conn.execute(
                """
                INSERT INTO telegram_users(
                  telegram_user_id,
                  allowed,
                  created_at,
                  updated_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(telegram_user_id) DO UPDATE SET
                  allowed = excluded.allowed,
                  updated_at = excluded.updated_at
                """,
                (telegram_user_id, 1, now, now),
            )
            cur = self.conn.execute(
                """
                INSERT INTO telegram_updates(
                  update_id,
                  telegram_user_id,
                  chat_id,
                  message_id,
                  message_type,
                  raw_update_json,
                  processing_status,
                  received_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(update_id) DO UPDATE SET
                  telegram_user_id = excluded.telegram_user_id,
                  chat_id = excluded.chat_id,
                  message_id = excluded.message_id,
                  message_type = excluded.message_type,
                  raw_update_json = excluded.raw_update_json,
                  processing_status = excluded.processing_status,
                  error_message = NULL,
                  received_at = excluded.received_at,
                  processed_at = NULL
                WHERE telegram_updates.processing_status = 'failed'
                """,
                (
                    update_id,
                    telegram_user_id,
                    chat_id,
                    message_id,
                    message_type,
                    json.dumps(raw_update, ensure_ascii=False, sort_keys=True),
                    "processing",
                    now,
                ),
            )
            self.conn.commit()
        except sqlite3.Error:
            self.conn.rollback()
            raise
        return cur.rowcount == 1

    def mark_telegram_update_processed(self, update_id: int) -> None:
        now = time.time()
        self.conn.execute(
            """
            UPDATE telegram_updates
            SET processing_status = ?, processed_at = ?, error_message = NULL
            WHERE update_id = ?
            """,
            ("processed", now, update_id),
        )
        self.conn.commit()

    def mark_telegram_update_failed(
        self,
        update_id: int,
        error_message: str,
    ) -> None:
        now = time.time()
        self.conn.execute(
            """
            UPDATE telegram_updates
            SET processing_status = ?, processed_at = ?, error_message = ?
            WHERE update_id = ?
            """,
            ("failed", now, error_message[:1000], update_id),
        )
        self.conn.commit()

    def create_target(self, alias: str, source: str | None = None) -> Target:
        target_id = str(uuid.uuid4())
        now = time.time()
        try:
            self.conn.execute(
                """
                INSERT INTO targets(
                  id,
                  alias,
                  source,
                  relationship_stage,
                  status,
                  created_at,
                  last_active_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_id,
                    alias,
                    source,
                    RelationshipStage.UNKNOWN.value,
                    "active",
                    now,
                    now,
                ),
            )
            self.conn.execute(
                """
                INSERT INTO target_profile(target_id, updated_at)
                VALUES (?, ?)
                """,
                (target_id, now),
            )
            self.conn.commit()
        except sqlite3.Error:
            self.conn.rollback()
            raise

        return self.get_target(target_id)

    def get_target(self, target_id: str) -> Target:
        row = self.conn.execute(
            """
            SELECT id, alias, source, relationship_stage, current_strategy, status
            FROM targets
            WHERE id = ?
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            raise KeyError(target_id)
        return _target_from_row(row)

    def find_target_by_alias(self, alias: str) -> Target | None:
        row = self.conn.execute(
            """
            SELECT id, alias, source, relationship_stage, current_strategy, status
            FROM targets
            WHERE alias = ?
            """,
            (alias,),
        ).fetchone()
        if row is None:
            return None
        return _target_from_row(row)

    def get_target_snapshot(self, target_id: str) -> dict[str, object]:
        columns = ", ".join(TARGET_SNAPSHOT_COLUMNS)
        row = self.conn.execute(
            f"""
            SELECT {columns}
            FROM targets
            WHERE id = ?
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            raise KeyError(target_id)
        return {column: row[column] for column in TARGET_SNAPSHOT_COLUMNS}

    def list_targets(self) -> list[Target]:
        rows = self.conn.execute(
            """
            SELECT id, alias, source, relationship_stage, current_strategy, status
            FROM targets
            ORDER BY created_at, alias
            """
        ).fetchall()
        return [_target_from_row(row) for row in rows]

    def set_active_target(self, telegram_user_id: int, target_id: str | None) -> None:
        now = time.time()
        cur = self.conn.execute(
            """
            UPDATE telegram_users
            SET active_target_id = ?, updated_at = ?
            WHERE telegram_user_id = ?
            """,
            (target_id, now, telegram_user_id),
        )
        if cur.rowcount == 0:
            self.conn.rollback()
            raise KeyError(telegram_user_id)
        self.conn.commit()

    def get_active_target(self, telegram_user_id: int) -> Target | None:
        row = self.conn.execute(
            """
            SELECT
              t.id,
              t.alias,
              t.source,
              t.relationship_stage,
              t.current_strategy,
              t.status
            FROM telegram_users u
            JOIN targets t ON t.id = u.active_target_id
            WHERE u.telegram_user_id = ?
            """,
            (telegram_user_id,),
        ).fetchone()
        if row is None:
            return None
        return _target_from_row(row)

    def add_evidence(
        self,
        *,
        target_id: str | None,
        source_type: str,
        raw_content: str | None = None,
        attachment_path: str | None = None,
        caption: str | None = None,
        commit: bool = True,
    ) -> EvidenceItem:
        now = time.time()
        cur = self.conn.execute(
            """
            INSERT INTO evidence_items(
              target_id,
              source_type,
              raw_content,
              attachment_path,
              caption,
              created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (target_id, source_type, raw_content, attachment_path, caption, now),
        )
        if commit:
            self.conn.commit()
        return self.get_evidence(cur.lastrowid)

    def get_evidence(self, evidence_id: int) -> EvidenceItem:
        row = self.conn.execute(
            """
            SELECT
              id,
              target_id,
              source_type,
              raw_content,
              attachment_path,
              caption,
              extracted_facts_json
            FROM evidence_items
            WHERE id = ?
            """,
            (evidence_id,),
        ).fetchone()
        if row is None:
            raise KeyError(evidence_id)
        return _evidence_from_row(row)

    def update_evidence_analysis(
        self,
        *,
        evidence_id: int,
        target_id: str,
        raw_content: str,
        extracted_facts: dict[str, object],
        agent_observations: list[str],
        commit: bool = True,
    ) -> EvidenceItem:
        try:
            cur = self.conn.execute(
                """
                UPDATE evidence_items
                SET raw_content = ?,
                    extracted_facts_json = ?,
                    agent_observations_json = ?
                WHERE id = ? AND target_id = ?
                """,
                (
                    raw_content,
                    json.dumps(extracted_facts),
                    json.dumps(agent_observations),
                    evidence_id,
                    target_id,
                ),
            )
            if cur.rowcount == 0:
                raise ValueError(
                    f"evidence {evidence_id} does not belong to target {target_id}"
                )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_evidence(evidence_id)

    def list_evidence_for_target(self, target_id: str) -> list[EvidenceItem]:
        rows = self.conn.execute(
            """
            SELECT
              id,
              target_id,
              source_type,
              raw_content,
              attachment_path,
              caption,
              extracted_facts_json
            FROM evidence_items
            WHERE target_id = ?
            ORDER BY created_at, id
            """,
            (target_id,),
        ).fetchall()
        return [_evidence_from_row(row) for row in rows]

    def add_interaction_event(
        self,
        *,
        target_id: str,
        event_type: str,
        summary: str,
        evidence_ids: list[int],
        event_time: float | None = None,
        commit: bool = True,
    ) -> InteractionEvent:
        now = time.time()
        event_at = now if event_time is None else event_time
        for evidence_id in evidence_ids:
            self._require_evidence_for_target(
                target_id=target_id,
                evidence_id=evidence_id,
                label="interaction event evidence",
            )

        try:
            cur = self.conn.execute(
                """
                INSERT INTO interaction_events(
                  target_id,
                  event_type,
                  event_time,
                  summary,
                  evidence_ids_json,
                  created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    target_id,
                    event_type,
                    event_at,
                    summary.strip(),
                    json.dumps(evidence_ids),
                    now,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_interaction_event(cur.lastrowid)

    def get_interaction_event(self, event_id: int) -> InteractionEvent:
        row = self.conn.execute(
            """
            SELECT id, target_id, event_type, summary, evidence_ids_json
            FROM interaction_events
            WHERE id = ?
            """,
            (event_id,),
        ).fetchone()
        if row is None:
            raise KeyError(event_id)
        return _interaction_event_from_row(row)

    def list_recent_interaction_events_for_target(
        self, target_id: str, *, limit: int = 5
    ) -> list[InteractionEvent]:
        rows = self.conn.execute(
            """
            SELECT id, target_id, event_type, summary, evidence_ids_json
            FROM interaction_events
            WHERE target_id = ?
            ORDER BY event_time DESC, id DESC
            LIMIT ?
            """,
            (target_id, limit),
        ).fetchall()
        return [_interaction_event_from_row(row) for row in rows]

    def get_latest_interaction_event_after_advice(
        self,
        *,
        target_id: str,
        advice_record_id: int,
        event_types: set[str],
    ) -> InteractionEvent | None:
        if not event_types:
            return None
        placeholders = ", ".join("?" for _ in event_types)
        params = [
            advice_record_id,
            target_id,
            target_id,
            *sorted(event_types),
        ]
        row = self.conn.execute(
            f"""
            SELECT
              events.id,
              events.target_id,
              events.event_type,
              events.summary,
              events.evidence_ids_json
            FROM interaction_events events
            JOIN advice_records advice
              ON advice.id = ?
             AND advice.target_id = ?
            WHERE events.target_id = ?
              AND events.event_time > advice.created_at
              AND events.event_type IN ({placeholders})
            ORDER BY events.event_time DESC, events.id DESC
            LIMIT 1
            """,
            params,
        ).fetchone()
        if row is None:
            return None
        return _interaction_event_from_row(row)

    def create_pending_action(
        self,
        *,
        action_type: str,
        payload: dict[str, object],
        commit: bool = True,
    ) -> PendingAction:
        now = time.time()
        try:
            cur = self.conn.execute(
                """
                INSERT INTO pending_actions(
                  action_type,
                  payload_json,
                  status,
                  created_at,
                  updated_at
                )
                VALUES (?, ?, 'open', ?, ?)
                """,
                (action_type, json.dumps(payload), now, now),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_pending_action(cur.lastrowid)

    def get_pending_action(self, action_id: int) -> PendingAction:
        row = self.conn.execute(
            """
            SELECT id, action_type, payload_json, status
            FROM pending_actions
            WHERE id = ?
            """,
            (action_id,),
        ).fetchone()
        if row is None:
            raise KeyError(action_id)
        return _pending_action_from_row(row)

    def get_pending_action_snapshot(self, action_id: int) -> dict[str, object]:
        columns = ", ".join(PENDING_ACTION_SNAPSHOT_COLUMNS)
        row = self.conn.execute(
            f"""
            SELECT {columns}
            FROM pending_actions
            WHERE id = ?
            """,
            (action_id,),
        ).fetchone()
        if row is None:
            raise KeyError(action_id)
        return {column: row[column] for column in PENDING_ACTION_SNAPSHOT_COLUMNS}

    def get_latest_open_pending_action(
        self,
        *,
        action_type: str,
        target_id: str | None = None,
    ) -> PendingAction | None:
        rows = self.conn.execute(
            """
            SELECT id, action_type, payload_json, status
            FROM pending_actions
            WHERE action_type = ?
              AND status = 'open'
            ORDER BY created_at DESC, id DESC
            """,
            (action_type,),
        ).fetchall()
        for row in rows:
            action = _pending_action_from_row(row)
            if target_id is None or action.payload.get("target_id") == target_id:
                return action
        return None

    def update_pending_action_payload(
        self,
        action_id: int,
        payload: dict[str, object],
        *,
        commit: bool = True,
    ) -> PendingAction:
        now = time.time()
        try:
            cur = self.conn.execute(
                """
                UPDATE pending_actions
                SET payload_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(payload), now, action_id),
            )
            if cur.rowcount == 0:
                raise KeyError(action_id)
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_pending_action(action_id)

    def close_pending_action(
        self,
        action_id: int,
        *,
        commit: bool = True,
    ) -> PendingAction:
        now = time.time()
        try:
            cur = self.conn.execute(
                """
                UPDATE pending_actions
                SET status = 'closed',
                    updated_at = ?
                WHERE id = ?
                """,
                (now, action_id),
            )
            if cur.rowcount == 0:
                raise KeyError(action_id)
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_pending_action(action_id)

    def get_latest_memory_summary(
        self,
        *,
        summary_type: str,
        subject_type: str,
        subject_id: str,
    ) -> MemorySummary | None:
        row = self.conn.execute(
            """
            SELECT
              id,
              summary_type,
              subject_type,
              subject_id,
              content,
              covered_event_ids_json
            FROM memory_summaries
            WHERE summary_type = ?
              AND subject_type = ?
              AND subject_id = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (summary_type, subject_type, subject_id),
        ).fetchone()
        if row is None:
            return None
        return _memory_summary_from_row(row)

    def get_memory_summary_snapshot(
        self,
        summary_id: int,
    ) -> dict[str, object]:
        columns = ", ".join(MEMORY_SUMMARY_SNAPSHOT_COLUMNS)
        row = self.conn.execute(
            f"""
            SELECT {columns}
            FROM memory_summaries
            WHERE id = ?
            """,
            (summary_id,),
        ).fetchone()
        if row is None:
            raise KeyError(summary_id)
        return {column: row[column] for column in MEMORY_SUMMARY_SNAPSHOT_COLUMNS}

    def upsert_memory_summary(
        self,
        *,
        summary_type: str,
        subject_type: str,
        subject_id: str,
        content: str,
        covered_event_ids: list[int],
        commit: bool = True,
    ) -> MemorySummarySaveResult:
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Memory summary content cannot be empty")

        now = time.time()
        previous = self.get_latest_memory_summary(
            summary_type=summary_type,
            subject_type=subject_type,
            subject_id=subject_id,
        )
        previous_snapshot = (
            None
            if previous is None
            else self.get_memory_summary_snapshot(previous.id)
        )
        try:
            if previous is None:
                cur = self.conn.execute(
                    """
                    INSERT INTO memory_summaries(
                      summary_type,
                      subject_type,
                      subject_id,
                      content,
                      covered_event_ids_json,
                      created_at,
                      updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        summary_type,
                        subject_type,
                        subject_id,
                        clean_content,
                        json.dumps(covered_event_ids),
                        now,
                        now,
                    ),
                )
                summary_id = cur.lastrowid
                created = True
            else:
                self.conn.execute(
                    """
                    UPDATE memory_summaries
                    SET content = ?,
                        covered_event_ids_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        clean_content,
                        json.dumps(covered_event_ids),
                        now,
                        previous.id,
                    ),
                )
                summary_id = previous.id
                created = False
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return MemorySummarySaveResult(
            summary=self.get_memory_summary(summary_id),
            created=created,
            previous_snapshot=previous_snapshot,
        )

    def get_memory_summary(self, summary_id: int) -> MemorySummary:
        row = self.conn.execute(
            """
            SELECT
              id,
              summary_type,
              subject_type,
              subject_id,
              content,
              covered_event_ids_json
            FROM memory_summaries
            WHERE id = ?
            """,
            (summary_id,),
        ).fetchone()
        if row is None:
            raise KeyError(summary_id)
        return _memory_summary_from_row(row)

    def get_latest_memory_summary_refresh_source(
        self,
        summary_id: int,
    ) -> MemorySummaryRefreshSource | None:
        rows = self.conn.execute(
            """
            SELECT
              id,
              transaction_type,
              created_rows_json,
              updated_rows_json,
              created_at
            FROM memory_transactions
            WHERE status = 'active'
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
        for row in rows:
            if _transaction_rows_include_memory_summary(
                row["updated_rows_json"],
                summary_id,
            ):
                return MemorySummaryRefreshSource(
                    transaction_id=row["id"],
                    transaction_type=row["transaction_type"],
                    operation="updated",
                    created_at=row["created_at"],
                )
            if _transaction_rows_include_memory_summary(
                row["created_rows_json"],
                summary_id,
            ):
                return MemorySummaryRefreshSource(
                    transaction_id=row["id"],
                    transaction_type=row["transaction_type"],
                    operation="created",
                    created_at=row["created_at"],
                )
        return None

    def list_recent_insights_for_target(
        self, target_id: str, *, limit: int = 5
    ) -> list[Insight]:
        rows = self.conn.execute(
            """
            SELECT id, claim, confidence
            FROM insights
            WHERE subject_type = 'target'
              AND subject_id = ?
              AND status = 'active'
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (target_id, limit),
        ).fetchall()
        return [_insight_from_row(row) for row in rows]

    def list_recent_advice_for_target(
        self, target_id: str, *, limit: int = 5
    ) -> list[AdviceRecord]:
        rows = self.conn.execute(
            """
            SELECT
                id,
                trigger_evidence_id,
                strategy,
                draft_natural,
                observe_after_send_json,
                user_selected_variant,
                user_sent,
                outcome_summary,
                outcome_evidence_id
            FROM advice_records
            WHERE target_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (target_id, limit),
        ).fetchall()
        return [_advice_from_row(row) for row in rows]

    def get_latest_advice_for_target(self, target_id: str) -> AdviceRecord | None:
        row = self.conn.execute(
            """
            SELECT
                id,
                trigger_evidence_id,
                strategy,
                draft_natural,
                observe_after_send_json,
                user_selected_variant,
                user_sent,
                outcome_summary,
                outcome_evidence_id
            FROM advice_records
            WHERE target_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            return None
        return _advice_from_row(row)

    def get_advice_snapshot(self, advice_record_id: int) -> dict[str, object]:
        columns = ", ".join(ADVICE_RECORD_SNAPSHOT_COLUMNS)
        row = self.conn.execute(
            f"""
            SELECT {columns}
            FROM advice_records
            WHERE id = ?
            """,
            (advice_record_id,),
        ).fetchone()
        if row is None:
            raise KeyError(advice_record_id)
        return {column: row[column] for column in ADVICE_RECORD_SNAPSHOT_COLUMNS}

    def apply_feedback_to_latest_advice(
        self,
        *,
        target_id: str,
        feedback_evidence_id: int,
        feedback: dict[str, object],
        commit: bool = True,
    ) -> FeedbackApplyResult:
        latest = self.get_latest_advice_for_target(target_id)
        if latest is None:
            raise ValueError("No prior advice for target")

        self._require_evidence_for_target(
            target_id=target_id,
            evidence_id=feedback_evidence_id,
            label="feedback evidence",
        )

        now = time.time()
        variant = self._clean_optional_str(feedback.get("user_selected_variant"))
        user_sent = feedback.get("user_sent")
        user_sent_value = None if user_sent is None else int(bool(user_sent))
        outcome_evidence_id = (
            feedback_evidence_id if user_sent_value == 1 else None
        )
        outcome_summary = self._clean_optional_str(feedback.get("outcome_summary"))
        strategy_adjustment = self._clean_optional_str(
            feedback.get("target_strategy_adjustment")
        )
        interest_delta = self._clean_optional_str(feedback.get("target_interest_delta"))
        voice_notes = self._clean_str_list(feedback.get("voice_notes"))
        voice_sample = self._clean_optional_str(feedback.get("user_voice_sample"))
        strength_actions = self._feedback_strength_action_lines(
            feedback=feedback,
            feedback_evidence_id=feedback_evidence_id,
        )

        profile_created = False
        profile_updated = False
        profile_evidence_id: int | None = None
        target_profile_updated = False
        target_updated = False

        try:
            self.conn.execute(
                """
                UPDATE advice_records
                SET user_selected_variant = ?,
                    user_sent = ?,
                    outcome_summary = ?,
                    outcome_evidence_id = ?,
                    updated_at = ?
                WHERE id = ? AND target_id = ?
                """,
                (
                    variant,
                    user_sent_value,
                    outcome_summary,
                    outcome_evidence_id,
                    now,
                    latest.id,
                    target_id,
                ),
            )

            if strategy_adjustment is not None:
                self.conn.execute(
                    """
                    UPDATE targets
                    SET current_strategy = ?,
                        last_active_at = ?
                    WHERE id = ?
                    """,
                    (strategy_adjustment, now, target_id),
                )
                target_updated = True

            if voice_notes or voice_sample is not None or strength_actions:
                profile_created, profile_evidence_id = (
                    self._apply_feedback_user_learning(
                        voice_notes=voice_notes,
                        voice_sample=voice_sample,
                        strength_actions=strength_actions,
                        feedback=feedback,
                        feedback_evidence_id=feedback_evidence_id,
                        now=now,
                    )
                )
                profile_updated = True

            if self._apply_feedback_target_signal(
                target_id=target_id,
                interest_delta=interest_delta,
                outcome_summary=outcome_summary,
                now=now,
            ):
                target_profile_updated = True

            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return FeedbackApplyResult(
            advice_record_id=latest.id,
            user_profile_created=profile_created,
            user_profile_updated=profile_updated,
            user_profile_evidence_id=profile_evidence_id,
            target_profile_updated=target_profile_updated,
            target_updated=target_updated,
        )

    def get_target_profile(self, target_id: str) -> TargetProfile:
        row = self.conn.execute(
            """
            SELECT
              target_id,
              identity_json,
              relationship_context_json,
              communication_style_json,
              interest_signals_json,
              hesitation_signals_json,
              preferences_json,
              boundaries_and_taboo_json,
              match_assessment_json,
              risk_summary,
              open_questions_json,
              summary
            FROM target_profile
            WHERE target_id = ?
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            raise KeyError(target_id)
        return _target_profile_from_row(row)

    def get_target_profile_snapshot(self, target_id: str) -> dict[str, object]:
        columns = ", ".join(TARGET_PROFILE_SNAPSHOT_COLUMNS)
        row = self.conn.execute(
            f"""
            SELECT {columns}
            FROM target_profile
            WHERE target_id = ?
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            raise KeyError(target_id)
        return {column: row[column] for column in TARGET_PROFILE_SNAPSHOT_COLUMNS}

    def update_target_profile(
        self,
        target_id: str,
        *,
        structured_profile: dict[str, object],
        commit: bool = True,
    ) -> TargetProfile:
        now = time.time()
        relationship_stage = structured_profile.get("relationship_stage")
        relationship_stage_value = (
            RelationshipStage(relationship_stage).value
            if relationship_stage is not None
            else None
        )
        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET identity_json = ?,
                    relationship_context_json = ?,
                    communication_style_json = ?,
                    interest_signals_json = ?,
                    hesitation_signals_json = ?,
                    preferences_json = ?,
                    boundaries_and_taboo_json = ?,
                    match_assessment_json = ?,
                    risk_summary = ?,
                    open_questions_json = ?,
                    summary = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(structured_profile.get("identity", {})),
                    json.dumps(structured_profile.get("relationship_context", {})),
                    json.dumps(structured_profile.get("communication_style", [])),
                    json.dumps(structured_profile.get("interest_signals", [])),
                    json.dumps(structured_profile.get("hesitation_signals", [])),
                    json.dumps(structured_profile.get("preferences", {})),
                    json.dumps(structured_profile.get("boundaries_and_taboo", [])),
                    json.dumps(structured_profile.get("match_assessment", {})),
                    structured_profile.get("risk_summary") or "",
                    json.dumps(structured_profile.get("open_questions", [])),
                    structured_profile.get("summary") or "",
                    now,
                    target_id,
                ),
            )
            if relationship_stage_value is None:
                self.conn.execute(
                    """
                    UPDATE targets
                    SET current_strategy = ?, last_active_at = ?
                    WHERE id = ?
                    """,
                    (
                        structured_profile.get("current_strategy"),
                        now,
                        target_id,
                    ),
                )
            else:
                self.conn.execute(
                    """
                    UPDATE targets
                    SET relationship_stage = ?,
                        current_strategy = ?,
                        last_active_at = ?
                    WHERE id = ?
                    """,
                    (
                        relationship_stage_value,
                        structured_profile.get("current_strategy"),
                        now,
                        target_id,
                    ),
                )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_target_profile(target_id)

    def remove_target_signal_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> dict[str, list[str]]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return {"interest_signals": [], "hesitation_signals": []}

        interest_signals = self._coerce_str_list(profile.interest_signals)
        hesitation_signals = self._coerce_str_list(profile.hesitation_signals)
        kept_interest_signals: list[str] = []
        kept_hesitation_signals: list[str] = []
        removed_interest_signals: list[str] = []
        removed_hesitation_signals: list[str] = []

        for signal in interest_signals:
            if any(keyword in signal for keyword in cleaned_keywords):
                removed_interest_signals.append(signal)
            else:
                kept_interest_signals.append(signal)
        for signal in hesitation_signals:
            if any(keyword in signal for keyword in cleaned_keywords):
                removed_hesitation_signals.append(signal)
            else:
                kept_hesitation_signals.append(signal)

        if not removed_interest_signals and not removed_hesitation_signals:
            return {"interest_signals": [], "hesitation_signals": []}

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET interest_signals_json = ?,
                    hesitation_signals_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_interest_signals),
                    json.dumps(kept_hesitation_signals),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return {
            "interest_signals": removed_interest_signals,
            "hesitation_signals": removed_hesitation_signals,
        }

    def remove_target_boundary_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []

        boundaries = self._coerce_str_list(profile.boundaries_and_taboo)
        kept_boundaries: list[str] = []
        removed_boundaries: list[str] = []

        for boundary in boundaries:
            if any(keyword in boundary for keyword in cleaned_keywords):
                removed_boundaries.append(boundary)
            else:
                kept_boundaries.append(boundary)

        if not removed_boundaries:
            return []

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET boundaries_and_taboo_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_boundaries),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_boundaries

    def remove_target_preference_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []
        if not isinstance(profile.preferences, dict):
            return []

        preferences = dict(profile.preferences)
        topics = self._coerce_str_list(preferences.get("topics"))
        kept_topics: list[str] = []
        removed_topics: list[str] = []
        for topic in topics:
            if any(keyword in topic for keyword in cleaned_keywords):
                removed_topics.append(topic)
            else:
                kept_topics.append(topic)

        if not removed_topics:
            return []

        if kept_topics:
            preferences["topics"] = kept_topics
        else:
            preferences.pop("topics", None)

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET preferences_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(preferences),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_topics

    def remove_target_communication_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []

        communication_style = self._coerce_str_list(profile.communication_style)
        kept_style: list[str] = []
        removed_style: list[str] = []
        for note in communication_style:
            if any(keyword in note for keyword in cleaned_keywords):
                removed_style.append(note)
            else:
                kept_style.append(note)

        if not removed_style:
            return []

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET communication_style_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_style),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_style

    def remove_target_match_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []
        if not isinstance(profile.match_assessment, dict):
            return []

        match_assessment = dict(profile.match_assessment)
        removed_items: list[str] = []
        kept_match_assessment: dict[str, object] = {}
        for key, value in match_assessment.items():
            item_text = f"{key}: {value}"
            if any(keyword in item_text for keyword in cleaned_keywords):
                removed_items.append(item_text)
            else:
                kept_match_assessment[key] = value

        if not removed_items:
            return []

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET match_assessment_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_match_assessment),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_items

    def clear_target_risk_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> str | None:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        risk_summary = str(profile.risk_summary or "")
        if not risk_summary or not cleaned_keywords:
            return None
        if not any(keyword in risk_summary for keyword in cleaned_keywords):
            return None

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET risk_summary = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    "",
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return risk_summary

    def clear_target_summary_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> str | None:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        summary = str(profile.summary or "")
        if not summary or not cleaned_keywords:
            return None
        if not any(keyword in summary for keyword in cleaned_keywords):
            return None

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET summary = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    "",
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return summary

    def remove_target_open_question_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []

        open_questions = self._coerce_str_list(profile.open_questions)
        kept_questions: list[str] = []
        removed_questions: list[str] = []
        for question in open_questions:
            if any(keyword in question for keyword in cleaned_keywords):
                removed_questions.append(question)
            else:
                kept_questions.append(question)

        if not removed_questions:
            return []

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET open_questions_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_questions),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_questions

    def remove_target_relationship_context_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []
        if not isinstance(profile.relationship_context, dict):
            return []

        relationship_context = dict(profile.relationship_context)
        kept_context: dict[str, object] = {}
        removed_items: list[str] = []
        for key, value in relationship_context.items():
            item_text = f"{key}: {value}"
            if any(keyword in item_text for keyword in cleaned_keywords):
                removed_items.append(item_text)
            else:
                kept_context[key] = value

        if not removed_items:
            return []

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET relationship_context_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_context),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_items

    def remove_target_identity_memory(
        self,
        target_id: str,
        keywords: list[str],
        *,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_target_profile(target_id)
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []
        if not isinstance(profile.identity, dict):
            return []

        identity = dict(profile.identity)
        kept_identity: dict[str, object] = {}
        removed_items: list[str] = []
        for key, value in identity.items():
            item_text = f"{key}: {value}"
            if any(keyword in item_text for keyword in cleaned_keywords):
                removed_items.append(item_text)
            else:
                kept_identity[key] = value

        if not removed_items:
            return []

        try:
            self.conn.execute(
                """
                UPDATE target_profile
                SET identity_json = ?,
                    updated_at = ?
                WHERE target_id = ?
                """,
                (
                    json.dumps(kept_identity),
                    time.time(),
                    target_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_items

    def add_target_profile_update(
        self,
        *,
        target_id: str,
        task: str,
        evidence_refs: list[str],
        evidence_ids: list[int],
        commit: bool = True,
    ) -> TargetProfileUpdate:
        for evidence_id in evidence_ids:
            self._require_evidence_for_target(
                target_id=target_id,
                evidence_id=evidence_id,
                label="target profile update evidence",
            )

        now = time.time()
        try:
            cur = self.conn.execute(
                """
                INSERT INTO target_profile_updates(
                  target_id,
                  task,
                  evidence_refs_json,
                  evidence_ids_json,
                  created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    target_id,
                    task,
                    json.dumps(evidence_refs),
                    json.dumps(evidence_ids),
                    now,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_target_profile_update(cur.lastrowid)

    def get_target_profile_update(self, update_id: int) -> TargetProfileUpdate:
        row = self.conn.execute(
            """
            SELECT id, target_id, task, evidence_refs_json, evidence_ids_json
            FROM target_profile_updates
            WHERE id = ?
            """,
            (update_id,),
        ).fetchone()
        if row is None:
            raise KeyError(update_id)
        return _target_profile_update_from_row(row)

    def get_latest_target_profile_update_for_target(
        self,
        target_id: str,
    ) -> TargetProfileUpdate | None:
        row = self.conn.execute(
            """
            SELECT id, target_id, task, evidence_refs_json, evidence_ids_json
            FROM target_profile_updates
            WHERE target_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            return None
        return _target_profile_update_from_row(row)

    def list_recent_target_profile_updates_for_target(
        self,
        target_id: str,
        *,
        limit: int = 3,
    ) -> list[TargetProfileUpdate]:
        rows = self.conn.execute(
            """
            SELECT id, target_id, task, evidence_refs_json, evidence_ids_json
            FROM target_profile_updates
            WHERE target_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (target_id, limit),
        ).fetchall()
        return [_target_profile_update_from_row(row) for row in rows]

    def get_user_profile(
        self, profile_id: str = DEFAULT_USER_PROFILE_ID
    ) -> UserProfile | None:
        row = self.conn.execute(
            """
            SELECT
              id,
              basic_facts_json,
              dating_goals_json,
              communication_style_json,
              personality_patterns_json,
              strengths_json,
              weaknesses_json,
              constraints_json,
              boundaries_json,
              voice_samples_json,
              coaching_preference,
              summary
            FROM user_profile
            WHERE id = ?
            """,
            (profile_id,),
        ).fetchone()
        if row is None:
            return None
        return _user_profile_from_row(row)

    def get_user_profile_snapshot(
        self, profile_id: str = DEFAULT_USER_PROFILE_ID
    ) -> dict[str, object] | None:
        columns = ", ".join(USER_PROFILE_SNAPSHOT_COLUMNS)
        row = self.conn.execute(
            f"""
            SELECT {columns}
            FROM user_profile
            WHERE id = ?
            """,
            (profile_id,),
        ).fetchone()
        if row is None:
            return None
        return {column: row[column] for column in USER_PROFILE_SNAPSHOT_COLUMNS}

    def count_user_profile_evidence(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS count FROM user_profile_evidence"
        ).fetchone()
        return int(row["count"])

    def remove_feedback_strength_actions(
        self,
        action_keywords: list[str],
        *,
        profile_id: str = DEFAULT_USER_PROFILE_ID,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_user_profile(profile_id)
        if profile is None:
            return []
        keywords = [keyword for keyword in action_keywords if keyword.strip()]
        if not keywords:
            return []
        strengths = self._coerce_str_list(profile.strengths)
        kept_strengths: list[str] = []
        removed_actions: list[str] = []
        for strength in strengths:
            if not strength.startswith("反馈验证过的优势动作："):
                kept_strengths.append(strength)
                continue
            if any(keyword in strength for keyword in keywords):
                removed_actions.append(
                    strength.removeprefix("反馈验证过的优势动作：").strip()
                )
                continue
            kept_strengths.append(strength)
        if not removed_actions:
            return []

        try:
            self.conn.execute(
                """
                UPDATE user_profile
                SET strengths_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(kept_strengths), time.time(), profile_id),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_actions

    def remove_user_strength_memory(
        self,
        keywords: list[str],
        *,
        profile_id: str = DEFAULT_USER_PROFILE_ID,
        commit: bool = True,
    ) -> list[str]:
        profile = self.get_user_profile(profile_id)
        if profile is None:
            return []
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return []

        strengths = self._coerce_str_list(profile.strengths)
        kept_strengths: list[str] = []
        removed_strengths: list[str] = []
        for strength in strengths:
            if strength.startswith("反馈验证过的优势动作："):
                kept_strengths.append(strength)
                continue
            if any(keyword in strength for keyword in cleaned_keywords):
                removed_strengths.append(strength)
            else:
                kept_strengths.append(strength)
        if not removed_strengths:
            return []

        try:
            self.conn.execute(
                """
                UPDATE user_profile
                SET strengths_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(kept_strengths), time.time(), profile_id),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return removed_strengths

    def remove_user_voice_memory(
        self,
        keywords: list[str],
        *,
        profile_id: str = DEFAULT_USER_PROFILE_ID,
        commit: bool = True,
    ) -> dict[str, list[str]]:
        profile = self.get_user_profile(profile_id)
        if profile is None:
            return {"voice_samples": [], "communication_style": []}
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return {"voice_samples": [], "communication_style": []}

        voice_samples = self._coerce_str_list(profile.voice_samples)
        communication_style = self._coerce_str_list(profile.communication_style)
        kept_voice_samples: list[str] = []
        kept_communication_style: list[str] = []
        removed_voice_samples: list[str] = []
        removed_communication_style: list[str] = []

        for sample in voice_samples:
            if any(keyword in sample for keyword in cleaned_keywords):
                removed_voice_samples.append(sample)
            else:
                kept_voice_samples.append(sample)
        for note in communication_style:
            if any(keyword in note for keyword in cleaned_keywords):
                removed_communication_style.append(note)
            else:
                kept_communication_style.append(note)

        if not removed_voice_samples and not removed_communication_style:
            return {"voice_samples": [], "communication_style": []}

        try:
            self.conn.execute(
                """
                UPDATE user_profile
                SET voice_samples_json = ?,
                    communication_style_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(kept_voice_samples),
                    json.dumps(kept_communication_style),
                    time.time(),
                    profile_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return {
            "voice_samples": removed_voice_samples,
            "communication_style": removed_communication_style,
        }

    def remove_user_self_control_memory(
        self,
        keywords: list[str],
        *,
        profile_id: str = DEFAULT_USER_PROFILE_ID,
        commit: bool = True,
    ) -> dict[str, list[str]]:
        profile = self.get_user_profile(profile_id)
        if profile is None:
            return {"weaknesses": [], "personality_patterns": []}
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return {"weaknesses": [], "personality_patterns": []}

        weaknesses = self._coerce_str_list(profile.weaknesses)
        personality_patterns = self._coerce_str_list(profile.personality_patterns)
        kept_weaknesses: list[str] = []
        kept_personality_patterns: list[str] = []
        removed_weaknesses: list[str] = []
        removed_personality_patterns: list[str] = []

        for weakness in weaknesses:
            if any(keyword in weakness for keyword in cleaned_keywords):
                removed_weaknesses.append(weakness)
            else:
                kept_weaknesses.append(weakness)
        for pattern in personality_patterns:
            if any(keyword in pattern for keyword in cleaned_keywords):
                removed_personality_patterns.append(pattern)
            else:
                kept_personality_patterns.append(pattern)

        if not removed_weaknesses and not removed_personality_patterns:
            return {"weaknesses": [], "personality_patterns": []}

        try:
            self.conn.execute(
                """
                UPDATE user_profile
                SET weaknesses_json = ?,
                    personality_patterns_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(kept_weaknesses),
                    json.dumps(kept_personality_patterns),
                    time.time(),
                    profile_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return {
            "weaknesses": removed_weaknesses,
            "personality_patterns": removed_personality_patterns,
        }

    def remove_user_boundary_memory(
        self,
        keywords: list[str],
        *,
        profile_id: str = DEFAULT_USER_PROFILE_ID,
        commit: bool = True,
    ) -> dict[str, list[str]]:
        profile = self.get_user_profile(profile_id)
        if profile is None:
            return {"constraints": [], "boundaries": []}
        cleaned_keywords = [keyword for keyword in keywords if keyword.strip()]
        if not cleaned_keywords:
            return {"constraints": [], "boundaries": []}

        constraints = self._coerce_str_list(profile.constraints)
        boundaries = self._coerce_str_list(profile.boundaries)
        kept_constraints: list[str] = []
        kept_boundaries: list[str] = []
        removed_constraints: list[str] = []
        removed_boundaries: list[str] = []

        for constraint in constraints:
            if any(keyword in constraint for keyword in cleaned_keywords):
                removed_constraints.append(constraint)
            else:
                kept_constraints.append(constraint)
        for boundary in boundaries:
            if any(keyword in boundary for keyword in cleaned_keywords):
                removed_boundaries.append(boundary)
            else:
                kept_boundaries.append(boundary)

        if not removed_constraints and not removed_boundaries:
            return {"constraints": [], "boundaries": []}

        try:
            self.conn.execute(
                """
                UPDATE user_profile
                SET constraints_json = ?,
                    boundaries_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(kept_constraints),
                    json.dumps(kept_boundaries),
                    time.time(),
                    profile_id,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        return {
            "constraints": removed_constraints,
            "boundaries": removed_boundaries,
        }

    def save_user_profile_intro(
        self,
        raw_intro: str,
        *,
        profile_id: str = DEFAULT_USER_PROFILE_ID,
        source_type: str = "self_intro",
        structured_profile: dict[str, object] | None = None,
        commit: bool = True,
    ) -> UserProfileSaveResult:
        intro = raw_intro.strip()
        if not intro:
            raise ValueError("User profile intro cannot be empty")

        now = time.time()
        previous_snapshot = self.get_user_profile_snapshot(profile_id)
        previous_profile = self.get_user_profile(profile_id)
        profile_created = previous_profile is None
        voice_samples = (
            [] if previous_profile is None else list(previous_profile.voice_samples)
        )
        voice_samples.append(intro)
        summary = self._updated_user_summary(
            previous_profile, intro, structured_profile
        )
        structured_fields = self._structured_profile_columns(structured_profile)
        linked_fields = self._linked_profile_fields(structured_profile)
        extracted_facts = structured_profile if structured_profile is not None else []

        try:
            if profile_created:
                self.conn.execute(
                    """
                    INSERT INTO user_profile(
                      id,
                      basic_facts_json,
                      dating_goals_json,
                      communication_style_json,
                      personality_patterns_json,
                      strengths_json,
                      weaknesses_json,
                      constraints_json,
                      boundaries_json,
                      summary,
                      voice_samples_json,
                      coaching_preference,
                      created_at,
                      updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        profile_id,
                        structured_fields["basic_facts_json"],
                        structured_fields["dating_goals_json"],
                        structured_fields["communication_style_json"],
                        structured_fields["personality_patterns_json"],
                        structured_fields["strengths_json"],
                        structured_fields["weaknesses_json"],
                        structured_fields["constraints_json"],
                        structured_fields["boundaries_json"],
                        summary,
                        json.dumps(voice_samples),
                        structured_fields["coaching_preference"],
                        now,
                        now,
                    ),
                )
            elif structured_profile is None:
                self.conn.execute(
                    """
                    UPDATE user_profile
                    SET summary = ?,
                        voice_samples_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        summary,
                        json.dumps(voice_samples),
                        now,
                        profile_id,
                    ),
                )
            else:
                self.conn.execute(
                    """
                    UPDATE user_profile
                    SET basic_facts_json = ?,
                        dating_goals_json = ?,
                        communication_style_json = ?,
                        personality_patterns_json = ?,
                        strengths_json = ?,
                        weaknesses_json = ?,
                        constraints_json = ?,
                        boundaries_json = ?,
                        summary = ?,
                        voice_samples_json = ?,
                        coaching_preference = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        structured_fields["basic_facts_json"],
                        structured_fields["dating_goals_json"],
                        structured_fields["communication_style_json"],
                        structured_fields["personality_patterns_json"],
                        structured_fields["strengths_json"],
                        structured_fields["weaknesses_json"],
                        structured_fields["constraints_json"],
                        structured_fields["boundaries_json"],
                        summary,
                        json.dumps(voice_samples),
                        structured_fields["coaching_preference"],
                        now,
                        profile_id,
                    ),
                )

            cur = self.conn.execute(
                """
                INSERT INTO user_profile_evidence(
                  source_type,
                  raw_content,
                  extracted_facts_json,
                  linked_profile_fields_json,
                  created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    source_type,
                    intro,
                    json.dumps(extracted_facts),
                    json.dumps(linked_fields),
                    now,
                ),
            )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        profile = self.get_user_profile(profile_id)
        if profile is None:
            raise RuntimeError("User profile was not saved")
        return UserProfileSaveResult(
            profile=profile,
            evidence_id=cur.lastrowid,
            profile_created=profile_created,
            previous_profile_snapshot=previous_snapshot,
        )

    def _apply_feedback_user_learning(
        self,
        *,
        voice_notes: list[str],
        voice_sample: str | None,
        strength_actions: list[str],
        feedback: dict[str, object],
        feedback_evidence_id: int,
        now: float,
    ) -> tuple[bool, int]:
        previous_profile = self.get_user_profile()
        profile_created = previous_profile is None
        voice_samples = (
            []
            if previous_profile is None
            else self._coerce_str_list(previous_profile.voice_samples)
        )
        communication_style = (
            []
            if previous_profile is None
            else self._coerce_str_list(previous_profile.communication_style)
        )
        strengths = (
            []
            if previous_profile is None
            else self._coerce_str_list(previous_profile.strengths)
        )

        if voice_sample is not None:
            self._append_unique(voice_samples, voice_sample)
        for note in voice_notes:
            self._append_unique(communication_style, note)
        for action in strength_actions:
            self._append_unique(strengths, action)

        if profile_created:
            self.conn.execute(
                """
                INSERT INTO user_profile(
                  id,
                  basic_facts_json,
                  dating_goals_json,
                  communication_style_json,
                  personality_patterns_json,
                  strengths_json,
                  weaknesses_json,
                  constraints_json,
                  boundaries_json,
                  summary,
                  voice_samples_json,
                  coaching_preference,
                  created_at,
                  updated_at
                )
                VALUES (?, '{}', '[]', ?, '[]', ?, '[]', '[]', '[]', '', ?, NULL, ?, ?)
                """,
                (
                    DEFAULT_USER_PROFILE_ID,
                    json.dumps(communication_style),
                    json.dumps(strengths),
                    json.dumps(voice_samples),
                    now,
                    now,
                ),
            )
        else:
            self.conn.execute(
                """
                UPDATE user_profile
                SET communication_style_json = ?,
                    strengths_json = ?,
                    voice_samples_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(communication_style),
                    json.dumps(strengths),
                    json.dumps(voice_samples),
                    now,
                    DEFAULT_USER_PROFILE_ID,
                ),
            )

        linked_fields = []
        if voice_notes:
            linked_fields.append("communication_style")
        if voice_sample is not None:
            linked_fields.append("voice_samples")
        if strength_actions:
            linked_fields.append("strengths")
        cur = self.conn.execute(
            """
            INSERT INTO user_profile_evidence(
              source_type,
              raw_content,
              extracted_facts_json,
              linked_profile_fields_json,
              created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                self._feedback_user_learning_source_type(
                    voice_notes=voice_notes,
                    voice_sample=voice_sample,
                    strength_actions=strength_actions,
                ),
                self._feedback_learning_raw_content(
                    voice_notes=voice_notes,
                    voice_sample=voice_sample,
                    strength_actions=strength_actions,
                    feedback=feedback,
                ),
                json.dumps(
                    {
                        "voice_notes": voice_notes,
                        "user_voice_sample": voice_sample,
                        "strength_actions": strength_actions,
                        "feedback_evidence_id": feedback_evidence_id,
                        "evidence_refs": feedback.get("evidence_refs", []),
                    }
                ),
                json.dumps(linked_fields),
                now,
            ),
        )
        return profile_created, cur.lastrowid

    def _feedback_user_learning_source_type(
        self,
        *,
        voice_notes: list[str],
        voice_sample: str | None,
        strength_actions: list[str],
    ) -> str:
        has_voice_learning = bool(voice_notes) or voice_sample is not None
        has_strength_learning = bool(strength_actions)
        if has_strength_learning and not has_voice_learning:
            return "feedback_strength_learning"
        if has_voice_learning and not has_strength_learning:
            return "feedback_voice_learning"
        return "feedback_user_learning"

    def _feedback_strength_action_lines(
        self,
        *,
        feedback: dict[str, object],
        feedback_evidence_id: int,
    ) -> list[str]:
        feedback_evidence = self.get_evidence(feedback_evidence_id)
        texts = [
            self._clean_optional_str(feedback_evidence.raw_content),
            self._clean_optional_str(feedback.get("outcome_summary")),
        ]
        text = "\n".join(item for item in texts if item)
        compact = text.lower().replace(" ", "")
        action_labels: list[str] = []
        if self._has_positive_on_time_strength_action(compact):
            action_labels.append("准时")
        if self._has_positive_detail_memory_strength_action(compact):
            action_labels.append("记得她说过的小事")
        if self._has_positive_no_pressure_strength_action(compact):
            action_labels.append("不给压力")
        if not action_labels:
            return []
        return ["反馈验证过的优势动作：" + "、".join(action_labels) + "。"]

    def _has_positive_on_time_strength_action(self, compact_text: str) -> bool:
        if any(
            marker in compact_text
            for marker in ("不准时", "没准时", "notontime", "noton-time", "late")
        ):
            return False
        return any(marker in compact_text for marker in ("准时", "ontime", "on-time"))

    def _has_positive_detail_memory_strength_action(self, compact_text: str) -> bool:
        if any(
            marker in compact_text
            for marker in (
                "不记得",
                "没记得",
                "忘了",
                "忘记",
                "forgot",
                "didnotremember",
                "didn'tremember",
            )
        ):
            return False
        return any(
            marker in compact_text
            for marker in (
                "记得",
                "remembered",
                "remembers",
                "preference",
                "details",
            )
        )

    def _has_positive_no_pressure_strength_action(self, compact_text: str) -> bool:
        if any(
            marker in compact_text
            for marker in (
                "还催",
                "催她",
                "施压",
                "pressured",
                "pressureher",
            )
        ) and not any(
            marker in compact_text
            for marker in ("没有催", "没催", "不给压力", "不施压", "didnotpressure")
        ):
            return False
        return any(
            marker in compact_text
            for marker in (
                "没有催",
                "没催",
                "不给压力",
                "不施压",
                "didnotpressure",
                "nopressure",
                "lowpressure",
            )
        )

    def _require_evidence_for_target(
        self, *, target_id: str, evidence_id: int, label: str
    ) -> None:
        row = self.conn.execute(
            """
            SELECT 1
            FROM evidence_items
            WHERE id = ? AND target_id = ?
            """,
            (evidence_id, target_id),
        ).fetchone()
        if row is None:
            raise ValueError(
                f"{label} {evidence_id} does not belong to target {target_id}"
            )

    def _clean_optional_str(self, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _clean_str_list(self, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [text for item in value if (text := self._clean_optional_str(item))]

    def _coerce_str_list(self, value: object) -> list[str]:
        if isinstance(value, list):
            return [text for item in value if (text := self._clean_optional_str(item))]
        if isinstance(value, dict):
            return [
                text
                for key, item in value.items()
                if (text := self._clean_optional_str(f"{key}: {item}"))
            ]
        text = self._clean_optional_str(value)
        return [] if text is None else [text]

    def _append_unique(self, items: list[str], value: str) -> None:
        if value not in items:
            items.append(value)

    def _apply_feedback_target_signal(
        self,
        *,
        target_id: str,
        interest_delta: str | None,
        outcome_summary: str | None,
        now: float,
    ) -> bool:
        if interest_delta not in {"increased", "decreased"}:
            return False
        if outcome_summary is None:
            return False

        profile = self.get_target_profile(target_id)
        interest_signals = self._coerce_str_list(profile.interest_signals)
        hesitation_signals = self._coerce_str_list(profile.hesitation_signals)
        if interest_delta == "increased":
            self._append_unique(
                interest_signals,
                f"Feedback outcome increased interest: {outcome_summary}",
            )
        else:
            self._append_unique(
                hesitation_signals,
                f"Feedback outcome decreased interest: {outcome_summary}",
            )

        self.conn.execute(
            """
            UPDATE target_profile
            SET interest_signals_json = ?,
                hesitation_signals_json = ?,
                updated_at = ?
            WHERE target_id = ?
            """,
            (
                json.dumps(interest_signals),
                json.dumps(hesitation_signals),
                now,
                target_id,
            ),
        )
        return True

    def _feedback_learning_raw_content(
        self,
        *,
        voice_notes: list[str],
        voice_sample: str | None,
        strength_actions: list[str],
        feedback: dict[str, object],
    ) -> str:
        if voice_sample is not None:
            return voice_sample
        if voice_notes:
            return "; ".join(voice_notes)
        if strength_actions:
            return "; ".join(strength_actions)
        outcome = self._clean_optional_str(feedback.get("outcome_summary"))
        return outcome or "Feedback voice learning"

    def _updated_user_summary(
        self,
        previous_profile: UserProfile | None,
        intro: str,
        structured_profile: dict[str, object] | None,
    ) -> str:
        if structured_profile is not None:
            summary = structured_profile.get("summary")
            if isinstance(summary, str) and summary.strip():
                return summary.strip()
        if previous_profile is None or not previous_profile.summary.strip():
            return intro
        return (
            f"{previous_profile.summary.strip()}\n\n"
            "Additional self-introduction:\n"
            f"{intro}"
        )

    def _structured_profile_columns(
        self, structured_profile: dict[str, object] | None
    ) -> dict[str, object]:
        profile = structured_profile or {}
        return {
            "basic_facts_json": json.dumps(profile.get("basic_facts", {})),
            "dating_goals_json": json.dumps(profile.get("dating_goals", {})),
            "communication_style_json": json.dumps(
                profile.get("communication_style", {})
            ),
            "personality_patterns_json": json.dumps(
                profile.get("personality_patterns", {})
            ),
            "strengths_json": json.dumps(profile.get("strengths", {})),
            "weaknesses_json": json.dumps(profile.get("weaknesses", {})),
            "constraints_json": json.dumps(profile.get("constraints", {})),
            "boundaries_json": json.dumps(profile.get("boundaries", {})),
            "coaching_preference": profile.get("coaching_preference"),
        }

    def _linked_profile_fields(
        self, structured_profile: dict[str, object] | None
    ) -> list[str]:
        fields = ["summary", "voice_samples"]
        if structured_profile is None:
            return fields
        fields.extend(
            [
                "basic_facts",
                "dating_goals",
                "communication_style",
                "personality_patterns",
                "strengths",
                "weaknesses",
                "constraints",
                "boundaries",
                "coaching_preference",
            ]
        )
        return fields


def _target_from_row(row: sqlite3.Row) -> Target:
    return Target(
        id=row["id"],
        alias=row["alias"],
        source=row["source"],
        relationship_stage=RelationshipStage(row["relationship_stage"]),
        current_strategy=row["current_strategy"],
        status=row["status"],
    )


def _target_profile_from_row(row: sqlite3.Row) -> TargetProfile:
    return TargetProfile(
        target_id=row["target_id"],
        identity=json.loads(row["identity_json"]),
        relationship_context=json.loads(row["relationship_context_json"]),
        communication_style=json.loads(row["communication_style_json"]),
        interest_signals=json.loads(row["interest_signals_json"]),
        hesitation_signals=json.loads(row["hesitation_signals_json"]),
        preferences=json.loads(row["preferences_json"]),
        boundaries_and_taboo=json.loads(row["boundaries_and_taboo_json"]),
        match_assessment=json.loads(row["match_assessment_json"]),
        risk_summary=row["risk_summary"],
        open_questions=json.loads(row["open_questions_json"]),
        summary=row["summary"],
    )


def _target_profile_update_from_row(row: sqlite3.Row) -> TargetProfileUpdate:
    return TargetProfileUpdate(
        id=row["id"],
        target_id=row["target_id"],
        task=row["task"],
        evidence_refs=json.loads(row["evidence_refs_json"]),
        evidence_ids=json.loads(row["evidence_ids_json"]),
    )


def _evidence_from_row(row: sqlite3.Row) -> EvidenceItem:
    return EvidenceItem(
        id=row["id"],
        target_id=row["target_id"],
        source_type=row["source_type"],
        raw_content=row["raw_content"],
        attachment_path=row["attachment_path"],
        caption=row["caption"],
        extracted_facts=_load_json(row["extracted_facts_json"], []),
    )


def _load_json(raw: str | None, fallback: object) -> object:
    try:
        return json.loads(raw or "")
    except (TypeError, json.JSONDecodeError):
        return fallback


def _interaction_event_from_row(row: sqlite3.Row) -> InteractionEvent:
    return InteractionEvent(
        id=row["id"],
        target_id=row["target_id"],
        event_type=row["event_type"],
        summary=row["summary"],
        evidence_ids=json.loads(row["evidence_ids_json"]),
    )


def _pending_action_from_row(row: sqlite3.Row) -> PendingAction:
    return PendingAction(
        id=row["id"],
        action_type=row["action_type"],
        payload=json.loads(row["payload_json"]),
        status=row["status"],
    )


def _memory_summary_from_row(row: sqlite3.Row) -> MemorySummary:
    return MemorySummary(
        id=row["id"],
        summary_type=row["summary_type"],
        subject_type=row["subject_type"],
        subject_id=row["subject_id"],
        content=row["content"],
        covered_event_ids=json.loads(row["covered_event_ids_json"]),
    )


def _transaction_rows_include_memory_summary(rows_json: str, summary_id: int) -> bool:
    return any(
        item.get("table") == "memory_summaries"
        and str(item.get("id")) == str(summary_id)
        for item in json.loads(rows_json or "[]")
    )


def _insight_from_row(row: sqlite3.Row) -> Insight:
    return Insight(
        id=row["id"],
        claim=row["claim"],
        confidence=row["confidence"],
    )


def _advice_from_row(row: sqlite3.Row) -> AdviceRecord:
    return AdviceRecord(
        id=row["id"],
        trigger_evidence_id=row["trigger_evidence_id"],
        strategy=row["strategy"],
        draft_natural=row["draft_natural"],
        observe_after_send=json.loads(row["observe_after_send_json"] or "[]"),
        outcome_evidence_id=row["outcome_evidence_id"],
        user_selected_variant=row["user_selected_variant"],
        user_sent=(
            None if row["user_sent"] is None else bool(row["user_sent"])
        ),
        outcome_summary=row["outcome_summary"],
    )


def _user_profile_from_row(row: sqlite3.Row) -> UserProfile:
    return UserProfile(
        id=row["id"],
        summary=row["summary"],
        voice_samples=json.loads(row["voice_samples_json"]),
        coaching_preference=row["coaching_preference"],
        basic_facts=json.loads(row["basic_facts_json"]),
        dating_goals=json.loads(row["dating_goals_json"]),
        communication_style=json.loads(row["communication_style_json"]),
        personality_patterns=json.loads(row["personality_patterns_json"]),
        strengths=json.loads(row["strengths_json"]),
        weaknesses=json.loads(row["weaknesses_json"]),
        constraints=json.loads(row["constraints_json"]),
        boundaries=json.loads(row["boundaries_json"]),
    )
