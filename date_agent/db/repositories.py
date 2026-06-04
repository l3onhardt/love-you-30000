import json
import sqlite3
import time
import uuid

from date_agent.domain.models import (
    AdviceRecord,
    EvidenceItem,
    Insight,
    Target,
    TargetProfile,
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
            """,
            (telegram_user_id, int(allowed), now, now),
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
            SELECT id, target_id, source_type, raw_content, attachment_path, caption
            FROM evidence_items
            WHERE id = ?
            """,
            (evidence_id,),
        ).fetchone()
        if row is None:
            raise KeyError(evidence_id)
        return _evidence_from_row(row)

    def list_evidence_for_target(self, target_id: str) -> list[EvidenceItem]:
        rows = self.conn.execute(
            """
            SELECT id, target_id, source_type, raw_content, attachment_path, caption
            FROM evidence_items
            WHERE target_id = ?
            ORDER BY created_at, id
            """,
            (target_id,),
        ).fetchall()
        return [_evidence_from_row(row) for row in rows]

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
            SELECT id, strategy, draft_natural
            FROM advice_records
            WHERE target_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (target_id, limit),
        ).fetchall()
        return [_advice_from_row(row) for row in rows]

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
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise

        return self.get_target_profile(target_id)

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


def _evidence_from_row(row: sqlite3.Row) -> EvidenceItem:
    return EvidenceItem(
        id=row["id"],
        target_id=row["target_id"],
        source_type=row["source_type"],
        raw_content=row["raw_content"],
        attachment_path=row["attachment_path"],
        caption=row["caption"],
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
        strategy=row["strategy"],
        draft_natural=row["draft_natural"],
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
