import sqlite3
import time
import uuid

from date_agent.domain.models import AdviceRecord, EvidenceItem, Insight, Target
from date_agent.domain.stages import RelationshipStage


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


def _target_from_row(row: sqlite3.Row) -> Target:
    return Target(
        id=row["id"],
        alias=row["alias"],
        source=row["source"],
        relationship_stage=RelationshipStage(row["relationship_stage"]),
        current_strategy=row["current_strategy"],
        status=row["status"],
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
