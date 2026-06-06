from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field


UNDO_TABLE_PRIMARY_KEYS = {
    "advice_records": "id",
    "evidence_items": "id",
    "insights": "id",
    "interaction_events": "id",
    "memory_summaries": "id",
    "pending_actions": "id",
    "target_profile": "target_id",
    "target_profile_updates": "id",
    "targets": "id",
    "user_profile": "id",
    "user_profile_evidence": "id",
}

UNDO_TABLE_UPDATE_COLUMNS = {
    "advice_records": {
        "user_selected_variant",
        "user_sent",
        "outcome_summary",
        "outcome_evidence_id",
        "updated_at",
    },
    "evidence_items": {
        "extracted_facts_json",
    },
    "pending_actions": {
        "payload_json",
        "status",
        "updated_at",
    },
    "memory_summaries": {
        "content",
        "covered_event_ids_json",
        "updated_at",
    },
    "target_profile": {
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
    },
    "targets": {
        "source",
        "relationship_stage",
        "current_strategy",
        "status",
        "created_at",
        "last_active_at",
    },
    "user_profile": {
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
    },
}


@dataclass(frozen=True)
class UndoResult:
    reverted: bool
    transaction_id: int | None = None
    target_id: str | None = None
    transaction_type: str | None = None
    deleted_rows: list[dict[str, object]] = field(default_factory=list)
    restored_rows: list[dict[str, object]] = field(default_factory=list)


class MemoryTransaction:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        target_id: str | None = None,
        transaction_type: str,
        telegram_update_id: int | None = None,
    ):
        self.conn = conn
        self.target_id = target_id
        self.transaction_type = transaction_type
        self.telegram_update_id = telegram_update_id
        self.created_rows: list[dict[str, object]] = []
        self.updated_rows: list[dict[str, object]] = []
        self.id: int | None = None

    def __enter__(self) -> MemoryTransaction:
        if self.conn.in_transaction:
            raise RuntimeError(
                "Cannot start MemoryTransaction while an active sqlite transaction exists"
            )
        self.conn.execute("BEGIN")
        return self

    def record_created(self, table: str, row_id: int | str) -> None:
        if table not in UNDO_TABLE_PRIMARY_KEYS:
            raise ValueError(f"Cannot undo created rows for table: {table}")
        self.created_rows.append({"table": table, "id": row_id})

    def record_updated(
        self,
        table: str,
        row_id: int | str,
        before: dict[str, object] | None,
    ) -> None:
        if before is None:
            raise ValueError("Updated row snapshot cannot be None")
        if table not in UNDO_TABLE_UPDATE_COLUMNS:
            raise ValueError(f"Cannot undo updated rows for table: {table}")
        unsupported_columns = set(before) - UNDO_TABLE_UPDATE_COLUMNS[table]
        if unsupported_columns:
            columns = ", ".join(sorted(unsupported_columns))
            raise ValueError(f"Unsupported columns for undo on {table}: {columns}")
        self.updated_rows.append({"table": table, "id": row_id, "before": before})

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.conn.rollback()
            return

        try:
            now = time.time()
            cur = self.conn.execute(
                """
                INSERT INTO memory_transactions(
                  telegram_update_id, target_id, transaction_type, created_rows_json,
                  updated_rows_json, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    self.telegram_update_id,
                    self.target_id,
                    self.transaction_type,
                    json.dumps(self.created_rows),
                    json.dumps(self.updated_rows),
                    now,
                ),
            )
            self.id = cur.lastrowid
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def undo_latest(self) -> UndoResult:
        row = self.conn.execute(
            """
            SELECT *
            FROM memory_transactions
            WHERE status = 'active'
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return UndoResult(reverted=False)

        self.conn.execute("BEGIN")
        try:
            created_rows = json.loads(row["created_rows_json"])
            updated_rows = json.loads(row["updated_rows_json"])
            for item in reversed(updated_rows):
                self._restore_updated_row(item)
            for item in reversed(created_rows):
                table = item["table"]
                primary_key = UNDO_TABLE_PRIMARY_KEYS.get(table)
                if primary_key is None:
                    raise ValueError(f"Cannot undo created rows for table: {table}")
                self.conn.execute(
                    f"DELETE FROM {table} WHERE {primary_key} = ?", (item["id"],)
                )
            self.conn.execute(
                """
                UPDATE memory_transactions
                SET status = 'reverted', reverted_at = ?
                WHERE id = ?
                """,
                (time.time(), row["id"]),
            )
            self.conn.commit()
            return UndoResult(
                reverted=True,
                transaction_id=row["id"],
                target_id=row["target_id"],
                transaction_type=row["transaction_type"],
                deleted_rows=created_rows,
                restored_rows=updated_rows,
            )
        except Exception:
            self.conn.rollback()
            raise

    def _restore_updated_row(self, item: dict[str, object]) -> None:
        table = item["table"]
        primary_key = UNDO_TABLE_PRIMARY_KEYS.get(table)
        columns = UNDO_TABLE_UPDATE_COLUMNS.get(table)
        if primary_key is None or columns is None:
            raise ValueError(f"Cannot undo updated rows for table: {table}")

        before = item["before"]
        if not isinstance(before, dict) or not before:
            raise ValueError(f"Invalid update snapshot for table: {table}")
        unsupported_columns = set(before) - columns
        if unsupported_columns:
            column_list = ", ".join(sorted(unsupported_columns))
            raise ValueError(
                f"Unsupported columns for undo on {table}: {column_list}"
            )

        ordered_columns = sorted(before)
        assignments = ", ".join(f"{column} = ?" for column in ordered_columns)
        values = [before[column] for column in ordered_columns]
        values.append(item["id"])
        self.conn.execute(
            f"UPDATE {table} SET {assignments} WHERE {primary_key} = ?",
            values,
        )
