from __future__ import annotations

import json
import sqlite3
import time


_UNDOABLE_CREATED_TABLES = {"evidence_items"}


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
        self.id: int | None = None

    def __enter__(self) -> MemoryTransaction:
        self.conn.execute("BEGIN")
        return self

    def record_created(self, table: str, row_id: int | str) -> None:
        if table not in _UNDOABLE_CREATED_TABLES:
            raise ValueError(f"Cannot undo created rows for table: {table}")
        self.created_rows.append({"table": table, "id": row_id})

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.conn.rollback()
            return

        now = time.time()
        cur = self.conn.execute(
            """
            INSERT INTO memory_transactions(
              telegram_update_id, target_id, transaction_type, created_rows_json,
              updated_rows_json, status, created_at
            )
            VALUES (?, ?, ?, ?, '[]', 'active', ?)
            """,
            (
                self.telegram_update_id,
                self.target_id,
                self.transaction_type,
                json.dumps(self.created_rows),
                now,
            ),
        )
        self.id = cur.lastrowid
        self.conn.commit()

    def undo_latest(self) -> None:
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
            return

        created_rows = json.loads(row["created_rows_json"])
        for item in reversed(created_rows):
            table = item["table"]
            if table not in _UNDOABLE_CREATED_TABLES:
                raise ValueError(f"Cannot undo created rows for table: {table}")
            self.conn.execute(f"DELETE FROM {table} WHERE id = ?", (item["id"],))
        self.conn.execute(
            """
            UPDATE memory_transactions
            SET status = 'reverted', reverted_at = ?
            WHERE id = ?
            """,
            (time.time(), row["id"]),
        )
        self.conn.commit()
