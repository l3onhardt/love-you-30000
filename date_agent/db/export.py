import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from date_agent.paths import attachments_dir, database_path, resolve_data_dir


EXPORT_SCHEMA = "date-agent-memory-export-v1"
DELETE_CONFIRMATION_PHRASE = "DELETE_ALL_LOCAL_DATE_AGENT_MEMORY"

EXPORT_TABLES = [
    "telegram_users",
    "user_profile",
    "user_profile_evidence",
    "targets",
    "target_profile",
    "target_profile_updates",
    "evidence_items",
    "interaction_events",
    "insights",
    "advice_records",
    "memory_summaries",
    "pending_actions",
]

JSON_COLUMNS = {
    "basic_facts_json",
    "dating_goals_json",
    "communication_style_json",
    "personality_patterns_json",
    "strengths_json",
    "weaknesses_json",
    "constraints_json",
    "boundaries_json",
    "voice_samples_json",
    "linked_profile_fields_json",
    "identity_json",
    "relationship_context_json",
    "interest_signals_json",
    "hesitation_signals_json",
    "preferences_json",
    "boundaries_and_taboo_json",
    "match_assessment_json",
    "open_questions_json",
    "evidence_refs_json",
    "evidence_ids_json",
    "extracted_facts_json",
    "agent_observations_json",
    "observe_after_send_json",
    "covered_event_ids_json",
    "payload_json",
}


def export_memory_json(*, data_dir: str, output_path: str | Path) -> Path:
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    db_path = database_path(data_dir)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        payload = build_memory_export(conn, data_dir=data_dir)
    finally:
        conn.close()
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return output


def delete_local_memory(*, data_dir: str, confirmation: str | None) -> list[Path]:
    if confirmation != DELETE_CONFIRMATION_PHRASE:
        raise ValueError(
            "确认短语不匹配；如确实要删除，请输入 "
            f"{DELETE_CONFIRMATION_PHRASE}"
        )
    db_path = database_path(data_dir)
    paths = [
        db_path,
        Path(str(db_path) + "-wal"),
        Path(str(db_path) + "-shm"),
        attachments_dir(data_dir),
    ]
    removed: list[Path] = []
    for path in paths:
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path)
    return removed


def build_memory_export(
    conn: sqlite3.Connection,
    *,
    data_dir: str,
) -> dict[str, Any]:
    data_root = resolve_data_dir(data_dir)
    rows_by_table = {
        table: [_serialize_row(row) for row in _select_all(conn, table)]
        for table in EXPORT_TABLES
    }
    target_profiles = {
        row["target_id"]: row for row in rows_by_table["target_profile"]
    }
    evidence_by_target = _group_by_target(rows_by_table["evidence_items"])
    events_by_target = _group_by_target(rows_by_table["interaction_events"])
    advice_by_target = _group_by_target(rows_by_table["advice_records"])
    summaries_by_target = _group_by_subject(rows_by_table["memory_summaries"])
    updates_by_target = _group_by_target(rows_by_table["target_profile_updates"])
    targets = []
    for target in rows_by_table["targets"]:
        target_id = target["id"]
        targets.append(
            {
                **target,
                "profile": target_profiles.get(target_id),
                "evidence": evidence_by_target.get(target_id, []),
                "interaction_events": events_by_target.get(target_id, []),
                "advice_records": advice_by_target.get(target_id, []),
                "memory_summaries": summaries_by_target.get(target_id, []),
                "profile_updates": updates_by_target.get(target_id, []),
            }
        )
    return {
        "schema": EXPORT_SCHEMA,
        "exported_at": time.time(),
        "source": {
            "data_dir": str(data_root),
            "database_path": str(database_path(data_dir)),
            "attachments_dir": str(attachments_dir(data_dir)),
        },
        "counts": {table: len(rows) for table, rows in rows_by_table.items()},
        "telegram_users": rows_by_table["telegram_users"],
        "user_profile": (
            rows_by_table["user_profile"][0]
            if rows_by_table["user_profile"]
            else None
        ),
        "user_profile_evidence": rows_by_table["user_profile_evidence"],
        "targets": targets,
        "pending_actions": rows_by_table["pending_actions"],
    }


def _select_all(conn: sqlite3.Connection, table: str) -> list[sqlite3.Row]:
    return conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()


def _serialize_row(row: sqlite3.Row) -> dict[str, Any]:
    serialized = {}
    for key in row.keys():
        value = row[key]
        if key in JSON_COLUMNS:
            serialized[key.removesuffix("_json")] = _parse_json(value)
        else:
            serialized[key] = value
    return serialized


def _parse_json(value: object) -> object:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _group_by_target(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        target_id = row.get("target_id")
        if isinstance(target_id, str):
            grouped.setdefault(target_id, []).append(row)
    return grouped


def _group_by_subject(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("subject_type") != "target":
            continue
        subject_id = row.get("subject_id")
        if isinstance(subject_id, str):
            grouped.setdefault(subject_id, []).append(row)
    return grouped
