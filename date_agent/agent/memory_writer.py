import json
import sqlite3
import time
from dataclasses import dataclass

from date_agent.agent.output import AgentOutput, validate_agent_output


DERIVED_CONTEXT_REFS = frozenset(
    {
        "memory_summary",
        "latest_advice_outcome",
        "judgment_confidence",
        "investment_signal_summary",
        "relationship_boundary_timeline",
    }
)


@dataclass(frozen=True)
class MemoryWriteResult:
    insight_ids: list[int]
    advice_record_id: int
    updated_evidence_snapshots: dict[int, dict[str, object]]


class MemoryWriter:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def write_advice(
        self,
        *,
        target_id: str,
        trigger_evidence_id: int,
        output: AgentOutput,
        evidence_ref_map: dict[str, int] | None = None,
        commit: bool = True,
    ) -> MemoryWriteResult:
        validate_agent_output(output, target_resolved=True)
        if commit and self.conn.in_transaction:
            raise RuntimeError("Cannot write advice inside an active sqlite transaction")
        if not commit and not self.conn.in_transaction:
            raise RuntimeError("commit=False requires an active sqlite transaction")

        ref_map = dict(evidence_ref_map or {})
        ref_map["current_input"] = trigger_evidence_id
        now = time.time()
        if not commit:
            return self._write_advice_rows(
                target_id=target_id,
                trigger_evidence_id=trigger_evidence_id,
                output=output,
                evidence_ref_map=ref_map,
                now=now,
            )
            return

        try:
            self.conn.execute("BEGIN")
            result = self._write_advice_rows(
                target_id=target_id,
                trigger_evidence_id=trigger_evidence_id,
                output=output,
                evidence_ref_map=ref_map,
                now=now,
            )
            self.conn.commit()
            return result
        except Exception:
            self.conn.rollback()
            raise

    def _write_advice_rows(
        self,
        *,
        target_id: str,
        trigger_evidence_id: int,
        output: AgentOutput,
        evidence_ref_map: dict[str, int],
        now: float,
    ) -> MemoryWriteResult:
        self._require_evidence_for_target(
            target_id=target_id,
            evidence_id=trigger_evidence_id,
            label="trigger evidence",
        )
        resolved_facts: list[tuple[int, dict[str, str]]] = []
        for fact in output.facts:
            evidence_id = self._resolve_evidence_ref(
                fact.evidence_ref, evidence_ref_map
            )
            self._require_evidence_for_target(
                target_id=target_id,
                evidence_id=evidence_id,
                label=f"fact evidence ref {fact.evidence_ref!r}",
            )
            resolved_facts.append(
                (
                    evidence_id,
                    {
                        "text": fact.text,
                        "source": "agent_output.fact",
                        "evidence_ref": fact.evidence_ref,
                    },
                )
            )
        updated_evidence_snapshots = self._persist_extracted_facts(resolved_facts)

        resolved_inferences = [
            (
                inference,
                self._resolve_evidence_refs(
                    inference.evidence_refs,
                    target_id=target_id,
                    evidence_ref_map=evidence_ref_map,
                ),
            )
            for inference in output.inferences
        ]
        insight_ids: list[int] = []
        for inference, evidence_ids in resolved_inferences:
            cur = self.conn.execute(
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
                (
                    target_id,
                    inference.claim,
                    inference.confidence,
                    json.dumps(evidence_ids),
                    now,
                    now,
                ),
            )
            insight_ids.append(cur.lastrowid)
        cur = self.conn.execute(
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
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                target_id,
                trigger_evidence_id,
                output.strategy,
                output.drafts.safe,
                output.drafts.natural,
                output.drafts.progressive,
                json.dumps(output.observe_after_send),
                now,
                now,
            ),
        )
        return MemoryWriteResult(
            insight_ids=insight_ids,
            advice_record_id=cur.lastrowid,
            updated_evidence_snapshots=updated_evidence_snapshots,
        )

    def _persist_extracted_facts(
        self,
        resolved_facts: list[tuple[int, dict[str, str]]],
    ) -> dict[int, dict[str, object]]:
        facts_by_evidence_id: dict[int, list[dict[str, str]]] = {}
        for evidence_id, fact_payload in resolved_facts:
            facts_by_evidence_id.setdefault(evidence_id, []).append(fact_payload)

        snapshots: dict[int, dict[str, object]] = {}
        for evidence_id, fact_payloads in facts_by_evidence_id.items():
            row = self.conn.execute(
                """
                SELECT extracted_facts_json
                FROM evidence_items
                WHERE id = ?
                """,
                (evidence_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"evidence {evidence_id} does not exist")
            existing = self._load_extracted_facts(row["extracted_facts_json"])
            merged = self._merged_extracted_facts(existing, fact_payloads)
            if merged == existing:
                continue
            snapshots[evidence_id] = {
                "extracted_facts_json": row["extracted_facts_json"]
            }
            self.conn.execute(
                """
                UPDATE evidence_items
                SET extracted_facts_json = ?
                WHERE id = ?
                """,
                (json.dumps(merged), evidence_id),
            )
        return snapshots

    def _load_extracted_facts(
        self,
        raw_json: str,
    ) -> list[dict[str, object]] | dict[str, object]:
        try:
            value = json.loads(raw_json or "[]")
        except json.JSONDecodeError:
            return []
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            return value
        return []

    def _merged_extracted_facts(
        self,
        existing: list[dict[str, object]] | dict[str, object],
        fact_payloads: list[dict[str, str]],
    ) -> list[dict[str, object]] | dict[str, object]:
        if isinstance(existing, dict):
            merged = dict(existing)
            existing_agent_facts = merged.get("agent_output_facts")
            agent_facts = (
                [
                    item
                    for item in existing_agent_facts
                    if isinstance(item, dict)
                ]
                if isinstance(existing_agent_facts, list)
                else []
            )
            for fact_payload in fact_payloads:
                if fact_payload not in agent_facts:
                    agent_facts.append(fact_payload)
            merged["agent_output_facts"] = agent_facts
            return merged

        merged = [*existing]
        for fact_payload in fact_payloads:
            if fact_payload not in merged:
                merged.append(fact_payload)
        return merged

    def _resolve_evidence_refs(
        self,
        refs: list[str],
        *,
        target_id: str,
        evidence_ref_map: dict[str, int],
    ) -> list[int]:
        evidence_ids: list[int] = []
        for ref in refs:
            evidence_id = self._resolve_evidence_ref(ref, evidence_ref_map)
            self._require_evidence_for_target(
                target_id=target_id,
                evidence_id=evidence_id,
                label=f"evidence ref {ref!r}",
            )
            evidence_ids.append(evidence_id)
        return evidence_ids

    def _resolve_evidence_ref(
        self, ref: str, evidence_ref_map: dict[str, int]
    ) -> int:
        if ref in DERIVED_CONTEXT_REFS:
            raise ValueError(f"derived context ref is not an evidence ref: {ref}")
        if ref in evidence_ref_map:
            evidence_id = evidence_ref_map[ref]
            if isinstance(evidence_id, bool) or not isinstance(evidence_id, int):
                raise ValueError(f"evidence ref {ref!r} maps to an invalid evidence id")
            return evidence_id
        raise ValueError(f"Unknown evidence ref: {ref}")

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
