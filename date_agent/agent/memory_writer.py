import json
import sqlite3
import time

from date_agent.agent.output import AgentOutput, validate_agent_output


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
    ) -> None:
        validate_agent_output(output, target_resolved=True)
        if commit and self.conn.in_transaction:
            raise RuntimeError("Cannot write advice inside an active sqlite transaction")
        if not commit and not self.conn.in_transaction:
            raise RuntimeError("commit=False requires an active sqlite transaction")

        ref_map = dict(evidence_ref_map or {})
        ref_map["current_input"] = trigger_evidence_id
        now = time.time()
        if not commit:
            self._write_advice_rows(
                target_id=target_id,
                trigger_evidence_id=trigger_evidence_id,
                output=output,
                evidence_ref_map=ref_map,
                now=now,
            )
            return

        try:
            self.conn.execute("BEGIN")
            self._write_advice_rows(
                target_id=target_id,
                trigger_evidence_id=trigger_evidence_id,
                output=output,
                evidence_ref_map=ref_map,
                now=now,
            )
            self.conn.commit()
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
    ) -> None:
        self._require_evidence_for_target(
            target_id=target_id,
            evidence_id=trigger_evidence_id,
            label="trigger evidence",
        )
        for fact in output.facts:
            evidence_id = self._resolve_evidence_ref(
                fact.evidence_ref, evidence_ref_map
            )
            self._require_evidence_for_target(
                target_id=target_id,
                evidence_id=evidence_id,
                label=f"fact evidence ref {fact.evidence_ref!r}",
            )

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
        for inference, evidence_ids in resolved_inferences:
            self.conn.execute(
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
        self.conn.execute(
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
