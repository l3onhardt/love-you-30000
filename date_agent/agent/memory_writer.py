import json
import sqlite3
import time

from date_agent.agent.output import AgentOutput, validate_agent_output


class MemoryWriter:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def write_advice(
        self, *, target_id: str, trigger_evidence_id: int, output: AgentOutput
    ) -> None:
        validate_agent_output(output, target_resolved=True)
        if self.conn.in_transaction:
            raise RuntimeError("Cannot write advice inside an active sqlite transaction")

        now = time.time()
        try:
            self.conn.execute("BEGIN")
            for inference in output.inferences:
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
                        json.dumps(inference.evidence_refs),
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
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
