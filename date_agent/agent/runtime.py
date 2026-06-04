import sqlite3

from date_agent.agent.context import ContextBuilder
from date_agent.agent.intent import IntentRouter
from date_agent.agent.memory_writer import MemoryWriter
from date_agent.agent.output import AgentOutput
from date_agent.db.repositories import Repository
from date_agent.domain.models import EvidenceItem, Target
from date_agent.llm.client import LlmClient


ADVICE_INTENTS = {"chat_advice", "evidence_ingest", "feedback", "date_review"}
MAX_RECENT_EVENTS = 5


class AgentRuntime:
    def __init__(self, conn: sqlite3.Connection, llm: LlmClient):
        self.conn = conn
        self.repo = Repository(conn)
        self.llm = llm
        self.router = IntentRouter()
        self.context_builder = ContextBuilder()
        self.memory_writer = MemoryWriter(conn)

    def handle_text(self, telegram_user_id: int, text: str) -> str:
        self.repo.upsert_telegram_user(telegram_user_id, allowed=True)
        intent = self.router.route(text)

        if intent.name == "target_create":
            return self._handle_target_create(
                telegram_user_id=telegram_user_id,
                alias=intent.args["alias"],
            )
        if intent.name == "target_switch":
            return self._handle_target_switch(
                telegram_user_id=telegram_user_id,
                alias=intent.args["alias"],
            )
        if intent.name == "command_error":
            return "请提供对象代号，例如：/new 小A 或 /use 小A。"
        if intent.name in ADVICE_INTENTS:
            return self._handle_advice_intent(
                telegram_user_id=telegram_user_id,
                text=text,
                task=intent.name,
            )

        return "这个命令暂时还没接入。你可以先用 /new 小A 建档，或 /use 小A 切换对象。"

    def _handle_target_create(self, *, telegram_user_id: int, alias: str) -> str:
        try:
            target = self.repo.create_target(alias=alias, source="telegram")
            message = f"已创建并切换到对象：{target.alias}"
        except sqlite3.IntegrityError:
            target = self.repo.find_target_by_alias(alias)
            if target is None:
                raise
            message = f"对象已存在，已切换到对象：{target.alias}"

        self.repo.set_active_target(telegram_user_id, target.id)
        return message

    def _handle_target_switch(self, *, telegram_user_id: int, alias: str) -> str:
        target = self.repo.find_target_by_alias(alias)
        if target is None:
            return f"没找到对象：{alias}。你可以先用 /new {alias} 建档。"

        self.repo.set_active_target(telegram_user_id, target.id)
        return f"已切换到对象：{target.alias}"

    def _handle_advice_intent(
        self, *, telegram_user_id: int, text: str, task: str
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return "这条内容是关于哪个对象？你可以先用 /new 小A 建档，或 /use 小A 切换。"

        recent_evidence = self._recent_evidence(active_target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        prompt = self.context_builder.build(
            user_summary="用户画像暂未完成。",
            target_summary=self._target_summary(active_target),
            recent_events=[
                self._evidence_event_text(evidence) for evidence in recent_evidence
            ],
            current_input=text,
            task=task,
        )
        output = self.llm.complete(prompt)

        try:
            self.conn.execute("BEGIN")
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type="chat_text",
                raw_content=text,
                commit=False,
            )
            self.memory_writer.write_advice(
                target_id=active_target.id,
                trigger_evidence_id=evidence.id,
                output=output,
                evidence_ref_map=evidence_ref_map,
                commit=False,
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

        return self._format_response(output)

    def _recent_evidence(self, target_id: str) -> list[EvidenceItem]:
        return self.repo.list_evidence_for_target(target_id)[-MAX_RECENT_EVENTS:]

    def _evidence_ref_map(self, evidence_items: list[EvidenceItem]) -> dict[str, int]:
        return {
            f"timeline_event_{index}": evidence.id
            for index, evidence in enumerate(evidence_items, start=1)
        }

    def _evidence_event_text(self, evidence: EvidenceItem) -> str:
        text = evidence.raw_content or evidence.caption or evidence.attachment_path
        text = (text or f"{evidence.source_type} evidence {evidence.id}").strip()
        text = " ".join(text.split())
        if len(text) > 200:
            return f"{text[:197]}..."
        return text

    def _target_summary(self, target: Target) -> str:
        return (
            f"对象代号：{target.alias}\n"
            f"关系阶段：{target.relationship_stage.value}\n"
            f"当前策略：{target.current_strategy or '暂未设置'}"
        )

    def _format_response(self, output: AgentOutput) -> str:
        lines: list[str] = []
        lines.append("事实")
        self._append_list(lines, [fact.text for fact in output.facts])

        lines.append("")
        lines.append("推断")
        self._append_list(
            lines,
            [
                f"{inference.claim}（信心 {inference.confidence:.2f}）"
                for inference in output.inferences
            ],
        )

        lines.append("")
        lines.append("风险提醒")
        self._append_list(lines, output.risk_for_user)

        lines.append("")
        lines.append(f"当前目标：{output.current_goal}")
        lines.append(f"策略：{output.strategy}")

        lines.append("")
        lines.append("推荐发法")
        lines.append(output.drafts.natural)

        lines.append("")
        lines.append("备选")
        lines.append(f"- 稳妥：{output.drafts.safe}")
        lines.append(f"- 自然：{output.drafts.natural}")
        lines.append(f"- 推进：{output.drafts.progressive}")

        lines.append("")
        lines.append("发送后观察")
        self._append_list(lines, output.observe_after_send)

        return "\n".join(lines)

    def _append_list(self, lines: list[str], items: list[str]) -> None:
        if not items:
            lines.append("- 暂无")
            return
        lines.extend(f"- {item}" for item in items)
