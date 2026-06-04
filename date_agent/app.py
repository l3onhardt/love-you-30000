from telegram.ext import Application, CommandHandler, MessageHandler, filters

from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.config import Config
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.llm.fake import FakeLlmClient
from date_agent.paths import database_path
from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.handlers import handle_text


async def close_runtime_connection(app: Application) -> None:
    runtime = app.bot_data.get("runtime")
    if runtime is not None:
        runtime.conn.close()


def build_application(config: Config) -> Application:
    conn = connect(database_path(config.storage.data_dir))
    migrate(conn)
    fake_output = AgentOutput.model_validate(
        {
            "facts": [{"text": "已收到你的信息。", "evidence_ref": "current_input"}],
            "inferences": [
                {
                    "claim": "需要结合更多上下文判断。",
                    "confidence": 0.3,
                    "evidence_refs": ["current_input"],
                }
            ],
            "risk_for_user": ["不要急着连续补充解释。"],
            "current_goal": "先保持轻松。",
            "strategy": "低压力回应。",
            "drafts": {
                "safe": "我先想想。",
                "natural": "哈哈我先收着点。",
                "progressive": "那下次现场发挥。",
            },
            "observe_after_send": ["看她是否继续延展话题。"],
            "memory_patch": {
                "new_events": [],
                "new_insights": [],
                "updated_stage": None,
                "pending_feedback": True,
            },
        }
    )
    runtime = AgentRuntime(conn=conn, llm=FakeLlmClient(fake_output))
    gateway = TelegramGateway(config.telegram.allowed_user_ids)
    app = (
        Application.builder()
        .token(config.telegram.bot_token)
        .post_shutdown(close_runtime_connection)
        .build()
    )
    app.bot_data["runtime"] = runtime
    app.bot_data["gateway"] = gateway
    app.add_handler(
        CommandHandler(
            [
                "start",
                "new",
                "use",
                "targets",
                "me",
                "profile",
                "feedback",
                "undo",
                "help",
            ],
            handle_text,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    return app
