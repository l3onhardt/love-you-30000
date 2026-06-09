from telegram.ext import Application, CommandHandler, MessageHandler, filters

from date_agent.agent.runtime import AgentRuntime
from date_agent.config import Config
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.llm.client import OpenAiCompatibleClient
from date_agent.paths import database_path
from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.handlers import handle_attachment, handle_text


async def close_runtime_connection(app: Application) -> None:
    runtime = app.bot_data.get("runtime")
    if runtime is not None:
        runtime.conn.close()


def build_application(config: Config) -> Application:
    conn = connect(database_path(config.storage.data_dir))
    migrate(conn)
    runtime = AgentRuntime(conn=conn, llm=OpenAiCompatibleClient(config.llm))
    gateway = TelegramGateway(config.telegram.allowed_user_ids)
    app = (
        Application.builder()
        .token(config.telegram.bot_token)
        .post_shutdown(close_runtime_connection)
        .build()
    )
    app.bot_data["runtime"] = runtime
    app.bot_data["gateway"] = gateway
    app.bot_data["data_dir"] = config.storage.data_dir
    app.add_handler(
        CommandHandler(
            [
                "start",
                "new",
                "use",
                "targets",
                "me",
                "profile",
                "status",
                "brief",
                "context",
                "memory",
                "privacy",
                "timeline",
                "feedback",
                "cancel",
                "undo",
                "help",
            ],
            handle_text,
        )
    )
    app.add_handler(
        MessageHandler(
            filters.PHOTO | filters.VIDEO | filters.Document.ALL,
            handle_attachment,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    return app
