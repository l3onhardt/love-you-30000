from date_agent.agent.runtime import AgentRuntime
import date_agent.app as app_module
from date_agent.config import Config, LlmConfig, StorageConfig, TelegramConfig
from date_agent.telegram.gateway import TelegramGateway
from telegram.ext import CommandHandler, MessageHandler


def test_build_application_wires_runtime_and_handlers(tmp_path, monkeypatch):
    created_clients = []

    class FakeOpenAiCompatibleClient:
        def __init__(self, llm_config):
            self.config = llm_config
            created_clients.append(self)

    monkeypatch.setattr(app_module, "OpenAiCompatibleClient", FakeOpenAiCompatibleClient)
    config = Config(
        telegram=TelegramConfig(
            bot_token="123:ABC",
            allowed_user_ids=[123],
        ),
        llm=LlmConfig(model="test-model"),
        storage=StorageConfig(data_dir=str(tmp_path)),
    )

    app = app_module.build_application(config)

    assert len(created_clients) == 1
    assert created_clients[0].config is config.llm
    assert isinstance(app.bot_data["runtime"], AgentRuntime)
    assert isinstance(app.bot_data["gateway"], TelegramGateway)
    assert app.handlers
    handler_count = sum(len(handlers) for handlers in app.handlers.values())
    assert handler_count >= 2
    assert (tmp_path / "state.db").exists()


def test_build_application_registers_profile_command_handlers(tmp_path, monkeypatch):
    class FakeOpenAiCompatibleClient:
        def __init__(self, llm_config):
            self.config = llm_config

    monkeypatch.setattr(app_module, "OpenAiCompatibleClient", FakeOpenAiCompatibleClient)
    config = Config(
        telegram=TelegramConfig(
            bot_token="123:ABC",
            allowed_user_ids=[123],
        ),
        llm=LlmConfig(model="test-model"),
        storage=StorageConfig(data_dir=str(tmp_path)),
    )

    app = app_module.build_application(config)
    registered_commands = set()
    for handlers in app.handlers.values():
        for handler in handlers:
            if isinstance(handler, CommandHandler):
                registered_commands.update(handler.commands)

    assert {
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
    }.issubset(registered_commands)


def test_build_application_registers_attachment_message_handler(tmp_path, monkeypatch):
    class FakeOpenAiCompatibleClient:
        def __init__(self, llm_config):
            self.config = llm_config

    monkeypatch.setattr(app_module, "OpenAiCompatibleClient", FakeOpenAiCompatibleClient)
    config = Config(
        telegram=TelegramConfig(
            bot_token="123:ABC",
            allowed_user_ids=[123],
        ),
        llm=LlmConfig(model="test-model"),
        storage=StorageConfig(data_dir=str(tmp_path)),
    )

    app = app_module.build_application(config)
    message_handlers = [
        handler
        for handlers in app.handlers.values()
        for handler in handlers
        if isinstance(handler, MessageHandler)
    ]

    assert len(message_handlers) >= 2
    assert app.bot_data["data_dir"] == str(tmp_path)


async def test_close_runtime_connection_closes_sqlite_connection(tmp_path, monkeypatch):
    class FakeOpenAiCompatibleClient:
        def __init__(self, llm_config):
            self.config = llm_config

    monkeypatch.setattr(app_module, "OpenAiCompatibleClient", FakeOpenAiCompatibleClient)
    config = Config(
        telegram=TelegramConfig(
            bot_token="123:ABC",
            allowed_user_ids=[123],
        ),
        llm=LlmConfig(model="test-model"),
        storage=StorageConfig(data_dir=str(tmp_path)),
    )
    app = app_module.build_application(config)
    runtime = app.bot_data["runtime"]
    close_runtime_connection = getattr(app_module, "close_runtime_connection", None)
    assert close_runtime_connection is not None

    await close_runtime_connection(app)

    try:
        runtime.conn.execute("SELECT 1")
    except Exception as exc:
        assert "closed" in str(exc)
    else:
        raise AssertionError("runtime connection should be closed")
