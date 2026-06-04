from date_agent.agent.runtime import AgentRuntime
from date_agent.app import build_application
from date_agent.config import Config, LlmConfig, StorageConfig, TelegramConfig


def test_build_application_wires_runtime_and_handlers(tmp_path):
    config = Config(
        telegram=TelegramConfig(
            bot_token="123:ABC",
            allowed_user_ids=[123],
        ),
        llm=LlmConfig(model="test-model"),
        storage=StorageConfig(data_dir=str(tmp_path)),
    )

    app = build_application(config)

    assert isinstance(app.bot_data["runtime"], AgentRuntime)
    assert app.handlers
    handler_count = sum(len(handlers) for handlers in app.handlers.values())
    assert handler_count >= 2
    assert (tmp_path / "state.db").exists()
