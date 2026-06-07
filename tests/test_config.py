import pytest

from date_agent.config import load_config
from date_agent.paths import resolve_data_dir


def test_package_imports():
    import date_agent

    assert date_agent.__version__ == "0.1.0"


def test_load_config_uses_env_api_key(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
telegram:
  bot_token: test-token
  allowed_user_ids: [123]
  mode: polling
llm:
  provider: openai-compatible
  base_url: https://api.example.com/v1
  api_key_env: DATE_AGENT_API_KEY
  model: test-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret")

    config = load_config(config_path)

    assert config.telegram.bot_token == "test-token"
    assert config.telegram.allowed_user_ids == [123]
    assert config.llm.api_key == "secret"


def test_load_config_requires_api_key_env(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
telegram:
  bot_token: test-token
  allowed_user_ids: [123]
llm:
  provider: openai-compatible
  api_key_env: DATE_AGENT_API_KEY
  model: test-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("DATE_AGENT_API_KEY", raising=False)

    with pytest.raises(ValueError, match="DATE_AGENT_API_KEY"):
        load_config(config_path)


def test_load_config_requires_non_empty_telegram_bot_token(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
telegram:
  bot_token: "   "
  allowed_user_ids: [123]
llm:
  provider: openai-compatible
  api_key_env: DATE_AGENT_API_KEY
  model: test-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret")

    with pytest.raises(ValueError, match="bot_token"):
        load_config(config_path)


@pytest.mark.parametrize("allowed_user_ids", ["[]", "[123, 456]"])
def test_load_config_requires_exactly_one_allowed_user_id(
    tmp_path, monkeypatch, allowed_user_ids
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
telegram:
  bot_token: test-token
  allowed_user_ids: {allowed_user_ids}
llm:
  provider: openai-compatible
  api_key_env: DATE_AGENT_API_KEY
  model: test-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret")

    with pytest.raises(ValueError, match="exactly one"):
        load_config(config_path)


def test_resolve_data_dir_expands_home(monkeypatch):
    monkeypatch.setenv("USERPROFILE", "C:/Users/example")

    resolved = resolve_data_dir("~/.date-agent")
    normalized = str(resolved).replace("\\", "/")

    assert normalized == "C:/Users/example/.date-agent" or normalized.startswith(
        "C:/Users/example/.date-agent/"
    )
