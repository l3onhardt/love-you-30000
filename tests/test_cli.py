import pytest

from date_agent import cli


def _write_config(path, *, api_key_env="DATE_AGENT_API_KEY"):
    path.write_text(
        f"""
telegram:
  bot_token: test-token
  allowed_user_ids: [123]
  mode: polling
llm:
  provider: openai-compatible
  base_url: https://api.example.com/v1
  api_key_env: {api_key_env}
  model: test-model
  vision_model: vision-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )


def test_cli_check_config_does_not_start_polling(
    tmp_path,
    monkeypatch,
    capsys,
):
    config_path = tmp_path / "config.yaml"
    _write_config(config_path)
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret-api-key")

    def fail_if_build_application(_config):
        raise AssertionError("check-config must not build the Telegram app")

    monkeypatch.setattr(cli, "build_application", fail_if_build_application)

    cli.main(["--config", str(config_path), "--check-config"])

    captured = capsys.readouterr()
    assert "配置检查通过" in captured.out
    assert "Telegram: polling, allowed_user_id=123" in captured.out
    assert "LLM: openai-compatible, model=test-model" in captured.out
    assert "Vision model: vision-model" in captured.out
    assert "Data dir:" in captured.out
    assert "secret-api-key" not in captured.out
    assert captured.err == ""


def test_cli_check_config_reports_missing_api_key_without_traceback(
    tmp_path,
    monkeypatch,
    capsys,
):
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, api_key_env="MISSING_DATE_AGENT_API_KEY")
    monkeypatch.delenv("MISSING_DATE_AGENT_API_KEY", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--config", str(config_path), "--check-config"])

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert captured.out == ""
    assert "配置检查失败" in captured.err
    assert "MISSING_DATE_AGENT_API_KEY" in captured.err
    assert "Traceback" not in captured.err
