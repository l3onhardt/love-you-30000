import pytest
import json

from date_agent import cli
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository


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


def test_cli_print_first_run_does_not_load_config_or_start_polling(
    monkeypatch,
    capsys,
):
    def fail_if_load_config(_path):
        raise AssertionError("print-first-run must not load config")

    def fail_if_build_application(_config):
        raise AssertionError("print-first-run must not build the Telegram app")

    monkeypatch.setattr(cli, "load_config", fail_if_load_config)
    monkeypatch.setattr(cli, "build_application", fail_if_build_application)

    cli.main(["--print-first-run"])

    captured = capsys.readouterr()
    assert "首次 Telegram 试聊脚本" in captured.out
    assert "/start" in captured.out
    assert "/me 我 28 岁" in captured.out
    assert "/new 抖音咖啡女生" in captured.out
    assert "补图片：这是主页截图" in captured.out
    assert "config.yaml" not in captured.out
    assert captured.err == ""


def test_cli_print_telegram_checklist_does_not_load_config_or_start_polling(
    monkeypatch,
    capsys,
):
    def fail_if_load_config(_path):
        raise AssertionError("print-telegram-checklist must not load config")

    def fail_if_build_application(_config):
        raise AssertionError(
            "print-telegram-checklist must not build the Telegram app"
        )

    monkeypatch.setattr(cli, "load_config", fail_if_load_config)
    monkeypatch.setattr(cli, "build_application", fail_if_build_application)

    cli.main(["--print-telegram-checklist"])

    captured = capsys.readouterr()
    assert "Telegram 手动验收清单" in captured.out
    assert "/start" in captured.out
    assert "/me" in captured.out
    assert "/new" in captured.out
    assert "公开资料" in captured.out
    assert "怎么回" in captured.out
    assert "/profile" in captured.out
    assert "补图片：" in captured.out
    assert "/status" in captured.out
    assert "/timeline" in captured.out
    assert "/privacy" in captured.out
    assert "/feedback" in captured.out
    assert "/undo" in captured.out
    assert "--export-memory" in captured.out
    assert "--delete-memory" in captured.out
    assert "DELETE_ALL_LOCAL_DATE_AGENT_MEMORY" in captured.out
    assert "先导出" in captured.out
    assert "停止 bot" in captured.out
    assert "不会替你发送" in captured.out
    assert "config.yaml" not in captured.out
    assert captured.err == ""


def test_cli_export_memory_writes_json_without_starting_polling(
    tmp_path,
    monkeypatch,
    capsys,
):
    config_path = tmp_path / "config.yaml"
    data_dir = tmp_path / "data"
    export_path = tmp_path / "memory-export.json"
    config_path.write_text(
        f"""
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
  data_dir: {data_dir.as_posix()}
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret-api-key")
    conn = connect(data_dir / "state.db")
    migrate(conn)
    repo = Repository(conn)
    repo.save_user_profile_intro("I am a quiet engineer.")
    target = repo.create_target(alias="target-a", source="telegram")
    repo.add_evidence(
        target_id=target.id,
        source_type="chat_text",
        raw_content="她说最近喜欢咖啡。",
    )
    conn.close()

    def fail_if_build_application(_config):
        raise AssertionError("export-memory must not build the Telegram app")

    monkeypatch.setattr(cli, "build_application", fail_if_build_application)

    cli.main(
        [
            "--config",
            str(config_path),
            "--export-memory",
            str(export_path),
        ]
    )

    captured = capsys.readouterr()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert "记忆导出完成" in captured.out
    assert str(export_path) in captured.out
    assert "secret-api-key" not in captured.out
    assert captured.err == ""
    assert exported["schema"] == "date-agent-memory-export-v1"
    assert exported["source"]["data_dir"] == str(data_dir.resolve())
    assert exported["counts"]["user_profile"] == 1
    assert exported["counts"]["targets"] == 1
    assert exported["counts"]["evidence_items"] == 1
    assert exported["user_profile"]["summary"] == "I am a quiet engineer."
    assert exported["targets"][0]["alias"] == "target-a"
    assert exported["targets"][0]["evidence"][0]["raw_content"] == "她说最近喜欢咖啡。"


def test_cli_delete_memory_requires_exact_confirmation(
    tmp_path,
    monkeypatch,
    capsys,
):
    config_path = tmp_path / "config.yaml"
    data_dir = tmp_path / "data"
    config_path.write_text(
        f"""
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
  data_dir: {data_dir.as_posix()}
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret-api-key")
    conn = connect(data_dir / "state.db")
    migrate(conn)
    conn.close()
    (data_dir / "attachments").mkdir(parents=True)
    (data_dir / "attachments" / "note.txt").write_text("private", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "--config",
                str(config_path),
                "--delete-memory",
                "--confirm-delete-memory",
                "wrong",
            ]
        )

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert "确认短语不匹配" in captured.err
    assert "secret-api-key" not in captured.err
    assert (data_dir / "state.db").exists()
    assert (data_dir / "attachments" / "note.txt").exists()


def test_cli_delete_memory_removes_database_and_attachments_without_polling(
    tmp_path,
    monkeypatch,
    capsys,
):
    config_path = tmp_path / "config.yaml"
    data_dir = tmp_path / "data"
    config_path.write_text(
        f"""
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
  data_dir: {data_dir.as_posix()}
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret-api-key")
    conn = connect(data_dir / "state.db")
    migrate(conn)
    repo = Repository(conn)
    repo.save_user_profile_intro("I am a quiet engineer.")
    conn.close()
    (data_dir / "attachments").mkdir(parents=True)
    (data_dir / "attachments" / "note.txt").write_text("private", encoding="utf-8")

    def fail_if_build_application(_config):
        raise AssertionError("delete-memory must not build the Telegram app")

    monkeypatch.setattr(cli, "build_application", fail_if_build_application)

    cli.main(
        [
            "--config",
            str(config_path),
            "--delete-memory",
            "--confirm-delete-memory",
            "DELETE_ALL_LOCAL_DATE_AGENT_MEMORY",
        ]
    )

    captured = capsys.readouterr()
    assert "本地记忆已删除" in captured.out
    assert "secret-api-key" not in captured.out
    assert captured.err == ""
    assert not (data_dir / "state.db").exists()
    assert not (data_dir / "state.db-wal").exists()
    assert not (data_dir / "state.db-shm").exists()
    assert not (data_dir / "attachments").exists()


def test_cli_help_includes_memory_export(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])

    captured = capsys.readouterr()
    assert excinfo.value.code == 0
    assert "--export-memory" in captured.out
    assert "--delete-memory" in captured.out
    assert "--confirm-delete-memory" in captured.out
