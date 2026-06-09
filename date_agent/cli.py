import argparse
import sys
from collections.abc import Sequence

from date_agent.app import build_application
from date_agent.config import load_config
from date_agent.paths import resolve_data_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate config and environment without starting Telegram polling",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except Exception as exc:
        print(f"配置检查失败：{exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.check_config:
        data_dir = resolve_data_dir(config.storage.data_dir)
        print("配置检查通过。")
        print(
            "Telegram: "
            f"{config.telegram.mode}, "
            f"allowed_user_id={config.telegram.allowed_user_ids[0]}"
        )
        print(f"LLM: {config.llm.provider}, model={config.llm.model}")
        print(f"Vision model: {config.llm.vision_model or config.llm.model}")
        print(f"Data dir: {data_dir}")
        return
    app = build_application(config)
    app.run_polling()
