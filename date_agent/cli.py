import argparse
import sys
from collections.abc import Sequence

from date_agent.app import build_application
from date_agent.config import load_config
from date_agent.paths import resolve_data_dir


FIRST_RUN_SCRIPT = """首次 Telegram 试聊脚本

把下面这些内容按顺序发给你的 Date Agent bot：

1.
/start

2.
/me 我 28 岁，在深圳做后端开发，平时聊天偏慢热，不太会主动推进。我比较稳定、认真，但容易想太多。希望找长期关系，不想装有钱或装很会玩。

3.
/new 抖音咖啡女生

4.
我在抖音刷到她，她主页有咖啡和徒步，还没有私聊过。我想找一个自然开场。

5. 如果你发主页截图后 bot 说图片类型不明确，可以补：
补图片：这是主页截图；图里写了咖啡；我想低压开场。

6. 如果你发聊天截图后 bot 说图片类型不明确，可以补：
补图片：这是聊天截图；我上一句说...；她回复我“...”；大概隔了 20 分钟。

7. 发出建议后，用反馈闭环：
/feedback 我发了自然版，她隔了半小时回了...
"""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate config and environment without starting Telegram polling",
    )
    parser.add_argument(
        "--print-first-run",
        action="store_true",
        help="print a Chinese first-run Telegram conversation script and exit",
    )
    args = parser.parse_args(argv)
    if args.print_first_run:
        print(FIRST_RUN_SCRIPT)
        return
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
