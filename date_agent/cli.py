import argparse
import sys
from collections.abc import Sequence

from date_agent.app import build_application
from date_agent.config import load_config
from date_agent.db.export import delete_local_memory, export_memory_json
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


TELEGRAM_CHECKLIST = """Telegram 手动验收清单

启动 bot 后，按下面顺序在 Telegram 私聊里检查：

1. 入口和边界
发送：/start
应该看到：先补你自己、再建对象、不会替你发送消息给对方。

2. 用户画像
发送：/me 我 28 岁，在深圳做后端开发，平时慢热，想找长期关系，不想装有钱。
应该看到：画像已更新，并提醒真实优势、现实约束和边界可以继续补。

3. 对象档案
发送：/new 抖音咖啡女生
应该看到：已建立独立对象档案，后续资料进入这个对象，不污染其他对象。

4. 公开资料边界
发送：她主页写了咖啡和徒步，还没有私聊过，我想自然开场。
应该看到：公开资料只能用于低压开场和避雷，不会被当成她喜欢你。

5. 图片补充
发一张主页或聊天截图；如果 bot 说图片类型不明确，发送：
补图片：这是主页截图；图里写了咖啡；我想低压开场。
应该看到：补充会进入当前对象档案，不会泄露本地文件路径。

6. 回复建议
发送：她回我“哈哈那你平时周末都干嘛”，怎么回？
应该看到：给出只供你复制/改写的回复草稿和策略提醒，不会自动替你发给对方。

7. 对象档案
发送：/profile
应该看到：当前对象画像、关系背景、偏好/信号/风险、纠错提示；这页只读，不写新记忆。

8. 状态检查
发送：/status
应该看到：当前关系状态、证据缺口、投入建议、下一步，不写新记忆。

9. 时间线
发送：/timeline
应该看到：当前对象的证据、互动、建议和待反馈记录，不显示其他对象内容。

10. 隐私和本地记忆控制
发送：/privacy
应该看到：本地 SQLite/附件目录、记忆计数、不会替你发送消息、/undo、导出、备份和删除边界。
需要备份或清空时：先导出，停止 bot，再在本机运行 --export-memory；确认 JSON 备份可用后，只有确实要清空才运行 --delete-memory --confirm-delete-memory DELETE_ALL_LOCAL_DATE_AGENT_MEMORY。

11. 反馈闭环
发送：/feedback 我发了自然版，她隔了半小时回了...
应该看到：反馈被记录，用来校准后续建议和你的说话风格。

12. 撤销
发送：/undo
应该看到：最近一次记忆写入被撤销；只读命令不会制造可撤销写入。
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
    parser.add_argument(
        "--print-telegram-checklist",
        action="store_true",
        help="print a Chinese manual Telegram smoke-test checklist and exit",
    )
    parser.add_argument(
        "--export-memory",
        metavar="PATH",
        help="export local SQLite memory to a JSON file without starting Telegram",
    )
    parser.add_argument(
        "--delete-memory",
        action="store_true",
        help="delete local SQLite memory and attachments after exact confirmation",
    )
    parser.add_argument(
        "--confirm-delete-memory",
        metavar="PHRASE",
        help="required phrase for --delete-memory",
    )
    args = parser.parse_args(argv)
    if args.print_first_run:
        print(FIRST_RUN_SCRIPT)
        return
    if args.print_telegram_checklist:
        print(TELEGRAM_CHECKLIST)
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
    if args.export_memory:
        output_path = export_memory_json(
            data_dir=config.storage.data_dir,
            output_path=args.export_memory,
        )
        print(f"记忆导出完成：{output_path}")
        return
    if args.delete_memory:
        try:
            removed_paths = delete_local_memory(
                data_dir=config.storage.data_dir,
                confirmation=args.confirm_delete_memory,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(2) from None
        print("本地记忆已删除。")
        if removed_paths:
            print("删除路径：")
            for path in removed_paths:
                print(f"- {path}")
        else:
            print("没有找到可删除的本地记忆文件。")
        return
    app = build_application(config)
    app.run_polling()
