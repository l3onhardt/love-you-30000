# 中文启动指南

这份指南面向第一次本地运行 Date Agent 的用户。你只需要准备 Telegram bot、
一个模型 API key，以及一个本地 `config.yaml`。

Date Agent v0.1 只支持一个操作者。它不会加入你和女生的聊天，也不会自动替你发
消息给对方；你在 Telegram 私聊 bot，把截图、聊天内容、约会复盘或问题发给它，
它在本地 SQLite 里保存记忆并给你建议草稿。

## 你需要准备什么

- Telegram 账号
- 一个 Telegram bot token
- 你的 Telegram user ID
- 一个 OpenAI-compatible 模型 API key
- Windows PowerShell 或其他命令行

## 1. 创建 Telegram Bot

1. 在 Telegram 里搜索 `@BotFather`。
2. 发送 `/newbot`。
3. 按提示给 bot 起一个显示名称和用户名。
4. BotFather 会返回一串 bot token，形如：

```text
BOTFATHER_TOKEN_EXAMPLE_DO_NOT_USE
```

把它临时放在旁边，下一步会填进 `config.yaml`。

## 2. 找到你的 Telegram User ID

你需要把自己的 Telegram user ID 写进白名单。v0.1 只允许这个 ID 使用 bot。

最简单的方式：

1. 在 Telegram 搜索 `@userinfobot` 或其他 user ID 查询 bot。
2. 给它发送任意消息。
3. 复制返回的数字 ID，例如：

```text
123456789
```

注意：这不是你的手机号，也不是 `@username`，而是一串数字。

## 3. 创建本地配置文件

在项目目录里，把示例配置复制成真正的本地配置：

```powershell
Copy-Item config.example.yaml config.yaml
```

打开 `config.yaml`，至少改这两处：

```yaml
telegram:
  bot_token: "这里填 BotFather 给你的 bot token"
  allowed_user_ids:
    - 这里填你的 Telegram 数字 user ID
```

例如：

```yaml
telegram:
  bot_token: "BOTFATHER_TOKEN_EXAMPLE_DO_NOT_USE"
  allowed_user_ids:
    - 123456789
  mode: "polling"
```

`config.yaml` 是你的本地私有文件，不要提交到 git，也不要发给别人。

## 4. 设置模型 API Key

默认配置会从环境变量 `DATE_AGENT_API_KEY` 读取模型 API key。

PowerShell 示例：

```powershell
$env:DATE_AGENT_API_KEY="你的-api-key"
```

这个设置只对当前 PowerShell 窗口有效。你关掉窗口后，下次运行前需要再设置一次。

如果你使用的不是 OpenAI 官方接口，而是其他 OpenAI-compatible 服务，修改
`config.yaml` 里的：

```yaml
llm:
  base_url: "https://api.openai.com/v1"
  model: "gpt-4.1-mini"
  vision_model: "gpt-4.1-mini"
```

保持 `api_key_env: "DATE_AGENT_API_KEY"` 不变即可。

## 5. 安装并启动

第一次运行前，在项目目录执行：

```powershell
python -m pip install -e .
```

建议先做一次配置自检：

```powershell
python -m date_agent --config config.yaml --check-config
```

如果看到 `配置检查通过。`，说明 bot token、白名单 user ID、模型配置、API key
环境变量和数据目录这些基础项能被正确读取。自检不会连接 Telegram，也不会调用模型。

如果你想先看第一次应该给 bot 发什么，可以打印一份可复制的试聊脚本：

```powershell
python -m date_agent --print-first-run
```

如果你已经启动 bot，想按步骤确认入口、画像、对象档案、图片补充、回复建议、
`/profile`、`/status`、`/timeline`、隐私、反馈和撤销都正常，可以打印一份手动验收清单：

```powershell
python -m date_agent --print-telegram-checklist
```

如果你想备份或审计本地长期记忆，推荐顺序是：先在 Telegram 里发送
`/privacy` 看本地记忆范围和计数；关闭 Telegram 轮询窗口；导出 JSON；打开
JSON 确认备份可用；只有真的要清空时再删除。

导出命令：

```powershell
python -m date_agent --config config.yaml --export-memory memory-export.json
```

如果你确认要清空本机记忆，先完成上面的导出和检查，然后使用强确认短语：

```powershell
python -m date_agent --config config.yaml --delete-memory --confirm-delete-memory DELETE_ALL_LOCAL_DATE_AGENT_MEMORY
```

然后启动 agent：

```powershell
python -m date_agent --config config.yaml
```

看到程序没有立刻退出，就说明 bot 正在轮询 Telegram。保持这个窗口打开。

## 6. 第一次和 Bot 说什么

打开你刚创建的 Telegram bot 私聊，按这个顺序试：

```text
/start
```

然后发一段自然自我介绍。不要写简历，像跟一个真正的顾问说明自己即可：

```text
/me 我 28 岁，在深圳做后端开发，平时聊天偏慢热，不太会主动推进。
我比较稳定、认真，但容易想太多。希望找长期关系，不想装有钱或装很会玩。
```

如果你在自我介绍里说“我很笨”“没魅力”“不会聊天”这类很重的自我评价，
bot 会把它当成当前感受和训练点，不会写成永久身份、人格缺陷或不可改变的弱点。

接着创建一个对象档案：

```text
/new 抖音咖啡女生
```

然后补这个对象的背景：

```text
我在抖音刷到她，她主页有咖啡和徒步，还没有私聊过。我想找一个自然开场。
```

之后你可以继续发：

- 她的回复原文
- 聊天截图
- 主页截图或评论区截图
- 约会准备
- 约会复盘
- 冲突修复问题
- `/feedback 我发了自然版，她隔了半小时回了...`

## 7. 图片看不清或类型不明确怎么办

如果你发了一张图，模型能看到一些内容，但不确定它是聊天截图、主页资料、评论区
还是别的材料，bot 会先保存图片，但不会立刻给建议。它会让你补一句：

```text
补图片：这是主页截图；图里写了咖啡；我想低压开场。
```

如果是聊天截图，最好这样补：

```text
补图片：这是聊天截图；我上一句说...；她回复我“...”；大概隔了 20 分钟。
```

这样 agent 才能把公开资料和真实互动分开：主页/评论区只适合找话题和避雷，聊天
截图才是她对你本人的直接回应证据。

## 8. 常用命令

- `/me`：查看或补充你的用户画像
- `/new <代号>`：创建对象档案
- `/use <代号>`：切换当前对象
- `/targets`：查看所有对象
- `/brief`：看当前对象简版状态
- `/status`：看当前对象完整状态
- `/profile`：看当前对象画像
- `/timeline`：看当前对象时间线
- `/context`：看当前有哪些待补资料和上下文边界
- `/memory`：看当前对象长期记忆摘要
- `/privacy`：看本地 SQLite/附件存储、记忆计数、撤销、备份、导出和强确认删除顺序
- `/feedback <发生了什么>`：记录建议发出后的结果
- `/undo`：撤销最近一次记忆写入
- `/help`：查看 bot 内帮助

## 9. 常见问题

### Bot 没回复

检查运行 agent 的 PowerShell 窗口有没有报错。也确认：

- `python -m date_agent --config config.yaml` 仍在运行
- `config.yaml` 里的 bot token 正确
- `allowed_user_ids` 是你的数字 user ID
- 你是在私聊 bot，不是在群里

### 提示缺少 API key

在同一个 PowerShell 窗口重新设置：

```powershell
$env:DATE_AGENT_API_KEY="你的-api-key"
python -m date_agent --config config.yaml
```

### Bot 说当前没有对象

先创建并切换对象：

```text
/new 小A
```

或者：

```text
/use 小A
```

### 我不想保存刚才那次记忆

发送：

```text
/undo
```

它会撤销最近一次可撤销的记忆写入。图片补充、长文本摘要、约会复盘、约会准备、
冲突修复、用户画像、对象画像和普通建议记录都走这条机制。

## 10. 安全边界

这个 agent 的目标是帮你更真实、清醒、低压力地推进关系，不是教操控。

它应该拒绝或改写这些方向：

- 假装有钱、假装身份、假装经历
- 欲擒故纵、吃醋、拿捏、打压、施压
- 明确拒绝后继续追
- 把公开主页当作她喜欢你的证据
- 把资源、礼物或帮忙当成换关系推进的手段
- 自动替你发消息给对方

如果它给的草稿不像你，或者你发了之后效果不好，用 `/feedback` 告诉它。这个反馈会
进入当前对象档案和你的语气校准里，后续建议会更贴近你。
