# Date Agent V1 Release Summary

Updated: 2026-06-11

This document is the release close-out for Date Agent V1. It does not add new
scope. The detailed completion audit remains in `docs/status/v0.1-acceptance-audit.md`.

## What V1 Is

Date Agent V1 is a local, single-user, Telegram-only relationship copilot.

It is inspired by Hermes Agent's architecture shape:

- Telegram is the gateway.
- `AgentRuntime` is the dating-specific agent core.
- The prompt/context stack combines stable rules, the user profile, the active
  target profile, timeline evidence, feedback, and current request context.
- The LLM provider is configured through an OpenAI-compatible client.
- SQLite is the local memory/session store.
- Each romantic target is isolated so one target's context does not leak into
  another target.

Hermes reference: https://hermes-agent.nousresearch.com/docs/developer-guide/architecture

V1 intentionally does not clone Hermes's full platform, plugin, MCP, Cron,
multi-user, or multi-gateway runtime.

## What Is Included

- Telegram polling bot for private chat.
- Single-operator whitelist through `allowed_user_ids`.
- Local `config.yaml` with Telegram token, allowed user ID, model endpoint,
  model name, vision model name, API-key env var, and local data directory.
- Local SQLite memory for user profile, target profiles, evidence, interaction
  events, advice, feedback, summaries, and undo rows.
- User onboarding through `/start`, `/me`, and natural self-introduction.
- Isolated target creation and switching through `/new`, natural new-target
  messages, `/use`, and `/targets`.
- Target profile updates from manual background, public-profile notes, chat
  text, screenshots/images, date preparation, date review, conflict repair, and
  feedback.
- Dating advice for reply drafting, next move, date preparation, date review,
  and conflict repair.
- Read-only views through `/profile`, `/brief`, `/status`, `/timeline`,
  `/memory`, `/context`, `/privacy`, `/storage`, and `/help`.
- Feedback learning through `/feedback`.
- Natural-language correction and `/undo` for recent memory writes.
- Local memory export and strong-confirmation delete commands.
- Safety boundaries against fake persona, manipulative tactics, pressure,
  public-profile overreads, and resource-for-romance assumptions.
- Chinese first-run script and Telegram manual smoke-test checklist.

## How To Run

Use `docs/setup-zh.md` as the primary first-run guide. The minimal local flow is:

```powershell
python -m pip install -e .
Copy-Item config.example.yaml config.yaml
$env:DATE_AGENT_API_KEY="你的-api-key"
python -m date_agent --config config.yaml --check-config
python -m date_agent --config config.yaml
```

Before starting the bot, edit `config.yaml` and set:

- `telegram.bot_token`
- `telegram.allowed_user_ids`
- `llm.base_url` if you are not using the default OpenAI-compatible endpoint
- `llm.model` and `llm.vision_model` if your provider uses different model IDs

## How To Validate

Command-line validation:

```powershell
python -m date_agent --help
python -m date_agent --print-first-run
python -m date_agent --print-telegram-checklist
$env:DATE_AGENT_API_KEY='test-key-for-local-config-check'; python -m date_agent --config config.example.yaml --check-config
```

Automated test validation:

```powershell
python -m pytest -q
```

Manual Telegram validation:

```powershell
python -m date_agent --print-telegram-checklist
```

The checklist covers `/start`, `/me`, `/new`, public-profile context, image
supplement, a concrete `怎么回` request, `/profile`, `/status`, `/timeline`,
`/privacy`, `/feedback`, and `/undo`.

## Release Verification

Final local verification for this release wrap:

- `git diff --check`: exit 0; only expected Windows LF/CRLF warnings.
- `python -m date_agent --help`: exit 0; CLI flags are listed.
- `python -m date_agent --print-first-run`: exit 0; Chinese first-run script is
  printed.
- `python -m date_agent --print-telegram-checklist`: exit 0; Chinese Telegram
  manual checklist is printed.
- `$env:DATE_AGENT_API_KEY='test-key-for-local-config-check'; python -m date_agent --config config.example.yaml --check-config`:
  exit 0; prints `配置检查通过。`
- `python -m pytest -q`: `2630 passed in 66.55s`.

Expected warning:

- `pytest-asyncio` reports an unset `asyncio_default_fixture_loop_scope`
  deprecation warning.

Manual real-bot validation with an actual Telegram token and operator ID is the
first recommended post-release check, not a blocker for this local V1 release.

## Known Limitations

- Single Telegram operator only.
- Private bot chat only.
- No Web UI, mobile app, SaaS account system, or multi-user privacy boundary.
- No automatic message sending to romantic targets.
- No scraping from WeChat, Douyin, Telegram chats, or other social platforms.
- No vector database or semantic retrieval layer.
- Rolling memory is deterministic summary text, not a full retrieval engine.
- Images can be analyzed through the configured vision model, but video, voice,
  and documents are stored with user-provided notes rather than fully parsed.
- Model quality depends on the configured OpenAI-compatible provider and API key.
- It is a relationship coaching assistant, not a psychological diagnosis,
  therapy, fraud-detection, or guaranteed dating-success product.

## Next Stage Recommendations

Only start V1.1 after V1 is released and manually tested by a real Telegram user.

Recommended next work:

- Run the printed Telegram checklist against a real bot token and real operator
  ID, then record the manual result.
- Add a small operational runbook for common Telegram/provider failures observed
  during real use.
- Improve packaging only if a fresh machine cannot follow `docs/setup-zh.md`.
- Consider retrieval, richer media parsing, or a Web dashboard only after real
  usage proves the need.
- Keep every future milestone finite: define acceptance criteria first, then
  implement only the gaps needed to satisfy them.

Explicitly do not restart the open-ended "make it as smart as Hermes" loop.
