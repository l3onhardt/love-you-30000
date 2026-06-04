# Date Agent

Local single-user Telegram dating agent with SQLite memory.

Date Agent is a private relationship copilot, not an auto-sender or pickup-line bot.
It keeps each romantic target in a separate profile, stores evidence locally, and asks
the configured model for grounded advice in a strict JSON output format.

See `docs/superpowers/specs/2026-06-04-date-agent-design.md` for the design notes.

## What Works in v0.1

- Telegram polling app for private chats.
- Single-operator whitelist through `allowed_user_ids`; configure one Telegram
  user ID for v0.1.
- Local SQLite database and local evidence storage schema.
- `/new <alias>` to create and activate a target.
- `/use <alias>` to switch active targets.
- `/targets`, `/profile`, `/timeline`, `/undo`, and `/help` for basic target
  archive management.
- Target-scoped text evidence, recent target context, advice records, and insights.
- OpenAI-compatible chat client configured through `config.yaml`.
- Strict model output validation before memory writes.
- Evidence-backed inferences with confidence scores.
- Safe, natural, and progressive draft variants.
- Automated tests for authorization, persistence rollback, and target isolation.

## Setup

1. Install the package and dependencies:

```powershell
python -m pip install -e .
```

2. Create a Telegram bot with BotFather.
3. Copy `config.example.yaml` to `config.yaml`.
4. Set `telegram.bot_token` in `config.yaml` to the token from BotFather.
5. Set your Telegram user ID in `allowed_user_ids`; use one operator ID for v0.1.
6. Set `DATE_AGENT_API_KEY` in your environment.
7. Run:

```powershell
python -m date_agent --config config.yaml
```

## Manual Smoke Test

1. Send `/start` to the bot.
2. Send `/new target-a`.
3. Send a short dating-context message, for example:

```text
She replied: "haha, you are kind of funny." How should I answer?
```

4. Verify the bot replies with facts, inferences, risk reminders, a current goal,
   a strategy, a recommended draft, alternatives, and observation points.
5. Send `/new target-b`, add different context, then switch with `/use target-a`.
6. Send another advice request for target A. The prompt and advice for target A
   should not include target B's history.
7. Send `/targets`, `/profile`, and `/timeline` to inspect stored target context.
8. Send `/undo` to revert the latest advice memory write if you want to remove it.

## Configuration

`config.example.yaml` uses placeholders only. Keep LLM provider credentials in
the environment variable named by `llm.api_key_env`; the default is
`DATE_AGENT_API_KEY`. The Telegram bot token is stored in your local
`config.yaml`, which should not be committed.

The app currently uses the real OpenAI-compatible client:

- `llm.base_url` points at the provider endpoint.
- `llm.model` is used for chat completions.
- `llm.vision_model` is reserved for later screenshot support.

## v0.1 Limitations

- Single Telegram operator only. `allowed_user_ids` is a list-shaped config
  field, but v0.1 is not a multi-user privacy boundary.
- Private chat only.
- No automatic message sending to romantic targets.
- Screenshots, photos, and documents are not accepted or stored through Telegram
  polling yet. Once that path is wired, interpretation will depend on the
  configured model.
- No vector database in v0.1.
- Telegram attachment-path and database foundations exist, but download handling
  is not wired into the polling handler yet.
- Conversational onboarding and user profile extraction are design/schema
  foundations in this version, not a finished guided flow.
- Model facts are displayed in the reply, but structured fact persistence through
  `extracted_facts_json` is not wired yet; raw evidence and target insights are
  persisted separately.
- User voice samples are not collected or used yet, so the default `natural`
  draft is model-generated from the current prompt and target context rather
  than a learned imitation of the user's voice.
- `/new`, `/use`, `/targets`, `/profile`, `/timeline`, `/undo`, `/help`, and
  `/start` have dedicated runtime behavior. Text advice/evidence works after an
  active target is selected.
- `/feedback` is routed as target-scoped advice/evidence context, but it does
  not update prior advice outcome fields or run a dedicated style-learning
  algorithm yet.
- `/me` is routed but does not yet have dedicated user-profile runtime behavior.
- Unsafe-strategy handling is expressed in the prompt rules and output boundary;
  additional deterministic policy checks should be added before wider use.
