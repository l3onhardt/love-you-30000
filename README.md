# Date Agent

Local single-user Telegram dating agent with SQLite memory.

Date Agent is a private relationship copilot, not an auto-sender or pickup-line bot.
It keeps each romantic target in a separate profile, stores evidence locally, and asks
the configured model for grounded advice in a strict JSON output format.

See `docs/superpowers/specs/2026-06-04-date-agent-design.md` for the design notes.

## What Works in v0.1

- Telegram polling app for private chats.
- Single-user whitelist through configured Telegram user IDs.
- Local SQLite database and local evidence storage schema.
- `/new <alias>` to create and activate a target.
- `/use <alias>` to switch active targets.
- Target-scoped text evidence, recent target context, advice records, and insights.
- OpenAI-compatible chat client configured through `config.yaml`.
- Strict model output validation before memory writes.
- Evidence-backed inferences with confidence scores.
- Safe, natural, and progressive draft variants.
- Automated tests for authorization, persistence rollback, and target isolation.

## Setup

1. Create a Telegram bot with BotFather.
2. Copy `config.example.yaml` to `config.yaml`.
3. Set your Telegram user ID in `allowed_user_ids`.
4. Set `DATE_AGENT_API_KEY` in your environment.
5. Run:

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
   Advice for target A should not include target B's history.

## Configuration

`config.example.yaml` uses placeholders only. Keep provider credentials in the
environment variable named by `llm.api_key_env`; the default is `DATE_AGENT_API_KEY`.

The app currently uses the real OpenAI-compatible client:

- `llm.base_url` points at the provider endpoint.
- `llm.model` is used for chat completions.
- `llm.vision_model` is reserved for later screenshot support.

## v0.1 Limitations

- Single Telegram user only.
- Private chat only.
- No automatic message sending to romantic targets.
- Screenshot understanding depends on the configured model.
- No vector database in v0.1.
- Telegram photo and document download handling is not wired into the polling
  handler yet; the database and attachment-path foundations exist.
- Conversational onboarding and user profile extraction are design/schema
  foundations in this version, not a finished guided flow.
- Model facts are displayed in the reply, but structured fact persistence through
  `extracted_facts_json` is not wired yet; raw evidence and target insights are
  persisted separately.
- `/targets`, `/me`, `/profile`, `/feedback`, `/undo`, and `/help` are routed,
  but several are not fully implemented in the runtime response layer yet.
- Feedback-like messages are stored as target-scoped evidence/advice context,
  but they do not yet update the outcome fields on prior advice records, and
  there is no dedicated style-learning algorithm yet.
- Unsafe-strategy handling is expressed in the prompt rules and output boundary;
  additional deterministic policy checks should be added before wider use.
