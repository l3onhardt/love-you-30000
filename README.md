# Date Agent

Local single-user Telegram dating agent with SQLite memory.

See `docs/superpowers/specs/2026-06-04-date-agent-design.md`.

## Manual Smoke Test

1. Create a Telegram bot with BotFather.
2. Copy `config.example.yaml` to `config.yaml`.
3. Set your Telegram user ID in `allowed_user_ids`.
4. Set `DATE_AGENT_API_KEY`.
5. Run `python -m date_agent --config config.yaml`.
6. Send `/start` to the bot.
7. Send `/new target-a`.
8. Send `她回我：哈哈，你还挺会说，怎么接？`.
9. Verify the bot replies with facts, judgment, goal, recommended draft, and observation points.

Note: the initial v0.1 scaffold may use fake output until the OpenAI-compatible client is configured.
