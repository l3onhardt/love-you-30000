from .prompts import OUTPUT_CONTRACT, STABLE_DATING_RULES


class ContextBuilder:
    def build(
        self,
        *,
        user_summary: str,
        target_summary: str | None,
        recent_events: list[str],
        current_input: str,
        task: str,
    ) -> str:
        events = "\n".join(f"- {event}" for event in recent_events) or "- None"
        target = target_summary or "No active target resolved."
        return f"""
Stable Layer:
{STABLE_DATING_RULES}

User Layer:
{user_summary}

Target Layer:
{target}

Timeline Layer:
{events}

Current Evidence Layer:
{current_input}

Task Layer:
{task}

Output Contract:
{OUTPUT_CONTRACT}
""".strip()
