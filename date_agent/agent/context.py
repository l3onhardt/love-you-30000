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
        events = (
            "\n".join(
                f"- timeline_event_{index}: {event}"
                for index, event in enumerate(recent_events, start=1)
            )
            or "- None"
        )
        target = (
            target_summary.strip()
            if target_summary and target_summary.strip()
            else "No active target resolved."
        )
        return f"""
Stable Layer:
{STABLE_DATING_RULES}

User Layer:
<user_profile>
{user_summary}
</user_profile>

Target Layer:
<target_profile>
{target}
</target_profile>

Timeline Layer:
<timeline>
{events}
</timeline>

Current Evidence Layer:
<current_evidence ref="current_input">
{current_input}
</current_evidence>

Task Layer:
{task}

Output Contract:
{OUTPUT_CONTRACT}
""".strip()
