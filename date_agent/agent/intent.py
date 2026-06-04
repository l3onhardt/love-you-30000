from dataclasses import dataclass, field


@dataclass(frozen=True)
class Intent:
    name: str
    args: dict[str, str] = field(default_factory=dict)


class IntentRouter:
    def route(self, text: str | None) -> Intent:
        text = (text or "").strip()
        if _matches_command(text, "/new"):
            return Intent("target_create", {"alias": text.removeprefix("/new").strip()})
        if _matches_command(text, "/use"):
            return Intent("target_switch", {"alias": text.removeprefix("/use").strip()})
        if _matches_command(text, "/targets"):
            return Intent("target_list")
        if _matches_command(text, "/me"):
            return Intent("user_profile_query")
        if _matches_command(text, "/profile"):
            return Intent("target_profile_query")
        if _matches_command(text, "/feedback") or "我发了" in text or "她回" in text:
            return Intent("feedback")
        if _matches_command(text, "/undo"):
            return Intent("undo")
        if _matches_command(text, "/start"):
            return Intent("onboarding")
        if "复盘" in text or "见面" in text:
            return Intent("date_review")
        if "怎么接" in text or "怎么回" in text:
            return Intent("chat_advice")
        return Intent("evidence_ingest")


def _matches_command(text: str, command: str) -> bool:
    if text == command:
        return True
    return text.startswith(command) and text[len(command)].isspace()
