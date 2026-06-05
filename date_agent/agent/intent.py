from dataclasses import dataclass, field


@dataclass(frozen=True)
class Intent:
    name: str
    args: dict[str, str] = field(default_factory=dict)


class IntentRouter:
    def route(self, text: str | None) -> Intent:
        text = (text or "").strip()
        if _matches_command(text, "/new"):
            alias = text.removeprefix("/new").strip()
            if not alias:
                return Intent(
                    "command_error", {"command": "/new", "reason": "missing_alias"}
                )
            return Intent("target_create", {"alias": alias})
        if _matches_command(text, "/use"):
            alias = text.removeprefix("/use").strip()
            if not alias:
                return Intent(
                    "command_error", {"command": "/use", "reason": "missing_alias"}
                )
            return Intent("target_switch", {"alias": alias})
        if _matches_command(text, "/targets"):
            return Intent("target_list")
        if _matches_command(text, "/me"):
            intro = text.removeprefix("/me").strip()
            if intro:
                return Intent("user_profile_update", {"intro": intro})
            return Intent("user_profile_query")
        if _matches_command(text, "/profile"):
            return Intent("target_profile_query")
        if _matches_command(text, "/timeline"):
            return Intent("target_timeline")
        if _matches_command(text, "/help"):
            return Intent("help")
        if "怎么接" in text or "怎么回" in text:
            return Intent("chat_advice")
        if _matches_command(text, "/feedback") or "我发了" in text:
            return Intent("feedback")
        if _matches_command(text, "/undo"):
            return Intent("undo")
        if _matches_command(text, "/start"):
            return Intent("onboarding")
        if "准备" in text or "约会" in text:
            return Intent("date_prepare")
        if "复盘" in text or "见面" in text:
            return Intent("date_review")
        return Intent("evidence_ingest")


def _matches_command(text: str, command: str) -> bool:
    if text == command:
        return True
    return text.startswith(command) and text[len(command)].isspace()
