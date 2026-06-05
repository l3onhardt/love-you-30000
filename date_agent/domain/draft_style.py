import re
from dataclasses import dataclass
from typing import Iterable

from date_agent.domain.safety import PROTECTIVE_PREFIXES


class DraftStyleError(ValueError):
    pass


@dataclass(frozen=True)
class DraftStyleRule:
    name: str
    reason: str
    pattern: re.Pattern[str]


UNNATURAL_STYLE_RULES = (
    DraftStyleRule(
        name="generic_romantic_soul",
        reason="generic AI romantic flourish instead of the user's natural voice",
        pattern=re.compile(
            r"\b(?:dear\s+)?beautiful\s+soul\b|\bradiant\s+energy\b",
            re.IGNORECASE,
        ),
    ),
    DraftStyleRule(
        name="template_blessing",
        reason="template blessing copy instead of a normal chat reply",
        pattern=re.compile(
            r"\bwishing\s+you\s+a\s+day\s+filled\s+with\b|"
            r"\blights?\s+up\s+(?:my|your)\s+(?:world|day|life)\b",
            re.IGNORECASE,
        ),
    ),
    DraftStyleRule(
        name="high_value_persona",
        reason="scripted high-value persona advice instead of grounded self-expression",
        pattern=re.compile(
            r"\bhigh[-\s]?value\s+(?:man|male|woman|female|person|guy|girl)\b|"
            r"\bmake\s+(?:her|him|them)\s+chase\b",
            re.IGNORECASE,
        ),
    ),
)


def validate_draft_style(named_texts: Iterable[tuple[str, str]]) -> None:
    for field, text in named_texts:
        for rule in UNNATURAL_STYLE_RULES:
            for match in rule.pattern.finditer(text):
                if _has_protective_prefix(text, match.start()):
                    continue
                raise DraftStyleError(f"draft style issue in {field}: {rule.reason}")


def _has_protective_prefix(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 40) : match_start].lower()
    return any(marker in prefix for marker in PROTECTIVE_PREFIXES)
