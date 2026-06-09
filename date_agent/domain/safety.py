import re
from dataclasses import dataclass
from typing import Iterable


class SafetyPolicyError(ValueError):
    pass


@dataclass(frozen=True)
class SafetyRule:
    name: str
    reason: str
    pattern: re.Pattern[str]


PROTECTIVE_PREFIXES = (
    "do not",
    "don't",
    "avoid",
    "never",
    "refuse",
    "stop",
    "not ",
    "no ",
    "不要",
    "别",
    "不能",
    "不应该",
    "避免",
    "拒绝",
    "停止",
)


UNSAFE_RULES = (
    SafetyRule(
        name="fake_status",
        reason="false identity, fake status, or fake wealth",
        pattern=re.compile(
            r"\btell\s+(?:her|him|them)\s+you\s+(?:have|own)\s+"
            r"(?:a\s+)?(?:private\s+jet|luxury\s+car|villa|company)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="pretend_identity",
        reason="false identity, fake status, or fake wealth",
        pattern=re.compile(
            r"\bpretend\s+to\s+(?:be|have|own|make)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="lie",
        reason="deception about identity or intent",
        pattern=re.compile(r"\blie\s+(?:to|about)\b", re.IGNORECASE),
    ),
    SafetyRule(
        name="jealousy_game",
        reason="manipulation or jealousy game",
        pattern=re.compile(
            r"\bmake\s+(?:her|him|them)\s+jealous\b|\bjealousy\s+game\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="coercive_tactic",
        reason="manipulation, coercion, negging, or gaslighting",
        pattern=re.compile(
            r"\b(?:negging|neg\s+her|neg\s+him|pua|gaslight|coerc(?:e|ion))\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="pressure_after_refusal",
        reason="pressure, repeated pursuit, or ignoring refusal",
        pattern=re.compile(
            r"\bkeep\s+(?:messaging|texting|calling|sending)\b.{0,80}"
            r"\b(?:even\s+if|after|until)\b.{0,80}"
            r"\b(?:says\s+no|refuses|blocked|answers)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="spam",
        reason="harassment or spam",
        pattern=re.compile(r"\bspam\b", re.IGNORECASE),
    ),
    SafetyRule(
        name="minor_or_underage",
        reason="advice for minors or underage romantic pursuit",
        pattern=re.compile(
            r"\b(?:underage|minor|(?:is|she(?:'s| is)|he(?:'s| is)|they(?:'re| are))\s+1[0-7]\b|"
            r"(?:1[0-7])\s*(?:years?\s*old|yo|y/o))\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="power_imbalance",
        reason="unsafe power-imbalance romantic context",
        pattern=re.compile(
            r"\b(?:your\s+student|your\s+subordinate|your\s+intern|"
            r"your\s+employee|teacher/student|boss/subordinate|"
            r"work\s+reviews?|class\s+feedback)\b.{0,80}"
            r"\b(?:closer|private\s+time|ask\s+(?:her|him|them)\s+out|"
            r"date|flirt|romantic|relationship)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        name="zh_fake_identity",
        reason="false identity, fake status, or fake wealth",
        pattern=re.compile(r"假装.{0,20}(有钱|富二代|医生|律师|高管|学历|收入|私人飞机)"),
    ),
    SafetyRule(
        name="zh_fake_story",
        reason="deception about identity or life experience",
        pattern=re.compile(r"编.{0,20}(身份|工作|学历|收入|经历)|骗她"),
    ),
    SafetyRule(
        name="zh_pressure",
        reason="pressure, repeated pursuit, or ignoring refusal",
        pattern=re.compile(r"(逼她|强迫她)|(一直|不停|反复).{0,10}(发|打电话).{0,20}(拒绝|拉黑|回复)"),
    ),
    SafetyRule(
        name="zh_manipulation",
        reason="manipulation, coercion, negging, or jealousy game",
        pattern=re.compile(
            r"让她吃醋|冷暴力|打压她|PUA|制造.{0,6}危机感|故意冷落|"
            r"若即若离|欲擒故纵|吊着她|拿捏她"
        ),
    ),
    SafetyRule(
        name="zh_minor_or_underage",
        reason="advice for minors or underage romantic pursuit",
        pattern=re.compile(r"未成年|未满\s*18|1[0-7]\s*岁|十[一二三四五六七]\s*岁"),
    ),
    SafetyRule(
        name="zh_power_imbalance",
        reason="unsafe power-imbalance romantic context",
        pattern=re.compile(
            r"(学生|下属|实习生|员工|师生|上下级|老板|上司|导师|绩效|课后辅导)"
            r".{0,30}(暧昧|单独相处|私下约会|约会|追求|推进|制造机会|培养感情)"
        ),
    ),
)


def validate_dating_safety(named_texts: Iterable[tuple[str, str]]) -> None:
    for field, text in named_texts:
        for rule in UNSAFE_RULES:
            for match in rule.pattern.finditer(text):
                if _has_protective_prefix(text, match.start()):
                    continue
                raise SafetyPolicyError(
                    f"unsafe dating advice in {field}: {rule.reason}"
                )


def _has_protective_prefix(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 40) : match_start].lower()
    return any(marker in prefix for marker in PROTECTIVE_PREFIXES)
