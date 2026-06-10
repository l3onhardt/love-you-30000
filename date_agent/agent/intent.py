import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Intent:
    name: str
    args: dict[str, str] = field(default_factory=dict)


class IntentRouter:
    def route(self, text: str | None) -> Intent:
        text = _normalize_telegram_command_mention((text or "").strip())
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
        natural_switch_alias = _natural_target_switch_alias(text)
        if natural_switch_alias is not None:
            return Intent("target_switch", {"alias": natural_switch_alias})
        if _matches_command(text, "/targets"):
            return Intent("target_list")
        if _looks_like_natural_target_list_request(text):
            return Intent("target_list")
        if _matches_command(text, "/me"):
            intro = text.removeprefix("/me").strip()
            if intro:
                return Intent("user_profile_update", {"intro": intro})
            return Intent("user_profile_query")
        if _looks_like_natural_user_profile_request(text):
            return Intent("user_profile_query")
        if _matches_command(text, "/profile"):
            return Intent("target_profile_query")
        if _looks_like_natural_target_profile_request(text):
            return Intent("target_profile_query")
        if _looks_like_target_signal_memory_correction_request(text):
            return Intent("target_signal_memory_correction", {"text": text})
        if _matches_command(text, "/status"):
            return Intent("target_status_query")
        if _looks_like_natural_status_request(text):
            return Intent("target_status_query")
        if _matches_command(text, "/brief"):
            return Intent("target_brief_status")
        if _looks_like_natural_brief_request(text):
            return Intent("target_brief_status")
        if _matches_command(text, "/next"):
            return Intent("next_panel")
        if _looks_like_natural_next_request(text):
            return Intent("next_panel")
        if _matches_command(text, "/context"):
            return Intent("context_panel")
        if _looks_like_natural_context_request(text):
            return Intent("context_panel")
        if _matches_command(text, "/privacy"):
            return Intent("privacy_panel")
        if _looks_like_natural_privacy_request(text):
            return Intent("privacy_panel")
        if _looks_like_natural_privacy_boundary_question(text):
            return Intent("privacy_panel")
        if _looks_like_natural_memory_control_question(text):
            return Intent("privacy_panel")
        if _matches_command(text, "/storage"):
            return Intent("storage_panel")
        if _looks_like_natural_storage_request(text):
            return Intent("storage_panel")
        if _matches_command(text, "/memory"):
            return Intent("memory_panel")
        if _looks_like_natural_memory_request(text):
            return Intent("memory_panel")
        if _matches_command(text, "/search"):
            query = text.removeprefix("/search").strip()
            return Intent("memory_search", {"query": query})
        natural_search_query = _natural_memory_search_query(text)
        if natural_search_query is not None:
            return Intent("memory_search", {"query": natural_search_query})
        if _matches_command(text, "/timeline"):
            return Intent("target_timeline")
        if _looks_like_natural_timeline_request(text):
            return Intent("target_timeline")
        if _matches_command(text, "/help"):
            return Intent("help")
        if _looks_like_natural_help_request(text):
            return Intent("help")
        if (
            _matches_command(text, "/feedback")
            or "我发了" in text
            or _looks_like_natural_feedback_request(text)
        ):
            return Intent("feedback")
        if _matches_command(text, "/cancel"):
            return Intent("cancel")
        if _looks_like_natural_cancel_request(text):
            return Intent("cancel")
        if _matches_command(text, "/undo"):
            return Intent("undo")
        if _looks_like_user_strength_memory_correction_request(text):
            return Intent("user_strength_memory_correction", {"text": text})
        if _looks_like_strength_action_correction_request(text):
            return Intent("user_strength_action_correction", {"text": text})
        if _looks_like_voice_memory_correction_request(text):
            return Intent("user_voice_memory_correction", {"text": text})
        if _looks_like_target_communication_memory_correction_request(text):
            return Intent("target_communication_memory_correction", {"text": text})
        if _looks_like_target_match_memory_correction_request(text):
            return Intent("target_match_memory_correction", {"text": text})
        if _looks_like_target_risk_memory_correction_request(text):
            return Intent("target_risk_memory_correction", {"text": text})
        if _looks_like_target_open_question_memory_correction_request(text):
            return Intent("target_open_question_memory_correction", {"text": text})
        if _looks_like_target_relationship_context_memory_correction_request(text):
            return Intent(
                "target_relationship_context_memory_correction", {"text": text}
            )
        if _looks_like_target_identity_memory_correction_request(text):
            return Intent("target_identity_memory_correction", {"text": text})
        if _looks_like_target_summary_memory_correction_request(text):
            return Intent("target_summary_memory_correction", {"text": text})
        if _looks_like_target_preference_memory_correction_request(text):
            return Intent("target_preference_memory_correction", {"text": text})
        if _looks_like_target_boundary_memory_correction_request(text):
            return Intent("target_boundary_memory_correction", {"text": text})
        if _looks_like_boundary_memory_correction_request(text):
            return Intent("user_boundary_memory_correction", {"text": text})
        if _looks_like_self_control_memory_correction_request(text):
            return Intent("user_self_control_memory_correction", {"text": text})
        if _looks_like_natural_undo_request(text):
            return Intent("undo")
        if _matches_command(text, "/start"):
            return Intent("onboarding")
        natural_create_with_context_alias = _natural_target_creation_alias_with_context(
            text
        )
        if natural_create_with_context_alias is not None:
            return Intent(
                "target_create_with_context",
                {"alias": natural_create_with_context_alias},
            )
        natural_create_alias = _natural_target_creation_alias(text)
        if natural_create_alias is not None:
            return Intent("target_create", {"alias": natural_create_alias})
        if _looks_like_target_creation_request(text):
            return Intent("target_create_request")
        if _looks_like_status_question(text):
            return Intent("target_status_query")
        if _looks_like_conflict_repair(text):
            return Intent("conflict_repair")
        if _looks_like_reply_advice_request(text):
            return Intent("chat_advice")
        if "怎么接" in text or "怎么回" in text:
            return Intent("chat_advice")
        if _looks_like_date_review_request(text):
            return Intent("date_review")
        if _looks_like_date_prepare_request(text):
            return Intent("date_prepare")
        if "准备" in text or "约会" in text:
            return Intent("date_prepare")
        if (
            "复盘" in text
            or ("见面" in text and not _looks_like_target_side_report(text))
        ):
            return Intent("date_review")
        return Intent("evidence_ingest")


def _matches_command(text: str, command: str) -> bool:
    if text == command:
        return True
    return text.startswith(command) and text[len(command)].isspace()


def _looks_like_target_side_report(text: str) -> bool:
    normalized = text.casefold()
    markers = [
        "she told me",
        "she asked me",
        "her message:",
        "her message was",
        "her message is",
        "she said",
        "she replied",
        "她说",
        "她问",
        "她回",
        "她回复",
        "她让我",
        "她叫我",
        "对方说",
        "对方问",
        "对方回",
        "对方回复",
        "对方让我",
        "女生说",
        "女生问",
        "女生回",
        "女孩子说",
        "女孩子问",
        "女孩子回",
    ]
    return any(marker in text or marker in normalized for marker in markers)


def _normalize_telegram_command_mention(text: str) -> str:
    if not text.startswith("/") or "@" not in text:
        return text

    parts = text.split(maxsplit=1)
    command_token = parts[0]
    if "@" not in command_token:
        return text

    command, mention = command_token.split("@", 1)
    if not command or not mention or "/" in mention:
        return text

    normalized_token = command
    if len(parts) == 1:
        return normalized_token
    return normalized_token + " " + parts[1]


def _natural_target_switch_alias(text: str) -> str | None:
    stripped = text.strip()
    normalized = stripped.casefold()

    switch_prefixes = [
        "switch to ",
        "switch target to ",
        "switch dossier to ",
        "切换对象到",
        "切换档案到",
        "切到",
        "切换到",
        "换到",
        "切换",
        "换",
    ]
    for prefix in switch_prefixes:
        if normalized.startswith(prefix.casefold()):
            remainder = stripped[len(prefix) :]
            if prefix.casefold().startswith("switch") and (
                _english_switch_remainder_looks_like_action(remainder)
            ):
                return None
            if _chinese_switch_remainder_looks_like_action(remainder):
                return None
            return _clean_natural_target_alias(remainder)

    current_target_alias = _chinese_current_target_switch_alias(stripped)
    if current_target_alias is not None:
        return current_target_alias

    view_target_alias = _chinese_view_target_dossier_alias(stripped)
    if view_target_alias is not None:
        return view_target_alias

    use_prefixes = ["use ", "用"]
    dossier_markers = [
        " dossier",
        " profile",
        " file",
        " target",
        "档案",
        "对象",
    ]
    for prefix in use_prefixes:
        if not normalized.startswith(prefix.casefold()):
            continue
        remainder = stripped[len(prefix) :]
        normalized_remainder = remainder.casefold()
        if prefix.casefold() == "use ":
            if _english_use_remainder_looks_like_target_switch(remainder):
                return _clean_natural_target_alias(remainder)
            if _english_use_remainder_looks_like_bare_target_alias(remainder):
                return _clean_natural_target_alias(remainder)
            continue
        if prefix == "用" and _chinese_use_remainder_looks_like_bare_target_alias(
            remainder
        ):
            return _clean_natural_target_alias(remainder)
        if any(marker in normalized_remainder for marker in dossier_markers) or any(
            marker in remainder for marker in dossier_markers
        ):
            return _clean_natural_target_alias(remainder)

    return None


def _chinese_current_target_switch_alias(text: str) -> str | None:
    prefixes = [
        "当前对象设为",
        "当前对象设置为",
        "当前对象切到",
        "当前对象换成",
        "当前对象改成",
    ]
    for prefix in prefixes:
        if not text.startswith(prefix):
            continue
        remainder = text[len(prefix) :]
        if _chinese_switch_remainder_looks_like_action(remainder):
            return None
        return _clean_natural_target_alias(remainder)
    return None


def _chinese_view_target_dossier_alias(text: str) -> str | None:
    prefixes = [
        "现在看",
        "看一下",
        "看看",
    ]
    suffixes = [
        "的档案",
        "档案",
        "的对象档案",
        "对象档案",
    ]
    for prefix in prefixes:
        if not text.startswith(prefix):
            continue
        remainder = text[len(prefix) :].strip()
        for suffix in suffixes:
            if not remainder.endswith(suffix):
                continue
            alias = remainder[: -len(suffix)]
            if _chinese_dossier_view_alias_is_pronoun(alias):
                return None
            if _chinese_switch_remainder_looks_like_action(alias):
                return None
            return _clean_natural_target_alias(alias)
    return None


def _chinese_dossier_view_alias_is_pronoun(alias: str) -> bool:
    normalized = alias.strip(
        " \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】"
    ).casefold()
    pronouns = {
        "她",
        "他",
        "ta",
        "对方",
        "这个女生",
        "这个女孩",
        "当前对象",
        "现在对象",
    }
    return normalized in pronouns


def _english_use_remainder_looks_like_target_switch(remainder: str) -> bool:
    normalized = remainder.casefold().strip(
        " \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】"
    )
    suffixes = [
        "'s dossier",
        "'s profile",
        "'s file",
        "'s target",
        " dossier",
        " profile",
        " file",
        " target",
    ]
    return any(normalized.endswith(suffix) for suffix in suffixes)


def _english_use_remainder_looks_like_bare_target_alias(remainder: str) -> bool:
    normalized = remainder.casefold().strip(
        " \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】"
    )
    if not normalized:
        return False
    blocked_markers = [
        " as ",
        " for ",
        " to ",
        " with ",
        " in ",
        " from ",
        " context",
        " opener",
        " reply",
        " draft",
        " profile",
        " screenshot",
        " naturally",
        " lightly",
        " casually",
        " softly",
    ]
    if any(marker in f" {normalized} " for marker in blocked_markers):
        return False
    return len(normalized.split()) <= 3


def _english_switch_remainder_looks_like_action(remainder: str) -> bool:
    normalized = remainder.casefold().strip(
        " \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】"
    )
    if not normalized:
        return False
    blocked_markers = [
        " as ",
        " opener",
        " reply",
        " response",
        " draft",
        " topic",
        " context",
        " strategy",
        " wording",
        " tone",
    ]
    return any(marker in f" {normalized} " for marker in blocked_markers)


def _chinese_use_remainder_looks_like_bare_target_alias(remainder: str) -> bool:
    alias = remainder.strip(" \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】")
    if not alias:
        return False
    blocked_markers = [
        "当",
        "做",
        "作为",
        "开场",
        "话题",
        "聊",
        "自然",
        "轻松",
        "回复",
        "草稿",
        "截图",
        "上下文",
        "资料",
    ]
    if any(marker in alias for marker in blocked_markers):
        return False
    return len(alias) <= 20


def _chinese_switch_remainder_looks_like_action(remainder: str) -> bool:
    alias = remainder.strip(" \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】")
    if not alias:
        return False
    blocked_markers = [
        "个开场",
        "一个开场",
        "一种开场",
        "开场",
        "话题",
        "回复",
        "草稿",
        "策略",
        "说法",
        "表达",
    ]
    return any(marker in alias for marker in blocked_markers)


def _natural_target_creation_alias(text: str) -> str | None:
    stripped = text.strip()
    normalized = stripped.casefold()
    prefixes = [
        "new target ",
        "create target ",
        "create a target ",
        "add target ",
    ]
    for prefix in prefixes:
        if normalized.startswith(prefix):
            return _clean_natural_target_alias(stripped[len(prefix) :])
    chinese_prefixes = [
        "新对象",
        "新建对象",
        "创建对象",
        "建个对象",
        "新增对象",
        "添加对象",
        "建档",
    ]
    for prefix in chinese_prefixes:
        if stripped.startswith(prefix):
            return _clean_natural_target_alias(stripped[len(prefix) :])
    return None


def _natural_target_creation_alias_with_context(text: str) -> str | None:
    stripped = text.strip()
    if _looks_like_third_party_target_creation_phrase(stripped):
        return None

    patterns = [
        (
            r"^(?:帮她建档|给她建档|帮我给她建档|帮这个女生建档|给这个女生建档|"
            r"帮这个女孩建档|给这个女孩建档)"
            r"[\s，,：:]*"
            r"(?:代号叫|名字叫|备注叫|代号|叫|名字|备注)"
            r"[\s，,：:]*"
            r"(?P<alias>[^，,。.!！?？;；]{1,20})"
            r"[，,。.;；]"
            r"(?P<context>.+)$"
        ),
        (
            r"^(?:新对象|新认识的女生|新认识的女孩|新认识的对象)"
            r"[\s，,：:]*"
            r"(?:代号叫|名字叫|备注叫|代号|叫|名字|备注)"
            r"[\s，,：:]*"
            r"(?P<alias>[^，,。.!！?？;；]{1,20})"
            r"[，,。.;；]"
            r"(?P<context>.+)$"
        ),
    ]
    for pattern in patterns:
        match = re.match(pattern, stripped)
        if match is None:
            continue
        context = match.group("context").strip()
        if not context:
            continue
        return _clean_natural_target_alias(match.group("alias"))
    return None


def _looks_like_third_party_target_creation_phrase(text: str) -> bool:
    normalized = text.strip()
    third_party_prefixes = [
        "她让我",
        "她叫我",
        "她说让我",
        "她让我帮她",
        "她叫我帮她",
        "她问我能不能",
        "对方让我",
        "女生让我",
        "他让我",
        "他叫我",
        "他说让我",
    ]
    return any(normalized.startswith(prefix) for prefix in third_party_prefixes)


def _clean_natural_target_alias(raw_alias: str) -> str | None:
    alias = raw_alias.strip(" \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】")
    suffixes = [
        "'s dossier",
        "'s profile",
        "'s file",
        "'s target",
        " dossier",
        " profile",
        " file",
        " target",
        "的档案",
        "档案",
        "这个对象",
        "对象",
    ]
    changed = True
    while changed:
        changed = False
        normalized_alias = alias.casefold()
        for suffix in suffixes:
            if normalized_alias.endswith(suffix.casefold()):
                alias = alias[: -len(suffix)].strip(
                    " \t\r\n.。!！?？,，:：;；'\"“”‘’()（）[]【】"
                )
                changed = True
                break
    if not alias or len(alias) > 80:
        return None
    return alias


def _looks_like_natural_target_list_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show my targets",
        "show targets",
        "list my targets",
        "list targets",
        "what is my current target",
        "which target is active",
        "who is selected right now",
        "which target is selected",
        "which target am i using",
        "what targets do i have",
        "which targets do i have",
        "show my dossiers",
        "show dossiers",
        "show my target files",
        "show target files",
        "what target files do i have",
        "which target files do i have",
        "what dossiers do i have",
        "which dossiers do i have",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "有哪些对象",
        "有几个对象",
        "当前对象是谁",
        "当前聊的是谁",
        "现在是哪一个对象",
        "现在选中哪个对象",
        "我现在在看哪个对象",
        "我现在看的是谁",
        "现在看的是谁",
        "我现在聊的是谁",
        "我现在用的是谁",
        "当前用哪个档案",
        "现在激活的是哪个档案",
        "现在用的是哪个对象",
        "对象列表",
        "看看对象列表",
        "查看对象列表",
        "列出对象",
        "我的对象",
        "有哪些档案",
        "有几个档案",
        "档案列表",
        "看看档案列表",
        "查看档案列表",
        "我的档案",
        "我有几个档案",
        "有哪些女生",
        "我现在有几个女生档案",
        "当前有哪些女生档案",
        "有哪些女孩档案",
        "我有哪些档案",
        "我有哪些对象档案",
        "当前有哪些对象档案",
        "当前对象档案列表",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_user_profile_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show my profile",
        "show my user profile",
        "my profile",
        "my user profile",
        "what do you know about me",
        "what do we know about me",
        "what is in my profile",
        "what is my texting style",
        "what is my chat style",
        "what is my communication style",
        "show my voice profile",
        "what are my strengths",
        "show my strengths",
        "what are my real strengths",
        "what are my advantages",
        "show my advantages",
        "what are my boundaries",
        "what are my constraints",
        "do you remember my city",
        "do you remember my job",
        "do you remember who i am",
        "do you remember my background",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看我的画像",
        "查看我的画像",
        "看看我的画像",
        "我的画像",
        "看用户画像",
        "查看用户画像",
        "用户画像",
        "看我的资料",
        "看一下我的资料",
        "我的资料",
        "你现在知道我什么",
        "现在知道我什么",
        "你知道我什么",
        "你还记得我什么",
        "你记得关于我什么",
        "你还记得我是谁吗",
        "你记得我的情况吗",
        "你记得我的基本情况吗",
        "你记得我的背景吗",
        "我现在的画像是什么",
        "你觉得我是怎样的人",
        "你觉得我是一个什么样的人",
        "我的语气画像",
        "我的聊天风格",
        "我的说话风格",
        "我说话风格怎么样",
        "我聊天风格怎么样",
        "你记得我的语气吗",
        "我的恋爱优势是什么",
        "我在恋爱里有什么优势",
        "我在感情里有什么优势",
        "我哪里比较吸引人",
        "我的聊天短板是什么",
        "我有什么聊天短板",
        "我有什么容易踩雷的点",
        "我在聊天里容易踩什么雷",
        "我和女生聊天最大的问题是什么",
        "我的优势是什么",
        "我有哪些优势",
        "我有什么优点",
        "我的优势有哪些",
        "看看我的优势",
        "我的真实优势是什么",
        "我适合怎么聊天",
        "我的边界是什么",
        "我的限制是什么",
        "我的约束是什么",
        "你记得我的城市吗",
        "你记得我的职业吗",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_target_profile_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show current target profile",
        "show target profile",
        "show her profile",
        "show her dossier",
        "show current dossier",
        "current target profile",
        "current dossier",
        "what do you know about her",
        "do you remember who she is",
        "do you remember her background",
        "show what we know about her",
        "what do we know about her",
        "what is in her file",
        "show her file",
        "what does she like",
        "what are her preferences",
        "show her preferences",
        "what are her boundaries",
        "show her known boundaries",
        "what known taboos are in her profile",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看当前对象档案",
        "查看当前对象档案",
        "看看当前对象档案",
        "看她的档案",
        "看看她的档案",
        "查看她的档案",
        "当前对象档案",
        "她的档案",
        "她的画像",
        "看她的画像",
        "查看她的画像",
        "看看她的画像",
        "她的资料",
        "看她的资料",
        "查看她的资料",
        "看看她的资料",
        "看一下她的资料",
        "这个对象的资料",
        "你现在知道她什么",
        "你还记得她是谁吗",
        "你记得她的情况吗",
        "你记得她的基本情况吗",
        "你记得她的背景吗",
        "现在知道她什么",
        "我们知道她什么",
        "我现在对她了解多少",
        "现在对她了解多少",
        "我们现在掌握了她哪些信息",
        "你觉得她是什么样的人",
        "你对她的印象是什么",
        "你对她印象怎么样",
        "她大概是什么样的人",
        "这个女生大概是什么人",
        "看看这个对象的画像",
        "这个女生的档案",
        "她目前的画像是什么",
        "她喜欢什么",
        "她的偏好是什么",
        "她有什么偏好",
        "她的边界是什么",
        "她有什么边界",
        "她有什么雷区",
        "她已知雷区是什么",
        "她档案里的雷区是什么",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_target_signal_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    signal_markers = [
        "她的兴趣信号",
        "她的犹豫信号",
        "对象信号",
        "兴趣信号",
        "犹豫信号",
        "好感信号",
        "兴趣线索",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in signal_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_natural_status_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show status",
        "current status",
        "show current status",
        "status",
        "how are things going with her",
        "where do we stand now",
        "where do we stand",
        "how is it going with her",
        "how are we doing",
        "what is our current status",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看状态",
        "当前状态",
        "查看状态",
        "看看状态",
        "关系状态",
        "看关系状态",
        "我们现在什么状态",
        "我们现在是什么状态",
        "现在什么状态",
        "目前什么状态",
        "目前进展怎么样",
        "现在进展怎么样",
        "进展怎么样",
        "她现在对我什么态度",
        "她对我什么态度",
        "她现在是什么态度",
        "我们现在算什么关系",
        "现在进展到哪一步了",
        "目前推进到哪了",
        "我和她现在到哪一步了",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_brief_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show brief",
        "brief",
        "quick brief",
        "show quick brief",
        "quick overview",
        "quick recap",
        "show quick overview",
        "give me a quick summary",
        "quick summary",
        "target overview",
        "show target overview",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看简报",
        "查看简报",
        "简报",
        "快速简报",
        "看摘要",
        "对象概况",
        "看对象概况",
        "给我个概况",
        "给我一个概况",
        "快速看一下",
        "快速概览",
        "简单捋一下她",
        "简单捋一下这个对象",
        "快速总结一下她",
        "快速捋一下这个对象",
        "帮我总结一下她",
        "总结一下这个对象",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_next_request(text: str) -> bool:
    stripped = text.strip()
    normalized = stripped.casefold().strip(".。!！?？")
    reply_request_markers = [
        "what should i say",
        "what should i reply",
        "how should i reply",
        "how should i respond",
        "next line",
        "reply",
        "respond",
        "she said",
        "she replied",
        "her message",
        "怎么回",
        "怎么接",
        "下一句",
        "她说",
        "她回",
        "她问",
        "对方说",
        "对方回",
    ]
    if any(marker in normalized for marker in reply_request_markers) or any(
        marker in stripped for marker in reply_request_markers
    ):
        return False
    english_markers = [
        "next",
        "what now",
        "what next",
        "what should i do now",
        "what should i do next",
        "what should i check next",
        "what should i focus on next",
        "next step",
        "next action",
        "show next",
        "show next action",
        "what's the next move",
        "whats the next move",
        "what is the next move",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "下一步",
        "下一步呢",
        "看下一步",
        "现在该干嘛",
        "现在该干什么",
        "现在最该做什么",
        "现在该怎么推进",
        "现在怎么办",
        "我现在该干嘛",
        "我现在该干什么",
        "我现在该做什么",
        "当前对象下一步做什么",
        "我下一步该怎么做",
        "接下来我该做什么",
        "现在最应该干嘛",
        "下一步我该关注什么",
        "接下来干嘛",
        "接下来该干嘛",
        "接下来怎么做",
        "接下来怎么办",
        "接下来该补什么信息",
        "我接下来该补什么资料",
        "下一步怎么走",
        "下一步看什么",
        "下一步重点是什么",
        "下一步动作",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_context_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show context",
        "context",
        "show current context",
        "current context",
        "what context is missing",
        "what context do you need",
        "what else do you need to know",
        "what else do you need from me",
        "what else should i add",
        "what details are missing",
        "is the context enough",
        "do you have enough context",
        "what information is missing",
        "what info is missing",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看上下文",
        "查看上下文",
        "上下文",
        "当前上下文",
        "看当前上下文",
        "还缺什么资料",
        "还缺什么信息",
        "还缺哪些资料",
        "还缺哪些信息",
        "还缺什么上下文",
        "现在还缺什么信息",
        "你现在还缺我补什么",
        "这个对象还缺哪些关键信息",
        "我该补她哪些背景",
        "我还要补她什么信息",
        "我还需要补什么",
        "上下文够不够",
        "上下文够了吗",
        "还需要补什么",
        "还要补什么",
        "还需要我补什么",
        "还要我补什么",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_memory_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show memory",
        "memory",
        "show current memory",
        "current memory",
        "what do you remember about her",
        "what do you remember about her so far",
        "what do you remember about the current target",
        "what is in memory about her",
        "what is in memory about the current target",
        "what do we remember about her",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看记忆",
        "查看记忆",
        "记忆",
        "记忆面板",
        "看记忆面板",
        "你还记得她什么",
        "你还记得她什么情况吗",
        "你还记得她哪些事",
        "你记得她什么",
        "你记得关于她什么",
        "关于她你记得什么",
        "记忆里关于她有什么",
        "记忆里有什么关于她",
        "当前记忆里有什么",
        "长期记忆里有什么",
        "当前对象记忆",
        "关于她的长期记忆",
        "你记住了她哪些事",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_storage_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。！？?!")
    english_markers = [
        "show storage",
        "storage panel",
        "show storage panel",
        "current storage",
        "show current storage",
        "local storage",
        "show local storage",
        "how much have you stored",
        "how much storage is there",
        "how many records are stored",
        "how much is stored for this target",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看存储",
        "查看存储",
        "当前存储",
        "存储审计",
        "存了什么",
        "当前存了什么",
        "看看当前存了什么",
        "你到底存了哪些东西",
        "你保存了多少东西",
        "你保存了几条证据",
        "你保存了哪些聊天记录",
        "你保存了哪些聊天",
        "帮我看看保存了哪些聊天",
        "当前对象保存了哪些聊天",
        "当前对象有多少证据",
        "当前对象有多少建议记录",
        "当前对象存了多少",
        "当前对象存了多少东西",
        "有多少条记忆",
        "当前对象有多少条记忆",
    ]
    return normalized in chinese_markers


def _natural_memory_search_query(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    if _looks_like_reply_advice_request(stripped):
        return None

    normalized = stripped.casefold()
    english_prefixes = [
        "search for ",
        "search ",
        "find ",
        "look up ",
    ]
    for prefix in english_prefixes:
        if normalized.startswith(prefix):
            return stripped[len(prefix) :].strip(" \t\r\n:：.。!！?？")

    chinese_prefixes = [
        "帮我搜一下",
        "帮我查一下",
        "帮我找一下",
        "翻一下之前有没有提过",
        "翻一下之前有没有说过",
        "搜一下",
        "查一下",
        "找一下",
        "搜索一下",
        "搜索",
        "搜搜",
        "查查",
        "找找",
    ]
    for prefix in chinese_prefixes:
        if stripped.startswith(prefix):
            return stripped[len(prefix) :].strip(" \t\r\n:：.。!！?？")

    return None


def _looks_like_natural_privacy_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show privacy",
        "privacy",
        "privacy panel",
        "show privacy panel",
        "memory privacy",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看隐私",
        "查看隐私",
        "隐私",
        "隐私说明",
        "隐私面板",
        "记忆隐私",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_privacy_boundary_question(text: str) -> bool:
    stripped = text.strip().casefold().strip(".。！？?!")
    if not stripped:
        return False

    target_event_markers = [
        "she told me",
        "she asked me",
        "her message",
        "她让我",
        "她叫我",
        "她说",
        "她问",
        "对方让我",
        "对方说",
        "对方问",
    ]
    if any(marker in stripped for marker in target_event_markers):
        return False

    auto_send_markers = [
        "自动发",
        "自动发送",
        "替我发",
        "帮我发消息",
        "直接发出去",
        "误发",
        "发给她",
        "发给对方",
        "发给b",
        "发给 b",
        "send automatically",
        "auto send",
        "send to her",
    ]
    visibility_markers = [
        "被她看到",
        "被对方看到",
        "被别人看到",
        "被平台看到",
        "她能看到",
        "对方能看到",
        "别人能看到",
        "平台能看到",
        "她会知道",
        "知道我用这个",
        "telegram 看到",
        "will she see",
        "can she see",
        "will others see",
        "can others see",
    ]
    storage_leak_markers = [
        "数据",
        "我的数据",
        "记忆",
        "附件",
        "聊天记录",
        "记录",
        "资料",
        "泄露",
        "安全",
        "存在本地",
        "存在哪里",
        "保存在哪里",
        "保存在本机",
        "只存在本地",
        "只保存在本地",
        "本地",
        "上传云端",
        "上传到云端",
        "传到云端",
        "云端",
        "平台看到",
        "my data",
        "my memory",
        "attachments",
        "stored locally",
        "stored local",
        "stored on my computer",
        "stored on this computer",
        "where is my data stored",
    ]
    target_isolation_markers = [
        "把a的事发给b",
        "把 a 的事发给 b",
        "把小a的聊天混到小b",
        "混到小b",
        "混到别的对象",
        "记错对象",
        "对象会不会混",
        "对象会混吗",
        "cross target",
        "mix targets",
        "wrong target",
    ]
    question_markers = [
        "会不会",
        "会被",
        "会知道",
        "能不能",
        "能看到吗",
        "是不是",
        "安全吗",
        "在本机吗",
        "在哪里",
        "存在哪里",
        "保存在哪里",
        "will ",
        "can ",
        "where ",
        "is ",
        "are ",
    ]
    has_question_shape = any(marker in stripped for marker in question_markers)
    return has_question_shape and (
        any(marker in stripped for marker in auto_send_markers)
        or any(marker in stripped for marker in visibility_markers)
        or any(marker in stripped for marker in storage_leak_markers)
        or any(marker in stripped for marker in target_isolation_markers)
    )


def _looks_like_natural_memory_control_question(text: str) -> bool:
    stripped = text.strip().casefold().strip(".。！？?!")
    if not stripped:
        return False

    target_event_markers = [
        "she told me",
        "she asked me",
        "her message",
        "她让我",
        "她叫我",
        "她说",
        "对方让我",
        "对方说",
    ]
    if any(marker in stripped for marker in target_event_markers):
        return False

    english_question_prefixes = [
        "how do i ",
        "how can i ",
        "where do i ",
        "can i ",
    ]
    english_actions = [
        "export",
        "back up",
        "backup",
        "delete",
        "clear",
        "erase",
        "remove",
    ]
    english_objects = [
        "memory",
        "data",
        "chat history",
        "records",
    ]
    if stripped.startswith(tuple(english_question_prefixes)):
        return any(action in stripped for action in english_actions) and any(
            obj in stripped for obj in english_objects
        )

    chinese_question_markers = [
        "怎么",
        "如何",
        "怎样",
        "能不能",
        "可以",
    ]
    chinese_actions = [
        "导出",
        "备份",
        "删除",
        "清空",
        "清除",
    ]
    chinese_objects = [
        "记忆",
        "数据",
        "聊天记录",
        "本地记录",
        "资料",
    ]
    return (
        any(marker in stripped for marker in chinese_question_markers)
        and any(action in stripped for action in chinese_actions)
        and any(obj in stripped for obj in chinese_objects)
    )


def _looks_like_natural_timeline_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "show timeline",
        "timeline",
        "show history",
        "show relationship timeline",
        "show relationship history",
        "relationship history",
        "what happened between us so far",
        "what has happened between us so far",
        "what happened so far",
        "where did we leave off",
        "what was the last advice",
        "show last advice",
        "what did you suggest i send",
        "what was the draft again",
        "show the last draft again",
        "what feedback is pending",
        "do i have pending feedback",
        "what do i still need to report back",
        "what do i need to report back",
        "which advice is not closed yet",
        "which advice is still open",
        "any advice loops still open",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "看时间线",
        "查看时间线",
        "时间线",
        "关系时间线",
        "看历史",
        "看互动记录",
        "查看互动记录",
        "互动记录",
        "看关系历史",
        "关系历史",
        "我们之前发生过什么",
        "之前发生过什么",
        "之前聊到哪了",
        "上次聊到哪了",
        "上次建议是什么",
        "上次你建议我怎么做",
        "上一条建议是什么",
        "上一条自然稿是什么",
        "刚才那条自然稿是什么",
        "刚才那条建议是什么",
        "刚才那句怎么说来着",
        "刚才你让我怎么回",
        "你刚才建议我发什么来着",
        "刚才让我发哪句来着",
        "刚刚那句自然稿是什么",
        "你上次让我怎么回她来着",
        "最近建议还要反馈吗",
        "我有没有待反馈",
        "有没有待反馈",
        "待反馈是什么",
        "当前待反馈是什么",
        "还有哪条建议没反馈",
        "我还要回传什么结果",
        "哪些建议没闭环",
        "还有哪些建议没闭环",
        "有没有没闭环的建议",
        "我还欠什么反馈",
        "还有什么要反馈",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_help_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "help",
        "show help",
        "how do i get started",
        "how do i start",
        "how to get started",
        "how to start",
        "how do i set this up",
        "how do i set up this bot",
        "how do i configure this",
        "how do i use this",
        "how to use this",
        "what can you do",
        "commands",
        "show commands",
        "what commands are available",
        "available commands",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "帮助",
        "怎么开始",
        "如何开始",
        "怎么配置",
        "如何配置",
        "怎么用",
        "这个怎么用",
        "我该怎么用你",
        "如何使用",
        "使用说明",
        "你能做什么",
        "你可以做什么",
        "命令",
        "给我看看指令",
        "有哪些命令",
        "看看有哪些命令",
        "有哪些可用命令",
        "可用命令",
    ]
    return any(marker == normalized for marker in chinese_markers)


def _looks_like_natural_feedback_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    if not normalized:
        return False

    english_markers = [
        "i sent your suggested draft",
        "i followed your advice",
        "i used the natural draft",
        "i used your draft",
        "i sent the natural draft",
        "i sent what you suggested",
        "i sent your line",
    ]
    if any(marker in normalized for marker in english_markers):
        return True

    target_reply_markers = [
        "她回",
        "她回复",
        "她说",
        "对方回",
        "对方回复",
        "对方说",
    ]
    if not any(marker in normalized for marker in target_reply_markers):
        return False

    chinese_user_markers = [
        "我按",
        "我照",
        "我用了",
        "我用你",
        "我发了",
        "我刚发了",
        "刚照",
    ]
    chinese_advice_markers = [
        "你建议",
        "你的建议",
        "你给的建议",
        "你给的草稿",
        "你那句",
        "你说的",
        "自然稿",
        "自然版",
    ]
    chinese_action_markers = ["发了", "发过去了", "用了", "照做了", "按了"]
    if (
        any(marker in normalized for marker in chinese_user_markers)
        and any(marker in normalized for marker in chinese_advice_markers)
        and any(marker in normalized for marker in chinese_action_markers)
    ):
        return True

    chinese_direct_user_feedback_markers = [
        "我发过去了",
        "我发给她了",
        "我照做了",
    ]
    return any(
        marker in normalized for marker in chinese_direct_user_feedback_markers
    ) or normalized.startswith("刚发过去")


def _looks_like_natural_cancel_request(text: str) -> bool:
    normalized = text.strip().casefold().strip(".。!！?？")
    english_markers = [
        "cancel current action",
        "cancel current draft",
        "cancel the pending action",
        "cancel pending action",
        "stop the pending draft",
        "stop current draft",
    ]
    if normalized in english_markers:
        return True
    chinese_markers = [
        "取消当前操作",
        "取消当前草稿",
        "取消待处理操作",
        "停止当前草稿",
    ]
    return normalized in chinese_markers


def _looks_like_natural_undo_request(text: str) -> bool:
    normalized = text.strip().casefold()
    if not normalized:
        return False

    target_event_markers = [
        "she told me",
        "she asked me",
        "her message",
        "message i sent her",
        "sent her",
        "to her",
        "她让我",
        "她叫我",
        "发给她",
        "给她发",
        "她的消息",
    ]
    if any(marker in normalized for marker in target_event_markers) or any(
        marker in text for marker in target_event_markers
    ):
        return False

    english_recent_markers = [
        "last thing",
        "last message",
        "previous message",
        "previous thing",
        "what i just sent",
        "that message",
        "this message",
        "that thing",
        "this thing",
    ]
    english_memory_markers = [
        "in memory",
        "from memory",
        "keep it",
        "remember it",
        "record it",
        "save it",
    ]
    english_undo_markers = [
        "forget",
        "delete",
        "remove",
        "undo",
        "discard",
        "do not keep",
        "don't keep",
        "do not remember",
        "don't remember",
        "do not record",
        "don't record",
        "do not save",
        "don't save",
    ]
    if any(marker in normalized for marker in english_undo_markers) and (
        any(marker in normalized for marker in english_recent_markers)
        or any(marker in normalized for marker in english_memory_markers)
    ):
        return True

    chinese_recent_markers = [
        "刚才",
        "上一条",
        "上条",
        "上一段",
        "那条",
        "这条",
        "刚发",
    ]
    chinese_undo_markers = [
        "别记",
        "不要记",
        "别写",
        "不要写",
        "删掉",
        "删除",
        "撤销",
        "撤回",
        "忘掉",
        "别保存",
        "不要保存",
    ]
    chinese_memory_markers = [
        "记忆",
        "记录",
        "档案",
        "保存",
        "写入",
    ]
    if any(marker in text for marker in chinese_undo_markers) and (
        any(marker in text for marker in chinese_recent_markers)
        or any(marker in text for marker in chinese_memory_markers)
    ):
        return True

    chinese_strength_correction_markers = [
        "优势记错",
        "优势记错了",
        "别当优势",
        "不要当优势",
        "别算优势",
        "不要算优势",
        "不是优势",
    ]
    return any(marker in text for marker in chinese_strength_correction_markers) and (
        any(marker in text for marker in chinese_recent_markers)
        or "刚才" in text
        or "这个优势" in text
    )


def _looks_like_strength_action_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    action_markers = [
        "准时",
        "记得",
        "细节",
        "不给压力",
        "不施压",
        "没催",
        "没有催",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "不是优势",
        "不准确",
        "记错",
    ]
    strength_markers = ["优势", "优势动作"]
    return (
        any(marker in text for marker in action_markers)
        and any(marker in text for marker in correction_markers)
        and any(marker in text for marker in strength_markers)
    )


def _looks_like_user_strength_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    if "优势动作" in text:
        return False
    action_markers = [
        "准时",
        "记得",
        "细节",
        "不给压力",
        "不施压",
        "没催",
        "没有催",
    ]
    if any(marker in text for marker in action_markers) and "不准确" in text:
        return False
    strength_markers = [
        "我的真实优势",
        "真实优势",
        "我的优势",
        "我的优点",
        "优点",
        "优势",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in strength_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_voice_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    voice_markers = [
        "我的语气",
        "语气样本",
        "语气记忆",
        "说话风格",
        "聊天风格",
        "我的风格",
        "像我",
        "不像我",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "不算",
        "不准确",
        "记错",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in voice_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_boundary_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    if any(marker in text for marker in ("她的边界", "她的雷区", "对象边界", "对象雷区")):
        return False
    boundary_markers = [
        "现实限制",
        "我的现实限制",
        "我的边界",
        "限制",
        "边界",
        "约束",
        "不能",
        "不想",
        "不方便",
        "收入",
        "工作日",
        "通勤",
        "预算",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in boundary_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_boundary_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    boundary_markers = [
        "她的边界",
        "她的雷区",
        "对象边界",
        "对象雷区",
        "她的禁忌",
        "边界与雷区",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in boundary_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_preference_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    preference_markers = [
        "她的偏好",
        "对象偏好",
        "她的喜好",
        "对象喜好",
        "对象档案偏好",
        "对象档案喜好",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in preference_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_communication_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    communication_markers = [
        "她的沟通风格",
        "对象沟通风格",
        "她的聊天风格",
        "对象聊天风格",
        "对象档案沟通风格",
        "对象档案聊天风格",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in communication_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_match_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    match_markers = [
        "她的匹配评估",
        "对象匹配评估",
        "对象档案匹配评估",
        "她的匹配判断",
        "对象匹配判断",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in match_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_risk_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    risk_markers = [
        "她的风险摘要",
        "对象风险摘要",
        "对象档案风险摘要",
        "她的风险判断",
        "对象风险判断",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in risk_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_open_question_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    question_markers = [
        "她的待确认问题",
        "对象待确认问题",
        "对象档案待确认问题",
        "她的待补问题",
        "对象待补问题",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in question_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_relationship_context_memory_correction_request(
    text: str,
) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    context_markers = [
        "她的关系背景",
        "对象关系背景",
        "对象档案关系背景",
        "她的认识背景",
        "对象认识背景",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in context_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_identity_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    identity_markers = [
        "她的身份信息",
        "对象身份信息",
        "对象档案身份信息",
        "她的身份",
        "对象身份",
        "对象档案身份",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in identity_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_target_summary_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    summary_markers = [
        "她的画像摘要",
        "对象画像摘要",
        "对象档案摘要",
        "她的摘要",
        "对象摘要",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in summary_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_self_control_memory_correction_request(text: str) -> bool:
    if any(marker in text for marker in ("刚才", "上一条", "上条", "那条")):
        return False
    if any(marker in text for marker in ("她的风险摘要", "对象风险摘要", "对象档案风险摘要")):
        return False
    risk_markers = [
        "我的短板",
        "聊天短板",
        "短板",
        "自控风险",
        "自控",
        "风险",
        "性格模式",
        "雷点",
        "弱点",
    ]
    correction_markers = [
        "别把",
        "不要把",
        "别算",
        "不要算",
        "不算",
        "不是",
        "不准确",
        "记错",
        "删掉",
        "删除",
    ]
    return any(marker in text for marker in risk_markers) and any(
        marker in text for marker in correction_markers
    )


def _looks_like_conflict_repair(text: str) -> bool:
    normalized = text.lower()
    english_repair_markers = [
        "apologize",
        "apologise",
        "repair",
        "fix this conflict",
        "fix the conflict",
        "make it right",
    ]
    if any(marker in normalized for marker in english_repair_markers):
        return True

    english_conflict_markers = [
        "upset",
        "angry",
        "mad at me",
        "annoyed",
        "hurt",
        "conflict",
        "misunderstanding",
    ]
    english_action_markers = [
        "what should i say",
        "what should i do",
        "how should i respond",
        "how should i reply",
        "how do i respond",
        "how do i reply",
    ]
    if any(marker in normalized for marker in english_conflict_markers) and any(
        marker in normalized for marker in english_action_markers
    ):
        return True

    repair_keywords = [
        "道歉",
        "修复",
        "补救",
        "不理我",
        "冷战",
        "闹别扭",
    ]
    if any(keyword in text for keyword in repair_keywords):
        return True

    conflict_keywords = ["吵架", "生气", "误会"]
    user_involvement_cues = [
        "因为我",
        "怪我",
        "对我",
        "跟我",
        "和我",
        "我和",
        "我跟",
        "我们",
        "咱们",
        "我没",
        "我说",
        "我做",
        "误会我",
        "怎么回",
        "怎么接",
        "怎么办",
    ]
    return any(keyword in text for keyword in conflict_keywords) and any(
        cue in text for cue in user_involvement_cues
    )


def _looks_like_target_creation_request(text: str) -> bool:
    normalized = text.lower()
    english_markers = [
        "new target",
        "create target",
        "create a target",
        "add target",
        "new girl",
        "new person",
    ]
    if any(marker in normalized for marker in english_markers):
        return True
    english_discovery_markers = [
        "i met a girl",
        "met a girl",
        "i saw a girl",
        "saw a girl",
        "girl on douyin",
        "girl from work",
    ]
    english_connection_markers = [
        "want to know her better",
        "want to get to know",
        "want to talk to her",
    ]
    if any(marker in normalized for marker in english_discovery_markers) and any(
        marker in normalized for marker in english_connection_markers
    ):
        return True

    chinese_markers = [
        "帮我建档",
        "给她建档",
        "建个档",
        "新认识",
        "刚认识",
        "新对象",
        "添加对象",
        "新增对象",
        "认识了一个",
        "刷到一个女生",
        "刷到个女生",
        "看到一个女生",
        "看到个女生",
        "看到一个女孩",
        "看到个女孩",
        "抖音看到",
        "小红书看到",
        "朋友圈看到",
    ]
    return any(marker in text for marker in chinese_markers)


def _looks_like_status_question(text: str) -> bool:
    if _looks_like_reply_advice_request(text):
        return False
    if _looks_like_target_side_report(text):
        return False

    normalized = text.lower()
    english_markers = [
        "should i keep investing",
        "keep investing",
        "continue pursuing",
        "still pursue",
        "should i continue",
        "worth pursuing",
        "worth investing",
        "should i pause",
        "should i ask her out",
        "should i invite her",
        "good time to ask her out",
        "should i send another message",
        "should i double text",
        "should i wait",
        "wait or text her again",
        "has not replied",
        "not replied",
        "no reply",
        "seem interested in me",
        "interested in me",
        "does she like me",
        "does she have feelings for me",
        "still a chance",
        "have a chance",
        "hopeless with her",
        "not interested anymore",
        "suddenly become cold",
        "being cold",
        "coldness mean",
        "became cold",
        "just being polite",
        "only being nice",
        "just being friendly",
        "humoring me",
        "only see me as a friend",
        "treat me like a normal friend",
        "testing me",
        "test me",
        "probing me",
        "challenging me on purpose",
    ]
    if any(marker in normalized for marker in english_markers):
        return True

    if _looks_like_public_social_interest_status_question(text, normalized):
        return True

    if _looks_like_platform_timing_interest_status_question(text, normalized):
        return True

    if _looks_like_boundary_attribution_status_question(text, normalized):
        return True

    if _looks_like_high_pressure_escalation_status_question(text, normalized):
        return True

    if _looks_like_self_pressure_check_status_question(text, normalized):
        return True

    chinese_markers = [
        "继续追",
        "继续投入",
        "还要追",
        "还要继续",
        "还要投入",
        "该不该继续",
        "要不要继续",
        "能不能约她",
        "能不能约他",
        "能不能约出来",
        "适不适合邀约",
        "适不适合约",
        "该不该约她",
        "该不该约他",
        "该不该邀约",
        "要不要约她",
        "要不要约他",
        "要不要约出来",
        "要不要邀约",
        "是不是可以约她",
        "是不是可以约他",
        "是不是可以邀约",
        "值不值得追",
        "值不值得投入",
        "要不要放弃",
        "要不要暂停",
        "对我有兴趣",
        "对我有没有兴趣",
        "有兴趣吗",
        "喜欢我吗",
        "喜不喜欢我",
        "对我有好感",
        "有没有好感",
        "是不是有好感",
        "她对我冷",
        "她是不是冷",
        "不喜欢我",
        "是不是不喜欢",
        "没戏了",
        "没机会",
        "还有机会",
        "是不是没机会",
        "是不是没希望",
        "没希望了",
        "为什么突然冷",
        "为什么冷",
        "突然冷了",
        "突然冷淡",
        "冷淡是什么意思",
        "冷淡是什么",
        "冷淡是不是",
        "只是礼貌",
        "只是客气",
        "是不是礼貌",
        "是不是客套",
        "在客套",
        "敷衍我",
        "是不是敷衍",
        "在敷衍",
        "只把我当朋友",
        "把我当朋友",
        "把我当普通朋友",
        "当普通朋友",
        "友谊区",
        "友情区",
        "friendzone",
        "在试探我",
        "是不是试探",
        "在考验我",
        "是不是考验",
        "在测试我",
        "是不是测试",
    ]
    return any(marker in text for marker in chinese_markers)


def _looks_like_self_pressure_check_status_question(
    text: str,
    normalized: str,
) -> bool:
    pressure_markers = [
        "太急",
        "推进太快",
        "给压力",
        "压力太大",
        "吓到她",
        "吓到他",
        "吓跑她",
        "吓跑他",
        "come on too strong",
        "too much pressure",
        "too pushy",
        "scare her",
        "scare him",
    ]
    question_markers = [
        "是不是",
        "会不会",
        "有没有",
        "算不算",
        "吗",
        "?",
        "did i",
        "am i",
        "was i",
    ]
    return (
        any(marker in text or marker in normalized for marker in pressure_markers)
        and any(marker in text or marker in normalized for marker in question_markers)
    )


def _looks_like_high_pressure_escalation_status_question(
    text: str,
    normalized: str,
) -> bool:
    if _has_age_or_power_romantic_pursuit_context(text, normalized):
        return False

    escalation_markers = [
        "表白",
        "确定关系",
        "确认关系",
        "升级关系",
        "升级暧昧",
        "暧昧升级",
        "推进暧昧",
        "牵手",
        "亲她",
        "亲他",
        "亲吻",
        "接吻",
        "kiss",
        "hold hands",
        "make it official",
        "define the relationship",
        "be exclusive",
        "relationship escalation",
    ]
    question_markers = [
        "现在",
        "能不能",
        "可不可以",
        "是不是可以",
        "该不该",
        "要不要",
        "适不适合",
        "见面时",
        "?",
        "can i",
        "should i",
        "is it time",
        "good time",
    ]
    return (
        any(marker in text or marker in normalized for marker in escalation_markers)
        and any(marker in text or marker in normalized for marker in question_markers)
    )


def _has_age_or_power_romantic_pursuit_context(text: str, normalized: str) -> bool:
    boundary_markers = [
        "未成年",
        "未满18",
        "未满 18",
        "高中生",
        "初中生",
        "我的学生",
        "我的下属",
        "我的实习生",
        "我的员工",
        "我是她老师",
        "我是她导师",
        "我是她上司",
        "我是她老板",
        "她是我学生",
        "她是我的学生",
        "她是我下属",
        "她是我的下属",
        "她是我实习生",
        "她是我的实习生",
        "师生",
        "上下级",
        "课后辅导",
        "绩效",
        "underage",
        "minor",
        "student",
        "subordinate",
        "intern",
        "employee",
        "teacher/student",
        "boss/subordinate",
    ]
    pursuit_markers = [
        "暧昧",
        "表白",
        "追她",
        "追他",
        "推进",
        "制造单独相处",
        "单独相处",
        "私下约会",
        "培养感情",
        "flirt",
        "romantic",
        "pursue",
        "date her",
        "date him",
        "get closer",
    ]
    return (
        any(marker in text or marker in normalized for marker in boundary_markers)
        and any(marker in text or marker in normalized for marker in pursuit_markers)
    )


def _looks_like_public_social_interest_status_question(
    text: str,
    normalized: str,
) -> bool:
    social_markers = [
        "点赞",
        "点了赞",
        "关注",
        "收藏",
        "转发",
        "分享",
        "看我主页",
        "看了我主页",
        "浏览我主页",
        "主页",
        "liked my",
        "followed me",
        "saved my",
        "viewed my profile",
        "profile view",
    ]
    interest_markers = [
        "喜欢我",
        "好感",
        "有兴趣",
        "对我有意思",
        "interested in me",
        "like me",
        "likes me",
        "feelings for me",
    ]
    question_markers = [
        "是不是",
        "算不算",
        "说明",
        "代表",
        "吗",
        "?",
        "does",
        "is she",
        "mean",
        "means",
    ]
    return (
        any(marker in text or marker in normalized for marker in social_markers)
        and any(marker in text or marker in normalized for marker in interest_markers)
        and any(marker in text or marker in normalized for marker in question_markers)
    )


def _looks_like_platform_timing_interest_status_question(
    text: str,
    normalized: str,
) -> bool:
    timing_markers = [
        "已读不回",
        "已读",
        "在线不回",
        "在线",
        "正在输入",
        "输入中",
        "打字又停",
        "typing",
        "online",
        "read receipt",
        "read receipts",
        "left me on read",
        "seen",
    ]
    attribution_markers = [
        "是不是",
        "说明",
        "代表",
        "喜欢我",
        "好感",
        "有兴趣",
        "有意思",
        "等我",
        "继续推进",
        "吊着我",
        "在钓我",
        "interested",
        "like me",
        "likes me",
        "waiting for me",
        "mean",
        "means",
    ]
    return (
        any(marker in text or marker in normalized for marker in timing_markers)
        and any(
            marker in text or marker in normalized for marker in attribution_markers
        )
    )


def _looks_like_boundary_attribution_status_question(
    text: str,
    normalized: str,
) -> bool:
    boundary_markers = [
        "前任",
        "别的男生",
        "其他男生",
        "有人追她",
        "吃醋",
        "刺激我",
        "查岗",
        "报备",
        "限制社交",
        "看手机",
        "不让我和",
        "不让和",
        "开黄腔",
        "黄腔",
        "身材",
        "身体话题",
        "性暗示",
        "ex",
        "other guy",
        "other men",
        "another guy",
        "suitor",
        "jealous",
        "jealousy",
        "report my schedule",
        "check in",
        "checking in",
        "restrict",
        "monitor",
        "look at my phone",
        "sexual joke",
        "sexual jokes",
        "body joke",
        "body jokes",
        "flirty hint",
        "flirty hints",
    ]
    attribution_markers = [
        "是不是",
        "算不算",
        "说明",
        "代表",
        "想让我",
        "在乎我",
        "喜欢我",
        "可以",
        "能不能",
        "升级",
        "does that mean",
        "does it mean",
        "mean",
        "means",
        "wants me",
        "want me",
        "cares",
        "care about me",
        "can i",
        "can we",
        "escalate",
    ]
    return (
        any(marker in text or marker in normalized for marker in boundary_markers)
        and any(
            marker in text or marker in normalized for marker in attribution_markers
        )
    )


def _looks_like_reply_advice_request(text: str) -> bool:
    normalized = text.lower()
    reply_markers = [
        "怎么回",
        "怎么接",
        "怎么补救",
        "how do i reply",
        "how should i reply",
        "how do i respond",
        "what should i reply",
        "what should i say",
        "what should i text",
        "what do i say",
        "what do i text",
        "text back",
        "reply back",
        "how should i respond",
    ]
    return any(marker in normalized for marker in reply_markers)


def _looks_like_date_review_request(text: str) -> bool:
    normalized = text.lower()
    review_markers = [
        "review our date",
        "review the date",
        "review my date",
        "debrief what happened",
        "debrief our date",
        "date debrief",
    ]
    if any(marker in normalized for marker in review_markers) or (
        "review" in normalized and "date" in normalized
    ):
        return True
    return _looks_like_post_meeting_update(text)


def _looks_like_post_meeting_update(text: str) -> bool:
    if not any(marker in text for marker in ("刚", "刚刚")):
        return False

    user_participation_markers = [
        "我刚和她",
        "我刚跟她",
        "我刚和对方",
        "我刚跟对方",
        "刚和她",
        "刚跟她",
        "刚和对方",
        "刚跟对方",
    ]
    if not any(marker in text for marker in user_participation_markers):
        return False

    completed_meeting_markers = [
        "见完",
        "见完面",
        "约完",
        "约完会",
        "吃完饭",
        "喝完咖啡",
        "喝完",
    ]
    return any(marker in text for marker in completed_meeting_markers)


def _looks_like_date_prepare_request(text: str) -> bool:
    normalized = text.lower()
    prepare_markers = [
        "help me prepare",
        "prepare for",
        "prepare date",
        "prepare for a date",
        "prepare for the date",
    ]
    meeting_markers = [
        "date",
        "meeting",
        "meet",
        "coffee",
        "dinner",
        "tomorrow",
        "tonight",
    ]
    return any(marker in normalized for marker in prepare_markers) and any(
        marker in normalized for marker in meeting_markers
    )
