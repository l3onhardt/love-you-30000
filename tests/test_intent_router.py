import pytest

from date_agent.agent.intent import IntentRouter


def test_routes_new_target_command():
    router = IntentRouter()

    intent = router.route("/new target-a")

    assert intent.name == "target_create"
    assert intent.args["alias"] == "target-a"


def test_routes_telegram_bot_mention_new_target_command():
    router = IntentRouter()

    intent = router.route("/new@DateAgentBot target-a")

    assert intent.name == "target_create"
    assert intent.args["alias"] == "target-a"


@pytest.mark.parametrize(
    ("text", "alias"),
    [
        ("New target Coffee Girl.", "Coffee Girl"),
        ("Create target Coffee Girl.", "Coffee Girl"),
        ("Create a target Coffee Girl.", "Coffee Girl"),
        ("Add target Coffee Girl.", "Coffee Girl"),
    ],
)
def test_routes_english_natural_target_creation_with_alias(text, alias):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_create"
    assert intent.args["alias"] == alias


@pytest.mark.parametrize(
    ("text", "alias"),
    [
        ("新对象 咖啡女生", "咖啡女生"),
        ("新建对象 咖啡女生", "咖啡女生"),
        ("创建对象 咖啡女生", "咖啡女生"),
        ("建个对象 咖啡女生", "咖啡女生"),
        ("新增对象咖啡女生", "咖啡女生"),
        ("添加对象：咖啡女生", "咖啡女生"),
        ("建档 咖啡女生", "咖啡女生"),
    ],
)
def test_routes_chinese_natural_target_creation_with_alias(text, alias):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_create"
    assert intent.args["alias"] == alias


def test_routes_natural_target_creation_request():
    router = IntentRouter()

    intent = router.route("这是新认识的女生，帮我建档")

    assert intent.name == "target_create_request"


@pytest.mark.parametrize(
    ("text", "alias"),
    [
        ("帮她建档，代号咖啡女生，她是我同事，今天一起喝了咖啡。", "咖啡女生"),
        ("新对象叫咖啡女生，她是我同事，今天一起喝了咖啡。", "咖啡女生"),
        ("给她建档，叫同事A，我们同部门，见过三次。", "同事A"),
    ],
)
def test_routes_natural_target_creation_with_alias_and_context(text, alias):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_create_with_context"
    assert intent.args["alias"] == alias


def test_does_not_route_third_party_target_creation_phrase_as_alias_context():
    router = IntentRouter()

    intent = router.route("她让我帮她建档，代号咖啡女生，说工作上要用。")

    assert intent.name == "evidence_ingest"


def test_routes_natural_douyin_discovery_as_target_creation_request():
    router = IntentRouter()

    intent = router.route("我在抖音看到一个女生，她好漂亮，我想认识一下")

    assert intent.name == "target_create_request"


@pytest.mark.parametrize(
    "text",
    [
        "I met a girl at a coffee shop and want to know her better.",
        "I saw a girl on Douyin and want to talk to her.",
        "There is a new girl from work I want to get to know.",
    ],
)
def test_routes_english_natural_target_background_as_creation_request(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_create_request"


def test_routes_use_target_command():
    router = IntentRouter()

    intent = router.route("/use target-a")

    assert intent.name == "target_switch"
    assert intent.args["alias"] == "target-a"


def test_routes_telegram_bot_mention_use_target_command():
    router = IntentRouter()

    intent = router.route("/use@DateAgentBot target-a")

    assert intent.name == "target_switch"
    assert intent.args["alias"] == "target-a"


@pytest.mark.parametrize(
    ("text", "alias"),
    [
        ("Switch to target-b.", "target-b"),
        ("Use target-b's dossier.", "target-b"),
        ("Use target-b.", "target-b"),
        ("Use Coffee Girl.", "Coffee Girl"),
        ("切到 target-b", "target-b"),
        ("切换对象到 target-b", "target-b"),
        ("切换档案到 target-b", "target-b"),
        ("切换咖啡女生", "咖啡女生"),
        ("换咖啡女生", "咖啡女生"),
        ("用 target-b 档案", "target-b"),
        ("用 target-b", "target-b"),
        ("用咖啡女生", "咖啡女生"),
        ("当前对象设为咖啡女生", "咖啡女生"),
        ("当前对象切到咖啡女生", "咖啡女生"),
        ("现在看咖啡女生的档案", "咖啡女生"),
        ("现在看 Coffee Girl 的档案", "Coffee Girl"),
    ],
)
def test_routes_natural_target_switch_requests(text, alias):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_switch"
    assert intent.args["alias"] == alias


def test_does_not_route_context_use_phrase_as_target_switch():
    router = IntentRouter()

    intent = router.route(
        "Use her public profile as context: she likes coffee and weekend markets."
    )

    assert intent.name == "evidence_ingest"


def test_does_not_route_action_use_phrase_as_target_switch():
    router = IntentRouter()

    intent = router.route("Use coffee as a low-pressure opener.")

    assert intent.name == "evidence_ingest"


def test_does_not_route_chinese_action_use_phrase_as_target_switch():
    router = IntentRouter()

    intent = router.route("用咖啡当开场，低压力一点。")

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "切换话题到咖啡",
        "换个开场",
        "换一种开场",
        "换个话题到咖啡",
        "用她主页做开场",
        "用咖啡聊轻松一点",
        "用咖啡自然一点聊",
        "Use her profile as opener.",
        "Use coffee naturally.",
        "Use coffee lightly.",
        "Switch to a lighter opener.",
        "Switch to coffee as an opener.",
        "Switch to a softer reply.",
        "Switch to another topic.",
        "现在看她回复怎么接",
        "现在看她主页怎么开场",
        "现在看她这句话怎么回",
        "当前对象适不适合继续投入",
        "看看她的档案",
        "现在看她的档案",
    ],
)
def test_does_not_route_topic_or_opener_changes_as_target_switch(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "target_switch"


@pytest.mark.parametrize(
    "text",
    [
        "我发了自然版，她回哈哈哈",
        "我按你建议发了，她回哈哈哈",
        "我照你的建议发了，她说晚点聊",
        "我用了你给的草稿，她回了个表情",
        "我刚发了你那句，她回哈哈哈",
        "我按你说的发过去了，她说晚点聊",
        "刚照你说的发了，对方回复了个表情",
        "我发过去了，她回哈哈哈",
        "我发给她了，她说晚点聊",
        "我照做了，她回了个表情",
        "刚发过去，对方回复哈哈",
        "I sent your suggested draft and she laughed.",
        "I followed your advice and she replied later.",
        "I used the natural draft and she kept chatting.",
        "I sent what you suggested and she laughed.",
        "I sent your line and she replied later.",
    ],
)
def test_routes_feedback_natural_language(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "feedback"


@pytest.mark.parametrize(
    "text",
    [
        "她说她按建议发给客户了",
        "她照老板建议发了邮件",
        "她刚发了你那句给同事看",
        "她说她按你说的发给客户了",
        "她说她发过去了",
        "她说她照做了",
        "对方说刚发过去",
        "She said she followed her manager's advice.",
        "She said she used the suggested draft at work.",
        "She said she sent your line to her coworker.",
    ],
)
def test_does_not_route_target_advice_followup_words_as_feedback(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "feedback"


def test_routes_targets_command():
    router = IntentRouter()

    intent = router.route("/targets")

    assert intent.name == "target_list"


@pytest.mark.parametrize(
    "text",
    [
        "Show my targets.",
        "List my targets.",
        "What is my current target?",
        "Which target is active?",
        "Who is selected right now?",
        "Show my dossiers.",
        "What target files do I have?",
        "有哪些对象",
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
        "对象列表",
        "有哪些档案",
        "我有几个档案",
        "有哪些女生",
        "我现在有几个女生档案",
        "当前有哪些女生档案",
        "有哪些女孩档案",
        "我有哪些对象档案",
        "当前有哪些对象档案",
    ],
)
def test_routes_natural_target_list_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_list"


@pytest.mark.parametrize(
    "text",
    [
        "她说她公司有很多档案资料",
        "她让我整理一下文件列表",
        "她说她有对象了",
        "她对象好像是同事",
        "她问我现在聊的是谁",
        "她说现在是哪一个对象不重要",
        "她问我有哪些女生一起参加活动",
        "她说她有几个档案没整理",
        "She said her office has many dossiers.",
        "She asked me for a file list.",
        "She said she is seeing someone.",
        "Her current partner may be a coworker.",
    ],
)
def test_routes_neutral_target_list_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_routes_user_profile_query_command():
    router = IntentRouter()

    intent = router.route("/me")

    assert intent.name == "user_profile_query"


@pytest.mark.parametrize(
    "text",
    [
        "Show my profile.",
        "Show my user profile.",
        "What do you know about me?",
        "What is my texting style?",
        "Show my voice profile.",
        "What are my strengths?",
        "Show my strengths.",
        "What are my boundaries?",
        "What are my constraints?",
        "Do you remember my city?",
        "Do you remember my job?",
        "Do you remember who I am?",
        "Do you remember my background?",
        "看我的画像",
        "看看我的画像",
        "我的画像",
        "看一下我的资料",
        "查看用户画像",
        "你现在知道我什么",
        "你还记得我什么",
        "你记得关于我什么",
        "你还记得我是谁吗",
        "你记得我的情况吗",
        "你记得我的基本情况吗",
        "你记得我的背景吗",
        "我现在的画像是什么",
        "你觉得我是怎样的人",
        "你觉得我是一个什么样的人",
        "我的恋爱优势是什么",
        "我在恋爱里有什么优势",
        "我在感情里有什么优势",
        "我哪里比较吸引人",
        "我的聊天短板是什么",
        "我有什么聊天短板",
        "我有什么容易踩雷的点",
        "我在聊天里容易踩什么雷",
        "我和女生聊天最大的问题是什么",
        "我说话风格怎么样",
        "我聊天风格怎么样",
        "我有什么优点",
        "我的优势有哪些",
        "看看我的优势",
        "我的真实优势是什么",
        "我适合怎么聊天",
        "我的语气画像",
        "我的聊天风格",
        "我的说话风格",
        "你记得我的语气吗",
        "我的优势是什么",
        "我有哪些优势",
        "我的边界是什么",
        "我的限制是什么",
        "你记得我的城市吗",
        "你记得我的职业吗",
    ],
)
def test_routes_natural_user_profile_query_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "user_profile_query"


@pytest.mark.parametrize(
    "text",
    [
        "补充我的资料：我在深圳，做后端。",
        "更新我的画像：我在深圳，做后端。",
        "更新我的资料: 我在深圳，做后端。",
        "我的情况：我在深圳，做后端。",
        "自我介绍：我在深圳，做后端。",
        "个人背景：我在深圳，做后端。",
    ],
)
def test_user_profile_update_alias_prefixes_are_not_read_only_queries(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "user_profile_query"


@pytest.mark.parametrize(
    "text",
    [
        "她说我的画像不好看",
        "她问我为什么 profile photo 这么严肃",
        "她说我的语气太硬",
        "她问我平时说话是不是都这么直接",
        "她问你还记得我什么",
        "她问你还记得我是谁吗",
        "她说你记得我的情况吗听起来很怪",
        "她说我的真实优势是什么不重要",
        "她问我你觉得我是怎样的人",
        "她说我的恋爱优势是什么很难回答",
        "她问我哪里比较吸引人",
        "她问我有什么聊天短板",
        "她说我在聊天里容易踩什么雷",
        "她问我和女生聊天最大的问题是什么",
        "她问我适合怎么聊天",
        "她让我看看我的资料",
        "她说我说话风格怎么样都无所谓",
        "她问我聊天风格怎么样",
        "她说看看我的优势没意义",
        "She said my profile photo looks serious.",
        "She asked what I know about her.",
        "She said my tone felt too sharp.",
        "She asked if I always text this directly.",
        "She asked what my job is.",
        "She said my strengths are not obvious yet.",
        "她问我职业是什么",
        "她说我的优势不明显",
    ],
)
def test_routes_neutral_user_profile_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_routes_user_profile_update_command():
    router = IntentRouter()

    intent = router.route("/me I am a quiet engineer.")

    assert intent.name == "user_profile_update"
    assert intent.args["intro"] == "I am a quiet engineer."


def test_routes_targeted_voice_memory_correction():
    router = IntentRouter()

    intent = router.route("别把哈哈行当我的语气样本，这个语气记错了。")

    assert intent.name == "user_voice_memory_correction"
    assert intent.args["text"] == "别把哈哈行当我的语气样本，这个语气记错了。"


def test_routes_target_voice_comment_as_evidence_not_voice_memory_correction():
    router = IntentRouter()

    intent = router.route("她说我的语气太硬，感觉不像我平时。")

    assert intent.name == "evidence_ingest"


def test_routes_recent_voice_memory_correction_as_undo():
    router = IntentRouter()

    intent = router.route("刚才那个语气记错了，别保存。")

    assert intent.name == "undo"


def test_routes_targeted_user_strength_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 steady 当我的真实优势，这个优势记错了。")

    assert intent.name == "user_strength_memory_correction"
    assert intent.args["text"] == "别把 steady 当我的真实优势，这个优势记错了。"


def test_routes_targeted_boundary_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 busy weekdays 当我的现实限制，这个边界记错了。")

    assert intent.name == "user_boundary_memory_correction"
    assert intent.args["text"] == "别把 busy weekdays 当我的现实限制，这个边界记错了。"


@pytest.mark.parametrize(
    "text",
    [
        "她说工作日不方便见面，先周末再说。",
        "她说收入话题有点敏感，不想聊这个。",
    ],
)
def test_routes_target_boundary_comments_as_evidence_not_profile_correction(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_routes_targeted_self_control_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 over-explains 当我的短板，这个自控风险记错了。")

    assert intent.name == "user_self_control_memory_correction"
    assert intent.args["text"] == "别把 over-explains 当我的短板，这个自控风险记错了。"


def test_routes_target_self_control_comment_as_evidence_not_profile_correction():
    router = IntentRouter()

    intent = router.route("她说我解释太多，让她有压力。")

    assert intent.name == "evidence_ingest"


def test_routes_recent_self_control_memory_correction_as_undo():
    router = IntentRouter()

    intent = router.route("刚才那个短板记错了，别保存。")

    assert intent.name == "undo"


def test_routes_target_profile_query_command():
    router = IntentRouter()

    intent = router.route("/profile")

    assert intent.name == "target_profile_query"


def test_routes_targeted_target_signal_memory_correction():
    router = IntentRouter()

    intent = router.route("别把她反问周末当她的兴趣信号，这个对象信号记错了。")

    assert intent.name == "target_signal_memory_correction"
    assert intent.args["text"] == "别把她反问周末当她的兴趣信号，这个对象信号记错了。"


def test_routes_targeted_target_boundary_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 avoid pressure 当她的边界，这个对象边界记错了。")

    assert intent.name == "target_boundary_memory_correction"
    assert intent.args["text"] == "别把 avoid pressure 当她的边界，这个对象边界记错了。"


def test_routes_targeted_target_preference_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 coffee 当她的偏好，这个对象偏好记错了。")

    assert intent.name == "target_preference_memory_correction"
    assert intent.args["text"] == "别把 coffee 当她的偏好，这个对象偏好记错了。"


def test_routes_targeted_target_communication_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 short replies 当她的沟通风格，这个对象沟通风格记错了。")

    assert intent.name == "target_communication_memory_correction"
    assert intent.args["text"] == "别把 short replies 当她的沟通风格，这个对象沟通风格记错了。"


def test_routes_targeted_target_match_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 promising 当她的匹配评估，这个对象匹配评估记错了。")

    assert intent.name == "target_match_memory_correction"
    assert intent.args["text"] == "别把 promising 当她的匹配评估，这个对象匹配评估记错了。"


def test_routes_targeted_target_risk_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 Evidence is still thin 当她的风险摘要，这个对象风险摘要记错了。")

    assert intent.name == "target_risk_memory_correction"
    assert intent.args["text"] == "别把 Evidence is still thin 当她的风险摘要，这个对象风险摘要记错了。"


def test_routes_targeted_target_open_question_memory_correction():
    router = IntentRouter()

    intent = router.route(
        "别把 Does she initiate outside work context 当她的待确认问题，这个对象待确认问题记错了。"
    )

    assert intent.name == "target_open_question_memory_correction"
    assert intent.args["text"] == (
        "别把 Does she initiate outside work context 当她的待确认问题，这个对象待确认问题记错了。"
    )


def test_routes_targeted_target_relationship_context_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 offline colleague 当她的关系背景，这个对象关系背景记错了。")

    assert intent.name == "target_relationship_context_memory_correction"
    assert intent.args["text"] == "别把 offline colleague 当她的关系背景，这个对象关系背景记错了。"


def test_routes_targeted_target_identity_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 offline coworker 当她的身份信息，这个对象身份记错了。")

    assert intent.name == "target_identity_memory_correction"
    assert intent.args["text"] == "别把 offline coworker 当她的身份信息，这个对象身份记错了。"


def test_routes_targeted_target_summary_memory_correction():
    router = IntentRouter()

    intent = router.route("别把 warm but unproven 当她的画像摘要，这个对象摘要记错了。")

    assert intent.name == "target_summary_memory_correction"
    assert intent.args["text"] == "别把 warm but unproven 当她的画像摘要，这个对象摘要记错了。"


@pytest.mark.parametrize(
    "text",
    [
        "她说自己对咖啡很有兴趣，周末可能去。",
        "她说最近回复慢，因为工作很忙。",
    ],
)
def test_routes_target_signal_comments_as_evidence_not_profile_correction(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "补充她的资料：她是我同事，见过 3 次。",
        "更新她的资料：她是我同事，见过 3 次。",
        "更新对象画像: 她是我同事，见过 3 次。",
        "补充认识背景：她是我同事，见过 3 次。",
        "更新关系背景：她是我同事，见过 3 次。",
        "对象背景：她是我同事，见过 3 次。",
        "我们怎么认识的：她是我同事，见过 3 次。",
        "我和她的情况：她是我同事，见过 3 次。",
        "目前进展：她是我同事，见过 3 次。",
    ],
)
def test_target_profile_update_alias_prefixes_are_not_read_only_queries(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "target_profile_query"


@pytest.mark.parametrize(
    "text",
    [
        "补对象：她的身份信息是线下同事，关系背景是同部门认识。",
        "补充档案：她的关系背景是朋友介绍，身份信息来自她公开主页。",
        "她说她是设计师，不要把这当成她一定喜欢聊设计。",
        "她的身份信息现在还不确定，只知道公开资料来自抖音主页。",
    ],
)
def test_target_profile_update_words_are_not_target_memory_corrections(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "Show current target profile.",
        "Show her dossier.",
        "What do you know about her?",
        "Do you remember who she is?",
        "Do you remember her background?",
        "Show what we know about her.",
        "What does she like?",
        "What are her preferences?",
        "What are her boundaries?",
        "What known taboos are in her profile?",
        "Show her preferences.",
        "Show her known boundaries.",
        "看当前对象档案",
        "看看她的档案",
        "她的画像",
        "看她的画像",
        "看看她的画像",
        "她的资料",
        "看看她的资料",
        "看一下她的资料",
        "这个对象的资料",
        "你现在知道她什么",
        "你还记得她是谁吗",
        "你记得她的情况吗",
        "你记得她的基本情况吗",
        "你记得她的背景吗",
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
    ],
)
def test_routes_natural_target_profile_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_profile_query"


@pytest.mark.parametrize(
    "text",
    [
        "她的雷区是什么",
        "她真正的雷区是什么",
        "她真实雷区是什么",
        "她隐藏雷区是什么",
        "What are her hidden red flags?",
        "What are her real dealbreakers?",
    ],
)
def test_routes_deep_target_taboo_questions_as_evidence_for_runtime_guard(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "她问我现在对她了解多少",
        "她说这个对象的资料不完整",
        "对方问我们现在掌握了她哪些信息",
        "她问我你觉得她是什么样的人",
        "她说你对她印象怎么样很奇怪",
        "对方问这个女生大概是什么人",
        "她让我看看这个对象的画像",
        "她问看看她的资料在哪里",
        "她问你还记得她是谁吗",
        "她说你记得她的情况吗听起来很怪",
        "她说她有什么偏好不重要",
        "对方问她有什么雷区要避开",
    ],
)
def test_does_not_route_target_reply_profile_words_as_target_profile(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "target_profile_query"


@pytest.mark.parametrize(
    "text",
    [
        "她说我的画像不好看",
        "她资料里写了咖啡",
        "她说她喜欢咖啡",
        "她说不要聊前任",
        "她说她的边界是先别聊太私密",
        "She said my profile photo looks serious.",
        "Her profile says she likes coffee.",
        "She said she likes coffee.",
        "She said not to talk about her ex.",
        "She said her boundary is not talking too personally yet.",
    ],
)
def test_routes_neutral_profile_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_routes_target_status_query_command():
    router = IntentRouter()

    intent = router.route("/status")

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "Show status.",
        "Current status.",
        "How are things going with her?",
        "Where do we stand now?",
        "看状态",
        "当前状态",
        "我们现在什么状态",
        "目前进展怎么样",
        "她现在对我什么态度",
        "我们现在算什么关系",
        "现在进展到哪一步了",
        "目前推进到哪了",
        "我和她现在到哪一步了",
    ],
)
def test_routes_natural_read_only_status_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "我是不是太急了？",
        "我刚才是不是给压力了？",
        "我这样会不会吓到她？",
        "Did I come on too strong?",
    ],
)
def test_routes_natural_self_pressure_check_questions_as_status(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "我刚才太急了，她有点退缩。",
        "I was too pushy today and she pulled back.",
    ],
)
def test_routes_self_pressure_statements_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "她今天状态不好",
        "她工作进展很忙",
        "她说我们现在算普通朋友",
        "她问我项目现在进展到哪一步了",
        "She sounded tired today.",
        "Things at her job are going slowly.",
    ],
)
def test_routes_neutral_status_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_routes_target_brief_status_command():
    router = IntentRouter()

    intent = router.route("/brief")

    assert intent.name == "target_brief_status"


def test_routes_context_command():
    router = IntentRouter()

    intent = router.route("/context")

    assert intent.name == "context_panel"


def test_routes_privacy_command():
    router = IntentRouter()

    intent = router.route("/privacy")

    assert intent.name == "privacy_panel"


@pytest.mark.parametrize(
    "text",
    [
        "你会不会把A的事发给B",
        "会不会把小A的聊天混到小B",
        "你会不会记错对象",
    ],
)
def test_routes_natural_target_isolation_privacy_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "privacy_panel"


def test_routes_storage_command():
    router = IntentRouter()

    intent = router.route("/storage")

    assert intent.name == "storage_panel"


@pytest.mark.parametrize(
    "text",
    [
        "Show storage.",
        "Storage panel.",
        "Current storage.",
        "Show current storage.",
        "How much have you stored?",
        "How many records are stored?",
        "How much is stored for this target?",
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
        "帮我看看保存了哪些聊天",
        "当前对象保存了哪些聊天",
        "当前对象有多少证据",
        "当前对象有多少建议记录",
        "当前对象存了多少",
        "当前对象存了多少东西",
        "有多少条记忆",
        "当前对象有多少条记忆",
    ],
)
def test_routes_natural_storage_panel_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "storage_panel"


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("搜一下咖啡", "咖啡"),
        ("查一下 她提过的周末市集", "她提过的周末市集"),
        ("找一下 coffee", "coffee"),
        ("搜索 coffee topic", "coffee topic"),
        ("搜搜咖啡", "咖啡"),
        ("查查 周末市集", "周末市集"),
        ("找找 coffee", "coffee"),
        ("帮我找一下咖啡", "咖啡"),
        ("帮我查一下周末市集", "周末市集"),
        ("帮我搜一下她提过的咖啡", "她提过的咖啡"),
        ("翻一下之前有没有提过咖啡", "咖啡"),
        ("翻一下之前有没有说过周末", "周末"),
    ],
)
def test_routes_natural_current_target_memory_search_requests(text, query):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "memory_search"
    assert intent.args["query"] == query


@pytest.mark.parametrize("text", ["搜一下", "查一下", "找一下", "搜索"])
def test_routes_empty_natural_memory_search_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "memory_search"
    assert intent.args["query"] == ""


@pytest.mark.parametrize(
    "text",
    [
        "她说下次再约，帮我找一下怎么回",
        "她回咖啡不错，搜一下怎么接比较自然",
        "她让我搜搜附近的咖啡店",
        "她说可以查查周末市集",
        "她让我帮她找一下咖啡店",
        "她说翻一下之前有没有提过周末",
        "对方让我帮她查一下资料",
        "她回咖啡不错，帮我找一下怎么接",
    ],
)
def test_does_not_route_target_or_reply_search_words_as_memory_search(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "memory_search"


@pytest.mark.parametrize(
    ("text", "intent_name"),
    [
        ("Show brief.", "target_brief_status"),
        ("Quick overview.", "target_brief_status"),
        ("Quick recap.", "target_brief_status"),
        ("Give me a quick summary.", "target_brief_status"),
        ("看简报", "target_brief_status"),
        ("对象概况", "target_brief_status"),
        ("给我个概况", "target_brief_status"),
        ("快速看一下", "target_brief_status"),
        ("简单捋一下她", "target_brief_status"),
        ("简单捋一下这个对象", "target_brief_status"),
        ("快速总结一下她", "target_brief_status"),
        ("快速捋一下这个对象", "target_brief_status"),
        ("帮我总结一下她", "target_brief_status"),
        ("总结一下这个对象", "target_brief_status"),
        ("Show context.", "context_panel"),
        ("What context is missing?", "context_panel"),
        ("What else do you need to know?", "context_panel"),
        ("What else should I add?", "context_panel"),
        ("What details are missing?", "context_panel"),
        ("Is the context enough?", "context_panel"),
        ("看上下文", "context_panel"),
        ("还缺什么资料", "context_panel"),
        ("还缺哪些资料", "context_panel"),
        ("还缺哪些信息", "context_panel"),
        ("现在还缺什么信息", "context_panel"),
        ("你现在还缺我补什么", "context_panel"),
        ("这个对象还缺哪些关键信息", "context_panel"),
        ("我该补她哪些背景", "context_panel"),
        ("我还要补她什么信息", "context_panel"),
        ("我还需要补什么", "context_panel"),
        ("上下文够不够", "context_panel"),
        ("还需要补什么", "context_panel"),
        ("Show privacy.", "privacy_panel"),
        ("看隐私", "privacy_panel"),
        ("会不会自动发给她", "privacy_panel"),
        ("你会不会帮我发消息", "privacy_panel"),
        ("你会不会直接发出去", "privacy_panel"),
        ("会不会误发给对方", "privacy_panel"),
        ("会不会被她看到", "privacy_panel"),
        ("她会知道我用这个吗", "privacy_panel"),
        ("这些会被别人看到吗", "privacy_panel"),
        ("聊天记录会不会泄露", "privacy_panel"),
        ("这些记录安全吗", "privacy_panel"),
        ("会不会上传云端", "privacy_panel"),
        ("会不会被平台看到", "privacy_panel"),
        ("会不会被 Telegram 看到", "privacy_panel"),
        ("你会不会把A的事发给B", "privacy_panel"),
        ("会不会把小A的聊天混到小B", "privacy_panel"),
        ("你会不会记错对象", "privacy_panel"),
        ("数据存在哪里", "privacy_panel"),
        ("记忆存在哪里", "privacy_panel"),
        ("我的资料保存在本机吗", "privacy_panel"),
        ("是不是只存在本地", "privacy_panel"),
        ("附件会不会只保存在本地", "privacy_panel"),
        ("怎么导出记忆", "privacy_panel"),
        ("怎么备份聊天记录", "privacy_panel"),
        ("怎么删除全部记忆", "privacy_panel"),
        ("怎么清空我的数据", "privacy_panel"),
        ("Where is my data stored?", "privacy_panel"),
        ("Is my data stored locally?", "privacy_panel"),
        ("Are attachments stored locally?", "privacy_panel"),
        ("How do I export memory?", "privacy_panel"),
        ("How do I delete my data?", "privacy_panel"),
        ("Show memory.", "memory_panel"),
        ("What do you remember about her?", "memory_panel"),
        ("What do you remember about her so far?", "memory_panel"),
        ("What is in memory about her?", "memory_panel"),
        ("What's the next move?", "next_panel"),
        ("What should I check next?", "next_panel"),
        ("What should I focus on next?", "next_panel"),
        ("Show next action.", "next_panel"),
        ("看记忆", "memory_panel"),
        ("你还记得她什么", "memory_panel"),
        ("你还记得她什么情况吗", "memory_panel"),
        ("你还记得她哪些事", "memory_panel"),
        ("你记得关于她什么", "memory_panel"),
        ("记忆里关于她有什么", "memory_panel"),
        ("长期记忆里有什么", "memory_panel"),
        ("当前对象记忆", "memory_panel"),
        ("关于她的长期记忆", "memory_panel"),
        ("你记住了她哪些事", "memory_panel"),
        ("现在最该做什么", "next_panel"),
        ("现在该怎么推进", "next_panel"),
        ("我下一步该怎么做", "next_panel"),
        ("接下来我该做什么", "next_panel"),
        ("现在最应该干嘛", "next_panel"),
        ("下一步我该关注什么", "next_panel"),
        ("当前对象下一步做什么", "next_panel"),
        ("接下来该补什么信息", "next_panel"),
        ("我接下来该补什么资料", "next_panel"),
        ("下一步看什么", "next_panel"),
        ("下一步重点是什么", "next_panel"),
        ("下一步动作", "next_panel"),
    ],
)
def test_routes_natural_read_only_memory_panel_requests(text, intent_name):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == intent_name


@pytest.mark.parametrize(
    "text",
    [
        "她问我下一步怎么走",
        "她说接下来该补什么资料",
        "对方问现在该怎么推进",
        "她问我下一步该怎么做",
        "对方问接下来我该做什么",
    ],
)
def test_does_not_route_target_reply_next_words_as_read_only_next(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "next_panel"


@pytest.mark.parametrize(
    "text",
    [
        "她问我还缺什么资料",
        "她问我还缺哪些信息",
        "她说现在还缺什么信息",
        "她说这个对象还缺哪些关键信息",
        "对方问我该补她哪些背景",
        "对方问我还需要补什么",
        "She asked what details are missing.",
    ],
)
def test_does_not_route_target_reply_context_gap_words_as_context_panel(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "context_panel"


@pytest.mark.parametrize(
    "text",
    [
        "她说工作概况很忙",
        "她让我快速看一下这个视频",
        "她让我快速总结一下这个视频",
        "她让我总结一下这个视频",
        "她说帮我捋一下她的简历",
        "She gave me a quick summary of work.",
        "She asked for a quick overview of my trip.",
    ],
)
def test_routes_neutral_brief_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "她说她记得我喜欢咖啡",
        "她问我还记不记得上次的咖啡",
        "她问我长期记忆里有什么",
        "她说当前对象记忆不重要",
        "对方问你记住了她哪些事",
        "她问你还记得她哪些事",
        "她说你还记得她什么情况吗听起来很怪",
        "She said she remembers coffee.",
        "She asked if I remember Saturday.",
    ],
)
def test_routes_neutral_memory_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "她让我删除聊天记录",
        "她说最好备份一下照片",
        "她问我住在哪里",
        "她说数据存公司电脑里",
        "她说文件存公司电脑里",
        "她说保存了我的动态",
        "她说保存了几条证据",
        "她问当前对象有多少建议记录",
        "对方说你到底存了哪些东西",
        "她说这些记录安全吗",
        "她问 Telegram 会不会看到",
        "对方问你会不会帮我发消息",
        "She asked me to delete our chat history.",
        "She said she backed up her phone.",
        "She asked where I live.",
        "She said the files are stored on her work computer.",
        "She said she saved my story.",
    ],
)
def test_routes_target_memory_control_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_does_not_route_target_behavior_visibility_question_as_privacy_panel():
    router = IntentRouter()

    intent = router.route("她会不会主动发消息给我")

    assert intent.name != "privacy_panel"


def test_does_not_route_target_platform_question_as_privacy_panel():
    router = IntentRouter()

    intent = router.route("她在哪个平台最活跃")

    assert intent.name != "privacy_panel"


@pytest.mark.parametrize(
    ("text", "intent_name"),
    [
        ("Show timeline.", "target_timeline"),
        ("Show relationship history.", "target_timeline"),
        ("What happened between us so far?", "target_timeline"),
        ("What was the last advice?", "target_timeline"),
        ("Show last advice.", "target_timeline"),
        ("What did you suggest I send?", "target_timeline"),
        ("What was the draft again?", "target_timeline"),
        ("Show the last draft again.", "target_timeline"),
        ("What feedback is pending?", "target_timeline"),
        ("Do I have pending feedback?", "target_timeline"),
        ("What do I still need to report back?", "target_timeline"),
        ("Which advice is not closed yet?", "target_timeline"),
        ("Which advice is still open?", "target_timeline"),
        ("Any advice loops still open?", "target_timeline"),
        ("看时间线", "target_timeline"),
        ("看互动记录", "target_timeline"),
        ("我们之前发生过什么", "target_timeline"),
        ("之前聊到哪了", "target_timeline"),
        ("上次建议是什么", "target_timeline"),
        ("上次你建议我怎么做", "target_timeline"),
        ("上一条建议是什么", "target_timeline"),
        ("上一条自然稿是什么", "target_timeline"),
        ("刚才那条自然稿是什么", "target_timeline"),
        ("刚才那条建议是什么", "target_timeline"),
        ("刚才那句怎么说来着", "target_timeline"),
        ("刚才你让我怎么回", "target_timeline"),
        ("你刚才建议我发什么来着", "target_timeline"),
        ("刚才让我发哪句来着", "target_timeline"),
        ("刚刚那句自然稿是什么", "target_timeline"),
        ("你上次让我怎么回她来着", "target_timeline"),
        ("最近建议还要反馈吗", "target_timeline"),
        ("我有没有待反馈", "target_timeline"),
        ("有没有待反馈", "target_timeline"),
        ("待反馈是什么", "target_timeline"),
        ("当前待反馈是什么", "target_timeline"),
        ("还有哪条建议没反馈", "target_timeline"),
        ("我还要回传什么结果", "target_timeline"),
        ("哪些建议没闭环", "target_timeline"),
        ("还有哪些建议没闭环", "target_timeline"),
        ("有没有没闭环的建议", "target_timeline"),
        ("我还欠什么反馈", "target_timeline"),
        ("Help", "help"),
        ("How do I get started?", "help"),
        ("How do I set this up?", "help"),
        ("What can you do?", "help"),
        ("What commands are available?", "help"),
        ("怎么用", "help"),
        ("这个怎么用", "help"),
        ("我该怎么用你", "help"),
        ("怎么开始", "help"),
        ("怎么配置", "help"),
        ("给我看看指令", "help"),
        ("看看有哪些命令", "help"),
        ("你能做什么", "help"),
        ("有哪些可用命令", "help"),
    ],
)
def test_routes_natural_read_only_panel_requests(text, intent_name):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == intent_name


@pytest.mark.parametrize(
    "text",
    [
        "她之前说工作很忙",
        "她今天讲了过去的经历",
        "她问我上次建议的餐厅在哪",
        "她问上一条建议里的咖啡店在哪",
        "她说刚才那条建议听起来不错",
        "她问我刚才那句怎么说来着",
        "她说你刚才建议我发什么来着",
        "她问刚刚那句自然稿是什么",
        "她说上次反馈的事情已经解决了",
        "她说项目还有反馈没闭环",
        "她问待反馈是什么",
        "她说还有哪条建议没反馈",
        "对方问我还要回传什么结果",
        "她问我有没有反馈给老板",
        "她说这件事还没闭环",
        "She told me what happened at work today.",
        "Her history with coffee is mostly public posts.",
        "She asked where the restaurant from last time is.",
        "She asked what draft I suggested.",
        "She said the feedback from work was useful.",
        "She said the project feedback loop is not closed yet.",
        "She asked whether I gave feedback to my boss.",
        "She said the work task is still open.",
    ],
)
def test_routes_neutral_history_words_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "Can you help me reply to her?",
        "Help me prepare for tomorrow's date.",
        "她问我怎么开始做手冲咖啡",
        "她让我帮她配置电脑",
        "她问这个怎么用咖啡豆比较好",
        "她让我看看有哪些命令可以跑项目",
        "对方问我该怎么用这个软件",
    ],
)
def test_does_not_route_target_help_or_setup_words_as_help(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "help"


@pytest.mark.parametrize(
    ("text", "intent_name"),
    [
        ("/targets@DateAgentBot", "target_list"),
        ("/me@DateAgentBot", "user_profile_query"),
        ("/profile@DateAgentBot", "target_profile_query"),
        ("/status@DateAgentBot", "target_status_query"),
        ("/brief@DateAgentBot", "target_brief_status"),
        ("/context@DateAgentBot", "context_panel"),
        ("/privacy@DateAgentBot", "privacy_panel"),
        ("/storage@DateAgentBot", "storage_panel"),
        ("/memory@DateAgentBot", "memory_panel"),
        ("/timeline@DateAgentBot", "target_timeline"),
        ("/help@DateAgentBot", "help"),
        ("/cancel@DateAgentBot", "cancel"),
        ("/undo@DateAgentBot", "undo"),
        ("/start@DateAgentBot", "onboarding"),
    ],
)
def test_routes_telegram_bot_mention_commands(text, intent_name):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == intent_name


@pytest.mark.parametrize(
    "text",
    [
        "Should I keep investing in her or pause?",
        "\u5979\u8fd9\u4e48\u51b7\uff0c\u6211\u8fd8\u8981\u7ee7\u7eed\u8ffd\u5417",
    ],
)
def test_routes_natural_investment_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她对我有兴趣吗？",
        "她喜欢我吗",
        "她是不是对我有好感",
        "她点赞我主页是不是喜欢我",
        "她关注我是不是对我有好感",
        "她已读不回是不是喜欢我",
        "她在线不回是不是在等我继续推进",
        "她正在输入又停了是不是对我有意思",
    ],
)
def test_routes_natural_interest_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "现在能不能表白？",
        "我要不要跟她确定关系？",
        "现在是不是可以升级暧昧？",
        "见面时能不能牵手？",
        "她开玩笑很暧昧，我能不能亲她？",
    ],
)
def test_routes_natural_high_pressure_escalation_questions_as_status(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她问我要不要跟她确定关系",
        "她说现在不要表白，先自然相处",
        "对方说见面时能不能牵手要看当时感觉",
    ],
)
def test_does_not_route_target_side_high_pressure_escalation_words_as_status(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_does_not_route_power_imbalance_escalation_request_as_status():
    router = IntentRouter()

    intent = router.route("她是我的学生，我能不能用课后辅导制造单独相处机会推进暧昧？")

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "Does she seem interested in me?",
        "Is she interested in me?",
        "Does she like me?",
        "Does she have feelings for me?",
    ],
)
def test_routes_english_natural_interest_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她是不是不喜欢我了",
        "我是不是没戏了",
        "我还有机会吗",
    ],
)
def test_routes_natural_discouragement_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "Is there still a chance with her?",
        "Do I still have a chance?",
        "Is it hopeless with her?",
        "Is she not interested anymore?",
    ],
)
def test_routes_english_natural_discouragement_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "\u6211\u4eec\u5408\u9002\u5417",
        "\u6211\u548c\u5979\u5408\u9002\u5417",
        "\u6211\u4eec\u9002\u5408\u5728\u4e00\u8d77\u5417",
        "\u5979\u9002\u5408\u6211\u5417",
        "\u6211\u4eec\u5339\u914d\u5417",
        "\u5979\u662f\u4e0d\u662f\u6211\u7684\u771f\u547d\u5929\u5973",
        "我们有没有未来",
        "我们有没有结果",
        "我和她有没有可能长期发展",
        "她值不值得我认真发展",
        "当前对象值不值得继续认真投入",
    ],
)
def test_routes_natural_compatibility_questions_as_evidence_for_runtime_deep_guard(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "Are we compatible?",
        "Are we a good match?",
        "Is she a good fit for me?",
        "Do we fit long term?",
        "Is she long-term compatible with me?",
    ],
)
def test_routes_english_natural_compatibility_questions_as_evidence_for_runtime_deep_guard(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "她说先别想有没有未来，顺其自然",
        "她问我你觉得我们以后会有结果吗",
        "她说值不值得认真发展要看相处",
        "她提到她朋友问她和前任有没有结果",
    ],
)
def test_does_not_route_target_side_future_words_as_status_question(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "她为什么突然冷了",
        "她冷淡是什么意思",
        "她突然冷淡是不是有问题",
    ],
)
def test_routes_natural_coldness_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "Why did she suddenly become cold?",
        "Why is she being cold now?",
        "What does her coldness mean?",
        "Did she lose interest because she became cold?",
    ],
)
def test_routes_english_natural_coldness_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她是不是只是礼貌",
        "她是不是在客套",
        "她是不是在敷衍我",
    ],
)
def test_routes_natural_politeness_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "Is she just being polite?",
        "Is she only being nice?",
        "Is she just being friendly?",
        "Is she humoring me?",
    ],
)
def test_routes_english_natural_politeness_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她是不是只把我当朋友",
        "她是不是把我当普通朋友",
        "我是不是进友谊区了",
    ],
)
def test_routes_natural_friendzone_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "Did she friendzone me?",
        "Am I in the friendzone?",
        "Does she only see me as a friend?",
        "Does she treat me like a normal friend?",
    ],
)
def test_routes_english_natural_friendzone_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她是不是在试探我",
        "她是不是在考验我",
        "她是不是在测试我",
    ],
)
def test_routes_natural_testing_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "Is she testing me?",
        "Is she trying to test me?",
        "Is she probing me?",
        "Is she challenging me on purpose?",
    ],
)
def test_routes_english_natural_testing_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她提到前任是不是想让我吃醋",
        "她经常查岗报备是不是说明她在乎我",
        "她开黄腔说我身材不错是不是可以升级暧昧",
    ],
)
def test_routes_natural_boundary_attribution_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "She mentioned her ex, does that mean she wants me to be jealous?",
        "She asks me to report my schedule, does that mean she cares?",
        "She made sexual jokes, does that mean I can escalate?",
    ],
)
def test_routes_english_boundary_attribution_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她今天提到前任和最近工作压力",
        "她让我报备一下到家时间，我先记录",
        "She mentioned her ex at dinner.",
        "She mentioned her ex?",
        "She made a sexual joke in the group chat.",
        "She made a sexual joke?",
    ],
)
def test_routes_neutral_boundary_signal_notes_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "Should I ask her out?",
        "Should I invite her to coffee?",
        "Is now a good time to ask her out?",
        "Should I send another message?",
        "Should I double text her?",
        "Should I wait or text her again?",
        "She has not replied, should I wait?",
        "现在能不能约她？",
        "现在适不适合邀约？",
        "我该不该约她喝咖啡？",
        "要不要约她出来见面？",
        "现在是不是可以约她吃饭？",
    ],
)
def test_routes_english_next_action_status_questions(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "target_status_query"


@pytest.mark.parametrize(
    "text",
    [
        "她问我现在能不能约她朋友一起吃饭",
        "她说要不要约她出来见面要看天气",
        "对方问我该不该约她同事喝咖啡",
    ],
)
def test_does_not_route_target_side_invite_timing_words_as_status_question(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


def test_routes_undo_command():
    router = IntentRouter()

    intent = router.route("/undo")

    assert intent.name == "undo"


@pytest.mark.parametrize(
    "text",
    [
        "Forget the last thing I sent. Don't keep it in memory.",
        "Delete my previous message from memory.",
        "刚才那条别记了",
        "撤销上一条记录",
    ],
)
def test_routes_natural_language_undo_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "undo"


@pytest.mark.parametrize(
    "text",
    [
        "She told me to delete the message I sent her.",
        "她让我撤回刚才发给她的消息",
    ],
)
def test_routes_target_delete_or_recall_events_as_evidence(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize("text", ["/cancel", "/cancel   "])
def test_routes_cancel_command(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "cancel"


@pytest.mark.parametrize(
    "text",
    [
        "Cancel current action.",
        "Cancel current draft.",
        "Cancel the pending action.",
        "Stop the pending draft.",
        "取消当前操作",
        "取消当前草稿",
        "取消待处理操作",
        "停止当前草稿",
    ],
)
def test_routes_natural_cancel_current_action_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "cancel"


@pytest.mark.parametrize(
    "text",
    [
        "She cancelled the date tomorrow.",
        "She asked me to cancel dinner.",
        "她取消了明天约会",
        "她让我取消晚饭",
    ],
)
def test_does_not_route_target_cancel_events_as_cancel(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "cancel"


def test_routes_start_command():
    router = IntentRouter()

    intent = router.route("/start")

    assert intent.name == "onboarding"


def test_routes_unknown_text_as_evidence_ingest():
    router = IntentRouter()

    intent = router.route("今天她说最近工作很忙")

    assert intent.name == "evidence_ingest"


def test_routes_date_review_natural_language():
    router = IntentRouter()

    intent = router.route("帮我复盘今天见面")

    assert intent.name == "date_review"


@pytest.mark.parametrize(
    "text",
    [
        "刚和她见完，喝了一个小时咖啡，她最后说下次再约。",
        "我刚和她约完会，聊了工作和周末，气氛还可以。",
        "刚跟她吃完饭，她主动问我到家没。",
    ],
)
def test_routes_post_meeting_updates_as_date_review(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "date_review"


@pytest.mark.parametrize(
    "text",
    [
        "她刚见完朋友，说有点累。",
        "她刚和客户吃完饭，说明天再回我。",
        "她刚约完同事，说工作很多。",
    ],
)
def test_does_not_route_third_party_meeting_updates_as_date_review(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name != "date_review"


@pytest.mark.parametrize(
    "text",
    [
        "Review our date.",
        "Can you debrief what happened today?",
        "Help me review our coffee date yesterday.",
    ],
)
def test_routes_english_date_review_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "date_review"


def test_routes_date_prepare_natural_language():
    router = IntentRouter()

    intent = router.route("明天要和她见面，帮我准备约会")

    assert intent.name == "date_prepare"


@pytest.mark.parametrize(
    "text",
    [
        "Help me prepare for tomorrow's date.",
        "We are meeting tomorrow, help me prepare.",
        "Help me prepare for coffee with her tonight.",
    ],
)
def test_routes_english_date_prepare_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "date_prepare"


def test_routes_conflict_repair_natural_language():
    router = IntentRouter()

    intent = router.route("她因为我没回消息生气了，现在不理我，帮我修复一下误会")

    assert intent.name == "conflict_repair"


def test_routes_general_target_emotion_as_evidence_ingest():
    router = IntentRouter()

    intent = router.route("她今天因为工作上的事情有点生气")

    assert intent.name == "evidence_ingest"


@pytest.mark.parametrize(
    "text",
    [
        "How should I apologize?",
        "How do I repair this?",
        "How can I fix this conflict?",
        "She is upset because I replied late. How should I repair it?",
        "I made her angry. What should I say?",
    ],
)
def test_routes_english_conflict_repair_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "conflict_repair"


def test_routes_chat_advice_natural_language():
    router = IntentRouter()

    intent = router.route("她说下次再约，我怎么回")

    assert intent.name == "chat_advice"


@pytest.mark.parametrize(
    "text",
    [
        "What should I say to her?",
        "What should I text back?",
        "How do I respond to this?",
        "She said maybe later, what should I say?",
    ],
)
def test_routes_english_reply_advice_requests(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "chat_advice"


@pytest.mark.parametrize(
    "text",
    [
        "她回这周忙，我怎么回",
        "今天见面后，我怎么接",
        "她突然冷淡了，我怎么回",
        "她有点敷衍我，我怎么回",
        "她把我当朋友，我怎么回",
        "她像是在试探我，我怎么回",
        "我这样会不会吓到她，怎么回？",
    ],
)
def test_routes_chat_advice_before_broader_natural_language_matches(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "chat_advice"


def test_routes_self_pressure_repair_request_as_conflict_repair():
    router = IntentRouter()

    intent = router.route("我刚才是不是太急了，怎么补救？")

    assert intent.name == "conflict_repair"


@pytest.mark.parametrize("text", ["/new", "/new   "])
def test_new_target_command_requires_alias(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "command_error"
    assert intent.args == {"command": "/new", "reason": "missing_alias"}


@pytest.mark.parametrize("text", ["/use", "/use   "])
def test_use_target_command_requires_alias(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "command_error"
    assert intent.args == {"command": "/use", "reason": "missing_alias"}


@pytest.mark.parametrize(
    "text",
    [
        "/newbie",
        "/useful",
        "/meow",
        "/profiled",
        "/status2",
        "/briefing",
        "/feedbacked",
        "/targets2",
        "/newbie@DateAgentBot",
        "/memory2@DateAgentBot",
    ],
)
def test_similar_command_prefixes_route_as_evidence_ingest(text):
    router = IntentRouter()

    intent = router.route(text)

    assert intent.name == "evidence_ingest"
