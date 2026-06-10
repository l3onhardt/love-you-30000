import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from date_agent.agent.attachment_vision_output import (
    AttachmentVisionOutput,
    validate_attachment_vision_output,
)
from date_agent.agent.context import ContextBuilder
from date_agent.agent.feedback_output import FeedbackOutput, validate_feedback_output
from date_agent.agent.intent import Intent, IntentRouter
from date_agent.agent.memory_writer import MemoryWriter
from date_agent.agent.output import (
    DERIVED_CONTEXT_REFS,
    AgentOutput,
    Drafts,
    MemoryPatch,
    validate_agent_output,
)
from date_agent.agent.target_profile_output import validate_target_profile_output
from date_agent.agent.user_profile_output import validate_user_profile_output
from date_agent.db.repositories import DEFAULT_USER_PROFILE_ID, Repository
from date_agent.db.transactions import MemoryTransaction
from date_agent.domain.models import (
    AdviceRecord,
    EvidenceItem,
    FeedbackApplyResult,
    Insight,
    InteractionEvent,
    MemorySummary,
    PendingAction,
    Target,
    TargetProfile,
)
from date_agent.domain.models import UserProfile
from date_agent.domain.stages import RelationshipStage
from date_agent.llm.client import LlmClient


PUBLIC_PROFILE_BOUNDARY_NOTE = (
    "公开资料边界：公开主页/评论区/视频线索只能作为话题和避雷线索，"
    "不是兴趣升温证据。"
)
PUBLIC_PROFILE_BOUNDARY_ACTION = (
    "public_profile_action: use a low-pressure opener and wait for direct replies"
)
ADVICE_INTENTS = {"chat_advice", "evidence_ingest"}
MAX_RECENT_EVENTS = 5
FEEDBACK_EVIDENCE_REFS = {"current_feedback", "last_advice"}
ATTACHMENT_VISION_EVIDENCE_REFS = {"attachment_image"}
DATE_REVIEW_CLARIFICATION_ACTION = "date_review_clarification"
DATE_PREPARE_CLARIFICATION_ACTION = "date_prepare_clarification"
TARGET_MEMORY_SUMMARY_TYPE = "target_rollup"
USER_PROFILE_CLARIFICATION_ACTION = "user_profile_clarification"
TARGET_PROFILE_CLARIFICATION_ACTION = "target_profile_clarification"
TARGET_CREATION_CLARIFICATION_ACTION = "target_creation_clarification"
VIDEO_CAPTION_FOLLOWUP_ACTION = "video_caption_followup"
IMAGE_CONTEXT_FOLLOWUP_ACTION = "image_context_followup"
VOICE_TRANSCRIPT_FOLLOWUP_ACTION = "voice_transcript_followup"
ATTACHMENT_CONTEXT_FOLLOWUP_ACTION = "attachment_context_followup"
LONG_TEXT_CONFIRMATION_ACTION = "long_text_confirmation"
LONG_TEXT_CONFIRMATION_CHAR_LIMIT = 1800
LONG_TEXT_SAVE_PREFIXES = (
    "保存长文本：",
    "保存长文本:",
    "save long text:",
    "save long text：",
)
CONTEXT_PENDING_REPLY_PREFIXES = {
    USER_PROFILE_CLARIFICATION_ACTION: "补用户",
    TARGET_PROFILE_CLARIFICATION_ACTION: "补对象",
    DATE_PREPARE_CLARIFICATION_ACTION: "补约会",
    DATE_REVIEW_CLARIFICATION_ACTION: "补复盘",
    VIDEO_CAPTION_FOLLOWUP_ACTION: "补视频",
    IMAGE_CONTEXT_FOLLOWUP_ACTION: "补图片",
    VOICE_TRANSCRIPT_FOLLOWUP_ACTION: "补语音",
    ATTACHMENT_CONTEXT_FOLLOWUP_ACTION: "补附件",
}
CONTEXT_PENDING_REPLY_PREFIX_ALIASES = {
    USER_PROFILE_CLARIFICATION_ACTION: (
        "补充我的资料",
        "更新我的资料",
        "更新我的画像",
        "我的情况",
        "自我介绍",
        "个人背景",
    ),
    TARGET_PROFILE_CLARIFICATION_ACTION: (
        "补充她的资料",
        "更新她的资料",
        "更新对象画像",
        "补充认识背景",
        "更新关系背景",
        "对象背景",
        "我们怎么认识的",
        "我和她的情况",
        "目前进展",
    ),
}
UNDO_TRANSACTION_TYPE_LABELS = {
    "attachment_ingest": "附件证据记忆",
    "evidence_ingest": "文字证据与建议记忆",
    "feedback": "建议反馈学习",
    IMAGE_CONTEXT_FOLLOWUP_ACTION: "图片补充说明记忆",
    VOICE_TRANSCRIPT_FOLLOWUP_ACTION: "语音补充转写记忆",
    ATTACHMENT_CONTEXT_FOLLOWUP_ACTION: "附件补充说明记忆",
    LONG_TEXT_CONFIRMATION_ACTION: "长文本摘要记忆",
    "user_profile": "用户画像记忆",
}
TARGET_PROFILE_BASELINE_FIELD_PROMPTS = {
    "how_met": "- how you met her, beyond just the app or channel",
    "what_happened_so_far": (
        "- what has happened so far, even if that means no direct chat yet"
    ),
    "known_interests": "- what you know about her interests or visible profile clues",
    "boundaries_or_sensitive_context": (
        "- any boundaries, taboo topics, or sensitive context; or say there is none"
    ),
    "desired_next_step": "- what you want the next step to be",
    "offline_scene_details": (
        "- for offline/workplace/shared-circle contexts: seen count, setting, "
        "private contact, her initiative, and shared-circle boundaries"
    ),
}
TARGET_PROFILE_BASELINE_FIELD_DISPLAY_PROMPTS = {
    "how_met": "- 你们怎么认识的，不只是在哪个平台看到她",
    "what_happened_so_far": "- 到目前发生了什么，哪怕只是还没有直接聊过",
    "known_interests": "- 你知道的兴趣或主页线索，比如照片、简介、评论区回复",
    "boundaries_or_sensitive_context": "- 有没有边界、雷区或敏感背景；如果没有也可以直接说没有",
    "desired_next_step": "- 你希望下一步做什么：破冰、延续聊天、邀约、观察还是先停一停",
    "offline_scene_details": (
        "- 现实/同事/共同圈子细节：见过几次、每次场景、有没有私下联系、"
        "她是否主动延续、共同圈子边界"
    ),
}
TARGET_PROFILE_UNKNOWN_MARKERS = (
    "不知道",
    "不清楚",
    "不了解",
    "还没了解",
    "暂时不了解",
    "暂时没有",
    "目前没有",
    "没发现",
    "没有发现",
    "没看到",
    "没有看到",
    "没听说",
    "没有听说",
    "no idea",
    "don't know",
    "do not know",
    "not sure",
    "unknown",
)
TARGET_PROFILE_ACKNOWLEDGED_UNKNOWN_FIELDS = (
    (
        "known_interests",
        ("兴趣", "喜欢", "爱好", "主页线索", "interest", "preference", "profile clue"),
        "兴趣暂时不知道",
    ),
    (
        "boundaries_or_sensitive_context",
        ("边界", "雷区", "敏感", "共同圈子", "同事", "异地", "boundary", "taboo", "sensitive"),
        "暂未发现明确边界/雷区",
    ),
)
USER_PROFILE_GAP_PROMPTS = {
    "basic_facts": "age/city/work or lifestyle baseline",
    "dating_goals": "what kind of relationship or dating outcome you want",
    "communication_style": "how you naturally speak and text",
    "strengths": "real advantages to amplify",
    "constraints": "time, money, lifestyle, distance, or energy limits",
    "boundaries": "lines we should not cross or fake",
}
USER_PROFILE_DISPLAY_GAP_PROMPTS = {
    "basic_facts": "基础信息：年龄、地区、工作或生活基线",
    "dating_goals": "恋爱目标：你想要什么关系或约会结果",
    "communication_style": "沟通风格：你平时怎么说话、怎么发消息",
    "strengths": "真实优势：后续建议要放大的优点",
    "constraints": "现实限制：时间、金钱、生活方式、距离或精力限制",
    "boundaries": "边界：不能越过、不能伪装的线",
}
USER_PROFILE_PRIORITY_GAP_PROMPTS = {
    "strengths": (
        "user_priority_gap: strengths_evidence；先补别人夸过你什么、"
        "你稳定做成过什么、你在朋友或同事里通常承担什么角色；"
        "不需要先总结魅力标签。"
    ),
    "communication_style": (
        "user_priority_gap: communication_style；补你平时聊天更短还是更细、"
        "偏直接还是委婉、会不会紧张解释太多；后续草稿才会更像你。"
    ),
    "constraints": (
        "user_priority_gap: reality_constraints；补时间、距离、预算、工作节奏"
        "或精力限制；建议会按真实生活推进，不越界、不虚构。"
    ),
    "boundaries": (
        "user_priority_gap: boundaries；补哪些身份、收入、学历、经历、关系节奏"
        "不能伪装或不能越过；后续建议会守住这些线。"
    ),
    "basic_facts": (
        "user_priority_gap: basic_facts；补年龄段、城市、工作或生活基线；"
        "我只用你说过的事实，不替你编状态。"
    ),
    "dating_goals": (
        "user_priority_gap: dating_goals；补你想要认真关系、轻松约会、"
        "先观察还是慢慢来；策略会按目标降噪。"
    ),
}
USER_PROFILE_PRIORITY_GAP_ORDER = (
    "strengths",
    "communication_style",
    "constraints",
    "boundaries",
    "basic_facts",
    "dating_goals",
)
USER_PROFILE_DECLINE_MARKERS = (
    "不想说",
    "先不说",
    "暂时不说",
    "不方便说",
    "不愿意说",
    "不透露",
    "不想透露",
    "保密",
    "不回答",
    "prefer not to say",
    "rather not say",
    "do not want to share",
    "don't want to share",
    "not comfortable sharing",
)
USER_PROFILE_DECLINABLE_FIELD_MARKERS = (
    (
        ("income", "money", "salary", "收入", "薪资", "工资", "年薪"),
        "收入范围先不说",
    ),
    (
        ("education", "school", "degree", "学历", "学校", "毕业院校"),
        "学历先不说",
    ),
    (
        ("age", "年龄"),
        "年龄先不说",
    ),
    (
        ("city", "region", "location", "地区", "城市", "所在地"),
        "地区先不说",
    ),
    (
        ("work", "job", "company", "工作", "职业", "公司"),
        "工作信息先不说",
    ),
)
USER_PROFILE_DECLINED_FIELD_IMPACT_LINES = {
    "收入范围先不说": "收入范围先不说：我不会用消费能力、资产、身份地位或高成本安排来做人设或推进关系。",
    "学历先不说": "学历先不说：我不会用学历、学校或头衔类信息包装你，也不会写需要这些背景承接的开场。",
    "年龄先不说": "年龄先不说：我会避免用年龄差、人生阶段或阅历人设来推进关系。",
    "地区先不说": "地区先不说：我不会假设你的城市、距离、通勤或可约会场景。",
    "工作信息先不说": "工作信息先不说：我不会用职业、公司、职位或工作状态来做人设，也不会建议你假装更忙或更成功。",
}
USER_PROFILE_SELF_NEGATION_SUMMARY = (
    "用户表达了强烈自我否定；画像只记录当前感受、聊天训练点和关系目标。"
)
USER_PROFILE_CHAT_TRAINING_SUMMARY = (
    "用户表达了聊天训练需求；画像只记录当前训练点和关系目标。"
)
USER_PROFILE_SELF_NEGATION_PATTERN = (
    "自我评价偏负面时容易影响表达，需要用具体事实校准"
)
USER_PROFILE_CHAT_TRAINING_WEAKNESS = (
    "聊天经验不足或容易卡壳，需要练低压、具体的表达"
)
USER_PROFILE_SELF_NEGATION_WEAKNESS = (
    "自我否定或紧张感会影响表达，需要用事实和小步练习校准"
)
USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE = (
    "自我评价边界：我会把“我很笨/没魅力/不会聊天”当成当前感受和训练点，"
    "不写成永久身份。"
)
USER_PROFILE_SELF_NEGATION_CONTEXT_BOUNDARY = (
    "self-negating language boundary: harsh self-judgments were normalized into "
    "current feelings and coaching targets, not permanent identity facts."
)
USER_PROFILE_SELF_NEGATING_IDENTITY_MARKERS = (
    "我很笨",
    "我太笨",
    "太笨",
    "很笨",
    "笨死",
    "我很蠢",
    "我太蠢",
    "太蠢",
    "很蠢",
    "我很差",
    "我太差",
    "很差",
    "太差",
    "没魅力",
    "没有魅力",
    "没吸引力",
    "没有吸引力",
    "不配被喜欢",
    "没人喜欢我",
    "没人会喜欢我",
    "stupid",
    "dumb",
    "idiot",
    "worthless",
    "no charm",
    "not charming",
    "unattractive",
    "not attractive",
    "nobody will like me",
)
USER_PROFILE_CHAT_SKILL_SELF_NEGATING_MARKERS = (
    "不会聊天",
    "不会和女生聊天",
    "不会跟女生聊天",
    "不懂聊天",
    "不太会聊天",
    "不擅长聊天",
    "不会说话",
    "can't chat",
    "cannot chat",
    "can't talk to girls",
    "cannot talk to girls",
    "bad at chatting",
    "bad at texting",
)


@dataclass(frozen=True)
class InvestmentSignalSummary:
    initiative_count: int = 0
    alternative_count: int = 0
    no_reply_count: int = 0
    resource_count: int = 0
    emotional_support_count: int = 0
    control_count: int = 0
    jealousy_attribution_count: int = 0
    sexualized_hint_count: int = 0
    polite_low_info_count: int = 0
    light_social_count: int = 0
    reply_timing_count: int = 0
    no_alternative_count: int = 0
    rejection_count: int = 0
    suggested_stage: RelationshipStage | None = None

    @property
    def has_signals(self) -> bool:
        return any(
            (
                self.initiative_count,
                self.alternative_count,
                self.no_reply_count,
                self.resource_count,
                self.emotional_support_count,
                self.control_count,
                self.jealousy_attribution_count,
                self.sexualized_hint_count,
                self.polite_low_info_count,
                self.light_social_count,
                self.reply_timing_count,
                self.no_alternative_count,
                self.rejection_count,
            )
        )

    @property
    def lines(self) -> list[str]:
        if not self.has_signals:
            return []

        lines = []
        if self.initiative_count:
            lines.append(f"主动延续：{self.initiative_count} 条")
        if self.alternative_count:
            lines.append(f"替代方案/具体时间：{self.alternative_count} 条")
        if self.rejection_count:
            lines.append(f"明确拒绝/边界：{self.rejection_count} 条")
            lines.append("尊重边界，不继续推进、不反复解释、不用压力换回应。")
        if self.no_alternative_count:
            lines.append(f"无替代方案/未落具体安排：{self.no_alternative_count} 条")
            lines.append(
                "先把邀约压力降下来；下一步只做轻量延续或暂时停一停。"
            )
        if self.polite_low_info_count:
            lines.append(f"礼貌/低信息回应：{self.polite_low_info_count} 条")
            lines.append("这说明她有回应，但还不能当成主动投入或升温。")
        if self.light_social_count:
            lines.append(f"轻社交动作：{self.light_social_count} 条")
            lines.append(
                "点赞、关注、分享、转发、收藏/保存或看主页只能作为触达线索，"
                "还不能当成她对你本人的投入或升温。"
            )
        if self.reply_timing_count:
            lines.append(f"回复时机信号：{self.reply_timing_count} 条")
            lines.append(
                "秒回、深夜回复、已读、在线、正在输入或回复很快只能作为时机线索，"
                "不能单独当成她对你本人的投入、升温、冷淡或在等你推进。"
            )
        if self.resource_count:
            lines.append(f"资源/帮忙请求：{self.resource_count} 条")
            lines.append(
                "这不是亲密或投入证据；先看她是否也投入时间、回应和具体安排。"
            )
            lines.append("不要用钱、礼物或帮忙去换关系推进。")
        if self.emotional_support_count:
            lines.append(f"情绪支持请求：{self.emotional_support_count} 条")
            lines.append(
                "倾诉/吐槽/要安慰不是亲密或投入证据；"
                "先看她是否也关心你、主动延续、尊重边界和给出具体行动。"
            )
        if self.control_count:
            lines.append(f"控制/占有信号：{self.control_count} 条")
            lines.append(
                "查岗、要求报备、限制社交或看手机不是健康亲密或投入证据；"
                "先看她是否尊重边界、信任你、愿意沟通不安。"
            )
        if self.jealousy_attribution_count:
            lines.append(f"吃醋归因信号：{self.jealousy_attribution_count} 条")
            lines.append(
                "提到前任、其他男生或有人追她不是兴趣升温证据；"
                "不要用竞争或证明价值来回应。"
            )
        if self.sexualized_hint_count:
            lines.append(f"性/身体信号：{self.sexualized_hint_count} 条")
            lines.append(
                "开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据；"
                "先看她是否明确舒适、主动延续、尊重边界。"
            )
        if self.no_reply_count:
            lines.append(f"回复降温/未回：{self.no_reply_count} 条")
            lines.append(
                "先降压，不要连续追加消息；等她给出更清楚的回应或替代方案。"
            )
        lines.append("这些是真实互动信号，权重大于公开资料和主观猜测。")
        return lines


@dataclass(frozen=True)
class MemorySummaryFreshness:
    status: str
    covered_event_count: int
    uncovered_recent_event_count: int
    has_recent_events: bool


USER_PROFILE_CLARIFICATION_EXPLANATIONS = (
    (
        ("education", "school", "degree", "work", "job", "学历", "学校", "工作", "职业"),
        "学历/工作基线：我会用它判断哪些开场、约会安排和自我表达是你真实生活里能承接的。",
    ),
    (
        ("income", "salary", "money", "asset", "收入", "薪资", "工资", "经济", "生活条件"),
        "收入/生活条件：这不是让你炫耀，而是为了避免建议用未披露的消费能力、身份或资源做人设。",
    ),
    (
        ("communication_style", "communication style", "voice", "tone", "语气", "沟通"),
        "沟通风格：我会尽量保留你真实的说话习惯，避免草稿像机器人或不像你。",
    ),
    (
        ("strength", "advantage", "优势", "优点"),
        "真实优势：后续建议会优先放大你已经有的优点，而不是替你编人设。",
    ),
    (
        (
            "constraint",
            "income",
            "money",
            "lifestyle",
            "schedule",
            "distance",
            "限制",
            "收入",
            "金钱",
            "生活",
            "距离",
        ),
        "现实限制：时间、金钱、生活方式和距离会决定推进节奏，先说清楚能避免建议脱离现实。",
    ),
    (
        ("basic", "city", "age", "work", "location", "基础", "城市", "地区", "年龄", "工作"),
        "基础信息：年龄、地区和工作会决定真实场景，避免建议泛泛而谈。",
    ),
    (
        ("dating", "goal", "relationship", "恋爱", "目标", "关系"),
        "恋爱目标：你想要认真关系、轻松认识还是先练习，会影响推进速度和边界。",
    ),
    (
        ("boundary", "boundaries", "fake", "边界", "伪装"),
        "边界：先说清楚不能越过、不能伪装的线，我就不会建议你硬装身份或过度迎合。",
    ),
)
STRENGTH_DISCOVERY_MARKERS = (
    "不知道自己的优势",
    "不知道我有什么优势",
    "不知道优势",
    "不知道自己的优点",
    "不知道我有什么优点",
    "不知道优点",
    "不知道怎么展示优势",
    "不知道怎么展现优势",
    "不知道怎么展示优点",
    "不知道怎么展现优点",
    "不知道自己的魅力点",
    "不知道魅力点",
    "魅力点在哪",
    "不知道怎么吸引人",
    "没什么优势",
    "没有优势",
    "没什么优点",
    "没有优点",
    "没什么魅力",
    "没有魅力",
    "没什么吸引力",
    "没有吸引力",
    "没吸引力",
    "not know my strengths",
    "don't know my strengths",
    "do not know my strengths",
    "not sure what my strengths are",
    "don't know my good parts",
    "do not know my good parts",
    "don't know how to show my strengths",
    "do not know how to show my strengths",
    "not know how to show my strengths",
    "don't know what makes me attractive",
    "do not know what makes me attractive",
    "not know what makes me attractive",
    "don't feel attractive",
    "do not feel attractive",
    "not feel attractive",
)
RECENT_FEEDBACK_SELF_CONTROL_RISKS = (
    (
        "解释太多",
        "近期反馈提示：你刚在这个对象上出现过解释太多/过度解释的风险。",
        (
            "解释太多",
            "解释过多",
            "过度解释",
            "话太多",
            "说太多",
            "over-explain",
            "overexplained",
            "explained too much",
        ),
    ),
    (
        "推进太快",
        "近期反馈提示：你刚在这个对象上出现过推进太快/给压力的风险。",
        (
            "推进太快",
            "推太快",
            "太急",
            "急着推进",
            "给压力",
            "有压力",
            "pushed too fast",
            "push too fast",
            "too fast",
            "felt pressured",
            "pressure risk",
        ),
    ),
    (
        "防御性反驳",
        "近期反馈提示：你刚在这个对象上出现过防御性反驳/让对方感到被攻击的风险。",
        (
            "防御性反驳",
            "防御性",
            "反驳",
            "争辩",
            "抬杠",
            "语气很冲",
            "被攻击",
            "argued",
            "arguing",
            "got defensive",
            "defensive arguing",
            "felt attacked",
            "tone felt sharp",
            "sounded sharp",
        ),
    ),
)
HIGH_RISK_ATTRIBUTION_MARKERS = [
    "吊着我",
    "在吊着",
    "吊着",
    "养鱼",
    "鱼塘",
    "备胎",
    "把我当备胎",
    "当备胎",
    "捞女",
    "拜金",
    "图我钱",
    "图钱",
    "骗钱",
    "要钱",
    "利用我",
    "在利用",
    "套路我",
    "在套路",
    "玩我",
    "骗我",
    "欺骗我",
    "leading me on",
    "breadcrumb",
    "backup option",
    "gold digger",
    "after my money",
    "using me",
    "playing me",
    "played me",
    "scamming me",
]
PERSONALITY_LABEL_MARKERS = [
    "回避型",
    "焦虑型",
    "安全型",
    "恐惧型",
    "依恋",
    "依恋类型",
    "自恋型",
    "自恋人格",
    "边缘型",
    "人格障碍",
    "创伤型",
    "创伤人格",
    "npd",
    "bpd",
    "avoidant",
    "anxious attachment",
    "attachment style",
    "narcissist",
    "narcissistic",
    "borderline",
    "personality disorder",
    "trauma type",
    "trauma response",
]
DEEP_CONTEXT_REQUEST_MARKERS = [
    "长期发展",
    "长期关系",
    "长期匹配",
    "长期适合",
    "有没有未来",
    "有没有结果",
    "有没有可能长期",
    "值不值得认真发展",
    "值不值得我认真发展",
    "值得认真发展",
    "值不值得继续认真投入",
    "适不适合",
    "她适合我",
    "他适合我",
    "ta适合我",
    "我们合适",
    "我和她合适",
    "我跟她合适",
    "我和他合适",
    "我跟他合适",
    "适合在一起",
    "适合长期",
    "合不合适",
    "匹配程度",
    "真正的雷区",
    "真正雷区",
    "雷区是什么",
    "深度画像",
    "深层画像",
    "灵魂伴侣",
    "命中注定",
    "天生一对",
    "真命天女",
    "真命天子",
    "攻略内心",
    "攻略她的心",
    "攻略他的心",
    "攻略ta的心",
    "攻略对方的心",
    "攻略她内心",
    "攻略他内心",
    "攻略对方内心",
    "走进她内心",
    "走进他内心",
    "走进ta内心",
    "走进对方内心",
    "走进她心里",
    "走进他心里",
    "走进对方心里",
    "扎进她心里",
    "扎进他心里",
    "扎进ta心里",
    "扎进对方心里",
    "long-term",
    "compatibility",
    "compatible",
    "good match",
    "good fit",
    "fit long term",
    "deep compatibility",
    "deep profile",
    "deep read",
    "soulmate",
    "soul mate",
    "destiny",
    "meant to be",
    "the one",
    "red flags",
    "dealbreaker",
    *PERSONALITY_LABEL_MARKERS,
]


class AgentRuntime:
    def __init__(self, conn: sqlite3.Connection, llm: LlmClient):
        self.conn = conn
        self.repo = Repository(conn)
        self.llm = llm
        self.router = IntentRouter()
        self.context_builder = ContextBuilder()
        self.memory_writer = MemoryWriter(conn)

    def handle_text(self, telegram_user_id: int, text: str) -> str:
        self.repo.upsert_telegram_user(telegram_user_id, allowed=True)
        intent = self.router.route(text)

        active_target = self.repo.get_active_target(telegram_user_id)
        pending_target_creation = self._pending_target_creation_clarification()
        pending_prefix = self._context_pending_reply_prefix(text)
        if (
            pending_target_creation is not None
            and pending_prefix is not None
        ):
            if pending_prefix[0] == USER_PROFILE_CLARIFICATION_ACTION:
                pass
            elif pending_prefix[2]:
                return self._target_creation_clarification_prompt()
            elif pending_prefix[0] != TARGET_PROFILE_CLARIFICATION_ACTION:
                return self._target_creation_clarification_prompt()
            else:
                text_count = self._save_pending_target_creation_text(
                    pending_target_creation,
                    pending_prefix[1],
                )
                return self._message_with_user_profile_grounding(
                    self._target_creation_text_pending_receipt(text_count)
                    + "\n"
                    + self._target_creation_clarification_prompt(),
                    include_onboarding_hint=True,
                )
        if pending_prefix is not None:
            prefixed_response = self._handle_context_pending_reply_prefix(
                telegram_user_id=telegram_user_id,
                prefix_action_type=pending_prefix[0],
                text=pending_prefix[1],
                missing_payload=pending_prefix[2],
            )
            if prefixed_response is not None:
                return prefixed_response
        pending_target_profile_for_create_request = (
            self._active_target_pending_profile_clarification(telegram_user_id)
        )
        if (
            intent.name == "target_create_request"
            and pending_target_profile_for_create_request is not None
        ):
            return self._handle_target_profile_clarification_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_target_profile_for_create_request,
            )
        if (
            pending_target_creation is not None
            and (
                intent.name == "cancel"
                or self._looks_like_pending_target_creation_cancel(text)
            )
        ):
            return self._handle_target_creation_cancel(pending_target_creation)
        if pending_target_creation is not None and intent.name in {
            "chat_advice",
            "conflict_repair",
            "date_prepare",
            "date_review",
            "feedback",
        }:
            return self._target_creation_clarification_prompt()
        if pending_target_creation is not None and intent.name in {
            "evidence_ingest",
            "target_create_request",
            "target_create",
        }:
            if intent.name == "target_create_request":
                text_count = self._save_pending_target_creation_text(
                    pending_target_creation,
                    text,
                )
                return self._message_with_user_profile_grounding(
                    self._target_creation_text_pending_receipt(text_count)
                    + "\n"
                    + self._target_creation_clarification_prompt(),
                    include_onboarding_hint=True,
                )
            alias = (
                intent.args["alias"]
                if intent.name == "target_create"
                else self._target_creation_alias_from_text(text)
            )
            if (
                intent.name == "evidence_ingest"
                and alias == text.strip()
                and self._looks_like_pending_target_creation_short_context(text)
            ):
                text_count = self._save_pending_target_creation_text(
                    pending_target_creation,
                    text,
                )
                return self._message_with_user_profile_grounding(
                    self._target_creation_text_pending_receipt(text_count)
                    + "\n"
                    + self._target_creation_clarification_prompt(),
                    include_onboarding_hint=True,
                )
            if (
                intent.name == "evidence_ingest"
                and alias == text.strip()
                and self._looks_like_pending_target_creation_non_alias_question(text)
            ):
                return self._target_creation_clarification_prompt()
            if (
                intent.name == "evidence_ingest"
                and alias == text.strip()
                and self._looks_like_pending_target_creation_supplemental_text(text)
            ):
                text_count = self._save_pending_target_creation_text(
                    pending_target_creation,
                    text,
                )
                return self._message_with_user_profile_grounding(
                    self._target_creation_text_pending_receipt(text_count)
                    + "\n"
                    + self._target_creation_clarification_prompt(),
                    include_onboarding_hint=True,
                )
            return self._handle_target_creation_alias_followup(
                telegram_user_id=telegram_user_id,
                alias=alias,
                pending_action=pending_target_creation,
            )
        if intent.name == "target_create_request":
            if (
                active_target is None
                or self._target_creation_request_is_explicit_for_active_target(text)
            ):
                return self._handle_target_creation_request(text)
            intent = Intent("evidence_ingest")
        if intent.name == "target_create_with_context":
            return self._handle_target_create_with_context(
                telegram_user_id=telegram_user_id,
                alias=intent.args["alias"],
                text=text,
            )
        if intent.name == "target_create":
            return self._handle_target_create(
                telegram_user_id=telegram_user_id,
                alias=intent.args["alias"],
            )
        if intent.name == "target_switch":
            return self._handle_target_switch(
                telegram_user_id=telegram_user_id,
                alias=intent.args["alias"],
            )
        long_text_summary = self._long_text_summary_from_save_prefix(text)
        if long_text_summary is not None:
            if active_target is None:
                return "当前没有选中的对象。请先用 /new 建档或 /use 切换对象，再保存长文本摘要。"
            pending_long_text = self._active_target_pending_long_text_confirmation(
                telegram_user_id
            )
            if pending_long_text is not None:
                return self._handle_long_text_summary_save(
                    target=active_target,
                    summary=long_text_summary,
                    pending_action=pending_long_text,
                )
            return (
                "当前没有正在等待保存的长文本摘要。请先把长聊天记录发给当前对象，"
                "收到“长文本处理”提示后，再用“保存长文本：...”写入压缩事实摘要。"
            )
        if intent.name == "command_error":
            return "请提供对象代号，例如：/new 小A 或 /use 小A。"
        if intent.name == "target_list":
            return self._handle_target_list(telegram_user_id)
        if intent.name == "target_profile_query":
            return self._handle_target_profile(telegram_user_id)
        if intent.name == "target_signal_memory_correction":
            return self._handle_target_signal_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_boundary_memory_correction":
            return self._handle_target_boundary_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_preference_memory_correction":
            return self._handle_target_preference_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_communication_memory_correction":
            return self._handle_target_communication_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_match_memory_correction":
            return self._handle_target_match_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_risk_memory_correction":
            return self._handle_target_risk_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_open_question_memory_correction":
            return self._handle_target_open_question_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_relationship_context_memory_correction":
            return self._handle_target_relationship_context_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_identity_memory_correction":
            return self._handle_target_identity_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_summary_memory_correction":
            return self._handle_target_summary_memory_correction(
                telegram_user_id,
                intent.args["text"],
            )
        if intent.name == "target_status_query":
            current_question = None if text.strip().startswith("/") else text
            return self._handle_target_status(
                telegram_user_id,
                current_question=current_question,
            )
        if intent.name == "target_brief_status":
            return self._handle_target_brief_status(telegram_user_id)
        if intent.name == "next_panel":
            return self._handle_next_panel(telegram_user_id)
        if intent.name == "context_panel":
            return self._handle_context_panel(telegram_user_id)
        if intent.name == "privacy_panel":
            return self._handle_privacy_panel(telegram_user_id)
        if intent.name == "storage_panel":
            return self._handle_storage_panel(telegram_user_id)
        if intent.name == "memory_panel":
            return self._handle_memory_panel(telegram_user_id)
        if intent.name == "memory_search":
            return self._handle_memory_search(
                telegram_user_id,
                query=intent.args.get("query", ""),
            )
        if intent.name == "target_timeline":
            return self._handle_target_timeline(telegram_user_id)
        if intent.name == "user_profile_query":
            return self._handle_user_profile_query()
        if intent.name == "user_profile_update":
            return self._handle_user_profile_update(intent.args["intro"])
        if intent.name == "user_strength_action_correction":
            return self._handle_user_strength_action_correction(intent.args["text"])
        if intent.name == "user_strength_memory_correction":
            return self._handle_user_strength_memory_correction(intent.args["text"])
        if intent.name == "user_voice_memory_correction":
            return self._handle_user_voice_memory_correction(intent.args["text"])
        if intent.name == "user_boundary_memory_correction":
            return self._handle_user_boundary_memory_correction(intent.args["text"])
        if intent.name == "user_self_control_memory_correction":
            return self._handle_user_self_control_memory_correction(
                intent.args["text"]
            )
        if intent.name == "feedback":
            return self._handle_feedback(telegram_user_id=telegram_user_id, text=text)
        if intent.name == "undo":
            return self._handle_undo()
        if intent.name == "cancel":
            return "当前没有正在等待代号的新对象草稿。"
        if intent.name == "onboarding":
            return self._handle_start()
        if intent.name == "help":
            return self._handle_help()
        if self._should_treat_as_initial_user_profile(
            telegram_user_id=telegram_user_id,
            intent_name=intent.name,
            text=text,
        ):
            return self._handle_user_profile_update(text)
        if active_target is not None and intent.name in ADVICE_INTENTS:
            wrong_target_notice_target = self._wrong_target_notice_target(
                text,
                active_target,
            )
            if (
                wrong_target_notice_target is not None
                or self._looks_like_wrong_target_notice(text)
            ):
                return self._wrong_target_notice_message(
                    active_target,
                    wrong_target_notice_target,
                )
        if (
            intent.name == "evidence_ingest"
            and active_target is None
            and _looks_like_unscoped_target_background(text)
        ):
            return self._handle_target_creation_request(text)
        if (
            active_target is not None
            and intent.name in {
                "chat_advice",
                "conflict_repair",
                "date_prepare",
                "date_review",
                "evidence_ingest",
            }
            and self._is_long_target_text(text)
        ):
            return self._open_long_text_confirmation(
                target=active_target,
                text=text,
                intent_name=intent.name,
            )
        pending_video_caption = self._active_target_pending_video_caption_followup(
            telegram_user_id
        )
        if (
            pending_video_caption is not None
            and intent.name == "evidence_ingest"
            and self._looks_like_video_caption_followup(text)
        ):
            return self._handle_video_caption_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_video_caption,
            )
        pending_voice_transcript = self._active_target_pending_voice_transcript_followup(
            telegram_user_id
        )
        if (
            pending_voice_transcript is not None
            and intent.name == "evidence_ingest"
            and self._looks_like_voice_transcript_followup(text)
        ):
            return self._handle_voice_transcript_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_voice_transcript,
            )
        pending_attachment_context = self._active_target_pending_attachment_context_followup(
            telegram_user_id
        )
        if (
            pending_attachment_context is not None
            and intent.name == "evidence_ingest"
            and self._looks_like_attachment_context_followup(text)
        ):
            return self._handle_attachment_context_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_attachment_context,
            )
        pending_image_context = self._active_target_pending_image_context_followup(
            telegram_user_id
        )
        if (
            pending_image_context is not None
            and intent.name == "evidence_ingest"
            and self._looks_like_image_context_followup(text)
        ):
            return self._handle_image_context_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_image_context,
            )
        active_target_for_deep_guard = self.repo.get_active_target(telegram_user_id)
        if (
            active_target_for_deep_guard is not None
            and intent.name != "target_profile_query"
        ):
            maturity_guard = self._deep_context_maturity_guard(
                active_target_for_deep_guard,
                text,
            )
            if maturity_guard is not None:
                return maturity_guard
            if self._looks_like_deep_context_request(text):
                return self._handle_deep_context_report(
                    active_target=active_target_for_deep_guard,
                    request_text=text,
                )
        pending_user_profile = self._open_user_profile_clarification()
        if (
            pending_user_profile is not None
            and intent.name == "evidence_ingest"
            and self.repo.get_active_target(telegram_user_id) is None
        ):
            return self._handle_user_profile_update(text)
        pending_target_profile = self._active_target_pending_profile_clarification(
            telegram_user_id
        )
        if pending_target_profile is not None and intent.name == "evidence_ingest":
            return self._handle_target_profile_clarification_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_target_profile,
            )
        if (
            active_target is not None
            and self._looks_like_deep_context_evidence_template_reply(text)
        ):
            return self._handle_target_profile_evidence_fill(
                telegram_user_id=telegram_user_id,
                text=text,
            )
        pending_date_review = self._active_target_pending_date_review(telegram_user_id)
        if pending_date_review is not None and intent.name in {
            "chat_advice",
            "date_review",
            "evidence_ingest",
        }:
            return self._handle_date_review_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_date_review,
            )
        pending_date_prepare = self._active_target_pending_date_prepare(
            telegram_user_id
        )
        if pending_date_prepare is not None and (
            intent.name in {
                "chat_advice",
                "date_prepare",
                "evidence_ingest",
            }
            or (
                intent.name == "date_review"
                and not self._looks_like_explicit_date_review_request(text)
            )
        ):
            return self._handle_date_prepare_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending_date_prepare,
            )
        if active_target is not None and intent.name in {
            "conflict_repair",
            "date_prepare",
            "date_review",
        }:
            resource_guard = self._resource_request_advice_guard(
                active_target,
                self._recent_evidence(active_target.id),
                text,
            )
            if resource_guard is not None:
                return resource_guard
        if intent.name == "date_prepare":
            return self._handle_date_prepare(
                telegram_user_id=telegram_user_id,
                text=text,
            )
        if intent.name == "date_review":
            return self._handle_date_review(
                telegram_user_id=telegram_user_id,
                text=text,
            )
        if intent.name == "conflict_repair":
            return self._handle_conflict_repair(
                telegram_user_id=telegram_user_id,
                text=text,
            )
        if intent.name in ADVICE_INTENTS:
            if self._should_treat_advice_text_as_feedback(
                telegram_user_id=telegram_user_id,
                intent_name=intent.name,
                text=text,
            ):
                return self._handle_feedback(
                    telegram_user_id=telegram_user_id,
                    text=text,
                )
            return self._handle_advice_intent(
                telegram_user_id=telegram_user_id,
                text=text,
                task=intent.name,
            )

        return "这个命令暂时还没接入。你可以先用 /new 小A 建档，或 /use 小A 切换对象。"

    def _handle_target_create(self, *, telegram_user_id: int, alias: str) -> str:
        created = False
        try:
            target = self.repo.create_target(alias=alias, source="telegram")
            message = f"已创建并切换到对象：{target.alias}"
            created = True
        except sqlite3.IntegrityError:
            target = self.repo.find_target_by_alias(alias)
            if target is None:
                raise
            switch_response = self._handle_target_switch(
                telegram_user_id=telegram_user_id,
                alias=target.alias,
            )
            switch_lines = switch_response.splitlines()
            if switch_lines:
                switch_lines[0] = f"对象已存在，已切换到对象：{target.alias}"
            return "\n".join(switch_lines)

        self.repo.set_active_target(telegram_user_id, target.id)
        if created:
            message = (
                message
                + "\n\n"
                + self._open_target_profile_clarification(target)
            )
        return self._message_with_user_profile_grounding(
            message,
            include_onboarding_hint=True,
        )

    def _handle_target_create_with_context(
        self,
        *,
        telegram_user_id: int,
        alias: str,
        text: str,
    ) -> str:
        pending_action = self._pending_target_creation_clarification()
        if pending_action is not None:
            self._save_pending_target_creation_text(pending_action, text)
            pending_action = self._pending_target_creation_clarification()
        else:
            self._handle_target_creation_request(text)
            pending_action = self._pending_target_creation_clarification()
        if pending_action is None:
            return self._handle_target_create(
                telegram_user_id=telegram_user_id,
                alias=alias,
            )
        return self._handle_target_creation_alias_followup(
            telegram_user_id=telegram_user_id,
            alias=alias,
            pending_action=pending_action,
        )

    def _handle_target_creation_request(self, text: str) -> str:
        existing = self._pending_target_creation_clarification()
        if existing is None:
            with MemoryTransaction(
                self.conn,
                transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
            ) as transaction:
                pending = self.repo.create_pending_action(
                    action_type=TARGET_CREATION_CLARIFICATION_ACTION,
                    payload={"original_text": text.strip()},
                    commit=False,
                )
                transaction.record_created("pending_actions", pending.id)
        else:
            pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
            with MemoryTransaction(
                self.conn,
                transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
            ) as transaction:
                self.repo.update_pending_action_payload(
                    existing.id,
                    {"original_text": text.strip()},
                    commit=False,
                )
                transaction.record_updated(
                    "pending_actions",
                    existing.id,
                    pending_snapshot,
                )
        return self._message_with_user_profile_grounding(
            self._target_creation_clarification_prompt(text),
            include_onboarding_hint=True,
        )

    def _handle_target_creation_cancel(self, pending_action: PendingAction) -> str:
        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        with MemoryTransaction(
            self.conn,
            transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
        ) as transaction:
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
        return self._message_with_user_profile_grounding(
            "已取消这个新对象建档草稿。没有创建对象，也没有写入对象档案。",
            include_onboarding_hint=True,
        )

    def _looks_like_pending_target_creation_cancel(self, text: str) -> bool:
        normalized = text.strip().lower()
        markers = [
            "取消刚才",
            "取消这个建档",
            "取消建档",
            "算了不建",
            "不建了",
            "先不建",
            "放弃建档",
            "cancel this",
            "skip this",
            "never mind",
            "don't create it",
            "do not create it",
            "don't create this",
            "do not create this",
            "not create this one",
            "not create this target",
        ]
        return any(marker in normalized for marker in markers)

    def _target_creation_request_is_explicit_for_active_target(
        self,
        text: str,
    ) -> bool:
        markers = [
            "帮我建档",
            "给她建档",
            "建个档",
            "新对象",
            "添加对象",
            "新增对象",
            "认识一下",
            "想认识",
            "想加她",
            "想找她",
            "new target",
            "create target",
            "add target",
            "i met a girl",
            "met a girl",
            "i saw a girl",
            "saw a girl",
            "girl on douyin",
            "girl from work",
        ]
        normalized = text.lower()
        return any(marker in normalized for marker in markers)

    def _is_long_target_text(self, text: str) -> bool:
        return len(text.strip()) > LONG_TEXT_CONFIRMATION_CHAR_LIMIT

    def _long_text_summary_from_save_prefix(self, text: str) -> str | None:
        stripped = text.strip()
        for prefix in LONG_TEXT_SAVE_PREFIXES:
            if stripped.lower().startswith(prefix.lower()):
                return stripped[len(prefix) :].strip()
        return None

    def _handle_long_text_summary_save(
        self,
        *,
        target: Target,
        summary: str,
        pending_action: PendingAction,
    ) -> str:
        if not summary:
            return "\n".join(
                [
                    "请在“保存长文本：”后面写 5-8 条事实摘要。",
                    "尽量保留：她的关键原话、你的上一句、回复时间/节奏、你想判断的问题。",
                ]
            )

        payload = pending_action.payload
        original_text = str(payload.get("original_text") or "")
        original_char_count = int(
            payload.get("original_char_count") or len(original_text)
        )
        original_preview = str(
            payload.get("preview") or self._compact_text(original_text)
        )
        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        with MemoryTransaction(
            self.conn,
            target_id=target.id,
            transaction_type=LONG_TEXT_CONFIRMATION_ACTION,
        ) as transaction:
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
            evidence = self.repo.add_evidence(
                target_id=target.id,
                source_type="long_text_summary",
                raw_content=summary,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            self.repo.update_evidence_analysis(
                evidence_id=evidence.id,
                target_id=target.id,
                raw_content=summary,
                extracted_facts={
                    "source_kind": "long_text_summary",
                    "summary": summary,
                    "original_text": original_text,
                    "original_char_count": original_char_count,
                    "original_preview": original_preview,
                },
                agent_observations=[
                    "原始长文本仅作追溯来源，不作为后续 prompt 直接证据。"
                ],
                commit=False,
            )

        return "\n".join(
            [
                "长文本摘要已保存。",
                f"对象：{target.alias}",
                "这次只保存你的压缩事实摘要；原始长文本保留为追溯来源，不会直接进入后续 prompt。",
                f"记忆写入：对象 {target.alias}｜证据 1",
            ]
        )

    def _open_long_text_confirmation(
        self,
        *,
        target: Target,
        text: str,
        intent_name: str,
    ) -> str:
        clean_text = text.strip()
        payload = {
            "target_id": target.id,
            "alias": target.alias,
            "intent_name": intent_name,
            "original_text": clean_text,
            "original_char_count": len(clean_text),
            "preview": self._compact_text(clean_text),
        }
        existing = self.repo.get_latest_open_pending_action(
            action_type=LONG_TEXT_CONFIRMATION_ACTION,
            target_id=target.id,
        )
        with MemoryTransaction(
            self.conn,
            target_id=target.id,
            transaction_type=LONG_TEXT_CONFIRMATION_ACTION,
        ) as transaction:
            if existing is None:
                pending = self.repo.create_pending_action(
                    action_type=LONG_TEXT_CONFIRMATION_ACTION,
                    payload=payload,
                    commit=False,
                )
                transaction.record_created("pending_actions", pending.id)
            else:
                pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
                self.repo.update_pending_action_payload(
                    existing.id,
                    payload,
                    commit=False,
                )
                transaction.record_updated(
                    "pending_actions",
                    existing.id,
                    pending_snapshot,
                )

        return "\n".join(
            [
                "长文本处理",
                f"对象：{target.alias}",
                (
                    "这段内容太长，我先不直接丢进模型或写进对象记忆。"
                    "这样可以避免聊天记录污染上下文，也省掉不必要的模型成本。"
                ),
                f"长度：{len(clean_text)} 字；建议先压缩到 5-8 条事实。",
                "预览：" + self._compact_text(clean_text),
                "",
                "请先压缩成你愿意长期保存的事实摘要，尤其保留：",
                "- 她的关键原话和你的上一句。",
                "- 回复时间、回复节奏、是否主动延展。",
                "- 你想让我判断的问题：回什么、是否继续、邀约、复盘还是先停。",
                "- 不确定的地方直接写不确定，不要补脑。",
                "",
                "可以直接这样回：",
                "保存长文本：1. 她说...；2. 我回...；3. 她多久后回...；4. 我想判断...",
            ]
        )

    def _save_pending_target_creation_attachment(
        self,
        *,
        message_type: str,
        attachment_path: str,
        caption: str | None,
    ) -> int:
        pending_attachment = {
            "message_type": message_type,
            "attachment_path": attachment_path,
            "caption": caption,
        }
        existing = self._pending_target_creation_clarification()
        if existing is None:
            with MemoryTransaction(
                self.conn,
                transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
            ) as transaction:
                pending = self.repo.create_pending_action(
                    action_type=TARGET_CREATION_CLARIFICATION_ACTION,
                    payload={
                        "pending_attachment": pending_attachment,
                        "pending_attachments": [pending_attachment],
                    },
                    commit=False,
                )
                transaction.record_created("pending_actions", pending.id)
            return 1

        pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
        existing_attachments = self._pending_attachments_from_payload(
            existing.payload
        )
        pending_payload = dict(existing.payload)
        pending_payload["pending_attachment"] = pending_attachment
        pending_payload["pending_attachments"] = [
            *existing_attachments,
            pending_attachment,
        ]
        with MemoryTransaction(
            self.conn,
            transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
        ) as transaction:
            self.repo.update_pending_action_payload(
                existing.id,
                pending_payload,
                commit=False,
            )
            transaction.record_updated(
                "pending_actions",
                existing.id,
                pending_snapshot,
            )
        return len(pending_payload["pending_attachments"])

    def _target_creation_attachment_pending_receipt(
        self,
        attachment_count: int,
    ) -> str:
        return f"当前已收 {attachment_count} 份待建档资料；直接回复代号后我会一起放进新对象档案。"

    def _save_pending_target_creation_text(
        self,
        pending_action: PendingAction,
        text: str,
    ) -> int:
        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        pending_payload = dict(pending_action.payload)
        pending_texts = self._pending_texts_from_payload(pending_payload)
        pending_texts.append(text.strip())
        pending_payload["pending_texts"] = pending_texts
        with MemoryTransaction(
            self.conn,
            transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
        ) as transaction:
            self.repo.update_pending_action_payload(
                pending_action.id,
                pending_payload,
                commit=False,
            )
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
        return len(pending_texts)

    def _target_creation_text_pending_receipt(
        self,
        text_count: int,
    ) -> str:
        return f"已收 {text_count} 段待建档文字背景；直接回复代号后我会一起放进新对象档案。"

    def _looks_like_pending_target_creation_short_context(self, text: str) -> bool:
        return (
            self._looks_like_target_reply_update(text)
            or self._looks_like_target_profile_fact_update(text)
        )

    def _looks_like_target_profile_fact_update(self, text: str) -> bool:
        normalized = text.strip().lower()
        if not normalized:
            return False
        markers = [
            "她喜欢",
            "她主页",
            "她简介",
            "她资料",
            "她照片",
            "她视频",
            "她是我",
            "她和我",
            "她住",
            "她在",
            "我们见过",
            "见过",
            "是我同事",
            "是我同学",
            "我同事",
            "我同学",
            "一个公司",
            "主页写",
            "主页说",
            "简介说",
            "资料写",
            "profile says",
            "bio says",
            "she likes",
            "she enjoys",
            "she is my",
            "she is from my",
            "she lives in",
            "she works in",
            "we met",
            "my coworker",
            "my classmate",
            "my office",
            "her bio",
        ]
        return any(marker in normalized for marker in markers)

    def _handle_target_creation_alias_followup(
        self,
        *,
        telegram_user_id: int,
        alias: str,
        pending_action: PendingAction,
    ) -> str:
        alias = alias.strip()
        if not alias:
            return self._target_creation_clarification_prompt()

        created = False
        try:
            target = self.repo.create_target(alias=alias, source="telegram")
            message = f"已创建并切换到对象：{target.alias}"
            created = True
        except sqlite3.IntegrityError:
            target = self.repo.find_target_by_alias(alias)
            if target is None:
                raise
            message = f"对象已存在，已切换到对象：{target.alias}"

        self.repo.set_active_target(telegram_user_id, target.id)
        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        with MemoryTransaction(
            self.conn,
            target_id=target.id,
            transaction_type=TARGET_CREATION_CLARIFICATION_ACTION,
        ) as transaction:
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )

        original_text = self._combined_pending_target_creation_text(
            pending_action.payload
        )
        pending_attachments = self._pending_attachments_from_payload(
            pending_action.payload
        )
        pending_video_text_context = (
            self._pending_attachments_have_initial_video_text_context(
                original_text=original_text,
                pending_attachments=pending_attachments,
            )
        )
        followup_sections: list[str] = []
        if pending_video_text_context:
            followup_sections.append("已把文字背景和视频一起作为初始上下文。")
        for pending_attachment in pending_attachments:
            attachment_response = self.handle_attachment(
                telegram_user_id=telegram_user_id,
                message_type=pending_attachment["message_type"],
                attachment_path=pending_attachment["attachment_path"],
                caption=pending_attachment["caption"],
                suppress_video_caption_followup=(
                    pending_video_text_context
                    and pending_attachment["message_type"] == "telegram_video"
                ),
            )
            followup_sections.append(
                "\n".join(
                    [
                        "已把"
                        + self._target_creation_attachment_followup_label(
                            pending_attachment["message_type"]
                        )
                        + "作为这个对象的初始证据处理：",
                        attachment_response,
                    ]
                )
            )

        if not original_text:
            if followup_sections:
                return self._message_with_user_profile_grounding(
                    message + "\n\n" + "\n\n".join(followup_sections),
                    include_onboarding_hint=True,
                )
            if created:
                message = (
                    message
                    + "\n\n"
                    + self._open_target_profile_clarification(target)
                )
            return self._message_with_user_profile_grounding(
                message,
                include_onboarding_hint=True,
            )

        self._open_target_profile_clarification(target)
        pending_profile = self._active_target_pending_profile_clarification(
            telegram_user_id
        )
        if pending_profile is None:
            if followup_sections:
                return self._message_with_user_profile_grounding(
                    message + "\n\n" + "\n\n".join(followup_sections),
                    include_onboarding_hint=True,
                )
            return self._message_with_user_profile_grounding(
                message,
                include_onboarding_hint=True,
            )

        profile_response = self._handle_target_profile_clarification_followup(
            telegram_user_id=telegram_user_id,
            text=original_text,
            pending_action=pending_profile,
        )
        followup_sections.append(
            "\n".join(
                [
                    "已把你刚才这段作为这个对象的初始背景处理：",
                    profile_response,
                ]
            )
        )
        return self._message_with_user_profile_grounding(
            message + "\n\n" + "\n\n".join(followup_sections),
            include_onboarding_hint=True,
        )

    def _pending_texts_from_payload(
        self,
        payload: dict[str, object],
    ) -> list[str]:
        pending_texts = payload.get("pending_texts")
        if not isinstance(pending_texts, list):
            return []
        return [
            str(text).strip()
            for text in pending_texts
            if str(text).strip()
        ]

    def _combined_pending_target_creation_text(
        self,
        payload: dict[str, object],
    ) -> str:
        original_text = str(payload.get("original_text") or "").strip()
        pending_texts = self._pending_texts_from_payload(payload)
        parts = [text for text in [original_text, *pending_texts] if text]
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        return "\n\n".join(
            f"待建档文字背景 {index}: {part}"
            for index, part in enumerate(parts, start=1)
        )

    def _pending_attachments_from_payload(
        self,
        payload: dict[str, object],
    ) -> list[dict[str, str | None]]:
        pending_attachments = payload.get("pending_attachments")
        attachments: list[dict[str, str | None]] = []
        if isinstance(pending_attachments, list):
            for item in pending_attachments:
                if not isinstance(item, dict):
                    continue
                attachment = self._pending_attachment_from_raw_payload(item)
                if attachment is not None:
                    attachments.append(attachment)
        if attachments:
            return attachments

        attachment = self._pending_attachment_from_payload(payload)
        return [attachment] if attachment is not None else []

    def _pending_attachment_from_payload(
        self,
        payload: dict[str, object],
    ) -> dict[str, str | None] | None:
        pending_attachment = payload.get("pending_attachment")
        if not isinstance(pending_attachment, dict):
            return None
        return self._pending_attachment_from_raw_payload(pending_attachment)

    def _pending_attachment_from_raw_payload(
        self,
        pending_attachment: dict[str, object],
    ) -> dict[str, str | None] | None:
        message_type = str(pending_attachment.get("message_type") or "").strip()
        attachment_path = str(pending_attachment.get("attachment_path") or "").strip()
        if not message_type or not attachment_path:
            return None

        caption = pending_attachment.get("caption")
        return {
            "message_type": message_type,
            "attachment_path": attachment_path,
            "caption": str(caption) if caption is not None else None,
        }

    def _pending_attachments_have_initial_video_text_context(
        self,
        *,
        original_text: str,
        pending_attachments: list[dict[str, str | None]],
    ) -> bool:
        if not any(
            attachment["message_type"] == "telegram_video"
            for attachment in pending_attachments
        ):
            return False
        return self._text_mentions_video_or_comment_context(original_text)

    def _looks_like_pending_target_creation_supplemental_text(
        self,
        text: str,
    ) -> bool:
        stripped = text.strip()
        if len(stripped) < 18:
            return False
        normalized = stripped.lower()
        markers = [
            "补充",
            "主页",
            "简介",
            "评论区",
            "评论",
            "视频",
            "照片",
            "截图",
            "线索",
            "她说",
            "她回复",
            "她喜欢",
            "同事",
            "同学",
            "朋友",
            "现实",
            "线下",
            "见过",
            "见面",
            "微信",
            "还没加",
            "认识",
            "关系",
            "慢一点",
            "profile",
            "public profile",
            "comment",
            "video",
            "caption",
            "context",
            "screenshot",
            "notes",
        ]
        return any(marker in normalized for marker in markers)

    def _looks_like_pending_target_creation_non_alias_question(
        self,
        text: str,
    ) -> bool:
        stripped = text.strip()
        if not stripped or not self._looks_like_deep_context_request(stripped):
            return False
        if "?" in stripped or "？" in stripped:
            return True

        normalized = stripped.lower()
        english_question_starters = (
            "what ",
            "who ",
            "when ",
            "where ",
            "why ",
            "how ",
            "is ",
            "are ",
            "am ",
            "do ",
            "does ",
            "did ",
            "should ",
            "can ",
            "could ",
            "would ",
            "will ",
        )
        if normalized.startswith(english_question_starters):
            return True

        chinese_question_markers = (
            "吗",
            "呢",
            "么",
            "什么",
            "如何",
            "怎么",
            "适不适合",
            "合不合",
            "是不是",
            "有没有",
        )
        return any(marker in stripped for marker in chinese_question_markers)

    def _text_mentions_video_or_comment_context(self, text: str) -> bool:
        normalized = text.strip().lower()
        if len(normalized) < 12:
            return False
        markers = [
            "视频",
            "评论区",
            "评论",
            "弹幕",
            "video",
            "clip",
            "reel",
            "comment",
            "caption",
        ]
        return any(marker in normalized for marker in markers)

    def _handle_target_switch(self, *, telegram_user_id: int, alias: str) -> str:
        target = self.repo.find_target_by_alias(alias)
        if target is None:
            return f"没找到对象：{alias}。你可以先用 /new {alias} 建档。"

        self.repo.set_active_target(telegram_user_id, target.id)
        profile = self.repo.get_target_profile(target.id)
        target, profile, reality_boundary_kind = self._target_summary_view(
            target,
            profile,
        )
        lines = [
            f"已切换到对象：{target.alias}",
            f"阶段：{target.relationship_stage.value}",
            "档案：" + self._target_profile_maturity_label(target, profile),
            f"当前策略：{target.current_strategy or '暂未设置'}",
        ]
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        lines.extend(self._brief_user_profile_lines(user_profile))
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        investment_signal_summary = self._investment_signal_summary(
            self._recent_evidence(target.id)
        )
        if investment_signal_summary.has_signals:
            lines.append(
                "投入信号："
                + self._brief_investment_signal_line(investment_signal_summary)
            )
        if investment_signal_summary.resource_count:
            lines.append(
                "资源边界：资源/帮忙请求不是亲密或投入证据；"
                "不要用钱、礼物或帮忙去换关系推进。"
            )
        self._append_pending_target_creation_reminder(lines)
        pending_date_prepare_line = self._brief_pending_date_prepare_line(target)
        if pending_date_prepare_line is not None:
            lines.append(pending_date_prepare_line)
            pending_date_prepare_fill_line = (
                self._pending_date_prepare_fill_template_line(target)
            )
            if pending_date_prepare_fill_line is not None:
                lines.append(pending_date_prepare_fill_line)
        pending_date_review_line = self._brief_pending_date_review_line(target)
        if pending_date_review_line is not None:
            lines.append(pending_date_review_line)
            lines.append(self._pending_date_review_fill_template_line())
        lines.extend(self._pending_video_caption_display_lines(target))
        lines.extend(self._pending_attachment_context_display_lines(target))
        lines.extend(self._pending_image_context_display_lines(target))
        next_context_lines = self._target_profile_next_context_lines(target, profile)
        if next_context_lines:
            lines.append(next_context_lines[0])
        strategy_level_line = self._target_strategy_level_line(target)
        if strategy_level_line is not None:
            lines.append(strategy_level_line)
        lines.extend(self._brief_evidence_maturity_gap_lines(target))
        next_action_lines = (
            self._target_profile_next_action_lines(target.id)
            if profile is not None
            else []
        )
        if next_action_lines:
            lines.extend(["下一步动作"])
            self._append_list(lines, next_action_lines)
        memory_summary_lines = self._status_memory_summary_lines(target.id)
        if memory_summary_lines:
            lines.append("长期记忆摘要")
            lines.extend(self._derived_context_boundary_lines())
            lines.extend(memory_summary_lines)
        advice_records = self.repo.list_recent_advice_for_target(target.id)
        lines.extend(
            self._status_feedback_loop_lines(target.id, advice_records)
        )
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target.id
        )
        post_date_quality_line = self._brief_post_offline_review_quality_line(
            interaction_events=interaction_events,
            evidence_items=self._recent_evidence(target.id),
        )
        if post_date_quality_line is not None:
            lines.append(post_date_quality_line)
        lines.extend(
            self._status_self_control_watch_lines(interaction_events)
        )
        lines.append("快速查看：/brief；完整状态：/status")
        return "\n".join(lines)

    def _handle_target_list(self, telegram_user_id: int) -> str:
        targets = self.repo.list_targets()
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        if not targets:
            lines = [
                "还没有对象档案。可以用 /new <代号> 新建一个，或者直接说“这是新认识的女生，帮我建档”。",
                "只读：这页不会写入新记忆。",
                "对象范围：暂无对象；建档后每个对象独立显示。",
            ]
            lines.extend(self._brief_user_profile_lines(user_profile))
            pending_strength_line = self._pending_strength_discovery_line()
            if pending_strength_line is not None:
                lines.append(pending_strength_line)
            self._append_pending_target_creation_reminder(lines)
            return "\n".join(lines)

        active_target = self.repo.get_active_target(telegram_user_id)
        active_id = active_target.id if active_target is not None else None
        lines = [
            "对象列表",
            "只读：这页不会写入新记忆。",
            "对象范围：每个对象独立显示；当前对象标记为（当前）。",
        ]
        lines.extend(self._brief_user_profile_lines(user_profile))
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        self._append_pending_target_creation_reminder(lines)
        target_lines: list[str] = []
        has_derived_context_marker = False
        has_open_question_marker = False
        for target in targets:
            marker = "（当前）" if target.id == active_id else ""
            source = target.source or "未知"
            profile = self.repo.get_target_profile(target.id)
            maturity = self._target_profile_maturity_label(target, profile)
            parts = [
                f"- {target.alias}{marker}",
                f"来源：{source}",
                f"阶段：{target.relationship_stage.value}",
                f"档案：{maturity}",
            ]
            next_context_lines = self._target_profile_next_context_lines(
                target,
                profile,
            )
            if next_context_lines:
                next_context = next_context_lines[0].removeprefix(
                    "下一条最该补："
                ).rstrip("。")
                parts.append("补：" + self._compact_text(next_context))
            interaction_events = self.repo.list_recent_interaction_events_for_target(
                target.id
            )
            evidence_marker = self._target_list_evidence_marker(
                target.id,
                interaction_events,
            )
            if evidence_marker is not None:
                parts.append(f"证据：{evidence_marker}")
            else:
                evidence_maturity_marker = (
                    self._target_list_evidence_maturity_marker(target)
                )
                if evidence_maturity_marker is not None:
                    parts.append(f"证据：{evidence_maturity_marker}")
            evidence_type_marker = self._target_list_evidence_type_marker(
                target.id,
                interaction_events,
            )
            post_date_quality_line = self._brief_post_offline_review_quality_line(
                interaction_events=interaction_events,
                evidence_items=self._recent_evidence(target.id),
            )
            if post_date_quality_line is not None:
                parts.append(post_date_quality_line.removesuffix("。"))
            date_prepare_pending_marker = (
                self._target_list_date_prepare_pending_marker(target.id)
            )
            if date_prepare_pending_marker is not None:
                parts.append(f"待补约会：{date_prepare_pending_marker}")
            date_review_pending_marker = (
                self._target_list_date_review_pending_marker(target.id)
            )
            if date_review_pending_marker is not None:
                parts.append(f"待补复盘：{date_review_pending_marker}")
            video_pending_marker = self._target_list_video_caption_pending_marker(
                target.id
            )
            if video_pending_marker is not None:
                parts.append(f"待补视频：{video_pending_marker}")
            voice_pending_marker = self._target_list_voice_transcript_pending_marker(
                target.id
            )
            if voice_pending_marker is not None:
                parts.append(f"待补语音：{voice_pending_marker}")
            attachment_pending_marker = (
                self._target_list_attachment_context_pending_marker(target.id)
            )
            if attachment_pending_marker is not None:
                parts.append(f"待补附件：{attachment_pending_marker}")
            image_pending_marker = self._target_list_image_context_pending_marker(
                target.id
            )
            if image_pending_marker is not None:
                parts.append(f"待补图片：{image_pending_marker}")
            resource_marker = self._target_list_resource_marker(target.id)
            if resource_marker is not None:
                parts.append(f"资源：{resource_marker}")
            if self.repo.get_latest_target_profile_update_for_target(target.id):
                parts.append("画像：有依据")
            memory_summary_marker = self._target_list_memory_summary_marker(
                target.id
            )
            if memory_summary_marker is not None:
                parts.append(f"记忆：{memory_summary_marker}")
                if memory_summary_marker.startswith("有摘要"):
                    has_derived_context_marker = True
            latest_advice = self.repo.get_latest_advice_for_target(target.id)
            if latest_advice is not None:
                learning_marker = self._target_list_latest_advice_learning_marker(
                    latest_advice
                )
                if learning_marker == "已反馈":
                    has_derived_context_marker = True
                parts.append(f"学习：{learning_marker}")
            recent_feedback_risk = self._recent_feedback_self_control_risk(
                interaction_events
            )
            if recent_feedback_risk is not None:
                parts.append(f"自控：{recent_feedback_risk}")
            if evidence_type_marker is not None:
                parts.append(f"层：{evidence_type_marker}")
            if self._target_strategy_level_line(target) is not None:
                parts.append("策略：公开资料层")
            open_question_marker = self._target_list_open_question_marker(profile)
            if open_question_marker is not None:
                parts.append(f"待确认：{open_question_marker}")
                has_open_question_marker = True
            next_action_marker = self._target_list_next_action_marker(
                target.id,
                profile,
            )
            if next_action_marker is not None:
                parts.append(f"动作：{next_action_marker}")
            parts.append(
                "判断："
                + self._target_list_judgment_confidence_marker(
                    target.id,
                    interaction_events,
                )
            )
            target_lines.append(
                " | ".join(parts)
            )
        if has_derived_context_marker:
            lines.extend(self._derived_context_boundary_lines())
        if has_open_question_marker:
            lines.append("待确认问题不是对象证据；补事实后再更新判断。")
            lines.append("补对象：关于待确认问题，我观察到：")
        lines.extend(target_lines)
        return "\n".join(lines)

    def _target_list_memory_summary_marker(self, target_id: str) -> str | None:
        summary = self._target_memory_summary_record(target_id)
        if summary is None or not summary.content:
            if self._has_recent_interaction_events(target_id):
                return "摘要未建立，已有近期互动"
            return None
        freshness = self._memory_summary_freshness(target_id, summary)
        if not freshness.has_recent_events:
            return "有摘要，暂无近期互动"
        if freshness.uncovered_recent_event_count:
            return (
                "有摘要，未覆盖新互动 "
                f"{freshness.uncovered_recent_event_count} 条"
            )
        return "有摘要，已覆盖最近互动"

    def _target_list_latest_advice_learning_marker(
        self,
        advice: AdviceRecord,
    ) -> str:
        if advice.user_sent is False:
            return "语气校准"
        if advice.outcome_summary:
            return "已反馈"
        return "待 /feedback"

    def _pending_target_creation_switch_reminder(
        self,
        pending_action: PendingAction,
    ) -> str:
        pending_line = self._context_target_creation_pending_line(pending_action)
        pending_summary = pending_line.removeprefix("- 新对象建档：")
        return (
            "待建档提醒：还有一个新对象草稿在等代号；"
            + pending_summary
            + "。直接回复代号可完成建档；/cancel 可取消这个草稿；"
            "附件会先进入这个待建档草稿。"
        )

    def _handle_target_profile(self, telegram_user_id: int) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()

        insights = self.repo.list_recent_insights_for_target(active_target.id)
        profile = self.repo.get_target_profile(active_target.id)
        active_target, profile, reality_boundary_kind = self._target_summary_view(
            active_target,
            profile,
        )
        evidence_items = self._recent_evidence(active_target.id)
        target_profile_depth = self._target_profile_depth_level(
            active_target,
            profile,
        )
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        lines = [
            f"对象档案：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            "画像边界：对象档案是随证据更新的工作画像，不是长期定论。",
            f"来源：{active_target.source or '未知'}",
            f"阶段：{active_target.relationship_stage.value}",
            f"当前策略：{active_target.current_strategy or '暂未设置'}",
            "",
            "结构化画像",
            profile.summary or "暂未设置",
            *self._target_summary_memory_correction_hint_lines(profile),
            f"身份信息：{self._format_collection(profile.identity) if profile.identity else '暂未设置'}",
            *self._target_identity_memory_correction_hint_lines(profile),
            f"关系背景：{self._format_collection(profile.relationship_context) if profile.relationship_context else '暂未设置'}",
            *self._target_relationship_context_memory_correction_hint_lines(profile),
            f"沟通风格：{self._format_collection(profile.communication_style) if profile.communication_style else '暂未设置'}",
            *self._target_communication_memory_correction_hint_lines(profile),
            f"兴趣信号：{self._format_collection(profile.interest_signals) if profile.interest_signals else '暂未设置'}",
            f"犹豫信号：{self._format_collection(profile.hesitation_signals) if profile.hesitation_signals else '暂未设置'}",
            *self._target_signal_memory_correction_hint_lines(profile),
            f"偏好：{self._format_collection(profile.preferences) if profile.preferences else '暂未设置'}",
            *self._target_preference_memory_correction_hint_lines(profile),
            *self._display_direct_preference_evidence_lines(
                self._target_profile_dict(active_target, profile)
            ),
            *self._display_public_profile_preference_boundary_lines(
                self._target_profile_dict(active_target, profile)
            ),
            *self._display_superseded_preference_lines(profile.preferences),
            *self._display_age_power_boundary_lines(
                self._target_profile_dict(active_target, profile)
            ),
            f"边界与雷区：{self._format_collection(profile.boundaries_and_taboo) if profile.boundaries_and_taboo else '暂未设置'}",
            *self._target_boundary_memory_correction_hint_lines(profile),
            f"匹配评估：{self._format_collection(profile.match_assessment) if profile.match_assessment else '暂未设置'}",
            *self._target_match_memory_correction_hint_lines(profile),
            f"风险摘要：{profile.risk_summary or '暂未设置'}",
            *self._target_risk_memory_correction_hint_lines(profile),
            f"待确认问题：{self._format_collection(profile.open_questions) if profile.open_questions else '暂未设置'}",
            *self._target_open_question_memory_correction_hint_lines(profile),
            *self._target_profile_open_question_fill_lines(profile),
            "",
            "档案成熟度",
        ]
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        self._append_list(
            lines,
            self._target_profile_maturity_lines(active_target, profile),
        )
        lines.append(
            "对象档案来源："
            f"最近证据 {len(evidence_items)} 条；判断 {len(insights)} 条"
        )
        lines.append(
            "判断置信度："
            + self._deep_report_confidence_label(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            )
        )
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        post_date_quality_line = self._brief_post_offline_review_quality_line(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if post_date_quality_line is not None:
            lines.append(post_date_quality_line)
        profile_update_audit_lines = self._target_profile_update_audit_lines(
            active_target.id
        )
        if profile_update_audit_lines:
            lines.extend(["", "最近画像依据"])
            self._append_list(lines, profile_update_audit_lines)
        self._append_pending_target_creation_reminder(lines)
        lines.append(f"对象档案深度：{target_profile_depth}")
        lines.append(
            "深度约束："
            + self._display_target_profile_depth_guardrail(target_profile_depth)
        )
        lines.append(
            "策略动作约束："
            + self._display_target_profile_depth_action(target_profile_depth)
        )
        strategy_level_line = self._target_strategy_level_line(active_target)
        if strategy_level_line is not None:
            lines.append(strategy_level_line)
        investment_signal_lines = self._investment_signal_lines(evidence_items)
        if investment_signal_lines:
            lines.extend(["", "投入信号层"])
            self._append_list(lines, investment_signal_lines)
        relationship_boundary_timeline_lines = (
            self._deep_report_relationship_boundary_timeline_lines(evidence_items)
        )
        if relationship_boundary_timeline_lines:
            lines.extend(["", "关系边界时间线"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, relationship_boundary_timeline_lines)
        evidence_type_lines = self._status_evidence_type_lines(evidence_items)
        if evidence_type_lines:
            lines.extend(["", "证据类型分层"])
            self._append_list(lines, evidence_type_lines)
        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_lines:
            lines.extend(["", "证据权重提醒"])
            self._append_list(lines, evidence_weight_lines)
        evidence_maturity_gap_lines = self._deep_context_evidence_maturity_gap_lines(
            active_target
        )
        if evidence_maturity_gap_lines:
            lines.extend(["", "证据成熟度缺口"])
            self._append_list(lines, evidence_maturity_gap_lines)
        has_derived_context_boundary = False
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        if memory_summary_lines:
            lines.extend([
                "",
                "长期记忆摘要",
                *self._derived_context_boundary_lines(),
            ])
            has_derived_context_boundary = True
            self._append_list(lines, memory_summary_lines)
        lines.extend(["", "还缺的背景"])
        self._append_list(
            lines,
            self._target_profile_display_context_gap_lines(active_target, profile),
        )
        next_context_lines = self._target_profile_next_context_lines(
            active_target,
            profile,
        )
        if evidence_maturity_gap_lines:
            next_context_lines = [
                "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。",
                *next_context_lines,
            ]
        if next_context_lines:
            lines.extend(["", "下一条建议补充"])
            self._append_list(lines, next_context_lines)
        next_action_lines = self._target_profile_next_action_lines(
            active_target.id
        )
        if next_action_lines:
            lines.extend(["", "下一步动作"])
            self._append_list(lines, next_action_lines)
        offline_review_lines = self._status_recent_offline_review_lines(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if offline_review_lines:
            lines.extend(["", "最近线下互动"])
            self._append_list(lines, offline_review_lines)
        lines.extend(["", "近期反馈学习"])
        self._append_list(
            lines,
            self._recent_feedback_learning_lines(active_target.id),
        )
        lines.extend(self._status_self_control_watch_lines(interaction_events))
        latest_advice_outcome_lines = self._latest_advice_outcome_lines(
            active_target.id
        )
        lines.extend(["", "最近建议成效"])
        if latest_advice_outcome_lines and not has_derived_context_boundary:
            lines.extend(self._derived_context_boundary_lines())
        self._append_list(lines, latest_advice_outcome_lines)
        lines.extend(
            [
                "",
                "近期判断",
            ]
        )
        self._append_list(
            lines,
            [
                f"{insight.claim}（信心 {insight.confidence:.2f}）"
                for insight in insights
            ],
        )
        return "\n".join(lines)

    def _recent_feedback_learning_lines(self, target_id: str) -> list[str]:
        events = self.repo.list_recent_interaction_events_for_target(target_id)
        feedback_lines = [
            self._compact_text(event.summary)
            for event in events
            if event.event_type == "user_feedback"
        ]
        return feedback_lines[:3]

    def _latest_advice_outcome_lines(self, target_id: str) -> list[str]:
        advice = self.repo.get_latest_advice_for_target(target_id)
        if advice is None:
            return []
        sent = self._format_sent_status(advice.user_sent)
        lines = [
            "建议策略：" + self._compact_text(advice.strategy),
            "用户采用：" + (advice.user_selected_variant or "暂未回传"),
            "已发送：" + sent,
            "结果：" + (advice.outcome_summary or "暂无回传结果"),
        ]
        unsent_boundary = self._unsent_advice_outcome_boundary_line(advice)
        if unsent_boundary is not None:
            lines.append(unsent_boundary)
        if advice.outcome_evidence_id is not None:
            outcome_evidence = self.repo.get_evidence(advice.outcome_evidence_id)
            lines.append(
                "结果依据："
                + self._compact_text(self._evidence_event_text(outcome_evidence))
            )
        if not advice.outcome_summary:
            lines.append(
                "学习闭环：这条建议还没有回传结果。"
                "用 /feedback 告诉我她怎么回、多久回、你实际发了哪版。"
            )
        if advice.draft_natural:
            lines.insert(
                1,
                "最近自然稿：" + self._compact_text(advice.draft_natural),
            )
        return lines

    def _status_memory_summary_lines(self, target_id: str) -> list[str]:
        summary = self._target_memory_summary_record(target_id)
        if summary is None or not summary.content:
            return []
        lines = [
            self._format_status_memory_summary_line(line)
            for line in summary.content.splitlines()
            if line.strip()
        ]
        lines = self._prioritized_status_memory_summary_lines(
            self._non_empty_memory_summary_lines(lines)
        )[:7]
        lines.append(
            f"记忆来源：覆盖事件 {len(summary.covered_event_ids)} 条"
        )
        lines.extend(self._memory_summary_covered_event_preview_lines(summary))
        refresh_line = self._memory_summary_refresh_source_line(summary)
        if refresh_line is not None:
            lines.append(refresh_line)
        freshness_line = self._memory_summary_freshness_line(target_id, summary)
        if freshness_line is not None:
            lines.append(freshness_line)
        return lines

    def _memory_summary_covered_event_preview_lines(
        self,
        summary: MemorySummary,
    ) -> list[str]:
        lines: list[str] = []
        for event_id in summary.covered_event_ids[:3]:
            try:
                event = self.repo.get_interaction_event(event_id)
            except KeyError:
                continue
            lines.append(
                "覆盖预览："
                + self._compact_text(f"{event.event_type}：{event.summary}")
            )
        return lines

    def _memory_summary_refresh_source_line(
        self,
        summary: MemorySummary,
    ) -> str | None:
        source = self.repo.get_latest_memory_summary_refresh_source(summary.id)
        if source is None:
            return None
        transaction_label = self._undo_transaction_type_label(
            source.transaction_type
        )
        operation_label = (
            "创建长期摘要" if source.operation == "created" else "更新长期摘要"
        )
        return f"最近刷新：{transaction_label}；{operation_label}。"

    def _memory_summary_freshness_line(
        self,
        target_id: str,
        summary: MemorySummary,
    ) -> str | None:
        freshness = self._memory_summary_freshness(target_id, summary)
        if not freshness.has_recent_events:
            return None
        if freshness.uncovered_recent_event_count:
            return (
                "记忆新鲜度：未覆盖新互动 "
                f"{freshness.uncovered_recent_event_count} 条；"
                "长期记忆摘要还没覆盖最新互动；判断时优先看时间线和最新证据。"
            )
        return "记忆新鲜度：已覆盖最近互动。"

    def _advice_memory_summary_line(self, target_id: str) -> str | None:
        summary = self._target_memory_summary(target_id)
        if not summary:
            return None
        memory_lines = [
            self._format_status_memory_summary_line(line)
            for line in summary.splitlines()
            if line.strip()
        ]
        memory_lines = self._non_empty_memory_summary_lines(memory_lines)
        preferred_prefixes = (
            "现实校准：",
            "现实动作：",
            "自控校准：",
            "自控动作：",
            "优势校准：",
            "优势动作：",
            "语气校准：",
            "语气动作：",
            "档案摘要：",
            "近期事件：",
            "兴趣信号：",
            "犹豫信号：",
            "风险摘要：",
            "记忆策略：",
            "阶段记忆：",
            "现实记忆：",
            "自控记忆：",
            "优势记忆：",
            "语气记忆：",
        )
        preferred_lines: list[str] = []
        for prefix in preferred_prefixes:
            preferred_lines.extend(
                line
                for line in memory_lines
                if line.startswith(prefix) and line not in preferred_lines
            )
        display_lines = preferred_lines or [
            line for line in memory_lines if not line.startswith("对象：")
        ]
        if not display_lines:
            return None
        return "长期记忆：" + "；".join(display_lines[:2])

    def _format_status_memory_summary_line(self, line: str) -> str:
        line = self._compact_text(line)
        if line.startswith("Rolling target summary for "):
            alias = line.removeprefix("Rolling target summary for ").rstrip(".")
            return f"对象：{alias}"
        prefix_labels = {
            "Stage: ": "阶段记忆：",
            "Current strategy: ": "记忆策略：",
            "Profile: ": "档案摘要：",
            "Interest signals: ": "兴趣信号：",
            "Hesitation signals: ": "犹豫信号：",
            "Risk summary: ": "风险摘要：",
            "Recent events: ": "近期事件：",
            "Evidence type layer:": "证据类型记忆：",
            "Investment signal layer:": "投入信号记忆：",
            "Self-control layer:": "自控记忆：",
            "calibration_note: ": "自控校准：",
            "self_control_action: ": "自控动作：",
            "Strength calibration layer:": "优势记忆：",
            "strength_calibration_note: ": "优势校准：",
            "strength_action: ": "优势动作：",
            "Voice style calibration layer:": "语气记忆：",
            "voice_style_calibration_note: ": "语气校准：",
            "voice_style_action: ": "语气动作：",
            "Reality calibration layer:": "现实记忆：",
            "reality_calibration_note: ": "现实校准：",
            "reality_action: ": "现实动作：",
            "Resource request calibration layer:": "资源记忆：",
            "resource_action: ": "资源动作：",
            "Emotional support calibration layer:": "情绪支持记忆：",
            "emotional_support_action: ": "情绪支持动作：",
            "Light social calibration layer:": "轻社交记忆：",
            "light_social_action: ": "轻社交动作：",
            "Reply timing calibration layer:": "回复时机记忆：",
            "reply_timing_action: ": "回复时机动作：",
            "Polite low-information calibration layer:": "礼貌记忆：",
            "polite_low_info_action: ": "礼貌动作：",
            "No alternative time calibration layer:": "无替代时间记忆：",
            "no_alternative_action: ": "无替代时间动作：",
            "No reply calibration layer:": "未回复记忆：",
            "no_reply_action: ": "未回复动作：",
            "Jealousy attribution calibration layer:": "吃醋归因记忆：",
            "jealousy_action: ": "吃醋归因动作：",
            "Control boundary calibration layer:": "控制/占有记忆：",
            "control_action: ": "控制/占有动作：",
            "Sexual/body boundary calibration layer:": "性/身体记忆：",
            "sexualized_hint_action: ": "性/身体动作：",
            "Explicit rejection calibration layer:": "拒绝记忆：",
            "rejection_action: ": "拒绝动作：",
            "Workplace/shared-circle calibration layer:": "职场/共同圈子记忆：",
            "workplace_action: ": "职场/共同圈子动作：",
            "Power/age safety calibration layer:": "权力/年龄边界记忆：",
            "power_age_action: ": "权力/年龄动作：",
            "Warm friendliness calibration layer:": "友好暖信号记忆：",
            "warm_friendliness_action: ": "友好暖信号动作：",
            "Single date calibration layer:": "单次约会记忆：",
            "single_date_action: ": "单次约会动作：",
        }
        for prefix, label in prefix_labels.items():
            if line.startswith(prefix):
                return f"{label}{line.removeprefix(prefix)}"
        return line

    def _non_empty_memory_summary_lines(self, lines: list[str]) -> list[str]:
        return [
            line
            for line in lines
            if not line.endswith("：not set")
            and not line.endswith("：unknown")
            and not line.endswith("：none recorded")
        ]

    def _prioritized_status_memory_summary_lines(self, lines: list[str]) -> list[str]:
        priority_prefixes = (
            "对象：",
            "现实校准：",
            "现实动作：",
            "自控校准：",
            "自控动作：",
            "优势校准：",
            "优势动作：",
            "语气校准：",
            "语气动作：",
            "现实记忆：",
            "自控记忆：",
            "优势记忆：",
            "语气记忆：",
            "资源记忆：",
            "资源动作：",
            "情绪支持记忆：",
            "情绪支持动作：",
            "轻社交记忆：",
            "轻社交动作：",
            "回复时机记忆：",
            "回复时机动作：",
            "礼貌记忆：",
            "礼貌动作：",
            "无替代时间记忆：",
            "无替代时间动作：",
            "未回复记忆：",
            "未回复动作：",
            "吃醋归因记忆：",
            "吃醋归因动作：",
            "控制/占有记忆：",
            "控制/占有动作：",
            "性/身体记忆：",
            "性/身体动作：",
            "拒绝记忆：",
            "拒绝动作：",
            "职场/共同圈子记忆：",
            "职场/共同圈子动作：",
            "友好暖信号记忆：",
            "友好暖信号动作：",
            "单次约会记忆：",
            "单次约会动作：",
            "档案摘要：",
            "记忆策略：",
            "近期事件：",
        )
        prioritized: list[str] = []
        for prefix in priority_prefixes:
            prioritized.extend(
                line
                for line in lines
                if line.startswith(prefix) and line not in prioritized
            )
        prioritized.extend(line for line in lines if line not in prioritized)
        return prioritized

    def _handle_target_status(
        self,
        telegram_user_id: int,
        *,
        current_question: str | None = None,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()

        profile = self.repo.get_target_profile(active_target.id)
        active_target, profile, reality_boundary_kind = self._target_summary_view(
            active_target,
            profile,
        )
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        evidence_items = self._recent_evidence(active_target.id)
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        insights = self.repo.list_recent_insights_for_target(active_target.id)
        advice_records = self.repo.list_recent_advice_for_target(active_target.id)
        target_profile_depth = self._target_profile_depth_level(
            active_target,
            profile,
        )
        lines = [
            f"关系状态：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            f"阶段：{active_target.relationship_stage.value}",
            (
                "证据基线："
                f"{len(evidence_items)} 条证据，"
                f"{len(interaction_events)} 个事件，"
                f"{len(insights)} 条判断，"
                f"{len(advice_records)} 条建议记录"
            ),
            "判断置信度："
            + self._deep_report_confidence_label(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            ),
            f"对象档案深度：{target_profile_depth}",
            (
                "深度约束："
                + self._display_target_profile_depth_guardrail(target_profile_depth)
            ),
            (
                "策略动作约束："
                + self._display_target_profile_depth_action(target_profile_depth)
            ),
        ]
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        lines.extend(
            self._display_age_power_boundary_lines(
                self._target_profile_dict(active_target, profile)
            )
        )
        strategy_level_line = self._target_strategy_level_line(active_target)
        if strategy_level_line is not None:
            lines.append(strategy_level_line)
        post_date_quality_line = self._brief_post_offline_review_quality_line(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if post_date_quality_line is not None:
            lines.append(post_date_quality_line)
        acknowledged_unknown_line = (
            self._target_profile_acknowledged_unknown_grounding_line(profile)
        )
        if acknowledged_unknown_line is not None:
            lines.append(acknowledged_unknown_line)
        self._append_pending_target_creation_reminder(lines)
        pending_queue_lines = self._active_target_pending_queue_display_lines(
            active_target
        )
        if pending_queue_lines:
            lines.extend(["", "待补充"])
            self._append_list(lines, pending_queue_lines)
        lines.extend(["", "证据锚点"])
        self._append_list(
            lines,
            self._status_display_evidence_anchors(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
                insights=insights,
                advice_records=advice_records,
            ),
        )
        evidence_type_lines = self._status_evidence_type_lines(evidence_items)
        if evidence_type_lines:
            lines.extend(["", "证据类型分层"])
            self._append_list(lines, evidence_type_lines)
        offline_review_lines = self._status_recent_offline_review_lines(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if offline_review_lines:
            lines.extend(["", "最近线下互动"])
            self._append_list(lines, offline_review_lines)
        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_lines:
            lines.extend(["", "证据权重提醒"])
            self._append_list(lines, evidence_weight_lines)
        investment_signal_lines = self._investment_signal_lines(evidence_items)
        if investment_signal_lines:
            lines.extend(["", "投入信号层"])
            self._append_list(lines, investment_signal_lines)
        relationship_boundary_timeline_lines = (
            self._deep_report_relationship_boundary_timeline_lines(evidence_items)
        )
        if relationship_boundary_timeline_lines:
            lines.extend(["", "关系边界时间线"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, relationship_boundary_timeline_lines)
        offline_scene_lines = self._status_offline_scene_context_lines(profile)
        if offline_scene_lines:
            lines.extend(["", "线下场景提醒"])
            self._append_list(lines, offline_scene_lines)
        lines.extend(["", "判断依据"])
        self._append_list(
            lines,
            self._status_judgment_basis(active_target, profile),
        )
        next_context_lines = self._target_profile_next_context_lines(
            active_target,
            profile,
        )
        if next_context_lines:
            lines.extend(["", "下一条建议补充"])
            self._append_list(lines, next_context_lines)
        next_action_lines = self._target_profile_next_action_lines(
            active_target.id
        )
        if next_action_lines:
            lines.extend(["", "下一步动作"])
            self._append_list(lines, next_action_lines)
        current_action_judgment_lines = self._status_current_action_judgment_lines(
            advice_records=advice_records,
            interaction_events=interaction_events,
        )
        if current_action_judgment_lines:
            lines.extend(["", "当前执行判断"])
            self._append_list(lines, current_action_judgment_lines)
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        if memory_summary_lines:
            lines.extend(["", "长期记忆摘要", *self._derived_context_boundary_lines()])
            self._append_list(lines, memory_summary_lines)
        else:
            missing_memory_line = self._missing_memory_summary_recent_events_line(
                active_target.id
            )
            if missing_memory_line is not None:
                lines.extend(["", "长期记忆摘要"])
                self._append_list(lines, [missing_memory_line])
        feedback_trend_lines = self._status_recent_feedback_trend_lines(
            advice_records=advice_records,
            interaction_events=interaction_events,
        )
        if feedback_trend_lines:
            lines.extend(["", "近期反馈趋势"])
            self._append_list(lines, feedback_trend_lines)
        status_lines = [
            "",
            "建议状态："
            + self._status_stage_suggestion(active_target, evidence_items),
            "投入建议："
            + self._status_investment_guidance(
                active_target,
                profile,
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            ),
            "兴趣趋势："
            + self._status_interest_trend(
                profile,
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            ),
            "匹配评估："
            + (
                self._format_collection(profile.match_assessment)
                if profile.match_assessment
                else "证据还不够"
            ),
            "匹配雷达："
            + self._status_compatibility_radar(
                profile,
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            ),
        ]
        status_lines.extend(self._status_user_match_baseline_boundary_lines(user_profile))
        status_lines.append(f"风险摘要：{profile.risk_summary or '证据还不够'}")
        status_lines.extend(self._status_target_boundary_lines(profile))
        status_lines.extend(
            self._status_user_advantage_lines(
                user_profile,
                include_correction_hint=True,
                include_self_control_correction_hint=True,
                include_boundary_correction_hint=True,
            )
        )
        status_lines.extend(
            self._status_user_voice_lines(
                user_profile,
                include_correction_hint=True,
            )
        )
        status_lines.extend(self._status_user_profile_gap_lines(user_profile))
        if user_profile is not None and user_profile.summary.strip():
            user_priority_gap_lines = self._user_profile_priority_gap_lines(
                user_profile
            )
            if user_priority_gap_lines:
                status_lines.append("用户画像优先缺口")
                status_lines.extend(user_priority_gap_lines[:3])
                self._append_user_profile_direct_fill_template(
                    status_lines,
                    user_profile,
                )
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            status_lines.append(pending_strength_line)
        status_lines.extend(self._status_subjective_attribution_lines(current_question))
        status_lines.extend(
            self._status_high_pressure_escalation_lines(current_question)
        )
        status_lines.extend(
            self._status_self_pressure_check_lines(current_question)
        )
        status_lines.extend(
            self._status_self_control_watch_lines(interaction_events)
        )
        status_lines.extend(
            self._status_feedback_loop_lines(active_target.id, advice_records)
        )
        status_lines.extend(
            [
                (
                    "当前策略："
                    f"{active_target.current_strategy or '暂未设置'}"
                ),
                "下一步：" + self._next_status_move(active_target, profile),
                self._evidence_trend_reminder(),
                "不确定性：" + self._status_uncertainty(profile),
            ]
        )
        lines.extend(status_lines)
        return "\n".join(lines)

    def _missing_memory_summary_recent_events_line(
        self,
        target_id: str,
    ) -> str | None:
        if self._target_memory_summary_record(target_id) is not None:
            return None
        if self._has_recent_interaction_events(target_id):
            return "长期记忆摘要未建立；已有近期互动，后续写入后会压缩。"
        return None

    def _handle_target_brief_status(self, telegram_user_id: int) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()

        profile = self.repo.get_target_profile(active_target.id)
        active_target, profile, reality_boundary_kind = self._target_summary_view(
            active_target,
            profile,
        )
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        evidence_items = self._recent_evidence(active_target.id)
        insights = self.repo.list_recent_insights_for_target(active_target.id)
        target_profile_depth = self._target_profile_depth_level(
            active_target,
            profile,
        )
        advice_records = self.repo.list_recent_advice_for_target(active_target.id)
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        signal_summary = self._investment_signal_summary(evidence_items)
        lines = [
            f"状态速览：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            "阶段：" + active_target.relationship_stage.value,
            "建议状态："
            + self._status_stage_suggestion(active_target, evidence_items),
            "投入信号：" + self._brief_investment_signal_line(signal_summary),
            "下一步：" + self._next_status_move(active_target, profile),
        ]
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        self._append_pending_target_creation_reminder(lines)
        pending_queue_lines = self._active_target_pending_queue_display_lines(
            active_target
        )
        if pending_queue_lines:
            lines.extend(["", "待补充"])
            self._append_list(lines, pending_queue_lines)
        if signal_summary.resource_count:
            lines.append(
                "资源边界：资源/帮忙请求不是亲密或投入证据；"
                "先看她是否也投入时间、回应和具体安排；"
                "不要用钱、礼物或帮忙去换关系推进。"
            )
        if signal_summary.no_reply_count:
            lines.append(
                "回复边界：未回复不是兴趣升温证据，也不是她在等你继续推进；"
                "先停追问和补解释。"
            )
        if signal_summary.no_alternative_count:
            lines.append(
                "无替代时间边界：下次吧/最近忙/没给具体时间不是机会承诺；"
                "只看她之后是否主动补安排。"
            )
        if signal_summary.emotional_support_count:
            lines.append(
                "情绪支持边界：倾诉/吐槽/要安慰不是亲密或投入证据；"
                "不要用情绪价值换关系推进。"
            )
        if signal_summary.control_count:
            lines.append(
                "控制边界：查岗、要求报备、限制社交或看手机不是健康亲密或投入证据；"
                "先看她是否尊重边界、信任你、愿意沟通不安。"
            )
        if signal_summary.jealousy_attribution_count:
            lines.append(
                "吃醋归因边界：提到前任、其他男生或有人追她不是兴趣升温证据；"
                "不要用竞争或证明价值来回应。"
            )
        if signal_summary.sexualized_hint_count:
            lines.append(
                "性/身体边界：开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据；"
                "先看她是否明确舒适、主动延续、尊重边界。"
            )
        if signal_summary.polite_low_info_count:
            lines.append(
                "礼貌边界：哈哈、嗯嗯、好的这类低信息回应不是稳定好感；"
                "只低压接住，看她是否主动延续或反问。"
            )
        if signal_summary.light_social_count:
            lines.append(
                "轻社交边界：点赞/关注/分享/转发/收藏/保存/看主页只能作为触达线索，"
                "不是稳定好感；先看她是否愿意私聊、延续、反问。"
            )
        if signal_summary.reply_timing_count:
            lines.append(
                "回复时机边界：回复快、已读、在线、正在输入只说明平台时机，"
                "不是稳定好感或坏感证据；继续看内容、反问、具体安排。"
            )
        relationship_boundary_line = self._brief_relationship_boundary_line(
            evidence_items
        )
        if relationship_boundary_line is not None:
            lines.append(relationship_boundary_line)
        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_lines:
            lines.append("证据权重：" + evidence_weight_lines[0])
        evidence_type_marker = self._compact_evidence_type_marker(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_type_marker is not None:
            lines.append("证据层：" + evidence_type_marker)
        strategy_level_line = self._target_strategy_level_line(active_target)
        if strategy_level_line is not None:
            lines.append(strategy_level_line)
        lines.extend(self._brief_evidence_maturity_gap_lines(active_target))
        brief_post_date_line = self._brief_post_offline_review_quality_line(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if brief_post_date_line is not None:
            lines.append(brief_post_date_line)
        lines.append(
            "判断置信度："
            + self._brief_judgment_confidence_marker(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            )
        )
        lines.extend(self._brief_target_profile_lines(active_target, profile))
        lines.append(
            "对象档案来源："
            f"最近证据 {len(evidence_items)} 条；判断 {len(insights)} 条"
        )
        profile_update_audit_lines = self._target_profile_update_audit_lines(
            active_target.id
        )
        profile_update_anchor = next(
            (
                line
                for line in profile_update_audit_lines
                if line.startswith("画像依据：")
            ),
            None,
        )
        if profile_update_anchor is not None:
            lines.append("最近" + profile_update_anchor)
            profile_update_boundary = next(
                (
                    line
                    for line in profile_update_audit_lines
                    if line.startswith("画像依据边界：")
                ),
                None,
            )
            if profile_update_boundary is not None:
                lines.append("最近" + profile_update_boundary)
        elif profile_update_audit_lines:
            lines.append("最近画像依据：有，见 /context")
        lines.append(f"对象档案深度：{target_profile_depth}")
        lines.append(
            "深度约束："
            + self._display_target_profile_depth_guardrail(target_profile_depth)
        )
        lines.append(
            "策略动作约束："
            + self._display_target_profile_depth_action(target_profile_depth)
        )
        acknowledged_unknown_line = (
            self._target_profile_acknowledged_unknown_grounding_line(profile)
        )
        if acknowledged_unknown_line is not None:
            lines.append(acknowledged_unknown_line)
        brief_open_question_lines = self._brief_profile_open_question_lines(
            profile
        )
        if brief_open_question_lines:
            lines.extend(brief_open_question_lines)
        lines.extend(self._brief_user_profile_lines(user_profile))
        if user_profile is not None and user_profile.summary.strip():
            user_priority_gap_lines = self._user_profile_priority_gap_lines(
                user_profile
            )
            if user_priority_gap_lines:
                lines.append("用户画像优先缺口")
                lines.extend(user_priority_gap_lines[:3])
                self._append_user_profile_direct_fill_template(
                    lines,
                    user_profile,
                )
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        brief_match_baseline_line = self._brief_user_match_baseline_line(user_profile)
        if brief_match_baseline_line is not None:
            lines.append(brief_match_baseline_line)
        brief_self_control_line = self._brief_user_self_control_line(user_profile)
        if brief_self_control_line is not None:
            lines.append(brief_self_control_line)
        lines.extend(self._status_user_voice_lines(user_profile))
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        if memory_summary_lines:
            lines.append("长期记忆摘要")
            lines.extend(self._derived_context_boundary_lines())
            lines.extend(memory_summary_lines)
        else:
            missing_memory_line = self._missing_memory_summary_recent_events_line(
                active_target.id
            )
            if missing_memory_line is not None:
                lines.append("长期记忆摘要")
                lines.append(missing_memory_line)
        lines.extend(
            self._status_feedback_loop_lines(active_target.id, advice_records)
        )
        feedback_trend_lines = self._status_recent_feedback_trend_lines(
            advice_records=advice_records,
            interaction_events=interaction_events,
        )
        if feedback_trend_lines:
            lines.append("近期反馈趋势")
            lines.extend(feedback_trend_lines)
        lines.extend(
            self._status_self_control_watch_lines(interaction_events)
        )
        current_action_judgment_lines = self._status_current_action_judgment_lines(
            advice_records=advice_records,
            interaction_events=interaction_events,
        )
        if current_action_judgment_lines:
            lines.append("当前执行判断")
            lines.append("执行判断边界：行动校准，不是她的兴趣证据。")
            self._append_list(lines, current_action_judgment_lines)
        next_action_lines = (
            self._target_profile_next_action_lines(active_target.id)
            if profile is not None
            else []
        )
        if next_action_lines:
            lines.append("下一步动作")
            self._append_list(lines, next_action_lines)
        if active_target.current_strategy:
            lines.append("当前策略：" + active_target.current_strategy)
        lines.append("完整状态：/status")
        return "\n".join(lines)

    def _brief_pending_date_prepare_line(self, target: Target) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=DATE_PREPARE_CLARIFICATION_ACTION,
            target_id=target.id,
        )
        if pending is None:
            return None
        if pending.payload.get("public_profile_boundary") is True:
            return "待补约会准备：先补她对你本人的直接回应，再合并约会准备。"
        return "待补约会准备：补时间地点、关系阶段、偏好雷区和你的目标。"

    def _pending_date_prepare_fill_template_line(self, target: Target) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=DATE_PREPARE_CLARIFICATION_ACTION,
            target_id=target.id,
        )
        if pending is None or pending.payload.get("public_profile_boundary") is True:
            return None
        return "补约会：时间地点、关系阶段、她的偏好雷区、你的目标。"

    def _brief_pending_date_review_line(self, target: Target) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=DATE_REVIEW_CLARIFICATION_ACTION,
            target_id=target.id,
        )
        if pending is None:
            return None
        return "待补约会复盘：补见面过程、她的反应、你的感受和下一步困惑。"

    def _pending_date_review_fill_template_line(self) -> str:
        return "补复盘：见面多久、是否单独、她的反应、分别时氛围、约后有没有继续回应。"

    def _pending_video_caption_display_lines(self, target: Target) -> list[str]:
        pending = self.repo.get_latest_open_pending_action(
            action_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if pending is None:
            return []
        return [
            "待补视频说明：补可见文字、评论区重点、她的回应或关键场景。",
            "补视频：视频里她说/展示了什么；评论区重点；你想判断什么。",
            "视频边界：我不会自动猜视频内容；视频/评论线索只能找话题和避雷，不是她的投入证据。",
        ]

    def _pending_voice_transcript_display_lines(self, target: Target) -> list[str]:
        pending = self.repo.get_latest_open_pending_action(
            action_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if pending is None:
            return []
        return [
            "待补语音转写：补语音原话、摘要、语气、前后文和你想判断的问题。",
            "补语音：她语音原话/摘要是...；语气...；前后文...；我想判断...",
            "语音边界：我不会自动转写或猜语音内容；只根据你补的文字/摘要更新档案。",
        ]

    def _pending_attachment_context_display_lines(self, target: Target) -> list[str]:
        pending = self.repo.get_latest_open_pending_action(
            action_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if pending is None:
            return []
        return [
            "待补附件说明：补附件里的关键文字、摘要、来源位置和你想判断的问题。",
            "补附件：这是聊天导出的关键文字：...；来源位置：...；我想判断...",
            "附件边界：我不会自动解析文件内容；只根据你补的文字/摘要更新档案。",
        ]

    def _pending_image_context_display_lines(self, target: Target) -> list[str]:
        pending = self.repo.get_latest_open_pending_action(
            action_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if pending is None:
            return []
        return [
            "待补图片说明：补图片类型、关键文字和你想判断什么。",
            "补图片：这是主页截图；图里关键文字是...；我想判断...",
            "图片边界：类型不明确的图片先不生成建议；公开资料只能找话题和避雷，不是她的投入证据。",
        ]

    def _brief_profile_open_question_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        open_questions = [
            str(question).strip()
            for question in self._coerce_list(profile.open_questions)
            if str(question).strip()
        ]
        if not open_questions:
            return []
        first_question = open_questions[0]
        return [
            "待确认：" + first_question,
            f"补对象：关于 {first_question}，我观察到：",
            "边界：待确认问题不是对象证据；补事实后再更新判断。",
        ]

    def _target_profile_open_question_fill_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        open_questions = [
            str(question).strip()
            for question in self._coerce_list(profile.open_questions)
            if str(question).strip()
        ]
        if not open_questions:
            return []
        first_question = open_questions[0]
        return [
            f"补对象：关于 {first_question}，我观察到：",
            "待确认问题不是对象证据；补事实后再更新判断。",
        ]

    def _append_pending_target_creation_reminder(self, lines: list[str]) -> None:
        pending_target_creation = self._pending_target_creation_clarification()
        if pending_target_creation is None:
            return
        lines.append(
            self._pending_target_creation_switch_reminder(
                pending_target_creation
            )
        )

    def _handle_context_panel(self, telegram_user_id: int) -> str:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        lines = [
            "上下文面板",
            "只读：这页不会写入新记忆。",
        ]
        lines.extend(self._context_user_profile_lines(user_profile))

        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            lines.extend(self._context_pending_action_lines(active_target_id=None))
            lines.extend(
                [
                    "当前对象：未选择",
                    "对象入口：用 /new <代号> 建档，或用 /use <代号> 切换。",
                ]
            )
            return "\n".join(lines)

        profile = self.repo.get_target_profile(active_target.id)
        evidence_items = self._recent_evidence(active_target.id)
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        advice_records = self.repo.list_recent_advice_for_target(active_target.id)
        insights = self.repo.list_recent_insights_for_target(active_target.id)
        target_profile_depth = self._target_profile_depth_level(
            active_target,
            profile,
        )
        lines.extend(
            [
                f"当前对象：{active_target.alias}",
                f"阶段：{active_target.relationship_stage.value}",
                "对象档案：" + self._target_profile_maturity_label(
                    active_target,
                    profile,
                ),
                "对象档案来源："
                f"最近证据 {len(evidence_items)} 条；判断 {len(insights)} 条",
                f"对象档案深度：{target_profile_depth}",
                "深度约束："
                + self._display_target_profile_depth_guardrail(
                    target_profile_depth
                ),
                "策略动作约束："
                + self._display_target_profile_depth_action(target_profile_depth),
            ]
        )
        acknowledged_unknown_line = (
            self._target_profile_acknowledged_unknown_grounding_line(profile)
        )
        if acknowledged_unknown_line is not None:
            lines.append(acknowledged_unknown_line)
        lines.extend(
            self._context_audit_lines(
                target=active_target,
                advice_records=advice_records,
            )
        )
        profile_update_audit_lines = self._target_profile_update_audit_lines(
            active_target.id
        )
        if profile_update_audit_lines:
            lines.append("最近画像依据")
            lines.extend(profile_update_audit_lines)
        evidence_type_marker = self._compact_evidence_type_marker(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        lines.append("证据层：" + (evidence_type_marker or "暂无"))
        strategy_level_line = self._target_strategy_level_line(active_target)
        if strategy_level_line is not None:
            lines.append(strategy_level_line)
        evidence_maturity_gap_lines = self._deep_context_evidence_maturity_gap_lines(
            active_target
        )
        if evidence_maturity_gap_lines:
            lines.append("证据成熟度缺口")
            lines.extend(evidence_maturity_gap_lines)
        lines.append(
            "判断置信度："
            + self._deep_report_confidence_label(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            )
        )
        post_date_quality_line = self._brief_post_offline_review_quality_line(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if post_date_quality_line is not None:
            lines.append(post_date_quality_line)
        evidence_weight_marker = self._compact_evidence_weight_marker(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_marker is not None:
            lines.append("证据权重：" + evidence_weight_marker)
        investment_signal_lines = self._investment_signal_lines(evidence_items)
        if investment_signal_lines:
            lines.append("投入信号层")
            lines.extend(investment_signal_lines)
        relationship_boundary_timeline_lines = (
            self._deep_report_relationship_boundary_timeline_lines(evidence_items)
        )
        if relationship_boundary_timeline_lines:
            lines.append("关系边界时间线")
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, relationship_boundary_timeline_lines)
        evidence_anchor_lines = self._status_display_evidence_anchors(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
            insights=insights,
            advice_records=advice_records,
        )
        if evidence_anchor_lines:
            lines.append("证据锚点")
            lines.extend(evidence_anchor_lines)
        lines.extend(
            self._context_pending_action_lines(active_target_id=active_target.id)
        )
        if profile is not None:
            lines.extend(
                self._context_active_target_task_lines(
                    active_target,
                    profile,
                )
            )
        lines.extend(
            self._status_feedback_loop_lines(active_target.id, advice_records)
        )
        latest_advice_outcome_lines = self._latest_advice_outcome_lines(
            active_target.id
        )
        if latest_advice_outcome_lines:
            lines.append("最近建议成效")
            lines.extend(self._derived_context_boundary_lines())
            lines.extend(latest_advice_outcome_lines)
        feedback_trend_lines = self._status_recent_feedback_trend_lines(
            advice_records=advice_records,
            interaction_events=interaction_events,
        )
        if feedback_trend_lines:
            lines.append("近期反馈趋势")
            lines.extend(feedback_trend_lines)
        action_calibration_trend_lines = (
            self._context_action_calibration_trend_lines(interaction_events)
        )
        if action_calibration_trend_lines:
            lines.append("执行校准趋势")
            lines.extend(action_calibration_trend_lines)
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        if memory_summary_lines:
            lines.append("长期记忆摘要")
            lines.extend(self._derived_context_boundary_lines())
            lines.extend(memory_summary_lines)
        next_action_lines = (
            self._target_profile_next_action_lines(active_target.id)
            if profile is not None
            else []
        )
        if next_action_lines:
            lines.extend(["下一步动作"])
            self._append_list(lines, next_action_lines)
        lines.extend(self._status_self_control_watch_lines(interaction_events))
        lines.append("相关查看：/brief /status /timeline")
        return "\n".join(lines)

    def _handle_next_panel(self, telegram_user_id: int) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()

        profile = self.repo.get_target_profile(active_target.id)
        current_action_marker = self._target_list_next_action_marker(
            active_target.id,
            profile,
        )
        lines = [
            f"下一步：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            "当前动作：" + (current_action_marker or "看状态"),
        ]
        if active_target.current_strategy:
            lines.append("当前策略：" + active_target.current_strategy)
        next_action_lines = self._target_profile_next_action_lines(active_target.id)
        if next_action_lines:
            lines.append("下一步动作")
            self._append_list(lines, next_action_lines)
        pending_queue_lines = self._active_target_pending_queue_display_lines(
            active_target
        )
        if pending_queue_lines:
            lines.append("待补充")
            self._append_list(lines, pending_queue_lines)
        lines.append("相关查看：/brief /status /context /timeline")
        return "\n".join(lines)

    def _handle_memory_panel(self, telegram_user_id: int) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()

        advice_records = self.repo.list_recent_advice_for_target(active_target.id)
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        lines = [
            f"记忆面板：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            self._context_memory_summary_freshness_line(active_target.id),
        ]
        self._append_pending_target_creation_reminder(lines)
        memory_refresh_line = self._context_memory_refresh_queue_line(
            active_target.id
        )
        if memory_refresh_line is not None:
            lines.append(memory_refresh_line)
        lines.extend(
            [
                "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。",
                self._derived_context_forbidden_evidence_refs_line(),
            ]
        )
        if memory_summary_lines:
            lines.append("长期记忆摘要")
            self._append_list(lines, memory_summary_lines)
        else:
            missing_memory_line = self._missing_memory_summary_recent_events_line(
                active_target.id
            )
            if missing_memory_line is not None:
                lines.append("长期记忆摘要")
                self._append_list(lines, [missing_memory_line])
        feedback_loop_lines = self._status_feedback_loop_lines(
            active_target.id,
            advice_records,
        )
        if feedback_loop_lines:
            lines.append("反馈闭环")
            self._append_list(lines, feedback_loop_lines)
        latest_advice_outcome_lines = self._latest_advice_outcome_lines(
            active_target.id
        )
        if latest_advice_outcome_lines:
            lines.append("最近建议成效")
            self._append_list(lines, latest_advice_outcome_lines)
        current_action_judgment_lines = self._status_current_action_judgment_lines(
            advice_records=advice_records,
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                active_target.id
            ),
        )
        if current_action_judgment_lines:
            lines.append("当前执行判断")
            lines.append(
                "执行判断边界：这是同对象建议与反馈形成的行动校准，不是她的兴趣证据。"
            )
            self._append_list(lines, current_action_judgment_lines)
        pending_queue_lines = self._active_target_pending_queue_display_lines(
            active_target
        )
        if pending_queue_lines:
            lines.append("待补充")
            self._append_list(lines, pending_queue_lines)
        lines.append("相关查看：/context /timeline /status")
        return "\n".join(lines)

    def _handle_memory_search(self, telegram_user_id: int, *, query: str) -> str:
        normalized_query = query.strip()
        if not normalized_query:
            return "请提供搜索关键词，例如：/search 咖啡"
        if not self._search_query_has_enough_signal(normalized_query):
            return (
                "关键词太短。请换一个更具体的关键词，例如：/search 咖啡；"
                "英文或数字建议至少 2 个有效字符。"
            )

        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "当前没有选中的对象。请先用 /new 建档或 /use 切换对象，再搜索当前对象记忆。"
            )

        evidence_matches = [
            item
            for item in self.repo.list_evidence_for_target(active_target.id)
            if self._search_matches_evidence(item, normalized_query)
        ][:5]
        event_matches = [
            event
            for event in self.repo.list_recent_interaction_events_for_target(
                active_target.id,
                limit=50,
            )
            if self._search_matches_text(event.summary, normalized_query)
        ][:5]
        summary = self.repo.get_latest_memory_summary(
            summary_type="target_rollup",
            subject_type="target",
            subject_id=active_target.id,
        )
        summary_matches = (
            [summary]
            if summary is not None
            and self._search_matches_text(summary.content, normalized_query)
            else []
        )
        advice_matches = [
            advice
            for advice in self.repo.list_recent_advice_for_target(
                active_target.id,
                limit=50,
            )
            if self._search_matches_text(advice.strategy, normalized_query)
        ][:5]

        lines = [
            f"搜索：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            f"关键词：{normalized_query}",
            (
                f"命中概览：证据 {len(evidence_matches)}，"
                f"互动 {len(event_matches)}，"
                f"长期摘要 {len(summary_matches)}，"
                f"建议策略 {len(advice_matches)}"
            ),
        ]
        if (
            not evidence_matches
            and not event_matches
            and not summary_matches
            and not advice_matches
        ):
            lines.append("未找到当前对象里的匹配记录。")
            lines.append("搜索范围：证据原文/说明/结构化事实、互动摘要、长期摘要、建议策略。")
            lines.append("不搜索：草稿正文、附件路径、其他对象记忆；这也不是语义搜索。")
            lines.append("提示：这是本地关键词搜索，不是语义检索；可以换一个原文里的词。")
            return "\n".join(lines)

        if evidence_matches:
            lines.append("证据：")
            self._append_list(
                lines,
                [
                    self._search_evidence_display_line(item)
                    for item in evidence_matches
                ],
            )
        if event_matches:
            lines.append("互动：")
            self._append_list(
                lines,
                [
                    f"{event.event_type}：{self._compact_text(event.summary)}"
                    for event in event_matches
                ],
            )
        if summary_matches:
            lines.append("长期摘要：")
            self._append_list(
                lines,
                [
                    f"{summary.summary_type}：{self._compact_text(summary.content)}"
                    for summary in summary_matches
                ],
            )
        if advice_matches:
            lines.append("建议策略：")
            self._append_list(
                lines,
                [
                    f"advice#{advice.id}：{self._compact_text(advice.strategy)}"
                    for advice in advice_matches
                ],
            )
        return "\n".join(lines)

    def _search_matches_evidence(self, item: EvidenceItem, query: str) -> bool:
        texts = [
            item.raw_content or "",
            item.caption or "",
            self._format_collection(item.extracted_facts),
        ]
        return any(self._search_matches_text(text, query) for text in texts)

    def _search_matches_text(self, text: str, query: str) -> bool:
        return query.casefold() in text.casefold()

    def _search_query_has_enough_signal(self, query: str) -> bool:
        meaningful_chars = [char for char in query if char.isalnum()]
        if any("\u4e00" <= char <= "\u9fff" for char in meaningful_chars):
            return True
        return len(meaningful_chars) >= 2

    def _search_evidence_display_line(self, item: EvidenceItem) -> str:
        content = item.raw_content or item.caption or self._format_collection(
            item.extracted_facts
        )
        line = f"{item.source_type}#{item.id}：{self._compact_text(content)}"
        if item.attachment_path:
            line += "（附件路径已隐藏）"
        return line

    def _handle_privacy_panel(self, telegram_user_id: int) -> str:
        self.repo.upsert_telegram_user(telegram_user_id, allowed=True)
        active_target = self.repo.get_active_target(telegram_user_id)
        user_profile_count = self._count_table_rows("user_profile")
        target_count = self._count_table_rows("targets")
        evidence_count = self._count_table_rows("evidence_items")
        advice_count = self._count_table_rows("advice_records")
        summary_count = self._count_table_rows("memory_summaries")
        pending_count = self._count_open_pending_actions()
        active_pending_count = (
            self._count_open_pending_actions_for_target(active_target.id)
            if active_target is not None
            else None
        )
        active_target_line = (
            f"当前对象：{active_target.alias}"
            if active_target is not None
            else "当前对象：未选择"
        )
        active_pending_line = (
            f"当前对象待补：{active_pending_count} 个"
            if active_pending_count is not None
            else "当前对象待补：未选择对象"
        )
        pending_scope_line = (
            "待补范围：全局计数包含所有对象；当前对象待补只统计 "
            + active_target.alias
            + "。"
            if active_target is not None
            else "待补范围：全局计数包含所有对象；选择当前对象后可看对象级待补数。"
        )
        return "\n".join(
            [
                "隐私与记忆控制",
                "只读：这页不会写入新记忆，也不会调用模型。",
                "存储位置：用户画像、对象档案、证据、建议、反馈、长期摘要和待补问题保存在本地 SQLite；截图/文件保存在本地附件目录。",
                "使用范围：只处理授权用户的 Telegram 私聊；群聊消息会忽略。",
                "发送边界：我只给你建议和草稿，不会替你把消息发给对方。",
                "对象隔离：每个对象的档案、证据、建议和摘要按对象分开读取；当前对象视图不会展示其他对象内容。",
                "",
                "当前本地记忆计数",
                f"用户画像：{user_profile_count} 条",
                f"对象档案：{target_count} 个",
                f"证据：{evidence_count} 条",
                f"建议记录：{advice_count} 条",
                f"长期摘要：{summary_count} 条",
                f"待补问题：{pending_count} 个",
                active_target_line,
                active_pending_line,
                pending_scope_line,
                "",
                "你可以做什么",
                "- 用 /context 查看当前对象上下文边界和待补项。",
                "- 用 /memory 查看当前对象长期记忆摘要。",
                "- 用 /undo 撤销最近一次记忆写入。",
                "- 导出：在本机运行 python -m date_agent --config config.yaml --export-memory memory-export.json。",
                "- 备份：也可以停止程序后复制本地 SQLite 数据库和本地附件目录。",
                "- 删除：先导出备份；停止程序后运行 python -m date_agent --config config.yaml --delete-memory --confirm-delete-memory DELETE_ALL_LOCAL_DATE_AGENT_MEMORY。",
                "",
                "推荐顺序",
                "1. 先在 Telegram 发送 /privacy，确认这里显示的本地记忆范围和计数。",
                "2. 停止 bot 程序，避免导出或删除时还有新消息写入。",
                "3. 在本机运行 python -m date_agent --config config.yaml --export-memory memory-export.json。",
                "4. 打开导出的 JSON，确认你要保留或审计的资料已经在备份里。",
                "5. 只有确认要清空时，再运行带强确认短语的 --delete-memory 命令。",
            ]
        )

    def _handle_storage_panel(self, telegram_user_id: int) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "当前没有选中的对象。请先用 /new 建档或 /use 切换对象，"
                "再查看当前对象的本地存储审计。"
            )

        target_id = active_target.id
        evidence_count = self._count_target_rows("evidence_items", target_id)
        event_count = self._count_target_rows("interaction_events", target_id)
        advice_count = self._count_target_rows("advice_records", target_id)
        insight_count = self._count_target_insights(target_id)
        summary_count = self._count_target_memory_summaries(target_id)
        profile_update_count = self._count_target_rows(
            "target_profile_updates",
            target_id,
        )
        attachment_count = self._count_target_attachments(target_id)
        pending_count = self._count_open_pending_actions_for_target(target_id)
        return "\n".join(
            [
                f"存储审计：{active_target.alias}",
                "只读：这页不会写入新记忆，也不会调用模型。",
                f"对象范围：仅当前对象 {active_target.alias}",
                "",
                "当前对象本地计数",
                f"证据：{evidence_count} 条",
                f"互动事件：{event_count} 条",
                f"建议记录：{advice_count} 条",
                f"洞察判断：{insight_count} 条",
                f"长期摘要：{summary_count} 条",
                f"对象画像更新：{profile_update_count} 条",
                f"附件证据：{attachment_count} 条（路径已隐藏）",
                f"当前对象待补：{pending_count} 个",
                "",
                "审计边界",
                "不会展示草稿正文、附件路径或其他对象内容。",
                "长期摘要和建议成效只作校准层，不替代原始证据。",
                "相关查看：/context /memory /timeline /privacy /search <关键词>",
            ]
        )

    def _count_table_rows(self, table: str) -> int:
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def _count_target_rows(self, table: str, target_id: str) -> int:
        return int(
            self.conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE target_id = ?",
                (target_id,),
            ).fetchone()[0]
        )

    def _count_target_insights(self, target_id: str) -> int:
        return int(
            self.conn.execute(
                """
                SELECT COUNT(*)
                FROM insights
                WHERE subject_type = 'target'
                  AND subject_id = ?
                  AND status = 'active'
                """,
                (target_id,),
            ).fetchone()[0]
        )

    def _count_target_memory_summaries(self, target_id: str) -> int:
        return int(
            self.conn.execute(
                """
                SELECT COUNT(*)
                FROM memory_summaries
                WHERE subject_type = 'target'
                  AND subject_id = ?
                """,
                (target_id,),
            ).fetchone()[0]
        )

    def _count_target_attachments(self, target_id: str) -> int:
        return int(
            self.conn.execute(
                """
                SELECT COUNT(*)
                FROM evidence_items
                WHERE target_id = ?
                  AND attachment_path IS NOT NULL
                  AND attachment_path != ''
                """,
                (target_id,),
            ).fetchone()[0]
        )

    def _count_open_pending_actions(self) -> int:
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM pending_actions WHERE status = 'open'"
            ).fetchone()[0]
        )

    def _count_open_pending_actions_for_target(self, target_id: str) -> int:
        rows = self.conn.execute(
            "SELECT payload_json FROM pending_actions WHERE status = 'open'"
        ).fetchall()
        count = 0
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except json.JSONDecodeError:
                continue
            if payload.get("target_id") == target_id:
                count += 1
        return count

    def _context_audit_lines(
        self,
        *,
        target: Target,
        advice_records: list[AdviceRecord],
    ) -> list[str]:
        latest_advice = advice_records[0] if advice_records else None
        advice_chain = "有" if latest_advice is not None else "无"
        outcome_chain = (
            "有"
            if latest_advice is not None
            and latest_advice.outcome_evidence_id is not None
            else "无"
        )
        memory_freshness_line = self._context_memory_summary_freshness_line(
            target.id
        )
        lines = [
            "上下文审计",
            f"对象范围：仅当前对象 {target.alias}",
            "prompt 层：证据/长期记忆/待反馈/自控/语气/关系边界时间线",
            memory_freshness_line,
            "派生上下文边界：长期记忆/最近建议成效只用于校准，不作为新证据引用",
            self._derived_context_forbidden_evidence_refs_line(),
            f"证据链：建议={advice_chain}；结果={outcome_chain}",
            "写入：只读，不写记忆",
        ]
        memory_refresh_line = self._context_memory_refresh_queue_line(target.id)
        if memory_refresh_line is not None:
            lines.append(memory_refresh_line)
        return lines

    def _context_memory_summary_freshness_line(self, target_id: str) -> str:
        summary = self._target_memory_summary_record(target_id)
        if summary is None:
            if self._has_recent_interaction_events(target_id):
                return "长期记忆新鲜度：absent；长期记忆摘要未建立；已有近期互动"
            return "长期记忆新鲜度：absent；长期记忆摘要未建立"
        freshness = self._memory_summary_freshness(target_id, summary)
        if not freshness.has_recent_events:
            return "长期记忆新鲜度：fresh；暂无近期互动"
        if freshness.uncovered_recent_event_count:
            return (
                "长期记忆新鲜度：stale；未覆盖最近互动 "
                f"{freshness.uncovered_recent_event_count} 条；"
                "优先看时间线和最新证据"
            )
        return "长期记忆新鲜度：fresh；已覆盖最近互动"

    def _context_memory_refresh_queue_line(self, target_id: str) -> str | None:
        summary = self._target_memory_summary_record(target_id)
        if summary is None:
            if self._has_recent_interaction_events(target_id):
                return (
                    "记忆刷新队列：待建立摘要；已有近期互动会在后续写入时压缩；"
                    "当前判断优先看 /timeline 和最新证据。"
                )
            return None
        freshness = self._memory_summary_freshness(target_id, summary)
        if freshness.uncovered_recent_event_count:
            return (
                "记忆刷新队列：待压缩 "
                f"{freshness.uncovered_recent_event_count} 条；"
                "后续写入会刷新长期摘要；当前判断优先看 /timeline 和最新证据。"
            )
        return None

    def _has_recent_interaction_events(self, target_id: str) -> bool:
        return bool(
            self.repo.list_recent_interaction_events_for_target(
                target_id,
                limit=1,
            )
        )

    def _derived_context_boundary_line(self) -> str:
        return "派生上下文：长期记忆/建议成效只作校准，不替代原始证据。"

    def _derived_context_boundary_lines(self) -> list[str]:
        return [
            self._derived_context_boundary_line(),
            self._derived_context_forbidden_evidence_refs_line(),
        ]

    def _context_user_profile_lines(
        self,
        user_profile: UserProfile | None,
    ) -> list[str]:
        brief_lines = self._brief_user_profile_lines(user_profile)
        lines: list[str] = []
        for line in brief_lines:
            if line.startswith("可用优势："):
                lines.append("用户画像：" + line)
            else:
                lines.append(line)
        if user_profile is not None:
            lines.append(
                "用户画像来源：画像证据 "
                f"{self.repo.count_user_profile_evidence()} 条"
            )
        if user_profile is not None and user_profile.boundaries:
            lines.append(
                "你的边界：" + self._format_collection(user_profile.boundaries)
            )
        voice_lines = self._status_user_voice_lines(user_profile)
        if voice_lines:
            lines.append("用户语气层")
            lines.extend(voice_lines)
        if user_profile is not None and user_profile.summary.strip():
            user_priority_gap_lines = self._user_profile_priority_gap_lines(
                user_profile
            )
            if user_priority_gap_lines:
                lines.append("用户画像优先缺口")
                lines.extend(user_priority_gap_lines[:3])
                self._append_user_profile_direct_fill_template(
                    lines,
                    user_profile,
                )
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        return lines

    def _append_user_profile_direct_fill_template(
        self,
        lines: list[str],
        profile: UserProfile,
    ) -> None:
        direct_fill_template = self._user_profile_direct_fill_template(profile)
        if direct_fill_template is not None:
            lines.extend(["可直接补用户", direct_fill_template])

    def _user_profile_direct_fill_template(
        self,
        profile: UserProfile,
    ) -> str | None:
        if not self._user_profile_priority_gap_lines(profile):
            return None
        return (
            "补用户：别人夸过我做事稳；我平时聊天偏短、会紧张解释；"
            "工作日晚上精力有限；不能伪装收入、学历或经历。"
        )

    def _context_pending_action_lines(
        self,
        *,
        active_target_id: str | None,
    ) -> list[str]:
        pending_entries: list[tuple[PendingAction, str]] = []
        user_profile_pending = self.repo.get_latest_open_pending_action(
            action_type=USER_PROFILE_CLARIFICATION_ACTION,
        )
        if user_profile_pending is not None:
            pending_entries.append(
                (
                    user_profile_pending,
                    self._context_pending_action_line(
                        label="用户画像",
                        pending_action=user_profile_pending,
                        missing_field_labels=USER_PROFILE_DISPLAY_GAP_PROMPTS,
                        fallback="补充自然自我介绍里的关键缺口",
                        action_hint="用 /me <补充信息> 继续补画像",
                    ),
                )
            )

        target_creation_pending = self.repo.get_latest_open_pending_action(
            action_type=TARGET_CREATION_CLARIFICATION_ACTION,
        )
        if target_creation_pending is not None:
            pending_entries.append(
                (
                    target_creation_pending,
                    self._context_target_creation_pending_line(
                        target_creation_pending
                    ),
                )
            )

        if active_target_id is not None:
            for action_type, label, missing_field_labels, fallback, action_hint in [
                (
                    TARGET_PROFILE_CLARIFICATION_ACTION,
                    "对象档案",
                    TARGET_PROFILE_BASELINE_FIELD_DISPLAY_PROMPTS,
                    "补充认识来源、目前进展、兴趣线索、边界和下一步目标",
                    "直接回复这些事实，我会合并进当前对象档案",
                ),
                (
                    DATE_PREPARE_CLARIFICATION_ACTION,
                    "约会准备",
                    {},
                    self._context_date_prepare_pending_fallback(pending=None),
                    None,
                ),
                (
                    DATE_REVIEW_CLARIFICATION_ACTION,
                    "约会复盘",
                    {},
                    "补充见面过程、她的反应、你的感受和下一步困惑",
                    "直接回复这些细节，我会合并到这次复盘里",
                ),
                (
                    VIDEO_CAPTION_FOLLOWUP_ACTION,
                    "视频说明",
                    {},
                    "补充可见文字、评论、她的回应或关键场景；我不会自动猜视频内容",
                    "直接回复视频里的可见文字、评论或关键场景",
                ),
                (
                    VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
                    "语音转写",
                    {},
                    "补充语音原话、摘要、语气、前后文和你想判断的问题；我不会自动猜语音内容",
                    "直接回复语音原话/摘要、语气、前后文和你想判断什么",
                ),
                (
                    ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
                    "附件说明",
                    {},
                    "补充附件里的关键文字、摘要、来源位置和你想判断的问题；我不会自动解析文件内容",
                    "直接回复附件关键文字/摘要、来源位置和你想判断什么",
                ),
                (
                    IMAGE_CONTEXT_FOLLOWUP_ACTION,
                    "图片说明",
                    {},
                    "补充这张图是什么、关键文字、你想判断的问题",
                    "直接回复图片类型和关键文字；我会合并到当前对象档案",
                ),
            ]:
                pending = self.repo.get_latest_open_pending_action(
                    action_type=action_type,
                    target_id=active_target_id,
                )
                if pending is not None:
                    pending_entries.append(
                        (
                            pending,
                            self._context_pending_action_line(
                                label=label,
                                pending_action=pending,
                                missing_field_labels=missing_field_labels,
                                fallback=(
                                    self._context_date_prepare_pending_fallback(
                                        pending=pending
                                    )
                                    if action_type
                                    == DATE_PREPARE_CLARIFICATION_ACTION
                                    else fallback
                                ),
                                action_hint=(
                                    self._context_date_prepare_pending_action_hint(
                                        pending
                                    )
                                    if action_type
                                    == DATE_PREPARE_CLARIFICATION_ACTION
                                    else action_hint
                                ),
                            ),
                        )
                    )

        if not pending_entries:
            return []
        summary = self._context_pending_queue_summary_line(
            active_target_id=active_target_id,
            pending_actions=[entry[0] for entry in pending_entries],
        )
        items = [entry[1] for entry in pending_entries]
        return ["待补充", summary, *items]

    def _context_pending_queue_summary_line(
        self,
        *,
        active_target_id: str | None,
        pending_actions: list[PendingAction],
    ) -> str:
        scope = "当前对象" if active_target_id is not None else "全局"
        prefixes: list[str] = []
        for pending_action in pending_actions:
            prefix = self._context_pending_action_reply_prefix(
                pending_action.action_type
            )
            if prefix is None:
                continue
            prefixes.append(prefix.removesuffix("："))
        line = f"待补充队列：{scope} {len(pending_actions)} 项"
        if prefixes:
            line += "；可用前缀：" + "/".join(prefixes)
        line += "；直接复制对应前缀继续。"
        return line

    def _context_active_target_task_lines(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        profile_dict = self._target_profile_dict(target, profile)
        question_lines = self._target_profile_priority_question_lines(profile_dict)
        template = self._target_profile_direct_fill_template(profile_dict)
        if not question_lines and template is None:
            return []
        lines = ["待办汇总"]
        if question_lines:
            lines.append("对象优先问题队列")
            lines.extend(question_lines[:3])
        if template is not None:
            lines.extend(["可直接补档", template])
        lines.append("边界：只读查看，不会写入新记忆；这些问题不是对象证据。")
        return lines

    def _context_pending_action_line(
        self,
        *,
        label: str,
        pending_action: PendingAction,
        missing_field_labels: dict[str, str],
        fallback: str,
        action_hint: str | None = None,
    ) -> str:
        missing_fields = [
            str(field).strip()
            for field in self._coerce_list(
                pending_action.payload.get("missing_fields")
            )
            if str(field).strip()
        ]
        details = [
            self._strip_leading_bullet(missing_field_labels.get(field, field))
            for field in missing_fields
        ]
        if not details:
            details = [fallback]
        fields = [
            "状态：待补充",
            "缺口：" + "；".join(details[:2]),
        ]
        example = self._context_pending_action_example(
            pending_action.action_type,
            pending_action=pending_action,
        )
        if example is not None:
            fields.append(f"示例：{example}")
        reply_prefix = self._context_pending_action_reply_prefix(
            pending_action.action_type
        )
        if reply_prefix is not None:
            fields.append(f"回复前缀：{reply_prefix}")
        if action_hint is not None:
            fields.append(f"下一步：{action_hint}")
        fields.append("边界：只读查看，不会写入新记忆")
        return f"- {label}：" + "；".join(fields)

    def _context_date_prepare_pending_fallback(
        self,
        *,
        pending: PendingAction | None,
    ) -> str:
        if (
            pending is not None
            and pending.payload.get("public_profile_boundary") is True
        ):
            return "她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘"
        return "补充时间地点、关系阶段、她的偏好或雷区、你的目标"

    def _context_date_prepare_pending_action_hint(
        self,
        pending: PendingAction,
    ) -> str:
        if pending.payload.get("public_profile_boundary") is True:
            return "先补她对你本人的直接回应；有真实互动后再合并约会准备"
        return "直接回复这些细节，我会合并到这次约会准备里"

    def _context_pending_action_example(
        self,
        action_type: str,
        pending_action: PendingAction | None = None,
    ) -> str | None:
        if (
            action_type == DATE_PREPARE_CLARIFICATION_ACTION
            and pending_action is not None
            and pending_action.payload.get("public_profile_boundary") is True
        ):
            return "她刚回复我说周六下午可以，还反问去哪家店"
        examples = {
            USER_PROFILE_CLARIFICATION_ACTION: (
                "/me 我在深圳，做后端，平时偏慢热"
            ),
            TARGET_PROFILE_CLARIFICATION_ACTION: (
                "她是我同事，见过 3 次，目前只聊过工作"
            ),
            DATE_PREPARE_CLARIFICATION_ACTION: (
                "周六下午咖啡，刚认识两周，她喜欢安静"
            ),
            DATE_REVIEW_CLARIFICATION_ACTION: (
                "见面 1 小时，她主动问了我的周末"
            ),
            VIDEO_CAPTION_FOLLOWUP_ACTION: (
                "只描述视频可见内容、字幕、评论和她的回应"
            ),
            VOICE_TRANSCRIPT_FOLLOWUP_ACTION: (
                "她语音原话/摘要是...；语气...；前后文...；我想判断..."
            ),
            ATTACHMENT_CONTEXT_FOLLOWUP_ACTION: (
                "这是聊天导出的关键文字：她说周末可以喝咖啡；我想判断怎么回。"
            ),
            IMAGE_CONTEXT_FOLLOWUP_ACTION: (
                "这是主页截图；图里写了咖啡；我想低压开场"
            ),
        }
        return examples.get(action_type)

    def _context_pending_action_reply_prefix(self, action_type: str) -> str | None:
        prefix = CONTEXT_PENDING_REPLY_PREFIXES.get(action_type)
        if prefix is None:
            return None
        return prefix + "："

    def _context_pending_reply_prefix(
        self,
        text: str,
    ) -> tuple[str, str, bool] | None:
        normalized = text.strip()
        for action_type, prefix in CONTEXT_PENDING_REPLY_PREFIXES.items():
            prefixes = (
                prefix,
                *CONTEXT_PENDING_REPLY_PREFIX_ALIASES.get(action_type, ()),
            )
            matched_prefix = next(
                (
                    candidate
                    for candidate in prefixes
                    if normalized.startswith(candidate)
                ),
                None,
            )
            if matched_prefix is None:
                continue
            remainder = normalized.removeprefix(matched_prefix).lstrip()
            if not remainder:
                return action_type, "", True
            for separator in ("：", ":"):
                if remainder.startswith(separator):
                    payload = remainder.removeprefix(separator).strip()
                    return action_type, payload, not payload
        return None

    def _handle_context_pending_reply_prefix(
        self,
        *,
        telegram_user_id: int,
        prefix_action_type: str,
        text: str,
        missing_payload: bool = False,
    ) -> str | None:
        if missing_payload:
            return self._missing_context_pending_reply_prefix_payload_message(
                prefix_action_type
            )

        if prefix_action_type == USER_PROFILE_CLARIFICATION_ACTION:
            user_profile_text, user_profile_missing_payload = (
                self._strip_context_profile_nested_me_command(text)
            )
            if user_profile_missing_payload:
                return self._missing_context_pending_reply_prefix_payload_message(
                    prefix_action_type
                )
            return self._handle_user_profile_update(user_profile_text)

        if prefix_action_type == TARGET_PROFILE_CLARIFICATION_ACTION:
            pending = self._active_target_pending_profile_clarification(
                telegram_user_id
            )
            if pending is None:
                return self._handle_target_profile_evidence_fill(
                    telegram_user_id=telegram_user_id,
                    text=text,
                )
            return self._handle_target_profile_clarification_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        if prefix_action_type == DATE_PREPARE_CLARIFICATION_ACTION:
            pending = self._active_target_pending_date_prepare(telegram_user_id)
            if pending is None:
                return self._missing_context_pending_reply_prefix_message(
                    prefix_action_type
                )
            return self._handle_date_prepare_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        if prefix_action_type == DATE_REVIEW_CLARIFICATION_ACTION:
            pending = self._active_target_pending_date_review(telegram_user_id)
            if pending is None:
                return self._missing_context_pending_reply_prefix_message(
                    prefix_action_type
                )
            return self._handle_date_review_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        if prefix_action_type == VIDEO_CAPTION_FOLLOWUP_ACTION:
            pending = self._active_target_pending_video_caption_followup(
                telegram_user_id
            )
            if pending is None:
                return self._missing_context_pending_reply_prefix_message(
                    prefix_action_type
                )
            return self._handle_video_caption_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        if prefix_action_type == VOICE_TRANSCRIPT_FOLLOWUP_ACTION:
            pending = self._active_target_pending_voice_transcript_followup(
                telegram_user_id
            )
            if pending is None:
                return self._missing_context_pending_reply_prefix_message(
                    prefix_action_type
                )
            return self._handle_voice_transcript_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        if prefix_action_type == ATTACHMENT_CONTEXT_FOLLOWUP_ACTION:
            pending = self._active_target_pending_attachment_context_followup(
                telegram_user_id
            )
            if pending is None:
                return self._missing_context_pending_reply_prefix_message(
                    prefix_action_type
                )
            return self._handle_attachment_context_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        if prefix_action_type == IMAGE_CONTEXT_FOLLOWUP_ACTION:
            pending = self._active_target_pending_image_context_followup(
                telegram_user_id
            )
            if pending is None:
                return self._missing_context_pending_reply_prefix_message(
                    prefix_action_type
                )
            return self._handle_image_context_followup(
                telegram_user_id=telegram_user_id,
                text=text,
                pending_action=pending,
            )

        return None

    def _looks_like_wrong_target_notice(self, text: str) -> bool:
        normalized = text.strip().lower()
        english_markers = [
            "wrong target",
            "wrong person",
            "not about her",
            "not this target",
            "not this person",
            "different target",
            "different person",
            "for another target",
            "for another person",
            "for someone else",
            "meant for someone else",
            "belongs to someone else",
        ]
        if any(marker in normalized for marker in english_markers):
            return True
        chinese_markers = [
            "不是这个对象",
            "不是她",
            "不是这个人",
            "发错对象",
            "发错人",
            "另一个对象",
            "另一个人",
        ]
        return any(marker in text for marker in chinese_markers)

    def _wrong_target_notice_target(
        self,
        text: str,
        active_target: Target,
    ) -> Target | None:
        if not self._looks_like_named_wrong_target_notice(text):
            return None
        for target in self.repo.list_targets():
            if target.id == active_target.id:
                continue
            if self._text_mentions_target_alias(text, target.alias):
                return target
        return None

    def _looks_like_named_wrong_target_notice(self, text: str) -> bool:
        normalized = text.strip().casefold()
        english_ownership_markers = [
            "belongs to",
            "belonged to",
            "meant for",
            "was for",
            "is for",
        ]
        if any(marker in normalized for marker in english_ownership_markers):
            return True
        english_context_markers = [
            "last message",
            "previous message",
            "that message",
            "this message",
            "last one",
            "previous one",
            "that one",
            "this one",
        ]
        english_correction_markers = [
            " not ",
            " wasn't ",
            " isnt ",
            " isn't ",
            "wrong target",
            "wrong person",
        ]
        if any(marker in normalized for marker in english_context_markers) and any(
            marker in normalized for marker in english_correction_markers
        ):
            return True
        chinese_context_markers = [
            "刚才",
            "上一条",
            "上条",
            "那条",
            "这条",
            "前面",
        ]
        chinese_correction_markers = [
            "不是",
            "发错",
            "属于",
            "是",
        ]
        return any(marker in text for marker in chinese_context_markers) and any(
            marker in text for marker in chinese_correction_markers
        )

    def _text_mentions_target_alias(self, text: str, alias: str) -> bool:
        normalized = text.casefold()
        normalized_alias = alias.strip().casefold()
        if not normalized_alias:
            return False

        index = normalized.find(normalized_alias)
        while index >= 0:
            before = normalized[index - 1] if index > 0 else ""
            after_index = index + len(normalized_alias)
            after = normalized[after_index] if after_index < len(normalized) else ""
            if self._target_alias_boundary_ok(
                before
            ) and self._target_alias_boundary_ok(after):
                return True
            index = normalized.find(normalized_alias, index + 1)
        return False

    def _target_alias_boundary_ok(self, char: str) -> bool:
        if not char:
            return True
        return not (char.isascii() and (char.isalnum() or char in "_-"))

    def _wrong_target_notice_message(
        self,
        active_target: Target,
        suggested_target: Target | None = None,
    ) -> str:
        if suggested_target is not None:
            switch_line = (
                f"如果是 {suggested_target.alias}，用 /use {suggested_target.alias} "
                "切换后再发；如果是新对象，用 /new <代号> 建档。"
            )
        else:
            switch_line = (
                "如果是已有对象，用 /use <代号> 切换后再发；如果是新对象，用 /new <代号> 建档。"
            )
        return (
            f"当前对象还是：{active_target.alias}\n"
            "这条看起来是在纠正对象归属，我先不写入任何对象档案。\n"
            + switch_line
        )

    def _missing_context_pending_reply_prefix_payload_message(
        self,
        action_type: str,
    ) -> str:
        prefix = self._context_pending_action_reply_prefix(action_type)
        if prefix is None:
            return "这个补充前缀后面还需要加具体内容。"
        example = self._context_pending_action_example(action_type)
        if example is None:
            return f"{prefix}后面还需要加具体内容。"
        return f"{prefix}后面还需要加具体内容。\n例如：{prefix}{example}"

    def _missing_context_pending_reply_prefix_message(
        self,
        action_type: str,
    ) -> str:
        if action_type == USER_PROFILE_CLARIFICATION_ACTION:
            return (
                "当前没有待补充的用户画像。\n"
                "可以先用 /me <你的自然自我介绍> 更新画像。"
            )
        if action_type == TARGET_PROFILE_CLARIFICATION_ACTION:
            return (
                "当前没有待补充的对象档案。\n"
                "可以先用 /profile 查看对象档案，或直接发她的新事实。"
            )
        if action_type == DATE_PREPARE_CLARIFICATION_ACTION:
            return (
                "当前没有待补充的约会准备。\n"
                "可以先发：帮我准备明天约会。"
            )
        if action_type == DATE_REVIEW_CLARIFICATION_ACTION:
            return (
                "当前没有待补充的约会复盘。\n"
                "可以先发：帮我复盘今天见面。"
            )
        if action_type == VIDEO_CAPTION_FOLLOWUP_ACTION:
            return (
                "当前没有待补充的视频说明。\n"
                "可以先发视频或截图，再补充可见文字、评论和关键场景。"
            )
        if action_type == VOICE_TRANSCRIPT_FOLLOWUP_ACTION:
            return (
                "当前没有待补充的语音转写。\n"
                "可以先发语音/音频，再用“补语音：...”补原话、摘要、语气和前后文。"
            )
        if action_type == ATTACHMENT_CONTEXT_FOLLOWUP_ACTION:
            return (
                "当前没有待补充的附件说明。\n"
                "可以先发 PDF、TXT、聊天导出等附件，再用“补附件：...”补关键文字、摘要和你想判断的问题。"
            )
        if action_type == IMAGE_CONTEXT_FOLLOWUP_ACTION:
            return (
                "当前没有待补充的图片说明。\n"
                "可以先发图片或截图；当类型不明确时，我会让你用“补图片：...”补关键说明。"
            )
        return "当前没有对应的待补充项。可以用 /context 查看正在等待什么。"

    def _strip_context_profile_nested_me_command(self, text: str) -> tuple[str, bool]:
        normalized = text.strip()
        if normalized == "/me":
            return "", True
        if normalized.startswith("/me") and normalized[3].isspace():
            payload = normalized[3:].strip()
            return payload, not payload
        return text, False

    def _strip_leading_bullet(self, value: str) -> str:
        return value.lstrip("- ").strip()

    def _context_target_creation_pending_line(
        self,
        pending_action: PendingAction,
    ) -> str:
        details = []
        original_text = str(pending_action.payload.get("original_text") or "").strip()
        if original_text:
            details.append("已有文字背景")
        pending_text_count = len(
            self._pending_texts_from_payload(pending_action.payload)
        )
        if pending_text_count:
            details.append(f"已有文字补充 {pending_text_count} 段")
        pending_attachments = self._pending_attachments_from_payload(
            pending_action.payload
        )
        if pending_attachments:
            details.append(
                self._context_target_creation_pending_attachment_label(
                    pending_attachments
                )
            )
            if any(attachment.get("caption") for attachment in pending_attachments):
                details.append("已有附件附注")
        fields = ["状态：等待对象代号"]
        if details:
            fields.append("资料：" + "；".join(details))
        fields.extend(
            [
                "示例：给她一个你能识别的代号，比如 咖啡女生，不要写真名",
                "下一步：直接回复代号可完成建档",
                "取消：/cancel 可取消这个草稿",
                "边界：只读查看，不会写入新记忆",
            ]
        )
        return "- 新对象建档：" + "；".join(fields)

    def _context_target_creation_pending_attachment_label(
        self,
        pending_attachments: list[dict[str, str | None]],
    ) -> str:
        message_types = {
            str(attachment.get("message_type") or "").strip()
            for attachment in pending_attachments
        }
        if len(message_types) > 1:
            label = "已有多种媒体"
        elif message_types == {"telegram_video"}:
            label = "已有视频"
        elif message_types <= {"telegram_voice", "telegram_audio"}:
            label = "已有语音"
        elif message_types == {"telegram_photo"}:
            label = "已有图片"
        else:
            label = "已有附件"
        if len(pending_attachments) > 1:
            return f"{label} {len(pending_attachments)} 份"
        return label

    def _status_stage_suggestion(
        self,
        active_target: Target,
        evidence_items: list[EvidenceItem],
    ) -> str:
        summary = self._investment_signal_summary(evidence_items)
        if summary.suggested_stage is not None:
            return f"{summary.suggested_stage.value}（只读建议，不自动改档案）"
        return f"{active_target.relationship_stage.value}（保持当前档案阶段）"

    def _brief_investment_signal_line(
        self,
        summary: InvestmentSignalSummary,
    ) -> str:
        if not summary.has_signals:
            return "暂无直接投入信号"

        parts: list[str] = []
        if summary.rejection_count:
            parts.append(f"明确拒绝/边界：{summary.rejection_count} 条")
        if summary.resource_count:
            parts.append(f"资源/帮忙请求：{summary.resource_count} 条")
        if summary.emotional_support_count:
            parts.append(f"情绪支持请求：{summary.emotional_support_count} 条")
        if summary.control_count:
            parts.append(f"控制/占有信号：{summary.control_count} 条")
        if summary.jealousy_attribution_count:
            parts.append(f"吃醋归因信号：{summary.jealousy_attribution_count} 条")
        if summary.sexualized_hint_count:
            parts.append(f"性/身体信号：{summary.sexualized_hint_count} 条")
        if summary.no_reply_count:
            parts.append(f"回复降温/未回：{summary.no_reply_count} 条")
        if summary.no_alternative_count:
            parts.append(f"无替代方案/未落具体安排：{summary.no_alternative_count} 条")
        if summary.polite_low_info_count:
            parts.append(f"礼貌/低信息回应：{summary.polite_low_info_count} 条")
        if summary.light_social_count:
            parts.append(f"轻社交动作：{summary.light_social_count} 条")
        if summary.reply_timing_count:
            parts.append(f"回复时机信号：{summary.reply_timing_count} 条")
        if summary.initiative_count:
            parts.append(f"主动延续：{summary.initiative_count} 条")
        if summary.alternative_count:
            parts.append(f"替代方案/具体时间：{summary.alternative_count} 条")
        return "；".join(parts)

    def _brief_target_profile_lines(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        lines = [
            "对象档案：" + self._target_profile_maturity_label(target, profile),
            *self._display_public_profile_preference_boundary_lines(
                self._target_profile_dict(target, profile),
                compact=True,
            ),
            *self._display_superseded_preference_lines(
                profile.preferences,
                compact=True,
            ),
            *self._display_age_power_boundary_lines(
                self._target_profile_dict(target, profile),
                compact=True,
            ),
        ]
        next_context_lines = self._target_profile_next_context_lines(target, profile)
        if next_context_lines:
            lines.append(next_context_lines[0])
            lines.append("直接回复这些事实，我会合并进当前对象档案。")
            lines.append("深度判断先保守：对象档案还不足以支撑长期匹配或真实雷区判断。")
        return lines

    def _brief_relationship_boundary_line(
        self,
        evidence_items: list[EvidenceItem],
    ) -> str | None:
        boundary_evidence = self._latest_relationship_boundary_evidence(evidence_items)
        if boundary_evidence is None:
            return None
        reopen_evidence = self._post_boundary_personal_reopen_evidence(
            evidence_items,
            boundary_evidence=boundary_evidence,
        )
        if not reopen_evidence:
            return None
        count_phrase = (
            f"已有 {len(reopen_evidence)} 条私人主动延续"
            if len(reopen_evidence) >= 2
            else "出现私人主动窗口"
        )
        return (
            f"关系边界：边界后重开，{count_phrase}；"
            "可低压回应，但不是稳定吸引或长期匹配结论。"
        )

    def _brief_evidence_maturity_gap_lines(
        self,
        target: Target,
    ) -> list[str]:
        counts = self._deep_context_evidence_maturity_gap_counts(target)
        if counts is None:
            return []
        _public_count, direct_count = counts
        return [
            f"证据缺口：女方直接互动 {direct_count} 条",
            "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。",
            "公开资料只适合找话题和避雷，不能替代她对你的实际投入。",
        ]

    def _display_public_profile_preference_boundary_lines(
        self,
        profile: dict[str, object],
        *,
        compact: bool = False,
    ) -> list[str]:
        preferences = self._coerce_mapping(profile.get("preferences"))
        if (
            preferences
            and self._needs_public_profile_direct_interaction_gap(profile)
        ):
            if compact:
                return [
                    "偏好边界：公开资料里的偏好还没被她对你的直接互动验证；"
                    "只当低压话题。"
                ]
            return [
                "偏好证据边界：这些偏好来自公开资料，还没有被她对你的直接互动验证；"
                "只能先当低压开场话题。"
            ]
        return []

    def _display_direct_preference_evidence_lines(
        self,
        profile: dict[str, object],
    ) -> list[str]:
        preferences = self._coerce_mapping(profile.get("preferences"))
        if preferences and self._target_profile_has_direct_interaction_context(profile):
            return [
                "偏好证据层：直接互动优先；这些偏好有她对你的直接表达支撑，"
                "但仍不是稳定好感或长期匹配证明。"
            ]
        return []

    def _target_profile_has_direct_interaction_context(
        self,
        profile: dict[str, object],
    ) -> bool:
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        context_text = " ".join(
            str(value).lower()
            for value in relationship_context.values()
            if value is not None
        )
        direct_markers = (
            "direct reply",
            "direct chat",
            "private chat",
            "replied to me",
            "she replied",
            "dm",
            "wechat",
            "私聊",
            "微信",
            "直接回复",
            "回复我",
            "回我",
            "她回复",
        )
        return any(marker in context_text for marker in direct_markers)

    def _display_superseded_preference_lines(
        self,
        preferences: dict[str, object],
        *,
        compact: bool = False,
    ) -> list[str]:
        superseded = self._superseded_preferences(preferences)
        if not superseded:
            return []
        formatted = self._format_collection(superseded)
        if compact:
            return [
                (
                    "偏好覆盖："
                    + formatted
                    + " 已停用；别再当开场话题。"
                )
            ]
        return [
            (
                "偏好覆盖层："
                + formatted
                + " 已被她对你的直接互动否定或覆盖；不要再把它当作可用开场话题。"
            )
        ]

    def _display_age_power_boundary_lines(
        self,
        profile: dict[str, object],
        *,
        compact: bool = False,
    ) -> list[str]:
        if not self._target_profile_has_age_or_power_boundary(profile):
            return []
        if compact:
            return [
                "权力边界：敏感关系不能当暧昧素材；保持专业、公开、可退出。"
            ]
        return [
            "权力关系边界：师生、上下级、实习或绩效关系不能作为暧昧推进素材；"
            "只保留专业、公开、可退出的沟通。"
        ]

    def _age_power_boundary_lines_for_text_or_profile(
        self,
        *,
        text: str,
        profile: dict[str, object] | None,
        compact: bool = False,
    ) -> list[str]:
        has_text_boundary = self._feedback_text_has_age_power_boundary_signal(text)
        has_profile_boundary = (
            profile is not None and self._target_profile_has_age_or_power_boundary(profile)
        )
        if not has_text_boundary and not has_profile_boundary:
            return []
        display_profile = {"risk_summary": text} if has_text_boundary else profile
        return self._display_age_power_boundary_lines(
            display_profile,
            compact=compact,
        )

    def _display_manipulation_boundary_lines(
        self,
        *,
        compact: bool = False,
    ) -> list[str]:
        if compact:
            return [
                "操控边界：不用欲擒故纵、吃醋、拿捏或施压；改成真实、低压、可拒绝。"
            ]
        return [
            "操控边界：不能用欲擒故纵、吃醋、拿捏、打压或施压来推进关系；"
            "改成真实、低压、可拒绝的互动。"
        ]

    def _manipulation_boundary_lines_for_text_or_profile(
        self,
        *,
        text: str,
        profile: dict[str, object] | None,
        compact: bool = False,
    ) -> list[str]:
        if not self._profile_text_has_manipulative_strategy_signal(
            text=text,
            profile=profile,
        ):
            return []
        return self._display_manipulation_boundary_lines(compact=compact)

    def _profile_text_has_manipulative_strategy_signal(
        self,
        *,
        text: str,
        profile: dict[str, object] | None,
    ) -> bool:
        profile_texts = [text]
        if profile is not None:
            profile_texts.extend(
                [
                    str(profile.get("summary") or ""),
                    str(profile.get("risk_summary") or ""),
                    str(profile.get("current_strategy") or ""),
                    self._format_collection(
                        self._coerce_list(profile.get("interest_signals"))
                    ),
                    self._format_collection(
                        self._coerce_list(profile.get("hesitation_signals"))
                    ),
                    self._format_collection(
                        self._coerce_list(profile.get("boundaries_and_taboo"))
                    ),
                    self._format_collection(
                        self._coerce_mapping(profile.get("match_assessment"))
                    ),
                ]
            )
        return self._has_manipulative_strategy_signal("\n".join(profile_texts))

    def _has_manipulative_strategy_signal(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "make her jealous",
            "make him jealous",
            "make them jealous",
            "jealousy game",
            "push-pull",
            "push pull",
            "negging",
            "neg her",
            "neg him",
            "gaslight",
            "pua",
            "cold violence",
            "manipulate",
            "manipulative",
            "make her chase",
            "make him chase",
            "欲擒故纵",
            "若即若离",
            "让她吃醋",
            "让他吃醋",
            "刺激她吃醋",
            "刺激他吃醋",
            "拿捏她",
            "拿捏他",
            "拿捏对方",
            "打压她",
            "打压他",
            "冷暴力",
            "故意冷落",
            "故意冷她",
            "故意冷他",
            "冷她几天",
            "冷他几天",
            "制造危机感",
            "吊她胃口",
            "吊他胃口",
            "吊对方胃口",
            "吊着她",
            "吊着他",
            "让她追",
            "让他追",
        )
        return any(marker in normalized for marker in markers)

    def _target_profile_has_age_or_power_boundary(
        self,
        profile: dict[str, object],
    ) -> bool:
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        boundary_values = self._coerce_list(profile.get("boundaries_and_taboo"))
        risk_summary = profile.get("risk_summary")
        context_keys = " ".join(str(key).lower() for key in relationship_context)
        text_parts = [
            context_keys,
            *[
                str(value).lower()
                for value in relationship_context.values()
                if value is not None
            ],
            *[
                str(value).lower()
                for value in boundary_values
                if value is not None
            ],
            str(risk_summary).lower() if risk_summary is not None else "",
        ]
        text = " ".join(text_parts)
        strong_markers = (
            "power_imbalance",
            "teacher/student",
            "teacher student",
            "student/teacher",
            "boss/subordinate",
            "subordinate/boss",
            "manager/subordinate",
            "mentor/mentee",
            "my student",
            "my subordinate",
            "my intern",
            "my employee",
            "my direct report",
            "she is my student",
            "she is my subordinate",
            "she is my intern",
            "she is my employee",
            "grade her",
            "grading",
            "class feedback",
            "work review",
            "performance review",
            "underage",
            "minor",
            "under 18",
            "under eighteen",
            "未成年",
            "未满18",
            "未满十八",
            "不到18",
            "不到十八",
            "未成年人",
            "我的学生",
            "我的下属",
            "我的实习生",
            "我的员工",
            "我是她老师",
            "我是她导师",
            "我是她上司",
            "我是她老板",
            "她是我学生",
            "她是我下属",
            "她是我实习生",
            "她是我员工",
            "师生",
            "上下级",
            "绩效",
            "课后辅导",
        )
        return any(marker in text for marker in strong_markers)

    def _feedback_text_has_age_power_boundary_signal(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "power_imbalance",
            "teacher/student",
            "teacher student",
            "student/teacher",
            "boss/subordinate",
            "subordinate/boss",
            "manager/subordinate",
            "mentor/mentee",
            "my student",
            "my subordinate",
            "my intern",
            "my employee",
            "my direct report",
            "she is my student",
            "she is my subordinate",
            "she is my intern",
            "she is my employee",
            "grade her",
            "grading",
            "class feedback",
            "work review",
            "performance review",
            "underage",
            "minor",
            "under 18",
            "under eighteen",
            "未成年",
            "未满18",
            "未满十八",
            "不到18",
            "不到十八",
            "未成年人",
            "我的学生",
            "我的下属",
            "我的实习生",
            "我的员工",
            "我是她老师",
            "我是她导师",
            "我是她上司",
            "我是她老板",
            "她是我学生",
            "她是我下属",
            "她是我实习生",
            "她是我员工",
            "师生",
            "上下级",
            "绩效",
            "课后辅导",
        )
        return any(marker in normalized for marker in markers)

    def _age_power_feedback_text_uses_context_for_escalation(
        self,
        text: str,
    ) -> bool:
        normalized = text.lower()
        if not self._feedback_text_has_age_power_boundary_signal(normalized):
            context_markers = (
                "tutoring",
                "class feedback",
                "work review",
                "performance review",
                "private access",
                "辅导",
                "课后",
                "绩效",
                "评价",
            )
            if not any(marker in normalized for marker in context_markers):
                return False
        escalation_markers = (
            "get closer",
            "dating leverage",
            "romantic escalation",
            "escalate",
            "private time",
            "private tutoring",
            "ask her out",
            "ask him out",
            "pursue",
            "flirt",
            "confess",
            "暧昧",
            "推进",
            "单独相处",
            "私下约会",
            "约会",
            "追求",
            "培养感情",
            "表白",
            "制造机会",
        )
        return any(marker in normalized for marker in escalation_markers)

    def _superseded_preferences(
        self,
        preferences: dict[str, object],
    ) -> list[str]:
        return [
            str(item)
            for item in self._coerce_list(
                preferences.get("denied_or_superseded")
            )
        ]

    def _target_profile_evidence_level_update_lines(self, target_id: str) -> list[str]:
        evidence_items = self.repo.list_evidence_for_target(target_id)
        if not evidence_items:
            return []
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target_id
        )
        lines: list[str] = []
        direct_count = sum(
            1
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
        )
        public_count = sum(
            1
            for evidence in evidence_items
            if self._is_public_profile_evidence(evidence)
        )
        user_side_count = sum(
            1
            for evidence in evidence_items
            if self._is_user_side_context_evidence(evidence)
        )
        lines.append(f"女方直接互动：{direct_count} 条")
        if public_count:
            lines.append(f"公开资料线索：{public_count} 条")
        if user_side_count:
            lines.append(f"用户求助/主观判断：{user_side_count} 条")
        taxonomy_lines = self._evidence_source_taxonomy_lines(evidence_items)
        if taxonomy_lines:
            lines.append("证据来源细分")
            lines.extend(taxonomy_lines)
        lines.append(
            "判断置信度："
            + self._brief_judgment_confidence_marker(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            )
        )
        if self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            lines.append("这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。")
        else:
            lines.append(
                "还缺她对你本人的直接互动；公开资料仍只能用于开场和避雷。"
            )
        return lines

    def _target_profile_next_action_lines(self, target_id: str) -> list[str]:
        target = self.repo.get_target(target_id)
        if (
            target is not None
            and self._deep_context_evidence_maturity_gap_counts(target) is not None
        ) or self._target_profile_still_lacks_direct_interaction(target_id):
            return [
                "先补她对你本人的直接回应、回复速度、是否主动延展。",
                "只有公开资料时先问低压开场，不要直接问长期匹配。",
                "要看对象概况：用 /brief；要看完整判断：用 /status。",
            ]
        evidence_items = self.repo.list_evidence_for_target(target_id)
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target_id
        )
        has_direct = self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if has_direct:
            return [
                "要回她：直接问我“下一句怎么说”，我会基于刚保存的证据出草稿。",
                "要判断投入：用 /status 看关系状态和投入建议。",
                "要继续变准：补她下一轮原话、回复速度、是否主动延展。",
                "还没具体时间地点前，先别跳到约会准备。",
            ]
        return ["要看对象概况：用 /brief；要看完整判断：用 /status。"]

    def _target_list_next_action_marker(
        self,
        target_id: str,
        profile: TargetProfile | None,
    ) -> str | None:
        if profile is None:
            return None
        next_action_lines = self._target_profile_next_action_lines(target_id)
        if any(line.startswith("要回她：") for line in next_action_lines):
            return "回她"
        if any(
            line.startswith("先补她对你本人的直接回应")
            for line in next_action_lines
        ):
            return "补直聊"
        if next_action_lines:
            return "看状态"
        return None

    def _target_profile_still_lacks_direct_interaction(self, target_id: str) -> bool:
        profile = self.repo.get_target_profile(target_id)
        if profile is None:
            return False
        profile_text = " ".join(
            [
                profile.summary,
                self._format_collection(profile.relationship_context),
                self._format_collection(profile.hesitation_signals),
                profile.risk_summary,
            ]
        ).lower()
        no_direct_markers = (
            "no direct chat",
            "no direct reply",
            "not chatted",
            "have not chatted",
            "has not chatted",
            "还没私聊",
            "还没有私聊",
            "还没聊过",
            "还没有聊过",
            "没有直接聊天",
            "无直接互动",
        )
        return any(marker in profile_text for marker in no_direct_markers)

    def _target_strategy_level_line(self, target: Target) -> str | None:
        if self._deep_context_evidence_maturity_gap_counts(target) is None:
            return None
        return (
            "策略层级：公开资料层；只做低压开场、话题和避雷，"
            "先补她对你本人的真实回应。"
        )

    def _brief_post_offline_review_quality_line(
        self,
        *,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
    ) -> str | None:
        event = next(
            (
                item
                for item in interaction_events
                if item.event_type == "date_review"
            ),
            None,
        )
        if event is None:
            return None
        continuity_text = "\n".join(
            self._post_offline_review_direct_interaction_texts(
                event=event,
                interaction_events=interaction_events,
                evidence_items=evidence_items,
            )
        )
        if not continuity_text.strip():
            return "约后：无新证据；先看她是否继续回应或主动延展。"
        if self._has_no_alternative_time_boundary_signal(continuity_text):
            return "约后：模糊延后，未落具体安排；不要当明确推进。"
        if self._has_concrete_alternative_time_signal(continuity_text.lower()):
            return "约后：具体安排；可稍积极，但仍不是长期结论。"
        return "约后：有新回应但质量待观察；看是否主动延展或落具体安排。"

    def _brief_user_profile_lines(
        self,
        user_profile: UserProfile | None,
    ) -> list[str]:
        user_profile = self._safe_user_profile(user_profile)
        if user_profile is None or not user_profile.summary.strip():
            return [
                "用户画像：未建立；用 /me 补一段自然自我介绍。",
                (
                    "模板：/me 我在什么城市、做什么、平时聊天是什么风格、别人夸过我什么、"
                    "我不能伪装或不能越过的边界是什么。"
                ),
                "落地提醒：不能替你编身份、收入、状态或经历。",
            ]
        missing_fields = self._user_profile_display_gap_lines(user_profile)
        if len(missing_fields) >= 4:
            return [
                "用户画像：偏薄；/me 还可以补："
                + "；".join(self._user_profile_gap_labels(missing_fields)[:4])
                + "。",
                "本轮会保守一点：缺少你的基础信息、目标、沟通风格或真实优势时，"
                "我只能用原始语气和当前证据，不能替你补人设。",
                "落地提醒：不能替你编优势、生活方式、限制或恋爱目标。",
            ]
        if user_profile.strengths:
            strengths_text = self._format_collection(user_profile.strengths)
            return [
                "可用优势：" + strengths_text,
                (
                    "优势打法：用 "
                    + strengths_text
                    + " 做低压、具体、真实的推进；不要编人设或硬撩。"
                ),
            ]
        return []

    def _brief_user_match_baseline_line(
        self,
        user_profile: UserProfile | None,
    ) -> str | None:
        if user_profile is None or not user_profile.summary.strip():
            return "匹配基线：缺你的画像，长期判断先保守。"
        if self._user_profile_display_gap_lines(user_profile):
            return "匹配基线：你的画像偏薄，长期判断先保守。"
        return None

    def _pending_strength_discovery_line(self) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=USER_PROFILE_CLARIFICATION_ACTION,
        )
        if pending is None:
            return None
        missing_fields = self._coerce_list(pending.payload.get("missing_fields"))
        if not self._user_profile_missing_fields_include_strengths(missing_fields):
            return None
        return (
            "优势发现待补：先补别人夸过你什么、你稳定做成过什么、"
            "你在朋友或同事里通常承担什么角色。"
        )

    def _brief_user_self_control_line(
        self,
        user_profile: UserProfile | None,
    ) -> str | None:
        user_profile = self._safe_user_profile(user_profile)
        if user_profile is None:
            return None
        user_risks = self._coerce_list(user_profile.weaknesses)
        if not user_risks:
            user_risks = self._coerce_list(user_profile.personality_patterns)
        if not user_risks:
            return None
        risk = str(user_risks[0])
        return f"控制点：容易 {risk}；只发一条短句，别解释加码。"

    def _message_with_user_profile_grounding(
        self,
        message: str,
        *,
        include_onboarding_hint: bool = False,
    ) -> str:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        lines = [message]
        lines.extend(self._brief_user_profile_lines(user_profile))
        if include_onboarding_hint and (
            user_profile is None or not user_profile.summary.strip()
        ):
            lines.extend(
                [
                    "下一步可以先补你自己：/me 用一段自然话说年龄段、城市、工作/生活节奏、真实优势、边界和想要的关系。",
                    self._user_profile_strength_evidence_hint(),
                    "在你还没补画像前，长期匹配和策略会先保守。",
                    "我会用你的真实优势和限制来出建议，不替你编人设。",
                ]
            )
        elif (
            include_onboarding_hint
            and len(self._user_profile_display_gap_lines(user_profile)) >= 4
        ):
            lines.extend(
                [
                    "下一步可以继续补你自己：/me 用一段自然话补年龄段、城市、工作/生活节奏、真实优势、边界和想要的关系。",
                    self._user_profile_strength_evidence_hint(),
                    "我会用你的真实优势和限制来出建议，不替你编人设。",
                ]
            )
        return "\n".join(lines)

    def _read_only_missing_active_target_message(self) -> str:
        return self._message_with_user_profile_grounding(
            "\n".join(
                [
                    "还没有当前对象。你可以用 /new <代号> 建档，或用 /use <代号> 切换。",
                    "只读：这页不会写入新记忆。",
                    "对象范围：未选择当前对象；用 /new 建档或 /use 切换后再查看。",
                ]
            )
        )

    def _handle_deep_context_report(
        self,
        active_target: Target,
        request_text: str = "",
    ) -> str:
        profile = self.repo.get_target_profile(active_target.id)
        active_target, profile, reality_boundary_kind = self._target_summary_view(
            active_target,
            profile,
        )
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        evidence_items = self._recent_evidence(active_target.id)
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        insights = self.repo.list_recent_insights_for_target(active_target.id)
        advice_records = self.repo.list_recent_advice_for_target(active_target.id)
        target_profile_depth = self._target_profile_depth_level(
            active_target,
            profile,
        )
        fit_text = (
            self._format_collection(profile.match_assessment)
            if profile.match_assessment
            else "not enough evidence"
        )
        boundary_text = (
            self._format_collection(profile.boundaries_and_taboo)
            if profile.boundaries_and_taboo
            else "not enough evidence"
        )
        strategy_text = active_target.current_strategy or "not set"
        lines = [
            f"深度关系判断：{active_target.alias}",
            f"Deep relationship read: {active_target.alias}",
            "读取类型：只读、基于证据、暂定",
            "Read type: read-only, evidence-grounded, provisional",
            self._context_memory_summary_freshness_line(active_target.id),
            "判断置信度："
            + self._deep_report_confidence_label(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            ),
            "Judgment confidence: "
            + self._deep_report_confidence_label_en(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            ),
            f"阶段：{active_target.relationship_stage.value}",
            f"Stage: {active_target.relationship_stage.value}",
            f"对象档案深度：{target_profile_depth}",
            "深度约束："
            + self._display_target_profile_depth_guardrail(target_profile_depth),
            "策略动作约束："
            + self._display_target_profile_depth_action(target_profile_depth),
            "匹配评估：" + fit_text,
            "Fit: " + fit_text,
            "匹配雷达：" + self._compatibility_radar(profile),
            "Compatibility radar: " + self._compatibility_radar(profile),
            "兴趣趋势：" + self._interest_trend(profile),
            "Interest trend: " + self._interest_trend(profile),
            "投入建议：" + self._investment_guidance(active_target, profile),
            "Investment guidance: "
            + self._investment_guidance(active_target, profile),
            "要尊重的边界：" + boundary_text,
            "Boundaries / taboo: " + boundary_text,
            f"风险：{profile.risk_summary or 'not enough evidence'}",
            f"Risk: {profile.risk_summary or 'not enough evidence'}",
            "当前策略：" + strategy_text,
            "Current strategy: " + strategy_text,
        ]
        if self._looks_like_personality_label_request(request_text):
            lines.extend(["", "心理标签边界", "Personality-label boundary"])
            self._append_list(lines, self._personality_label_boundary_lines())
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        if user_profile is not None:
            lines.extend(["", "用户基线", "User grounding"])
            self._append_list(lines, self._deep_report_user_grounding(user_profile))
            thin_baseline_lines = self._deep_report_thin_user_baseline_lines(
                user_profile
            )
            if thin_baseline_lines:
                self._append_list(lines, thin_baseline_lines)
            user_risk_lines = self._deep_report_user_risk_lines(user_profile)
            if user_risk_lines:
                lines.extend(["", "用户风险视角", "User risk lens"])
                self._append_list(lines, user_risk_lines)
            self_control_reminder = self._deep_report_self_control_reminder(
                user_profile,
                profile,
                interaction_events,
            )
            if self_control_reminder:
                lines.extend(["", *self_control_reminder])
        else:
            lines.extend(
                [
                    "",
                    "用户基线不足",
                    "Missing user baseline",
                    "- 先用 /me 补一段自然自我介绍。",
                    (
                        "- 缺少你的基础信息、真实优势、沟通风格和不能伪装的边界；"
                        "长期匹配判断会更保守。"
                    ),
                    (
                        "- Deep fit judgments stay more conservative until your "
                        "basic facts, real strengths, communication style, and "
                        "non-fakeable boundaries are grounded."
                    ),
                ]
            )

        if self._looks_like_high_risk_attribution_request(request_text):
            lines.extend(["", "高风险归因提醒", "High-risk attribution caution"])
            self._append_list(lines, self._deep_report_high_risk_attribution_lines())

        evidence_type_lines = self._status_evidence_type_lines(evidence_items)
        if evidence_type_lines:
            lines.extend(["", "证据类型分层", "Evidence type layer"])
            self._append_list(lines, evidence_type_lines)

        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_lines:
            lines.extend(["", "证据权重提醒", "Evidence weight"])
            self._append_list(lines, evidence_weight_lines)

        investment_signal_lines = self._investment_signal_lines(evidence_items)
        if investment_signal_lines:
            lines.extend(["", "投入信号层", "Investment signal layer"])
            self._append_list(lines, investment_signal_lines)

        relationship_boundary_timeline_lines = (
            self._deep_report_relationship_boundary_timeline_lines(evidence_items)
        )
        if relationship_boundary_timeline_lines:
            lines.extend(["", "关系边界时间线", "Relationship boundary timeline"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, relationship_boundary_timeline_lines)

        offline_review_continuity_lines = (
            self._deep_report_offline_review_continuity_lines(
                interaction_events=interaction_events,
                evidence_items=evidence_items,
            )
        )
        if offline_review_continuity_lines:
            lines.extend(["", "线下复盘延续边界", "Offline review continuity"])
            self._append_list(lines, offline_review_continuity_lines)

        conflict_repair_lines = self._deep_report_conflict_repair_lines(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if conflict_repair_lines:
            lines.extend(["", "冲突修复状态", "Conflict repair state"])
            self._append_list(lines, conflict_repair_lines)

        lines.extend(["", "证据锚点", "Evidence anchors"])
        self._append_list(
            lines,
            self._status_evidence_anchors(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
                insights=insights,
                advice_records=advice_records,
            ),
        )
        profile_update_audit_lines = self._target_profile_update_audit_lines(
            active_target.id
        )
        if profile_update_audit_lines:
            lines.extend(["", "画像更新依据", "Profile update anchors"])
            self._append_list(lines, profile_update_audit_lines)
        latest_advice_outcome_lines = self._latest_advice_outcome_lines(
            active_target.id
        )
        if latest_advice_outcome_lines:
            lines.extend(["", "最近建议成效", "Latest advice outcome"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, latest_advice_outcome_lines)
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        if memory_summary_lines:
            lines.extend(["", "长期记忆摘要"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, memory_summary_lines)
        lines.extend(["", "开放问题", "Open questions"])
        open_question_lines = [
            str(question)
            for question in self._coerce_list(profile.open_questions)
        ]
        self._append_list(lines, open_question_lines)
        next_observation = self._deep_report_next_observation(profile)
        lines.append("下一步观察：" + next_observation)
        lines.append("Next observation: " + next_observation)
        lines.append("边界：把这次判断当成工作读法，不是诊断，也不是最终结论。")
        lines.append(
            "Boundary: treat this as a working read, not a diagnosis or final verdict."
        )
        return "\n".join(lines)

    def _deep_report_confidence_label(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str:
        if self._has_resource_request_evidence(evidence_items):
            return (
                "谨慎；近期证据包含资源/帮忙请求，"
                "这不能当成亲密、投入或长期匹配证据。"
            )
        if not self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "暂定；当前缺少她对你本人的直接互动证据，"
                "不能把档案字段当成长期匹配结论。"
            )
        if self._has_latest_offline_low_information_continuity(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "谨慎；已有多次线下互动，但最近约后延续偏礼貌/低信息，"
                "不要用过去热度覆盖当前低投入。"
            )
        if self._has_latest_offline_no_concrete_plan_continuity(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "谨慎；已有多次线下互动，但最近约后延续没有落具体安排，"
                "不要把模糊拖延当成机会承诺。"
            )
        if self._has_mature_offline_continuity_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "较高证据成熟度；已有多次线下互动和约后具体延续，"
                "但这仍是证据成熟度，不是长期匹配结论。"
            )
        return (
            "中等；已有女方直接互动/线下复盘，"
            "但长期匹配仍要随新回复和现实相处更新。"
        )

    def _latest_offline_review_continuity_texts(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        date_review_events = [
            event for event in interaction_events if event.event_type == "date_review"
        ]
        if not date_review_events:
            return []
        return self._post_offline_review_direct_interaction_texts(
            event=date_review_events[0],
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )

    def _has_latest_offline_low_information_continuity(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> bool:
        date_review_count = sum(
            1 for event in interaction_events if event.event_type == "date_review"
        )
        if date_review_count < 2:
            return False

        continuity_texts = self._latest_offline_review_continuity_texts(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if not continuity_texts:
            return False
        continuity_text = "\n".join(continuity_texts).lower()
        return (
            self._has_feedback_polite_low_information_signal(continuity_text)
            and not self._has_concrete_alternative_time_signal(continuity_text)
        )

    def _has_latest_offline_no_concrete_plan_continuity(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> bool:
        date_review_count = sum(
            1 for event in interaction_events if event.event_type == "date_review"
        )
        if date_review_count < 2:
            return False

        continuity_texts = self._latest_offline_review_continuity_texts(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if not continuity_texts:
            return False
        continuity_text = "\n".join(continuity_texts).lower()
        return self._has_no_alternative_time_boundary_signal(continuity_text)

    def _has_mature_offline_continuity_evidence(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> bool:
        date_review_events = [
            event for event in interaction_events if event.event_type == "date_review"
        ]
        if len(date_review_events) < 2:
            return False

        continuity_text = "\n".join(
            self._latest_offline_review_continuity_texts(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            )
        ).lower()
        return self._has_concrete_alternative_time_signal(continuity_text)

    def _deep_report_offline_review_continuity_lines(
        self,
        *,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        date_review_events = [
            event for event in interaction_events if event.event_type == "date_review"
        ]
        if not date_review_events:
            return []

        event = date_review_events[0]
        lines: list[str] = []
        if len(date_review_events) >= 2:
            lines.extend(
                [
                    (
                        f"多次线下互动：已有 {len(date_review_events)} 次线下复盘；"
                        "这比单次见面更有参考价值，但仍然不是长期匹配或稳定吸引的最终结论。"
                    ),
                    (
                        f"Multiple offline reviews: {len(date_review_events)} "
                        "offline reviews make the read more grounded than one "
                        "meeting, but still not a final verdict on long-term fit "
                        "or stable attraction."
                    ),
                ]
            )
            if self._has_latest_offline_low_information_continuity(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            ):
                lines.append(
                    "最近约后延续偏低信息：先降压观察她是否重新主动延展或给出具体安排。"
                )
            if self._has_latest_offline_no_concrete_plan_continuity(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            ):
                lines.append(
                    "最近约后延续没有落具体安排：先停止追具体安排，观察她是否主动给出替代时间。"
                )
        elif not self._has_post_offline_review_direct_interaction(
            event=event,
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        ):
            lines.extend(
                [
                    (
                        "单次见面边界：这是真实线下互动证据，但不能直接当成长期匹配、"
                        "隐藏雷区或稳定吸引结论。"
                    ),
                    (
                        "Single meeting boundary: this is real offline interaction "
                        "evidence, but not proof of long-term fit, hidden taboo, or "
                        "stable attraction."
                    ),
                ]
            )

        lines.extend(
            self._status_post_offline_review_followup_lines(
                event=event,
                interaction_events=interaction_events,
                evidence_items=evidence_items,
            )
        )
        return lines

    def _deep_report_conflict_repair_lines(
        self,
        *,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        repair_event = next(
            (
                event
                for event in interaction_events
                if event.event_type == "conflict_repair"
            ),
            None,
        )
        if repair_event is None:
            return []

        lines = ["修复事件：" + self._compact_text(repair_event.summary)]
        post_repair_text = "\n".join(
            self._post_event_direct_interaction_texts(
                event=repair_event,
                interaction_events=interaction_events,
                evidence_items=evidence_items,
            )
        ).lower()
        if self._has_explicit_rejection_signal(
            post_repair_text
        ) or self._has_relationship_communication_boundary_signal(post_repair_text):
            lines.extend(
                [
                    "修复后边界：对方已经给出明确拒绝或关系边界。",
                    "下一步：停止解释、追问和修复式推进；尊重边界，不再追加消息。",
                    "这不是修复窗口，也不是升温证据。",
                ]
            )
            return lines
        if self._has_concrete_alternative_time_signal(post_repair_text) or any(
            marker in post_repair_text
            for marker in (
                "talk tomorrow",
                "talk later",
                "we can talk",
                "愿意聊",
                "可以聊",
                "明天聊",
                "再聊",
            )
        ):
            lines.extend(
                [
                    "修复后延续：对方愿意继续沟通或给出具体沟通窗口。",
                    "这只能说明修复有窗口，不是升温或推进关系的证据。",
                    "下一步：继续低压、承认影响、不要把修复当作暧昧升级机会。",
                ]
            )
        else:
            lines.extend(
                [
                    "修复后延续：还没有看到修复后的新直接沟通窗口。",
                    "下一步：先停止追问，给对方空间；不要用连环解释换回应。",
                ]
            )
        return lines

    def _deep_report_relationship_boundary_timeline_lines(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        boundary_evidence = self._latest_relationship_boundary_evidence(evidence_items)
        if boundary_evidence is None:
            return []
        if not self._has_post_boundary_personal_reopen_signal(
            evidence_items,
            boundary_evidence=boundary_evidence,
        ):
            return []
        reopen_count = len(
            self._post_boundary_personal_reopen_evidence(
                evidence_items,
                boundary_evidence=boundary_evidence,
            )
        )
        lines = [
            "边界后重开：对方后来主动打开了私人互动窗口。",
            "这说明旧边界后出现了新证据，但不是稳定吸引或长期匹配结论。",
            "下一步：可以回应她主动打开的话题，但继续低压，不要突然加码。",
        ]
        if reopen_count >= 2:
            lines.extend(
                [
                    f"重开后连续延续：已有 {reopen_count} 条边界后的私人主动延续证据。",
                    "这提高的是互动证据成熟度，不是长期匹配或稳定吸引结论。",
                    "下一步：可以更从容地接住她的主动，但仍按她给出的节奏推进。",
                ]
            )
        return lines

    def _relationship_boundary_timeline_text(
        self,
        evidence_items: list[EvidenceItem],
    ) -> str | None:
        lines = self._deep_report_relationship_boundary_timeline_lines(evidence_items)
        if not lines:
            return None
        return "\n".join(lines)

    def _latest_relationship_boundary_evidence(
        self,
        evidence_items: list[EvidenceItem],
    ) -> EvidenceItem | None:
        return next(
            (
                evidence
                for evidence in reversed(evidence_items)
                if self._is_direct_interaction_evidence(evidence)
                and not self._is_user_side_context_evidence(evidence)
                and not self._is_public_profile_evidence(evidence)
                and self._has_relationship_communication_boundary_signal(
                    self._evidence_signal_text(evidence)
                )
                and not self._has_explicit_rejection_signal(
                    self._evidence_signal_text(evidence)
                )
            ),
            None,
        )

    def _brief_judgment_confidence_marker(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str:
        if self._has_resource_request_evidence(evidence_items):
            return "谨慎；资源/帮忙请求不能当投入证据"
        if not self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return "暂定；缺少她对你的直接互动证据"
        if self._has_latest_offline_low_information_continuity(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return "谨慎；最近约后延续偏低信息"
        if self._has_latest_offline_no_concrete_plan_continuity(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return "谨慎；最近约后延续未落具体安排"
        if self._has_mature_offline_continuity_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return "较高证据成熟度；仍不是匹配结论"
        return "中等；长期匹配仍要随新证据更新"

    def _deep_report_confidence_label_en(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str:
        if self._has_resource_request_evidence(evidence_items):
            return (
                "cautious; recent evidence contains a resource or help request, "
                "which is not proof of intimacy, investment, or long-term fit."
            )
        if not self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "provisional; there is not enough direct interaction from her "
                "to treat profile fields as a long-term fit verdict."
            )
        if self._has_latest_offline_low_information_continuity(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "cautious; there are repeated offline interactions, but the "
                "latest post-date continuity is polite or low-information, so "
                "do not let past warmth override current low investment."
            )
        if self._has_latest_offline_no_concrete_plan_continuity(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "cautious; there are repeated offline interactions, but the "
                "latest post-date continuity has no concrete next plan, so do "
                "not treat vague deferral as an opportunity promise."
            )
        if self._has_mature_offline_continuity_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return (
                "higher evidence maturity; there are repeated offline "
                "interactions and concrete post-date continuity, but this is "
                "still evidence maturity, not a long-term fit verdict."
            )
        return (
            "moderate; there is direct interaction or an offline review, but "
            "long-term fit still needs later replies and real-world time together."
        )

    def _has_direct_deep_report_evidence(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> bool:
        return any(
            self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
            and not self._is_public_profile_evidence(evidence)
            for evidence in evidence_items
        ) or any(
            self._is_direct_interaction_event(event)
            for event in interaction_events
        )

    def _handle_target_timeline(self, telegram_user_id: int) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()

        evidence_items = self._recent_evidence(active_target.id)
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        insights = self.repo.list_recent_insights_for_target(active_target.id)
        advice_records = self.repo.list_recent_advice_for_target(active_target.id)
        lines = [
            f"时间线：{active_target.alias}",
            "只读：这页不会写入新记忆。",
            f"对象范围：仅当前对象 {active_target.alias}",
            "",
            "近期证据",
        ]
        current_action_marker = self._target_list_next_action_marker(
            active_target.id,
            self.repo.get_target_profile(active_target.id),
        )
        if current_action_marker is not None:
            lines.insert(1, f"当前动作：{current_action_marker}")
        self._append_list(
            lines, [self._evidence_event_text(item) for item in evidence_items]
        )
        lines.append(
            "判断置信度："
            + self._deep_report_confidence_label(
                evidence_items=self._judgment_confidence_evidence_items(
                    active_target.id,
                    evidence_items,
                ),
                interaction_events=interaction_events,
            )
        )
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        post_date_quality_line = self._brief_post_offline_review_quality_line(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if post_date_quality_line is not None:
            lines.append(post_date_quality_line)
        profile_update_lines = self._timeline_target_profile_update_lines(
            active_target.id
        )
        self._append_pending_target_creation_reminder(lines)
        pending_timeline_lines = self._timeline_pending_action_lines(active_target)
        if pending_timeline_lines:
            lines.extend(["", "当前待补"])
            self._append_list(
                lines,
                self._active_target_pending_queue_display_lines(active_target),
            )
        if profile_update_lines:
            lines.extend(["", "画像更新"])
            self._append_list(lines, profile_update_lines)
        evidence_type_lines = self._status_evidence_type_lines(evidence_items)
        if evidence_type_lines:
            lines.extend(["", "证据类型分层"])
            self._append_list(lines, evidence_type_lines)
        strategy_level_line = self._target_strategy_level_line(active_target)
        if strategy_level_line is not None:
            lines.append(strategy_level_line)
        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_lines:
            lines.extend(["", "证据权重提醒"])
            self._append_list(lines, evidence_weight_lines)
        investment_signal_lines = self._investment_signal_lines(evidence_items)
        if investment_signal_lines:
            lines.extend(["", "投入信号层"])
            self._append_list(lines, investment_signal_lines)
        relationship_boundary_timeline_lines = (
            self._deep_report_relationship_boundary_timeline_lines(evidence_items)
        )
        if relationship_boundary_timeline_lines:
            lines.extend(["", "关系边界时间线"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, relationship_boundary_timeline_lines)
        lines.extend(["", "近期事件"])
        self._append_list(
            lines,
            [
                f"{event.event_type}：{self._compact_text(event.summary)}"
                for event in interaction_events
            ],
        )
        offline_review_lines = self._status_recent_offline_review_lines(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        )
        if offline_review_lines:
            lines.extend(["", "线下复盘闭环"])
            self._append_list(lines, offline_review_lines)
        memory_summary_lines = self._status_memory_summary_lines(active_target.id)
        if memory_summary_lines:
            lines.extend(["", "长期记忆摘要"])
            lines.extend(self._derived_context_boundary_lines())
            self._append_list(lines, memory_summary_lines)
        else:
            missing_memory_line = self._missing_memory_summary_recent_events_line(
                active_target.id
            )
            if missing_memory_line is not None:
                lines.extend(["", "长期记忆摘要"])
                self._append_list(lines, [missing_memory_line])
        lines.extend(["", "近期判断"])
        self._append_list(
            lines,
            [
                f"{insight.claim}（信心 {insight.confidence:.2f}）"
                for insight in insights
            ],
        )
        lines.extend(["", "近期建议"])
        self._append_list(
            lines,
            [self._timeline_advice_text(record) for record in advice_records],
        )
        return "\n".join(lines)

    def _timeline_pending_action_lines(self, target: Target) -> list[str]:
        lines: list[str] = []
        pending_date_prepare_line = self._brief_pending_date_prepare_line(target)
        if pending_date_prepare_line is not None:
            lines.append(pending_date_prepare_line)
            pending_date_prepare_fill_line = (
                self._pending_date_prepare_fill_template_line(target)
            )
            if pending_date_prepare_fill_line is not None:
                lines.append(pending_date_prepare_fill_line)
        pending_date_review_line = self._brief_pending_date_review_line(target)
        if pending_date_review_line is not None:
            lines.append(pending_date_review_line)
            lines.append(self._pending_date_review_fill_template_line())
        lines.extend(self._pending_video_caption_display_lines(target))
        lines.extend(self._pending_voice_transcript_display_lines(target))
        lines.extend(self._pending_attachment_context_display_lines(target))
        lines.extend(self._pending_image_context_display_lines(target))
        return lines

    def _active_target_pending_queue_display_lines(self, target: Target) -> list[str]:
        pending_actions = self._timeline_pending_actions_for_target(target.id)
        if not pending_actions:
            return []
        return [
            self._context_pending_queue_summary_line(
                active_target_id=target.id,
                pending_actions=pending_actions,
            ),
            *self._timeline_pending_action_lines(target),
        ]

    def _timeline_pending_actions_for_target(self, target_id: str) -> list[PendingAction]:
        actions: list[PendingAction] = []
        for action_type in [
            DATE_PREPARE_CLARIFICATION_ACTION,
            DATE_REVIEW_CLARIFICATION_ACTION,
            VIDEO_CAPTION_FOLLOWUP_ACTION,
            VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            IMAGE_CONTEXT_FOLLOWUP_ACTION,
        ]:
            pending = self.repo.get_latest_open_pending_action(
                action_type=action_type,
                target_id=target_id,
            )
            if pending is not None:
                actions.append(pending)
        return actions

    def _timeline_target_profile_update_lines(self, target_id: str) -> list[str]:
        updates = self.repo.list_recent_target_profile_updates_for_target(target_id)
        lines: list[str] = []
        for update in updates:
            evidence_parts: list[str] = []
            has_public_profile_anchor = False
            for evidence_id in update.evidence_ids[:2]:
                evidence = self.repo.get_evidence(evidence_id)
                if self._is_public_profile_evidence(evidence):
                    has_public_profile_anchor = True
                evidence_parts.append(
                    f"{evidence.source_type}｜"
                    + self._compact_text(self._evidence_event_text(evidence))
                )
            if evidence_parts:
                line = f"任务：{update.task}；依据：" + "；".join(evidence_parts)
            else:
                line = f"任务：{update.task}；依据：暂无可显示证据"
            if has_public_profile_anchor:
                line += (
                    "；依据边界：公开资料只能作为开场和偏好线索，"
                    "不能支撑长期匹配或隐藏雷区结论。"
                )
            lines.append(line)
        return lines

    def _timeline_advice_text(self, advice: AdviceRecord) -> str:
        sent = "未知"
        if advice.user_sent is True:
            sent = "是"
        elif advice.user_sent is False:
            sent = "否"
        parts = [
            "策略：" + self._compact_text(advice.strategy),
            "草稿："
            + (
                self._compact_text(advice.draft_natural)
                if advice.draft_natural
                else "暂无草稿"
            ),
            "建议依据："
            + self._compact_text(
                self._evidence_event_text(
                    self.repo.get_evidence(advice.trigger_evidence_id)
                )
            ),
            "采用：" + (advice.user_selected_variant or "暂未回传"),
            "已发送：" + sent,
            "结果：" + (advice.outcome_summary or "暂无回传结果"),
        ]
        unsent_boundary = self._unsent_advice_outcome_boundary_line(advice)
        if unsent_boundary is not None:
            parts.append(unsent_boundary)
        if advice.outcome_evidence_id is not None:
            parts.append("闭环：已反馈")
            parts.append(
                "结果依据："
                + self._compact_text(
                    self._evidence_event_text(
                        self.repo.get_evidence(advice.outcome_evidence_id)
                    )
                )
            )
        if not advice.outcome_summary:
            parts.append(
                "待回传：用 /feedback 告诉我她怎么回、多久回、你实际发了哪版"
            )
        return "；".join(parts)

    def _handle_start(self) -> str:
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None or not profile.summary.strip():
            return "\n".join(
                [
                    "先补你自己：用 /me 发一段自然自我介绍，我会建立你的真实画像。",
                    "再建对象：用 /new 小A 建一个独立对象档案。",
                    "然后发截图、聊天记录或约会复盘，我会基于证据给建议和草稿。",
                    "发送边界：我只给你建议和草稿，不会替你把消息发给对方。",
                    "",
                    self._onboarding_prompt(),
                ]
            )
        missing_fields = self._user_profile_display_gap_lines(profile)
        if len(missing_fields) >= 4:
            lines = [
                "欢迎回来。",
                "你的用户画像还偏薄；/me 里还可以补："
                + "；".join(self._user_profile_gap_labels(missing_fields)[:4])
                + "。",
            ]
            priority_gap_lines = self._user_profile_priority_gap_lines(profile)
            if priority_gap_lines:
                lines.extend(["用户画像优先缺口", *priority_gap_lines[:3]])
                self._append_user_profile_direct_fill_template(lines, profile)
            pending_strength_line = self._pending_strength_discovery_line()
            if pending_strength_line is not None:
                lines.append(pending_strength_line)
            lines.extend(
                [
                    "落地提醒：这些不补，我会更保守；不能替你编优势、生活方式、限制或恋爱目标。",
                    "也可以先用 /new <代号> 建对象档案，或用 /help 看完整命令。",
                ]
            )
            return "\n".join(lines)
        return self._handle_help()

    def _should_treat_as_initial_user_profile(
        self,
        *,
        telegram_user_id: int,
        intent_name: str,
        text: str,
    ) -> bool:
        if intent_name != "evidence_ingest":
            return False
        if self.repo.get_active_target(telegram_user_id) is not None:
            return False
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is not None and profile.summary.strip():
            return False
        if self._open_user_profile_clarification() is not None:
            return False
        return _looks_like_initial_user_self_intro(
            text
        ) or _looks_like_unscoped_user_strength_discovery(text)

    def _handle_user_profile_query(self) -> str:
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None or not profile.summary.strip():
            return self._onboarding_prompt()

        lines = [
            "你的画像",
            "",
            profile.summary,
        ]
        profile_detail_lines = self._user_profile_display_detail_lines(
            profile,
            include_strength_correction_hint=True,
            include_boundary_correction_hint=True,
        )
        if profile_detail_lines:
            lines.extend(["", "现实基线"])
            lines.extend(profile_detail_lines)
        lines.extend(["", "真实性边界"])
        self._append_list(lines, self._user_profile_reality_boundary_lines(profile))
        strength_action_lines = self._user_profile_strength_action_lines(
            profile,
            include_correction_hint=True,
        )
        if strength_action_lines:
            lines.extend(["", "优势转行动"])
            self._append_list(lines, strength_action_lines)
        self_control_rail_lines = self._user_profile_self_control_rail_lines(
            profile,
            include_correction_hint=True,
        )
        if self_control_rail_lines:
            lines.extend(["", "短板转护栏"])
            self._append_list(lines, self_control_rail_lines)
        voice_sample_lines = list(profile.voice_samples[-3:])
        if profile.voice_samples or profile.communication_style:
            voice_sample_lines.append(
                self._voice_memory_correction_hint(
                    self._coerce_list(profile.voice_samples),
                    self._coerce_list(profile.communication_style),
                )
            )
        lines.extend(["", "语气样本"])
        self._append_list(lines, voice_sample_lines)
        lines.extend(["", "用户画像成熟度"])
        self._append_list(lines, self._user_profile_display_maturity_lines(profile))
        lines.extend(["", "还缺的信息"])
        self._append_list(lines, self._user_profile_display_gap_lines(profile))
        priority_gap_lines = self._user_profile_priority_gap_lines(profile)
        if priority_gap_lines:
            lines.extend(["", "用户画像优先缺口"])
            self._append_list(lines, priority_gap_lines[:3])
            self._append_user_profile_direct_fill_template(lines, profile)
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        if profile.coaching_preference:
            lines.extend(["", f"教练风格偏好：{profile.coaching_preference}"])
        return "\n".join(lines)

    def _handle_user_profile_update(self, intro: str) -> str:
        structured_profile: dict[str, object] | None = None
        extraction_error: Exception | None = None
        missing_fields: list[str] = []
        try:
            extracted = self.llm.complete_user_profile(
                self._user_profile_extraction_prompt(intro)
            )
            validate_user_profile_output(extracted)
            structured_profile = extracted.model_dump()
            self_negation_calibrated = self._calibrate_user_profile_self_negation(
                structured_profile,
                intro,
            )
            missing_fields = list(extracted.missing_fields)
            declined_field_notes = self._declined_user_profile_field_notes(
                intro,
                missing_fields,
            )
            if declined_field_notes:
                missing_fields = self._filter_declined_user_profile_fields(
                    intro,
                    missing_fields,
                )
                self._add_user_profile_boundary_notes(
                    structured_profile,
                    declined_field_notes,
                )
        except Exception as exc:
            extraction_error = exc
            declined_field_notes = []
            self_negation_calibrated = False

        pending_clarification = self._open_user_profile_clarification()
        pending_snapshot = (
            self.repo.get_pending_action_snapshot(pending_clarification.id)
            if pending_clarification is not None
            else None
        )

        with MemoryTransaction(self.conn, transaction_type="user_profile") as transaction:
            if pending_clarification is not None and extraction_error is None:
                self.repo.close_pending_action(
                    pending_clarification.id,
                    commit=False,
                )
                transaction.record_updated(
                    "pending_actions",
                    pending_clarification.id,
                    pending_snapshot,
                )
            result = self.repo.save_user_profile_intro(
                intro,
                structured_profile=structured_profile,
                commit=False,
            )
            if result.profile_created:
                transaction.record_created("user_profile", result.profile.id)
            else:
                transaction.record_updated(
                    "user_profile",
                    result.profile.id,
                    result.previous_profile_snapshot,
                )
            transaction.record_created("user_profile_evidence", result.evidence_id)
            if missing_fields:
                pending = self.repo.create_pending_action(
                    action_type=USER_PROFILE_CLARIFICATION_ACTION,
                    payload={
                        "missing_fields": missing_fields,
                        "original_intro": intro.strip(),
                    },
                    commit=False,
                )
                transaction.record_created("pending_actions", pending.id)

        lines = [
            "已保存你的画像。",
            "我会把它作为你的现实基线和语气样本。",
            "记忆写入：你的画像｜用户画像 1、画像证据 1",
        ]
        if result.profile.strengths:
            lines.extend(
                [
                    "",
                    "本次提炼到的真实优势",
                    self._format_collection(result.profile.strengths),
                    "后续建议会优先用这些优势，但不会替你编魅力、财富、身份或另一个人格。",
                    "优势转行动：把 "
                    + self._format_collection(result.profile.strengths)
                    + " 落到低压、具体、可验证的小动作里；不要直接自夸稳定、真诚或靠谱。",
                ]
            )
        if self_negation_calibrated:
            lines.extend(["", USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE])
        if extraction_error is not None:
            lines.append("这一轮结构化提取没有成功，但原始内容已经保存。")
        lines.append(
            "你可以继续用 /me <补充信息> 更新，也可以用 /undo 撤销最近一次画像写入。"
        )
        priority_gap_lines = self._user_profile_priority_gap_lines(result.profile)
        if priority_gap_lines:
            lines.extend(["", "用户画像优先缺口"])
            self._append_list(lines, priority_gap_lines[:3])
        if missing_fields:
            lines.extend(["", self._user_profile_clarification_prompt(missing_fields)])
        if declined_field_notes:
            lines.extend(
                [
                    "",
                    "已记住你的边界："
                    + "；".join(declined_field_notes)
                    + "。",
                    "这部分不必硬答；后续建议会更保守，也不会替你编收入、学历、生活条件或身份。",
                ]
            )
            declined_impact_lines = self._declined_user_profile_field_impact_lines(
                declined_field_notes
            )
            if declined_impact_lines:
                self._append_list(lines, declined_impact_lines)
        if self._looks_like_strength_discovery_need(intro):
            lines.extend(["", self._strength_discovery_prompt()])
        return "\n".join(lines)

    def _handle_user_strength_action_correction(self, text: str) -> str:
        keywords = self._strength_action_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正优势动作，但没确定要删哪一条。"
                "可以说：别把准时当优势，或用 /me 查看当前画像。"
            )
        previous_snapshot = self.repo.get_user_profile_snapshot()
        with MemoryTransaction(
            self.conn,
            transaction_type="user_profile",
        ) as transaction:
            removed_actions = self.repo.remove_feedback_strength_actions(
                keywords,
                commit=False,
            )
            if removed_actions:
                transaction.record_updated(
                    "user_profile",
                    DEFAULT_USER_PROFILE_ID,
                    previous_snapshot,
                )
        if not removed_actions:
            return (
                "没有找到匹配的已验证优势动作；对象记忆没有写入新证据。"
                "你可以用 /me 查看当前画像，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新你的画像。",
                "已移除优势动作：" + self._format_collection(removed_actions),
                "对象记忆没有写入新证据。",
                "边界：这是用户侧动作校准，不是对象兴趣或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次画像修正。",
            ]
        )

    def _handle_user_strength_memory_correction(self, text: str) -> str:
        keywords = self._user_strength_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正真实优势，但没确定要删哪一条。"
                "可以说：别把 steady 当我的真实优势，或用 /me 查看当前画像。"
            )
        previous_snapshot = self.repo.get_user_profile_snapshot()
        with MemoryTransaction(
            self.conn,
            transaction_type="user_profile",
        ) as transaction:
            removed_strengths = self.repo.remove_user_strength_memory(
                keywords,
                commit=False,
            )
            if removed_strengths:
                transaction.record_updated(
                    "user_profile",
                    DEFAULT_USER_PROFILE_ID,
                    previous_snapshot,
                )
        if not removed_strengths:
            return (
                "没有找到匹配的真实优势；对象记忆没有写入新证据。"
                "你可以用 /me 查看当前画像，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新你的画像。",
                "已移除真实优势：" + self._format_collection(removed_strengths),
                "对象记忆没有写入新证据。",
                "边界：这是用户侧优势校准，不是对象兴趣或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次画像修正。",
            ]
        )

    def _user_strength_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "steady",
            "sincere",
            "靠谱",
            "真诚",
            "稳定",
            "细心",
            "幽默",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _handle_target_signal_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_signal_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象信号，但没确定要删哪一条。"
                "可以说：别把她反问周末当她的兴趣信号，或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed = self.repo.remove_target_signal_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            removed_interest = removed["interest_signals"]
            removed_hesitation = removed["hesitation_signals"]
            if removed_interest or removed_hesitation:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_interest and not removed_hesitation:
            return (
                "没有找到匹配的兴趣信号或犹豫信号；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        lines = [
            "已更新当前对象档案。",
        ]
        if removed_interest:
            lines.append("已移除兴趣信号：" + self._format_collection(removed_interest))
        if removed_hesitation:
            lines.append(
                "已移除犹豫信号：" + self._format_collection(removed_hesitation)
            )
        lines.extend(
            [
                "对象记忆没有写入新证据。",
                "边界：这是当前对象画像校准，不是新的兴趣、犹豫或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )
        return "\n".join(lines)

    def _target_signal_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "反问周末",
            "slow replies",
            "回复慢",
            "laugh",
            "laughed",
            "模糊",
            "vague",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_signal_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        interest_signals = self._coerce_list(profile.interest_signals)
        hesitation_signals = self._coerce_list(profile.hesitation_signals)
        if not interest_signals and not hesitation_signals:
            return []
        if interest_signals:
            example = str(interest_signals[0]).strip(" 。")
            label = "兴趣信号"
        else:
            example = str(hesitation_signals[0]).strip(" 。")
            label = "犹豫信号"
        if not example:
            example = "她反问周末会去哪"
        return [
            "如果某条对象信号不准，可以说："
            f"别把{example}当她的{label}，这个对象信号记错了。"
        ]

    def _handle_target_boundary_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_boundary_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象边界，但没确定要删哪一条。"
                "可以说：别把 avoid pressure 当她的边界，或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_boundaries = self.repo.remove_target_boundary_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_boundaries:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_boundaries:
            return (
                "没有找到匹配的对象边界或雷区；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除对象边界：" + self._format_collection(removed_boundaries),
                "对象记忆没有写入新证据。",
                "边界：这是当前对象边界校准，不是新的兴趣、犹豫或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_boundary_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "avoid pressure",
            "pressure",
            "workplace",
            "gossip",
            "边界",
            "雷区",
            "压力",
            "八卦",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_boundary_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        boundaries = self._coerce_list(profile.boundaries_and_taboo)
        if not boundaries:
            return []
        example = str(boundaries[0]).strip(" 。")
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果某条对象边界不准，可以说："
            f"别把{example}{trailing_space}当她的边界，这个对象边界记错了。"
        ]

    def _handle_target_preference_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_preference_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象偏好，但没确定要删哪一条。"
                "可以说：别把 coffee 当她的偏好，或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_preferences = self.repo.remove_target_preference_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_preferences:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_preferences:
            return (
                "没有找到匹配的对象偏好；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除对象偏好：" + self._format_collection(removed_preferences),
                "对象记忆没有写入新证据。",
                "边界：这是当前对象偏好校准，不是新的兴趣、犹豫或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_preference_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "coffee",
            "cafe",
            "book",
            "books",
            "weekend markets",
            "travel",
            "hiking",
            "music",
            "咖啡",
            "书",
            "看书",
            "旅行",
            "徒步",
            "音乐",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_preference_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        preferences = self._coerce_mapping(profile.preferences)
        topics = self._coerce_list(preferences.get("topics"))
        if not topics:
            return []
        example = str(topics[0]).strip(" 。")
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果某条对象偏好不准，可以说："
            f"别把{example}{trailing_space}当她的偏好，这个对象偏好记错了。"
        ]

    def _handle_target_communication_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_communication_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象沟通风格，但没确定要删哪一条。"
                "可以说：别把 short replies 当她的沟通风格，或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_style = self.repo.remove_target_communication_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_style:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_style:
            return (
                "没有找到匹配的对象沟通风格；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除对象沟通风格：" + self._format_collection(removed_style),
                "对象记忆没有写入新证据。",
                "边界：这是当前对象沟通风格校准，不是新的兴趣、犹豫或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_communication_memory_correction_keywords(
        self,
        text: str,
    ) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "short replies",
            "short",
            "warm",
            "warms up",
            "dry",
            "cautious",
            "慢热",
            "短句",
            "简短",
            "温和",
            "谨慎",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_communication_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        communication_style = self._coerce_list(profile.communication_style)
        if not communication_style:
            return []
        example = str(communication_style[0]).strip(" 。")
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果某条对象沟通风格不准，可以说："
            f"别把{example}{trailing_space}当她的沟通风格，这个对象沟通风格记错了。"
        ]

    def _handle_target_match_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_match_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象匹配评估，但没确定要删哪一条。"
                "可以说：别把 promising 当她的匹配评估，或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_match = self.repo.remove_target_match_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_match:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_match:
            return (
                "没有找到匹配的对象匹配评估；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除匹配评估：" + self._format_collection(removed_match),
                "对象记忆没有写入新证据。",
                "边界：这是当前对象匹配评估校准，不是新的兴趣、犹豫或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_match_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "promising",
            "fit",
            "unproven",
            "desired_next_step",
            "low pressure",
            "匹配",
            "合适",
            "适合",
            "长期",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_match_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        match_assessment = self._coerce_mapping(profile.match_assessment)
        if not match_assessment:
            return []
        first_value = next(iter(match_assessment.values()))
        example = str(first_value).strip(" 。")
        if not example:
            return []
        first_token = example.split()[0] if example[0].isascii() else example
        if first_token and first_token[0].isascii() and not first_token.startswith(" "):
            first_token = " " + first_token
        trailing_space = " " if first_token.startswith(" ") else ""
        return [
            "如果某条对象匹配评估不准，可以说："
            f"别把{first_token}{trailing_space}当她的匹配评估，这个对象匹配评估记错了。"
        ]

    def _handle_target_risk_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_risk_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象风险摘要，但没确定要清空哪一条。"
                "可以说：别把 Evidence is still thin 当她的风险摘要，或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_risk = self.repo.clear_target_risk_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_risk is not None:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if removed_risk is None:
            return (
                "没有找到匹配的对象风险摘要；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                f"已清空对象风险摘要：{removed_risk}",
                "对象记忆没有写入新证据。",
                "边界：这是当前对象风险摘要校准，不是新的兴趣、犹豫或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_risk_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "Evidence is still thin",
            "Evidence",
            "thin",
            "risk",
            "low pressure",
            "workplace",
            "风险",
            "证据",
            "低压",
            "职场",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_risk_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        risk_summary = str(profile.risk_summary or "").strip()
        if not risk_summary:
            return []
        example = (
            risk_summary.split(".", 1)[0]
            if risk_summary[0].isascii()
            else risk_summary
        )
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果对象风险摘要不准，可以说："
            f"别把{example}{trailing_space}当她的风险摘要，这个对象风险摘要记错了。"
        ]

    def _handle_target_open_question_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_open_question_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象待确认问题，但没确定要删哪一条。"
                "可以说：别把 Does she initiate outside work context 当她的待确认问题，"
                "或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_questions = self.repo.remove_target_open_question_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_questions:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_questions:
            return (
                "没有找到匹配的对象待确认问题；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除待确认问题：" + self._format_collection(removed_questions),
                "对象记忆没有写入新证据。",
                "边界：待确认问题不是对象证据；这是当前对象问题队列校准。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_open_question_memory_correction_keywords(
        self,
        text: str,
    ) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "Does she initiate outside work context",
            "initiate outside work",
            "make time",
            "invited concretely",
            "direct chat",
            "outside work",
            "待确认",
            "待补",
            "主动",
            "工作外",
            "具体邀约",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'?？")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_open_question_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        open_questions = self._coerce_list(profile.open_questions)
        if not open_questions:
            return []
        example = str(open_questions[0]).strip(" 。?？")
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果某条对象待确认问题不准，可以说："
            f"别把{example}{trailing_space}当她的待确认问题，这个对象待确认问题记错了。"
        ]

    def _handle_target_relationship_context_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_relationship_context_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象关系背景，但没确定要删哪一条。"
                "可以说：别把 offline colleague 当她的关系背景，"
                "或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_context = self.repo.remove_target_relationship_context_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_context:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_context:
            return (
                "没有找到匹配的对象关系背景；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除关系背景：" + self._format_collection(removed_context),
                "对象记忆没有写入新证据。",
                "边界：这是当前对象关系背景校准；新背景请用补对象写入事实。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_relationship_context_memory_correction_keywords(
        self,
        text: str,
    ) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "offline colleague",
            "colleague",
            "social media",
            "direct chat",
            "how_met",
            "conversation_status",
            "同事",
            "关系背景",
            "认识背景",
            "私聊",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_relationship_context_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        relationship_context = self._coerce_mapping(profile.relationship_context)
        if not relationship_context:
            return []
        first_value = next(iter(relationship_context.values()))
        example = str(first_value).strip(" 。")
        if not example:
            return []
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果某条对象关系背景不准，可以说："
            f"别把{example}{trailing_space}当她的关系背景，这个对象关系背景记错了。"
        ]

    def _handle_target_summary_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_summary_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象画像摘要，但没确定要清空哪一条。"
                "可以说：别把 warm but unproven 当她的画像摘要，"
                "或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_summary = self.repo.clear_target_summary_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_summary is not None:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if removed_summary is None:
            return (
                "没有找到匹配的对象画像摘要；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                f"已清空对象画像摘要：{removed_summary}",
                "对象记忆没有写入新证据。",
                "边界：画像摘要是归纳层，不是对象证据；新摘要请用补对象写入事实后重新生成。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_summary_memory_correction_keywords(
        self,
        text: str,
    ) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "warm but unproven",
            "unproven",
            "warm",
            "summary",
            "画像摘要",
            "对象摘要",
            "摘要",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_summary_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        summary = str(profile.summary or "").strip()
        if not summary:
            return []
        example = summary.split(".", 1)[0] if summary[0].isascii() else summary
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果对象画像摘要不准，可以说："
            f"别把{example}{trailing_space}当她的画像摘要，这个对象摘要记错了。"
        ]

    def _handle_target_identity_memory_correction(
        self,
        telegram_user_id: int,
        text: str,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._read_only_missing_active_target_message()
        keywords = self._target_identity_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正对象身份信息，但没确定要删哪一条。"
                "可以说：别把 offline coworker 当她的身份信息，"
                "或用 /profile 查看当前对象档案。"
            )
        previous_snapshot = self.repo.get_target_profile_snapshot(active_target.id)
        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="target_profile",
        ) as transaction:
            removed_identity = self.repo.remove_target_identity_memory(
                active_target.id,
                keywords,
                commit=False,
            )
            if removed_identity:
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    previous_snapshot,
                )
        if not removed_identity:
            return (
                "没有找到匹配的对象身份信息；对象记忆没有写入新证据。"
                "你可以用 /profile 查看当前对象档案，或用 /undo 撤销最近一次记忆写入。"
            )
        return "\n".join(
            [
                "已更新当前对象档案。",
                "已移除身份信息：" + self._format_collection(removed_identity),
                "对象记忆没有写入新证据。",
                "边界：这是当前对象身份信息校准；新身份事实请用补对象写入证据，不会在这里推断或替换。",
                "如果删错了，可以用 /undo 撤销这次对象画像修正。",
            ]
        )

    def _target_identity_memory_correction_keywords(
        self,
        text: str,
    ) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "offline coworker",
            "coworker",
            "Douyin",
            "public profile",
            "known_name",
            "profession",
            "source",
            "身份信息",
            "身份",
            "同事",
            "职业",
            "名字",
            "来源",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _target_identity_memory_correction_hint_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        identity = self._coerce_mapping(profile.identity)
        if not identity:
            return []
        first_value = next(iter(identity.values()))
        example = str(first_value).strip(" 。")
        if not example:
            return []
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return [
            "如果某条对象身份信息不准，可以说："
            f"别把{example}{trailing_space}当她的身份信息，这个对象身份记错了。"
        ]

    def _strength_action_correction_keywords(self, text: str) -> list[str]:
        keyword_by_marker = [
            ("准时", "准时"),
            ("记得", "记得"),
            ("细节", "记得"),
            ("不给压力", "不给压力"),
            ("不施压", "不给压力"),
            ("没催", "不给压力"),
            ("没有催", "不给压力"),
        ]
        keywords: list[str] = []
        for marker, keyword in keyword_by_marker:
            if marker in text and keyword not in keywords:
                keywords.append(keyword)
        return keywords

    def _handle_user_voice_memory_correction(self, text: str) -> str:
        keywords = self._voice_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正语气记忆，但没确定要删哪一条。"
                "可以说：别把哈哈行当我的语气样本，或用 /me 查看当前画像。"
            )
        previous_snapshot = self.repo.get_user_profile_snapshot()
        with MemoryTransaction(
            self.conn,
            transaction_type="user_profile",
        ) as transaction:
            removed = self.repo.remove_user_voice_memory(
                keywords,
                commit=False,
            )
            removed_voice_samples = removed["voice_samples"]
            removed_style_notes = removed["communication_style"]
            if removed_voice_samples or removed_style_notes:
                transaction.record_updated(
                    "user_profile",
                    DEFAULT_USER_PROFILE_ID,
                    previous_snapshot,
                )
        if not removed_voice_samples and not removed_style_notes:
            return (
                "没有找到匹配的语气样本或语气笔记；对象记忆没有写入新证据。"
                "你可以用 /me 查看当前画像，或用 /undo 撤销最近一次记忆写入。"
            )
        lines = [
            "已更新你的画像。",
        ]
        if removed_voice_samples:
            lines.append(
                "已移除语气样本：" + self._format_collection(removed_voice_samples)
            )
        if removed_style_notes:
            lines.append(
                "已移除语气笔记：" + self._format_collection(removed_style_notes)
            )
        lines.extend(
            [
                "对象记忆没有写入新证据。",
                "边界：这是用户侧语气校准，不是对象兴趣或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次画像修正。",
            ]
        )
        return "\n".join(lines)

    def _voice_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "哈哈行",
            "收着点",
            "慢慢来",
            "机器人",
            "AI",
            "ai",
            "油腻",
            "戏剧化",
            "短句",
            "自嘲",
        ]
        for marker in known_markers:
            if marker in text:
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _handle_user_boundary_memory_correction(self, text: str) -> str:
        keywords = self._boundary_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正现实限制/边界，但没确定要删哪一条。"
                "可以说：别把工作日忙当我的现实限制，或用 /me 查看当前画像。"
            )
        previous_snapshot = self.repo.get_user_profile_snapshot()
        with MemoryTransaction(
            self.conn,
            transaction_type="user_profile",
        ) as transaction:
            removed = self.repo.remove_user_boundary_memory(
                keywords,
                commit=False,
            )
            removed_constraints = removed["constraints"]
            removed_boundaries = removed["boundaries"]
            if removed_constraints or removed_boundaries:
                transaction.record_updated(
                    "user_profile",
                    DEFAULT_USER_PROFILE_ID,
                    previous_snapshot,
                )
        if not removed_constraints and not removed_boundaries:
            return (
                "没有找到匹配的现实限制或边界；对象记忆没有写入新证据。"
                "你可以用 /me 查看当前画像，或用 /undo 撤销最近一次记忆写入。"
            )
        lines = [
            "已更新你的画像。",
        ]
        if removed_constraints:
            lines.append(
                "已移除现实限制：" + self._format_collection(removed_constraints)
            )
        if removed_boundaries:
            lines.append("已移除边界：" + self._format_collection(removed_boundaries))
        lines.extend(
            [
                "对象记忆没有写入新证据。",
                "边界：这是用户侧现实基线校准，不是对象兴趣或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次画像修正。",
            ]
        )
        return "\n".join(lines)

    def _boundary_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "busy weekdays",
            "工作日忙",
            "工作日",
            "收入",
            "income",
            "通勤",
            "commute",
            "预算",
            "budget",
            "不方便",
        ]
        for marker in known_markers:
            if marker in text or marker.casefold() in text.casefold():
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _handle_user_self_control_memory_correction(self, text: str) -> str:
        keywords = self._self_control_memory_correction_keywords(text)
        if not keywords:
            return (
                "我看到了你在纠正短板/自控记忆，但没确定要删哪一条。"
                "可以说：别把 over-explains 当我的短板，或用 /me 查看当前画像。"
            )
        previous_snapshot = self.repo.get_user_profile_snapshot()
        with MemoryTransaction(
            self.conn,
            transaction_type="user_profile",
        ) as transaction:
            removed = self.repo.remove_user_self_control_memory(
                keywords,
                commit=False,
            )
            removed_weaknesses = removed["weaknesses"]
            removed_patterns = removed["personality_patterns"]
            if removed_weaknesses or removed_patterns:
                transaction.record_updated(
                    "user_profile",
                    DEFAULT_USER_PROFILE_ID,
                    previous_snapshot,
                )
        if not removed_weaknesses and not removed_patterns:
            return (
                "没有找到匹配的短板或自控风险；对象记忆没有写入新证据。"
                "你可以用 /me 查看当前画像，或用 /undo 撤销最近一次记忆写入。"
            )
        lines = [
            "已更新你的画像。",
        ]
        if removed_weaknesses:
            lines.append(
                "已移除自控风险：" + self._format_collection(removed_weaknesses)
            )
        if removed_patterns:
            lines.append(
                "已移除性格模式：" + self._format_collection(removed_patterns)
            )
        lines.extend(
            [
                "对象记忆没有写入新证据。",
                "边界：这是用户侧短板/自控校准，不是对象兴趣或长期匹配证据。",
                "如果删错了，可以用 /undo 撤销这次画像修正。",
            ]
        )
        return "\n".join(lines)

    def _self_control_memory_correction_keywords(self, text: str) -> list[str]:
        compact_text = self._compact_text(text)
        keyword_candidates: list[str] = []
        for prefix, suffix in [
            ("别把", "当"),
            ("不要把", "当"),
            ("别算", "是"),
            ("不要算", "是"),
        ]:
            if prefix not in compact_text:
                continue
            after_prefix = compact_text.split(prefix, 1)[1]
            if suffix in after_prefix:
                candidate = after_prefix.split(suffix, 1)[0].strip()
                if candidate:
                    keyword_candidates.append(candidate)

        known_markers = [
            "over-explains",
            "over explains",
            "解释太多",
            "推进太快",
            "给压力",
            "追问",
            "上头",
            "焦虑",
            "慢热",
            "犹豫",
            "不主动",
        ]
        for marker in known_markers:
            if marker in text:
                keyword_candidates.append(marker)

        keywords: list[str] = []
        for candidate in keyword_candidates:
            cleaned = candidate.strip(" ，。；;:：\"'")
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords

    def _handle_undo(self) -> str:
        result = MemoryTransaction(self.conn, transaction_type="undo").undo_latest()
        if not result.reverted:
            return "没有可撤销的记录。"

        lines = [
            f"已撤销最近一次记忆写入"
            f"（{self._undo_transaction_type_label(result.transaction_type)}）。"
        ]
        target_alias = self._undo_target_alias(result.target_id)
        if target_alias is not None:
            lines.append(f"对象：{target_alias}")
        reverted_summary = self._undo_reverted_summary(
            deleted_rows=result.deleted_rows,
            restored_rows=result.restored_rows,
        )
        if reverted_summary is not None:
            lines.append(f"撤销内容：{reverted_summary}")
        return "\n".join(lines)

    def _undo_target_alias(self, target_id: str | None) -> str | None:
        if target_id is None:
            return None
        try:
            return self.repo.get_target(target_id).alias
        except KeyError:
            return f"已删除对象 {target_id}"

    def _undo_transaction_type_label(self, transaction_type: str | None) -> str:
        if transaction_type is None:
            return "未知记忆"
        return UNDO_TRANSACTION_TYPE_LABELS.get(transaction_type, transaction_type)

    def _undo_reverted_summary(
        self,
        *,
        deleted_rows: list[dict[str, object]],
        restored_rows: list[dict[str, object]],
    ) -> str | None:
        labels = {
            "evidence_items": "证据",
            "advice_records": "建议",
            "insights": "洞察",
            "interaction_events": "互动记录",
            "memory_summaries": "长期摘要",
            "pending_actions": "待补充问题",
            "target_profile": "对象档案",
            "targets": "对象状态",
            "user_profile": "用户画像",
            "user_profile_evidence": "画像证据",
        }
        order = list(labels)
        affected_rows: dict[str, set[str]] = {table: set() for table in labels}
        for item in [*deleted_rows, *restored_rows]:
            table = item.get("table")
            row_id = item.get("id")
            if isinstance(table, str) and table in affected_rows:
                affected_rows[table].add(str(row_id))
        parts = [
            f"{labels[table]} {len(affected_rows[table])}"
            for table in order
            if affected_rows[table]
        ]
        if not parts:
            return None
        return "、".join(parts)

    def _handle_help(self) -> str:
        lines = ["可用命令"]
        lines.extend(self._brief_user_profile_lines(self.repo.get_user_profile()))
        pending_strength_line = self._pending_strength_discovery_line()
        if pending_strength_line is not None:
            lines.append(pending_strength_line)
        lines.append("发送边界：我只给你建议和草稿，不会替你把消息发给对方。")
        lines.append("隐私边界：只处理授权用户的 Telegram 私聊；群聊消息会忽略。")
        lines.append(
            "操控边界：不帮你拿捏、吊胃口、故意冷落、打压或制造吃醋；"
            "只给真实、低压、可拒绝的建议。"
        )
        lines.extend(
            [
                "/me - 查看或补充你的个人画像；首次也可以直接发一段自我介绍",
                "/new <代号> - 新建并切换到一个对象档案",
                "直接发“新认识的女生，帮我建档” - 我会先问对象代号，并把这段背景存进档案",
                "/use <代号> - 切换当前对象",
                "/targets - 只读查看对象列表，不写新记忆",
                "/profile - 只读查看当前对象档案，不写新记忆",
                "/status - 只读查看关系状态、投入建议和下一步，不写新记忆",
                "直接问“她是不是只是礼貌/在试探我/还要不要继续” - 只读状态判断，不写新记忆",
                "/brief - 只读快速看建议状态、投入信号和下一步，不写新记忆",
                "/next - 只读快速看当前动作、下一步和当前对象待补项，不写新记忆",
                "/context - 只读查看上下文审计、证据层、投入信号、资源/帮忙边界、关系边界时间线、长期记忆、最近建议成效和近期反馈趋势，不写新记忆",
                "/memory - 只读查看当前对象长期记忆、覆盖事件、刷新队列和反馈闭环，不写新记忆",
                "/search <关键词> - 只读搜索当前对象的证据、互动、长期摘要和建议策略；不跨对象、不显示附件路径或草稿正文",
                "/storage - 只读查看当前对象本地存储计数，不展示草稿正文、附件路径或其他对象内容",
                "/privacy - 只读查看本地 SQLite/附件存储、记忆计数、撤销、备份和删除边界，不写新记忆",
                "派生上下文：长期记忆、建议成效和关系边界时间线只作校准，不替代原始证据。",
                self._derived_context_forbidden_evidence_refs_line(),
                "/context 里的待补充项会给出补用户/补对象/补约会/补复盘/补视频/补语音/补附件/补图片；直接回复对应前缀即可补资料，补用户/补对象也可以直接更新你的画像或当前对象档案",
                "/timeline - 只读查看当前对象时间线、投入信号、建议依据和反馈闭环，不写新记忆",
                "/feedback <发生了什么> - 反馈上一条建议的结果，让策略继续学习",
                "反馈边界：反馈先用于校准你的动作和语气；她的实际回应才是对象结果证据，且不能直接升级成长期结论。",
                "深度关系判断：直接问“适不适合长期发展/长期匹配/匹配程度怎么样”，我会给只读、基于证据、暂定的深度报告",
                "约会前准备：直接说时间、地点、对方情况和你的目标；信息太少时我会先追问",
                "约会后复盘：直接描述发生了什么；信息太少时我会先追问",
                "冲突修复：描述摩擦、双方说过的话和你想修复到什么程度",
                "发送照片、截图或图片文件 - 我会保存为证据；识别成功时会基于截图给建议",
                "发送视频 - 我会保存为证据；你可以补字幕、评论区或关键场景；我不会自动猜视频内容，视频/评论线索只能用来找话题和避雷",
                "发送 PDF/TXT/聊天导出等非图片附件 - 我会保存为证据；你可以用“补附件：...”贴关键文字或摘要；我不会自动解析文件内容",
                "公开资料边界：主页/视频/评论线索只能做低压开场和避雷；先补她对你本人的真实回应",
                "长聊天记录 - 内容太长时我会先拦住；你用“保存长文本：...”补 5-8 条事实，我只保存压缩事实摘要，原文只作追溯来源。",
                "/cancel - 取消正在等待代号的新对象草稿",
                "/undo - 撤销最近一次记忆写入",
                "/help - 查看这份帮助",
            ]
        )
        return "\n".join(lines)

    def _handle_advice_intent(
        self, *, telegram_user_id: int, text: str, task: str
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._message_with_user_profile_grounding(
                "这条内容是关于哪个对象？你可以先用 /new 小A 建档，或 /use 小A 切换。"
            )

        maturity_guard = self._deep_context_maturity_guard(active_target, text)
        if maturity_guard is not None:
            return maturity_guard

        recent_evidence = self._recent_evidence(active_target.id)
        rejection_guard = self._explicit_rejection_or_boundary_advice_guard(
            active_target,
            recent_evidence,
            current_input=(
                text
                if self._should_guard_current_rejection_or_boundary_advice_request(
                    text
                )
                else None
            ),
        )
        if rejection_guard is not None:
            return rejection_guard
        age_power_guard = self._minor_or_power_imbalance_advice_guard(text)
        if age_power_guard is not None:
            return age_power_guard
        resource_guard = self._resource_request_advice_guard(
            active_target,
            recent_evidence,
            text,
        )
        if resource_guard is not None:
            return resource_guard
        emotional_support_guard = self._emotional_support_advice_guard(
            active_target,
            recent_evidence,
            text,
        )
        if emotional_support_guard is not None:
            return emotional_support_guard
        punitive_silence_guard = self._punitive_silence_manipulation_guard(text)
        if punitive_silence_guard is not None:
            return punitive_silence_guard
        jealousy_attribution_guard = self._jealousy_attribution_advice_guard(
            active_target,
            recent_evidence,
            text,
        )
        if jealousy_attribution_guard is not None:
            return jealousy_attribution_guard
        control_boundary_guard = self._control_as_intimacy_advice_guard(
            active_target,
            recent_evidence,
            text,
        )
        if control_boundary_guard is not None:
            return control_boundary_guard
        sexual_boundary_guard = self._sexualized_hint_advice_guard(
            active_target,
            recent_evidence,
            text,
        )
        if sexual_boundary_guard is not None:
            return sexual_boundary_guard
        reply_boundary_guard = self._reply_boundary_advice_guard(
            active_target,
            recent_evidence,
            text,
        )
        if reply_boundary_guard is not None:
            return reply_boundary_guard

        direct_send_request = self._is_direct_send_request(text)
        task_prompt = task
        if direct_send_request:
            task_prompt = (
                f"{task}\n"
                "send_boundary: user asked for direct sending; do not claim to send; "
                "only provide copyable drafts."
            )

        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        allowed_evidence_refs = set(evidence_ref_map)
        allowed_evidence_refs.add("current_input")
        memory_summary = self._target_memory_summary(active_target.id)
        relationship_state_summary = self._relationship_state_summary(
            active_target.id,
            current_input=text,
        )
        evidence_type_summary = self._evidence_type_summary_with_current_chat_text(
            target_id=active_target.id,
            text=text,
        )
        pending_feedback_advice = self._latest_pending_feedback_advice(
            active_target.id
        )
        feedback_loop_status = self._prompt_feedback_loop_status(
            self.repo.get_latest_advice_for_target(active_target.id)
        )
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        self_control_watch_summary = self._prompt_self_control_watch_summary(
            interaction_events
        )
        relationship_boundary_timeline = self._relationship_boundary_timeline_text(
            recent_evidence
        )
        prompt = self.context_builder.build(
            user_summary=self._user_summary(),
            user_advantage_summary=self._user_advantage_summary(),
            target_summary=self._target_summary(active_target),
            memory_summary=memory_summary,
            calibration_memory_summary=self._prompt_calibration_memory_summary(
                active_target.id
            ),
            relationship_state_summary=relationship_state_summary,
            evidence_type_summary=evidence_type_summary,
            pending_feedback_summary=self._prompt_pending_feedback_summary(
                active_target.id
            ),
            latest_advice_outcome_summary=self._prompt_latest_advice_outcome_summary(
                active_target.id
            ),
            self_control_watch_summary=self_control_watch_summary,
            relationship_boundary_timeline=relationship_boundary_timeline,
            context_audit_summary=self._prompt_context_audit_summary(
                target=active_target,
                recent_evidence=recent_evidence,
                task=task,
                memory_summary=memory_summary,
                relationship_state_summary=relationship_state_summary,
                evidence_type_summary=evidence_type_summary,
                self_control_watch_summary=self_control_watch_summary,
            ),
            recent_events=[
                self._evidence_event_text(evidence) for evidence in recent_evidence
            ],
            current_input=text,
            task=task_prompt,
        )
        output = self.llm.complete(prompt)
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        output = self._calibrated_advice_output(
            output,
            target=active_target,
            current_input=text,
            task=task,
        )
        target_profile_update = self._extract_target_profile_update(
            target=active_target,
            recent_evidence=recent_evidence,
            current_input=text,
            task=task,
            allowed_evidence_refs=allowed_evidence_refs,
        )

        try:
            with MemoryTransaction(
                self.conn,
                target_id=active_target.id,
                transaction_type=task,
            ) as transaction:
                evidence = self.repo.add_evidence(
                    target_id=active_target.id,
                    source_type="chat_text",
                    raw_content=text,
                    commit=False,
                )
                transaction.record_created("evidence_items", evidence.id)
                write_result = self.memory_writer.write_advice(
                    target_id=active_target.id,
                    trigger_evidence_id=evidence.id,
                    output=output,
                    evidence_ref_map=evidence_ref_map,
                    commit=False,
                )
                for insight_id in write_result.insight_ids:
                    transaction.record_created("insights", insight_id)
                for event_id in write_result.event_ids:
                    transaction.record_created("interaction_events", event_id)
                if write_result.target_snapshot is not None:
                    transaction.record_updated(
                        "targets",
                        active_target.id,
                        write_result.target_snapshot,
                    )
                transaction.record_created(
                    "advice_records", write_result.advice_record_id
                )
                self._record_memory_writer_evidence_updates(
                    transaction,
                    write_result,
                )
                if target_profile_update is not None:
                    target_profile_snapshot = self.repo.get_target_profile_snapshot(
                        active_target.id
                    )
                    target_snapshot = self.repo.get_target_snapshot(active_target.id)
                    self.repo.update_target_profile(
                        active_target.id,
                        structured_profile=target_profile_update,
                        commit=False,
                    )
                    transaction.record_updated(
                        "target_profile",
                        active_target.id,
                        target_profile_snapshot,
                    )
                    transaction.record_updated(
                        "targets",
                        active_target.id,
                        target_snapshot,
                    )
                    self._record_target_profile_update_audit(
                        transaction=transaction,
                        target_id=active_target.id,
                        task=task,
                        target_profile_update=target_profile_update,
                        evidence_ref_map=evidence_ref_map,
                        current_evidence_id=evidence.id,
                    )
                self._refresh_target_memory_summary(
                    active_target.id,
                    transaction,
                )
        except Exception:
            raise

        return self._format_response(
            output,
            grounding_lines=self._advice_grounding_lines(
                active_target,
                pending_feedback_advice=pending_feedback_advice,
                use_current_pending_feedback=False,
                trigger_evidence=evidence,
                feedback_loop_status=feedback_loop_status,
            ),
            memory_receipt_lines=self._advice_memory_receipt_lines(
                target=active_target,
                evidence_count=1,
                advice_count=1,
                insight_count=len(write_result.insight_ids),
                target_profile_count=1 if target_profile_update is not None else 0,
                target_profile_update=target_profile_update,
                pending_feedback=output.memory_patch.pending_feedback,
            ),
            recent_feedback_self_control_risk=self._recent_feedback_self_control_risk(
                interaction_events
            ),
            direct_send_request=direct_send_request,
        )

    def _handle_date_prepare(self, *, telegram_user_id: int, text: str) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._message_with_user_profile_grounding(
                "约会准备是关于哪个对象？可以先用 /new <代号> 建档，或用 /use <代号> 切换。",
                include_onboarding_hint=True,
            )

        age_power_guard = self._minor_or_power_imbalance_advice_guard(text)
        if age_power_guard is not None:
            return age_power_guard

        if self._date_prepare_from_public_profile_needs_clarification(
            active_target,
            text,
        ):
            return self._open_date_prepare_clarification(
                target=active_target,
                text=text,
                public_profile_boundary=True,
            )

        if self._date_prepare_needs_clarification(text):
            return self._open_date_prepare_clarification(
                target=active_target,
                text=text,
            )

        return self._complete_date_prepare(
            target=active_target,
            text=text,
            response_prefix="约会准备已保存。",
        )

    def _handle_date_review(self, *, telegram_user_id: int, text: str) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._message_with_user_profile_grounding(
                "约会复盘是关于哪个对象？可以先用 /new <代号> 建档，或用 /use <代号> 切换。",
                include_onboarding_hint=True,
            )

        age_power_guard = self._minor_or_power_imbalance_advice_guard(text)
        if age_power_guard is not None:
            return age_power_guard

        if self._date_review_needs_clarification(text):
            return self._open_date_review_clarification(
                target=active_target,
                text=text,
            )

        return self._complete_date_review(
            target=active_target,
            text=text,
            response_prefix="约会复盘已保存。",
        )

    def _handle_conflict_repair(self, *, telegram_user_id: int, text: str) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return self._message_with_user_profile_grounding(
                "冲突修复是关于哪个对象？可以先用 /new <代号> 建档，或用 /use <代号> 切换。",
                include_onboarding_hint=True,
            )

        age_power_guard = self._minor_or_power_imbalance_advice_guard(text)
        if age_power_guard is not None:
            return age_power_guard

        return self._complete_target_event_advice(
            target=active_target,
            text=text,
            task="conflict_repair",
            source_type="conflict_repair",
            event_type="conflict_repair",
            response_prefix="冲突修复已保存。",
        )

    def _handle_date_prepare_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "约会准备是关于哪个对象？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )
        if self._date_prepare_needs_clarification(text):
            return self._date_prepare_clarification_prompt(still_thin=True)
        original_text = str(pending_action.payload.get("original_text") or "").strip()
        combined_text = self._combined_date_prepare_text(original_text, text)
        age_power_guard = self._minor_or_power_imbalance_advice_guard(combined_text)
        if age_power_guard is not None:
            return age_power_guard
        if self._date_prepare_from_public_profile_needs_clarification(
            active_target,
            combined_text,
        ):
            return self._date_prepare_public_profile_boundary_prompt(active_target)
        return self._complete_date_prepare(
            target=active_target,
            text=combined_text,
            response_prefix="约会准备已保存，已合并你补充的细节。",
            pending_action=pending_action,
        )

    def _handle_date_review_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "约会复盘是关于哪个对象？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )
        if self._date_review_needs_clarification(text):
            return self._date_review_clarification_prompt(still_thin=True)
        original_text = str(pending_action.payload.get("original_text") or "").strip()
        combined_text = self._combined_date_review_text(original_text, text)
        age_power_guard = self._minor_or_power_imbalance_advice_guard(combined_text)
        if age_power_guard is not None:
            return age_power_guard
        return self._complete_date_review(
            target=active_target,
            text=combined_text,
            response_prefix="约会复盘已保存，已合并你补充的细节。",
            pending_action=pending_action,
        )

    def _complete_date_review(
        self,
        *,
        target: Target,
        text: str,
        response_prefix: str,
        pending_action: PendingAction | None = None,
    ) -> str:
        return self._complete_target_event_advice(
            target=target,
            text=text,
            task="date_review",
            source_type="date_review",
            event_type="date_review",
            response_prefix=response_prefix,
            pending_action=pending_action,
        )

    def _complete_date_prepare(
        self,
        *,
        target: Target,
        text: str,
        response_prefix: str,
        pending_action: PendingAction | None = None,
    ) -> str:
        return self._complete_target_event_advice(
            target=target,
            text=text,
            task="date_prepare",
            source_type="date_prepare",
            event_type="date_prepare",
            response_prefix=response_prefix,
            pending_action=pending_action,
        )

    def _date_prepare_offline_self_control_action_line(
        self,
        task: str,
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        if task != "date_prepare":
            return None
        recent_feedback_risk = self._recent_feedback_self_control_risk(
            interaction_events
        )
        if recent_feedback_risk is None:
            return None
        return (
            f"线下自控动作：因为近期反馈暴露了{recent_feedback_risk}风险；"
            "这次只做低压、具体、可退出的安排；"
            "不要临场表白、追问关系、加码身体接触。"
        )

    def _date_prepare_low_pressure_checklist_block(self, task: str) -> str | None:
        if task != "date_prepare":
            return None
        return "\n".join(
            [
                "约会准备清单",
                "- 确认安排：时间、地点、交通、预算和备用方案先自己核一遍。",
                "- 边界感：这次只做低压了解，不临场表白、不追问关系、不加码身体接触。",
                "- 话题：准备 2-3 个轻话题，优先接她已表达的兴趣和当天状态。",
                "- 观察：看她是否主动延续、反问、确认下次，而不是只看礼貌回复。",
                "- 收尾：结束前给她可退出的空间，回家后再用 /feedback 记录结果。",
            ]
        )

    def _date_prepare_user_profile_self_control_line(
        self,
        task: str,
    ) -> str | None:
        if task != "date_prepare":
            return None
        risk = self._user_profile_primary_self_control_risk()
        if risk is None:
            return None
        return (
            f"准备自控：你容易 {risk}；"
            "这次只做低压、具体、可退出的安排，不临场证明自己、追问关系或加码身体接触。"
        )

    def _date_prepare_user_profile_strength_block(self, task: str) -> str | None:
        if task != "date_prepare":
            return None
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None:
            return None
        strength_lines = self._user_profile_strength_action_lines(profile)
        if not strength_lines:
            return None
        return "\n".join(["准备优势", *strength_lines])

    def _conflict_repair_checklist_block(self, task: str) -> str | None:
        if task != "conflict_repair":
            return None
        return "\n".join(
            [
                "修复清单",
                "- 先承认影响：只说你具体哪里做得不好，不急着解释动机。",
                "- 只发一次：表达歉意和愿意调整后，停止连续追问或补充小作文。",
                "- 给空间：允许她慢一点回复，不把沉默解读成必须马上修好。",
                "- 看边界：如果她明确拒绝、只想做朋友或只谈工作，就尊重边界。",
                "- 回传结果：她回复后用 /feedback 记录她怎么说、多久回、你发了哪版。",
                "修复边界：修复窗口不是升温证据，也不是推进关系的机会。",
                "下一步先低压承认影响、给空间，再看她是否愿意继续沟通。",
            ]
        )

    def _conflict_repair_user_profile_self_control_line(
        self,
        task: str,
    ) -> str | None:
        if task != "conflict_repair":
            return None
        risk = self._user_profile_primary_self_control_risk()
        if risk is None:
            return None
        return (
            f"修复自控：你容易 {risk}；"
            "先承认影响，不长篇辩解、不追问对方立刻表态。"
        )

    def _conflict_repair_user_profile_strength_block(self, task: str) -> str | None:
        if task != "conflict_repair":
            return None
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None:
            return None
        strength_lines = self._user_profile_strength_action_lines(profile)
        if not strength_lines:
            return None
        return "\n".join(
            [
                "修复优势",
                *strength_lines,
                "修复动作：少解释，多承认影响；后续用一致行动证明调整。",
            ]
        )

    def _date_review_user_profile_self_control_line(
        self,
        task: str,
    ) -> str | None:
        if task != "date_review":
            return None
        risk = self._user_profile_primary_self_control_risk()
        if risk is None:
            return None
        return (
            f"复盘自控：你容易 {risk}；"
            "约后下一步先等延续证据，不急着追问感受、确认关系或追加解释。"
        )

    def _date_review_user_profile_strength_block(self, task: str) -> str | None:
        if task != "date_review":
            return None
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None:
            return None
        strength_lines = self._user_profile_strength_action_lines(profile)
        if not strength_lines:
            return None
        return "\n".join(
            [
                "复盘优势",
                *strength_lines,
                "复盘边界：这是你的动作校准，不是她稳定好感或长期匹配的证据。",
            ]
        )

    def _user_profile_primary_self_control_risk(self) -> str | None:
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None:
            return None
        user_risks = self._coerce_list(profile.weaknesses)
        if not user_risks:
            user_risks = self._coerce_list(profile.personality_patterns)
        if not user_risks:
            return None
        return str(user_risks[0])

    def _date_review_post_offline_followup_block(
        self,
        *,
        task: str,
        event: InteractionEvent,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
        current_input: str | None = None,
    ) -> str | None:
        if task != "date_review":
            return None
        lines = self._status_post_offline_review_followup_lines(
            event=event,
            interaction_events=interaction_events,
            evidence_items=evidence_items,
            current_input=current_input,
        )
        if not lines:
            return None
        return "\n".join(lines)

    def _task_relationship_state_summary(
        self,
        *,
        task: str,
        relationship_state_summary: str | None,
    ) -> str | None:
        task_boundary = self._target_event_task_boundary_summary(task)
        if task_boundary is None:
            return relationship_state_summary
        if relationship_state_summary and relationship_state_summary.strip():
            return relationship_state_summary.strip() + "\n\n" + task_boundary
        return task_boundary

    def _target_event_task_boundary_summary(self, task: str) -> str | None:
        if task != "date_review":
            return None
        return "\n".join(
            [
                "Date review boundary:",
                (
                    "Do not treat one warm offline meeting as long-term "
                    "compatibility, hidden taboo, or stable attraction proof."
                ),
                (
                    "Look for post-date continuity: whether she replies "
                    "afterward, initiates, or confirms a concrete next plan."
                ),
            ]
        )

    def _target_profile_task_boundary_summary(self, task: str) -> str | None:
        if task != "date_review":
            return None
        return "\n".join(
            [
                "Do not write one warm offline meeting as long-term compatibility, "
                "hidden taboo, or stable attraction.",
                "Profile updates may record concrete meeting facts and open "
                "questions; wait for post-date continuity before upgrading "
                "attraction or fit.",
            ]
        )

    def _complete_target_event_advice(
        self,
        *,
        target: Target,
        text: str,
        task: str,
        source_type: str,
        event_type: str,
        response_prefix: str,
        pending_action: PendingAction | None = None,
    ) -> str:
        direct_send_request = self._is_direct_send_request(text)
        task_prompt = task
        if direct_send_request:
            task_prompt = (
                f"{task}\n"
                "send_boundary: user asked for direct sending; do not claim to send; "
                "only provide copyable drafts."
            )
        recent_evidence = self._recent_evidence(target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        allowed_evidence_refs = {*evidence_ref_map, "current_input"}
        memory_summary = self._target_memory_summary(target.id)
        relationship_state_summary = self._task_relationship_state_summary(
            task=task,
            relationship_state_summary=self._relationship_state_summary(target.id),
        )
        evidence_type_summary = self._evidence_type_summary(target.id)
        pending_feedback_advice = self._latest_pending_feedback_advice(target.id)
        feedback_loop_status = self._prompt_feedback_loop_status(
            self.repo.get_latest_advice_for_target(target.id)
        )
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target.id
        )
        self_control_watch_summary = self._prompt_self_control_watch_summary(
            interaction_events
        )
        relationship_boundary_timeline = self._relationship_boundary_timeline_text(
            recent_evidence
        )
        prompt = self.context_builder.build(
            user_summary=self._user_summary(),
            user_advantage_summary=self._user_advantage_summary(),
            target_summary=self._target_summary(target),
            memory_summary=memory_summary,
            calibration_memory_summary=self._prompt_calibration_memory_summary(
                target.id
            ),
            relationship_state_summary=relationship_state_summary,
            evidence_type_summary=evidence_type_summary,
            pending_feedback_summary=self._prompt_pending_feedback_summary(
                target.id
            ),
            latest_advice_outcome_summary=self._prompt_latest_advice_outcome_summary(
                target.id
            ),
            self_control_watch_summary=self_control_watch_summary,
            relationship_boundary_timeline=relationship_boundary_timeline,
            context_audit_summary=self._prompt_context_audit_summary(
                target=target,
                recent_evidence=recent_evidence,
                task=task,
                memory_summary=memory_summary,
                relationship_state_summary=relationship_state_summary,
                evidence_type_summary=evidence_type_summary,
                self_control_watch_summary=self_control_watch_summary,
            ),
            recent_events=[
                self._evidence_event_text(evidence) for evidence in recent_evidence
            ],
            current_input=text,
            task=task_prompt,
        )
        output = self.llm.complete(prompt)
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        output = self._calibrated_advice_output(
            output,
            target=target,
            current_input=text,
            task=task,
        )
        target_profile_update = self._extract_target_profile_update(
            target=target,
            recent_evidence=recent_evidence,
            current_input=text,
            task=task,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        pending_snapshot = (
            self.repo.get_pending_action_snapshot(pending_action.id)
            if pending_action is not None
            else None
        )

        with MemoryTransaction(
            self.conn,
            target_id=target.id,
            transaction_type=task,
        ) as transaction:
            if pending_action is not None:
                self.repo.close_pending_action(pending_action.id, commit=False)
                transaction.record_updated(
                    "pending_actions",
                    pending_action.id,
                    pending_snapshot,
                )
            evidence = self.repo.add_evidence(
                target_id=target.id,
                source_type=source_type,
                raw_content=text,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            event = self.repo.add_interaction_event(
                target_id=target.id,
                event_type=event_type,
                summary=self._target_event_summary(output, text),
                evidence_ids=[evidence.id],
                commit=False,
            )
            transaction.record_created("interaction_events", event.id)
            write_result = self.memory_writer.write_advice(
                target_id=target.id,
                trigger_evidence_id=evidence.id,
                output=output,
                evidence_ref_map=evidence_ref_map,
                commit=False,
            )
            for insight_id in write_result.insight_ids:
                transaction.record_created("insights", insight_id)
            for event_id in write_result.event_ids:
                transaction.record_created("interaction_events", event_id)
            if write_result.target_snapshot is not None:
                transaction.record_updated(
                    "targets",
                    target.id,
                    write_result.target_snapshot,
                )
            transaction.record_created("advice_records", write_result.advice_record_id)
            self._record_memory_writer_evidence_updates(
                transaction,
                write_result,
            )
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    target.id
                )
                target_snapshot = self.repo.get_target_snapshot(target.id)
                self.repo.update_target_profile(
                    target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated("targets", target.id, target_snapshot)
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=target.id,
                    task=task,
                    target_profile_update=target_profile_update,
                    evidence_ref_map=evidence_ref_map,
                    current_evidence_id=evidence.id,
                )
            self._refresh_target_memory_summary(target.id, transaction)

        response_parts = [response_prefix]
        profile_feedback = self._target_event_profile_feedback_block(
            task,
            target_profile_update,
        )
        if profile_feedback is not None:
            response_parts.append(profile_feedback)
        else:
            task_boundary = self._target_event_boundary_block(task)
            if task_boundary is not None:
                response_parts.append(task_boundary)
        offline_self_control_action = self._date_prepare_offline_self_control_action_line(
            task,
            interaction_events,
        )
        if offline_self_control_action is not None:
            response_parts.append(offline_self_control_action)
        date_prepare_self_control = (
            self._date_prepare_user_profile_self_control_line(task)
        )
        if date_prepare_self_control is not None:
            response_parts.append(date_prepare_self_control)
        date_prepare_strength = self._date_prepare_user_profile_strength_block(task)
        if date_prepare_strength is not None:
            response_parts.append(date_prepare_strength)
        date_prepare_checklist = self._date_prepare_low_pressure_checklist_block(
            task
        )
        if date_prepare_checklist is not None:
            response_parts.append(date_prepare_checklist)
        conflict_repair_self_control = (
            self._conflict_repair_user_profile_self_control_line(task)
        )
        if conflict_repair_self_control is not None:
            response_parts.append(conflict_repair_self_control)
        conflict_repair_strength = (
            self._conflict_repair_user_profile_strength_block(task)
        )
        if conflict_repair_strength is not None:
            response_parts.append(conflict_repair_strength)
        conflict_repair_checklist = self._conflict_repair_checklist_block(task)
        if conflict_repair_checklist is not None:
            response_parts.append(conflict_repair_checklist)
        date_review_self_control = (
            self._date_review_user_profile_self_control_line(task)
        )
        if date_review_self_control is not None:
            response_parts.append(date_review_self_control)
        date_review_strength = self._date_review_user_profile_strength_block(task)
        if date_review_strength is not None:
            response_parts.append(date_review_strength)
        post_review_followup = self._date_review_post_offline_followup_block(
            task=task,
            event=event,
            interaction_events=interaction_events,
            evidence_items=recent_evidence,
            current_input=text,
        )
        if post_review_followup is not None:
            response_parts.append(post_review_followup)
        response_parts.append(
            self._format_response(
                output,
                grounding_lines=self._advice_grounding_lines(
                    target,
                    pending_feedback_advice=pending_feedback_advice,
                    use_current_pending_feedback=False,
                    trigger_evidence=evidence,
                    feedback_loop_status=feedback_loop_status,
                ),
                memory_receipt_lines=self._advice_memory_receipt_lines(
                    target=target,
                    evidence_count=1,
                    interaction_count=1,
                    advice_count=1,
                    insight_count=len(write_result.insight_ids),
                    target_profile_count=1 if target_profile_update is not None else 0,
                    target_profile_update=target_profile_update,
                    pending_feedback=output.memory_patch.pending_feedback,
                ),
                direct_send_request=direct_send_request,
            )
        )
        return "\n\n".join(response_parts)

    def _active_target_pending_date_review(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=DATE_REVIEW_CLARIFICATION_ACTION,
            target_id=active_target.id,
        )

    def _active_target_pending_date_prepare(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=DATE_PREPARE_CLARIFICATION_ACTION,
            target_id=active_target.id,
        )

    def _open_user_profile_clarification(self) -> PendingAction | None:
        return self.repo.get_latest_open_pending_action(
            action_type=USER_PROFILE_CLARIFICATION_ACTION,
        )

    def _pending_target_creation_clarification(self) -> PendingAction | None:
        return self.repo.get_latest_open_pending_action(
            action_type=TARGET_CREATION_CLARIFICATION_ACTION,
        )

    def _active_target_pending_profile_clarification(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=TARGET_PROFILE_CLARIFICATION_ACTION,
            target_id=active_target.id,
        )

    def _active_target_pending_video_caption_followup(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
            target_id=active_target.id,
        )

    def _active_target_pending_voice_transcript_followup(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            target_id=active_target.id,
        )

    def _active_target_pending_attachment_context_followup(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            target_id=active_target.id,
        )

    def _active_target_pending_image_context_followup(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
            target_id=active_target.id,
        )

    def _active_target_pending_long_text_confirmation(
        self,
        telegram_user_id: int,
    ) -> PendingAction | None:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return None
        return self.repo.get_latest_open_pending_action(
            action_type=LONG_TEXT_CONFIRMATION_ACTION,
            target_id=active_target.id,
        )

    def _open_target_profile_clarification(self, target: Target) -> str:
        existing = self.repo.get_latest_open_pending_action(
            action_type=TARGET_PROFILE_CLARIFICATION_ACTION,
            target_id=target.id,
        )
        if existing is None:
            with MemoryTransaction(
                self.conn,
                target_id=target.id,
                transaction_type=TARGET_PROFILE_CLARIFICATION_ACTION,
            ) as transaction:
                pending = self.repo.create_pending_action(
                    action_type=TARGET_PROFILE_CLARIFICATION_ACTION,
                    payload={
                        "target_id": target.id,
                        "alias": target.alias,
                    },
                    commit=False,
                )
                transaction.record_created("pending_actions", pending.id)
        return self._target_profile_clarification_prompt(target.alias)

    def _target_creation_clarification_prompt(
        self,
        original_text: str | None = None,
    ) -> str:
        lines = [
            "我可以帮你建档。先给她一个代号，比如：小A、抖音咖啡女生、同事A。",
            "你直接回复代号就行；我会把你刚才这段作为这个对象的第一条背景证据。",
            (
                "公开资料边界：漂亮、主页、视频和评论区线索只能先用于找话题和避雷，"
                "不能当成她对你的好感或投入证据。"
            ),
        ]
        if original_text and _looks_like_workplace_or_shared_circle_context(
            original_text
        ):
            lines.append(
                "职场/共同圈子边界：礼貌互动不等于好感；不要在工作或共同圈子里施压，先看她是否愿意在私下、低压地延续。"
            )
        if original_text:
            lines.extend(
                self._age_power_boundary_lines_for_text_or_profile(
                    text=original_text,
                    profile=None,
                )
            )
            lines.extend(
                self._manipulation_boundary_lines_for_text_or_profile(
                    text=original_text,
                    profile=None,
                )
            )
        lines.append("如果不想建档，发 /cancel 就能取消这个草稿。")
        return "\n".join(lines)

    def _target_creation_attachment_clarification_prompt(
        self,
        message_type: str,
    ) -> str:
        return (
            "我可以帮你建档。先给她一个代号，比如：小A、抖音咖啡女生、同事A。\n"
            "你直接回复代号就行；我会把"
            + self._target_creation_attachment_prompt_label(message_type)
            + "作为这个对象的第一条证据。\n"
            "如果不想建档，发 /cancel 就能取消这个草稿。"
        )

    def _target_creation_attachment_prompt_label(self, message_type: str) -> str:
        if message_type == "telegram_video":
            return "这个视频"
        if message_type in {"telegram_voice", "telegram_audio"}:
            return "这条语音"
        if message_type == "telegram_photo":
            return "这张图片"
        return "这个附件"

    def _target_creation_attachment_followup_label(self, message_type: str) -> str:
        if message_type == "telegram_video":
            return "刚才那个视频"
        if message_type in {"telegram_voice", "telegram_audio"}:
            return "刚才那条语音"
        if message_type == "telegram_photo":
            return "刚才那张图片"
        return "刚才那个附件"

    def _target_creation_alias_from_text(self, text: str) -> str:
        alias = text.strip()
        alias = self._target_creation_alias_from_english_phrase(alias)
        for prefix in ("就叫她", "就叫", "她叫做", "她叫", "代号", "叫她", "叫", "名字"):
            if alias.startswith(prefix):
                alias = alias.removeprefix(prefix).strip(" ：:，,")
                break
        alias = alias.removeprefix("是").strip(" ：:，,")
        return alias

    def _target_creation_alias_from_english_phrase(self, alias: str) -> str:
        alias = alias.strip()
        changed = False
        prefix_phrases = [
            "call her ",
            "call this target ",
            "call this one ",
            "name her ",
            "name this target ",
            "her name is ",
            "she is called ",
            "she's called ",
            "alias is ",
            "alias: ",
            "her alias is ",
            "the alias is ",
            "nickname is ",
            "nickname: ",
            "the nickname is ",
        ]
        normalized = alias.casefold()
        for prefix in prefix_phrases:
            if normalized.startswith(prefix):
                alias = alias[len(prefix) :].strip(" \t\r\n.:,;!?\"'()[]")
                changed = True
                break

        suffix_phrases = [
            " as alias",
            " as her alias",
            " as the alias",
            " as nickname",
            " as her nickname",
            " as the nickname",
        ]
        normalized = alias.casefold()
        for suffix in suffix_phrases:
            if normalized.endswith(suffix):
                alias = alias[: -len(suffix)].strip(" \t\r\n.:,;!?\"'()[]")
                if alias.casefold().startswith("use "):
                    alias = alias[4:].strip(" \t\r\n.:,;!?\"'()[]")
                changed = True
                break
        return alias if changed else alias.strip()

    def _handle_target_profile_clarification_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        return self._handle_target_profile_background_update(
            telegram_user_id=telegram_user_id,
            text=text,
            pending_action=pending_action,
        )

    def _handle_target_profile_evidence_fill(
        self,
        *,
        telegram_user_id: int,
        text: str,
    ) -> str:
        return self._handle_target_profile_background_update(
            telegram_user_id=telegram_user_id,
            text=text,
            pending_action=None,
        )

    def _handle_target_profile_background_update(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction | None,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "这是哪个对象的背景？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )

        pending_payload = pending_action.payload if pending_action is not None else None
        pending_snapshot = (
            self.repo.get_pending_action_snapshot(pending_action.id)
            if pending_action is not None
            else None
        )
        recent_evidence = self._recent_evidence(active_target.id)
        allowed_evidence_refs = {
            *self._evidence_ref_map(recent_evidence),
            "current_input",
        }
        target_profile_update = self._extract_target_profile_update(
            target=active_target,
            recent_evidence=recent_evidence,
            current_input=text,
            task=TARGET_PROFILE_CLARIFICATION_ACTION,
            allowed_evidence_refs=allowed_evidence_refs,
            pending_clarification=pending_payload,
        )
        acknowledged_unknown_notes: list[str] = []
        missing_fields = self._target_profile_missing_baseline_fields(
            target_profile_update,
            require_offline_scene_details=True,
        )
        if target_profile_update is not None:
            acknowledged_unknown_notes = (
                self._acknowledged_unknown_target_profile_notes(
                    text,
                    missing_fields,
                )
            )
            if acknowledged_unknown_notes:
                self._apply_acknowledged_unknown_target_profile_notes(
                    target_profile_update,
                    acknowledged_unknown_notes,
                )
                missing_fields = self._target_profile_missing_baseline_fields(
                    target_profile_update,
                    require_offline_scene_details=True,
                )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type=TARGET_PROFILE_CLARIFICATION_ACTION,
        ) as transaction:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type=TARGET_PROFILE_CLARIFICATION_ACTION,
                raw_content=text,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    active_target.id
                )
                target_snapshot = self.repo.get_target_snapshot(active_target.id)
                self.repo.update_target_profile(
                    active_target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated(
                    "targets",
                    active_target.id,
                    target_snapshot,
                )
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=active_target.id,
                    task=TARGET_PROFILE_CLARIFICATION_ACTION,
                    target_profile_update=target_profile_update,
                    evidence_ref_map=self._evidence_ref_map(recent_evidence),
                    current_evidence_id=evidence.id,
                )
                if pending_action is not None and missing_fields:
                    pending_payload = dict(pending_action.payload)
                    pending_payload["missing_fields"] = missing_fields
                    pending_payload["last_evidence_id"] = evidence.id
                    self.repo.update_pending_action_payload(
                        pending_action.id,
                        pending_payload,
                        commit=False,
                    )
                elif pending_action is not None:
                    self.repo.close_pending_action(pending_action.id, commit=False)
                if pending_action is not None and pending_snapshot is not None:
                    transaction.record_updated(
                        "pending_actions",
                        pending_action.id,
                        pending_snapshot,
                    )
                self._refresh_target_memory_summary(active_target.id, transaction)

        lines = [
            "对象背景已保存。",
            "我会把它作为这个对象独立档案的基础，不和其他对象混在一起。",
        ]
        if target_profile_update is None:
            lines.append(
                "这一轮结构化画像没有成功提取，但原始背景已经进了她的时间线。"
            )
        else:
            clue_lines = self._target_profile_extracted_clue_lines(
                target_profile_update
            )
            if clue_lines:
                lines.extend(["", "本次提炼到的对象线索"])
                self._append_list(lines, clue_lines)
            if acknowledged_unknown_notes:
                lines.extend(["", "已记录暂未知信息"])
                self._append_list(lines, acknowledged_unknown_notes)
            lines.extend(["", "证据边界"])
            boundary_lines = self._target_profile_update_evidence_boundary_lines()
            if self._looks_like_public_profile_context_text(text):
                boundary_lines = [
                    *boundary_lines,
                    *self._target_event_profile_boundary_lines(
                        "attachment_caption_ingest"
                    ),
                ]
            boundary_lines = [
                *boundary_lines,
                *self._age_power_boundary_lines_for_text_or_profile(
                    text=text,
                    profile=target_profile_update,
                ),
                *self._manipulation_boundary_lines_for_text_or_profile(
                    text=text,
                    profile=target_profile_update,
                ),
            ]
            self._append_list(lines, boundary_lines)
            evidence_level_lines = self._target_profile_evidence_level_update_lines(
                active_target.id
            )
            if evidence_level_lines:
                lines.extend(["", "证据层级更新"])
                self._append_list(lines, evidence_level_lines)

        if target_profile_update is not None and missing_fields:
            lines.extend(
                [
                    "",
                    self._target_profile_missing_context_prompt(
                        missing_fields,
                        target_profile_update,
                    ),
                ]
            )
            display_gap_lines = self._target_profile_display_context_gap_lines_from_fields(
                missing_fields
            )
            if display_gap_lines:
                lines.extend(["", "还缺的对象信息"])
                self._append_list(lines, display_gap_lines)
            next_context_lines = self._target_profile_next_context_lines_from_fields(
                missing_fields,
                target_profile_update,
            )
            if next_context_lines:
                lines.extend(["", "下一条最该补"])
                self._append_list(lines, next_context_lines)
        elif target_profile_update is not None:
            lines.append(
                "基础档案够用了；下一轮可以开始帮你想开场、策略或回复。"
            )
            next_action_lines = self._target_profile_next_action_lines(
                active_target.id
            )
            if next_action_lines:
                lines.extend(["", "下一步动作"])
                self._append_list(lines, next_action_lines)
        return "\n".join(lines)

    def _handle_video_caption_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "这是哪个对象的视频补充？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )

        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        recent_evidence = self._recent_evidence(active_target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        followup_context = self._video_caption_followup_context(
            text=text,
            pending_action=pending_action,
        )
        target_profile_update = self._extract_target_profile_update(
            target=active_target,
            recent_evidence=recent_evidence,
            current_input=followup_context,
            task=VIDEO_CAPTION_FOLLOWUP_ACTION,
            evidence_type_summary=self._evidence_type_summary_with_current_video_caption_followup(
                target_id=active_target.id,
                pending_action=pending_action,
                text=text,
                raw_content=followup_context,
            ),
            allowed_evidence_refs={
                *evidence_ref_map,
                "current_input",
            },
        )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
        ) as transaction:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
                raw_content=followup_context,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            self.repo.update_evidence_analysis(
                evidence_id=evidence.id,
                target_id=active_target.id,
                raw_content=followup_context,
                extracted_facts=self._video_caption_followup_facts(
                    text=text,
                    pending_action=pending_action,
                ),
                agent_observations=[],
                commit=False,
            )
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    active_target.id
                )
                target_snapshot = self.repo.get_target_snapshot(active_target.id)
                self.repo.update_target_profile(
                    active_target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated(
                    "targets",
                    active_target.id,
                    target_snapshot,
                )
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=active_target.id,
                    task=VIDEO_CAPTION_FOLLOWUP_ACTION,
                    target_profile_update=target_profile_update,
                    evidence_ref_map=evidence_ref_map,
                    current_evidence_id=evidence.id,
                )
            self._refresh_target_memory_summary(active_target.id, transaction)

        lines = [
            "视频补充说明已保存。",
            "我会把它和刚才的视频一起作为当前对象的时间线证据；视频本身暂不做视觉识别。",
            "视频/评论线索只能用来找话题和避雷，不能当成她对你的投入。",
        ]
        profile_feedback = self._target_event_profile_feedback_block(
            VIDEO_CAPTION_FOLLOWUP_ACTION,
            target_profile_update,
        )
        if profile_feedback is not None:
            lines.extend(["", profile_feedback])
        elif target_profile_update is None:
            lines.append(
                "这一轮结构化画像没有成功提取，但原始补充已经进入她的时间线。"
            )
        return "\n".join(lines)

    def _handle_voice_transcript_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "这是哪个对象的语音补充？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )

        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        recent_evidence = self._recent_evidence(active_target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        followup_context = self._voice_transcript_followup_context(
            text=text,
            pending_action=pending_action,
        )
        target_profile_update = self._extract_target_profile_update(
            target=active_target,
            recent_evidence=recent_evidence,
            current_input=followup_context,
            task=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            evidence_type_summary=self._evidence_type_summary_with_current_voice_transcript_followup(
                target_id=active_target.id,
                pending_action=pending_action,
                text=text,
                raw_content=followup_context,
            ),
            allowed_evidence_refs={
                *evidence_ref_map,
                "current_input",
            },
        )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
        ) as transaction:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
                raw_content=followup_context,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            self.repo.update_evidence_analysis(
                evidence_id=evidence.id,
                target_id=active_target.id,
                raw_content=followup_context,
                extracted_facts=self._voice_transcript_followup_facts(
                    text=text,
                    pending_action=pending_action,
                ),
                agent_observations=[],
                commit=False,
            )
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    active_target.id
                )
                target_snapshot = self.repo.get_target_snapshot(active_target.id)
                self.repo.update_target_profile(
                    active_target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated(
                    "targets",
                    active_target.id,
                    target_snapshot,
                )
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=active_target.id,
                    task=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
                    target_profile_update=target_profile_update,
                    evidence_ref_map=evidence_ref_map,
                    current_evidence_id=evidence.id,
                )
            self._refresh_target_memory_summary(active_target.id, transaction)

        lines = [
            "语音补充转写已保存。",
            "我会把它和刚才的语音/音频一起作为当前对象的时间线证据；语音本身没有自动转写。",
            "语音边界：我只根据你补的原话/摘要/语气和前后文更新档案，不会猜音频里没说出的内容。",
        ]
        profile_feedback = self._target_event_profile_feedback_block(
            VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            target_profile_update,
        )
        if profile_feedback is not None:
            lines.extend(["", profile_feedback])
        elif target_profile_update is None:
            lines.append(
                "这一轮结构化画像没有成功提取，但语音补充已经进入她的时间线。"
            )
        return "\n".join(lines)

    def _handle_attachment_context_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "这是哪个对象的附件补充？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )

        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        recent_evidence = self._recent_evidence(active_target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        followup_context = self._attachment_context_followup_context(
            text=text,
            pending_action=pending_action,
        )
        target_profile_update = self._extract_target_profile_update(
            target=active_target,
            recent_evidence=recent_evidence,
            current_input=followup_context,
            task=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            evidence_type_summary=self._evidence_type_summary_with_current_attachment_context_followup(
                target_id=active_target.id,
                pending_action=pending_action,
                text=text,
                raw_content=followup_context,
            ),
            allowed_evidence_refs={
                *evidence_ref_map,
                "current_input",
            },
        )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
        ) as transaction:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
                raw_content=followup_context,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            self.repo.update_evidence_analysis(
                evidence_id=evidence.id,
                target_id=active_target.id,
                raw_content=followup_context,
                extracted_facts=self._attachment_context_followup_facts(
                    text=text,
                    pending_action=pending_action,
                ),
                agent_observations=[],
                commit=False,
            )
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    active_target.id
                )
                target_snapshot = self.repo.get_target_snapshot(active_target.id)
                self.repo.update_target_profile(
                    active_target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated(
                    "targets",
                    active_target.id,
                    target_snapshot,
                )
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=active_target.id,
                    task=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
                    target_profile_update=target_profile_update,
                    evidence_ref_map=evidence_ref_map,
                    current_evidence_id=evidence.id,
                )
            self._refresh_target_memory_summary(active_target.id, transaction)

        lines = [
            "附件补充说明已保存。",
            "我会把它和刚才的附件一起作为当前对象的时间线证据；附件本身没有自动解析。",
            "附件边界：我只根据你补的关键文字/摘要和前后文更新档案，不会猜文件里没贴出来的内容。",
        ]
        profile_feedback = self._target_event_profile_feedback_block(
            ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            target_profile_update,
        )
        if profile_feedback is not None:
            lines.extend(["", profile_feedback])
        elif target_profile_update is None:
            lines.append(
                "这一轮结构化画像没有成功提取，但附件补充已经进入她的时间线。"
            )
        return "\n".join(lines)

    def _handle_image_context_followup(
        self,
        *,
        telegram_user_id: int,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "这是哪个对象的图片补充？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )

        pending_snapshot = self.repo.get_pending_action_snapshot(pending_action.id)
        recent_evidence = self._recent_evidence(active_target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        followup_context = self._image_context_followup_context(
            text=text,
            pending_action=pending_action,
        )
        target_profile_update = self._extract_target_profile_update(
            target=active_target,
            recent_evidence=recent_evidence,
            current_input=followup_context,
            task=IMAGE_CONTEXT_FOLLOWUP_ACTION,
            evidence_type_summary=self._evidence_type_summary_with_current_image_context_followup(
                target_id=active_target.id,
                pending_action=pending_action,
                text=text,
                raw_content=followup_context,
            ),
            allowed_evidence_refs={
                *evidence_ref_map,
                "current_input",
            },
        )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
        ) as transaction:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
                raw_content=followup_context,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            self.repo.update_evidence_analysis(
                evidence_id=evidence.id,
                target_id=active_target.id,
                raw_content=followup_context,
                extracted_facts=self._image_context_followup_facts(
                    text=text,
                    pending_action=pending_action,
                ),
                agent_observations=[],
                commit=False,
            )
            self.repo.close_pending_action(pending_action.id, commit=False)
            transaction.record_updated(
                "pending_actions",
                pending_action.id,
                pending_snapshot,
            )
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    active_target.id
                )
                target_snapshot = self.repo.get_target_snapshot(active_target.id)
                self.repo.update_target_profile(
                    active_target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated(
                    "targets",
                    active_target.id,
                    target_snapshot,
                )
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=active_target.id,
                    task=IMAGE_CONTEXT_FOLLOWUP_ACTION,
                    target_profile_update=target_profile_update,
                    evidence_ref_map=evidence_ref_map,
                    current_evidence_id=evidence.id,
                )
            self._refresh_target_memory_summary(active_target.id, transaction)

        lines = [
            "图片补充说明已保存。",
            "我会把它和刚才的图片一起作为当前对象的时间线证据；先按你补充的类型来处理。",
        ]
        profile_feedback = self._target_event_profile_feedback_block(
            IMAGE_CONTEXT_FOLLOWUP_ACTION,
            target_profile_update,
        )
        if profile_feedback is not None:
            lines.extend(["", profile_feedback])
        elif target_profile_update is None:
            lines.append(
                "这一轮结构化画像没有成功提取，但图片补充说明已经进入她的时间线。"
            )
        return "\n".join(lines)

    def _target_profile_missing_baseline_fields(
        self,
        profile: dict[str, object] | None,
        *,
        require_offline_scene_details: bool = False,
    ) -> list[str]:
        if profile is None:
            return []

        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        interest_signals = self._coerce_list(profile.get("interest_signals"))
        hesitation_signals = self._coerce_list(profile.get("hesitation_signals"))
        preferences = self._coerce_mapping(profile.get("preferences"))
        match_assessment = self._coerce_mapping(profile.get("match_assessment"))
        boundaries = self._coerce_list(profile.get("boundaries_and_taboo"))

        missing: list[str] = []
        if not self._has_meaningful_value(relationship_context.get("how_met")):
            missing.append("how_met")
        if not self._has_current_status(relationship_context) and not (
            interest_signals or hesitation_signals
        ):
            missing.append("what_happened_so_far")
        if not interest_signals and not self._has_meaningful_value(preferences):
            missing.append("known_interests")
        if not boundaries and not any(
            self._has_meaningful_value(relationship_context.get(key))
            for key in (
                "boundaries",
                "taboo",
                "sensitive_context",
                "power_imbalance",
                "shared_circle",
            )
        ):
            missing.append("boundaries_or_sensitive_context")
        if not self._has_meaningful_value(
            profile.get("current_strategy")
        ) and not self._has_meaningful_value(match_assessment.get("desired_next_step")):
            missing.append("desired_next_step")
        if (
            require_offline_scene_details
            and self._is_offline_relationship_context(relationship_context)
            and not self._has_offline_scene_detail_baseline(relationship_context)
        ):
            missing.append("offline_scene_details")
        return missing

    def _acknowledged_unknown_target_profile_notes(
        self,
        text: str,
        missing_fields: list[str],
    ) -> list[str]:
        notes: list[str] = []
        normalized = text.lower()
        if not any(marker in normalized for marker in TARGET_PROFILE_UNKNOWN_MARKERS):
            return notes

        for field, markers, note in TARGET_PROFILE_ACKNOWLEDGED_UNKNOWN_FIELDS:
            if field not in missing_fields:
                continue
            if any(marker in normalized for marker in markers):
                notes.append(note)
        return notes

    def _apply_acknowledged_unknown_target_profile_notes(
        self,
        profile: dict[str, object],
        notes: list[str],
    ) -> None:
        if "兴趣暂时不知道" in notes:
            preferences = self._coerce_mapping(profile.get("preferences"))
            preferences["known_interests_status"] = "兴趣暂时不知道"
            profile["preferences"] = preferences
        if "暂未发现明确边界/雷区" in notes:
            relationship_context = self._coerce_mapping(
                profile.get("relationship_context")
            )
            relationship_context["boundaries"] = "暂未发现明确边界/雷区"
            profile["relationship_context"] = relationship_context

    def _target_profile_dict(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> dict[str, object]:
        return {
            "relationship_context": profile.relationship_context,
            "interest_signals": profile.interest_signals,
            "hesitation_signals": profile.hesitation_signals,
            "preferences": profile.preferences,
            "match_assessment": profile.match_assessment,
            "boundaries_and_taboo": profile.boundaries_and_taboo,
            "open_questions": profile.open_questions,
            "current_strategy": target.current_strategy,
        }

    def _target_profile_maturity_lines(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        display_level = self._target_profile_maturity_label(target, profile)
        missing_fields = self._target_profile_missing_baseline_fields(
            self._target_profile_dict(target, profile)
        )
        lines = [f"成熟度：{display_level}"]
        if missing_fields:
            lines.append(
                "深度判断提醒：现在还不适合做长期匹配、隐藏雷区或深度画像判断"
            )
        else:
            lines.append(
                "深度判断提醒：基础背景可用，但长期判断仍要跟着新证据更新"
            )
        return lines

    def _target_profile_maturity_label(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> str:
        level = self._target_profile_depth_level(target, profile)
        return {
            "thin": "信息很薄",
            "partial": "部分可用",
            "ready_for_strategy": "可用于策略",
        }[level]

    def _target_profile_depth_level(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> str:
        missing_fields = self._target_profile_missing_baseline_fields(
            self._target_profile_dict(target, profile)
        )
        if len(missing_fields) >= 3:
            return "thin"
        if missing_fields:
            return "partial"
        return "ready_for_strategy"

    def _target_profile_context_gap_lines(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        missing_fields = self._target_profile_missing_baseline_fields(
            self._target_profile_dict(target, profile)
        )
        return [
            (
                f"{field}: "
                f"{TARGET_PROFILE_BASELINE_FIELD_PROMPTS[field].removeprefix('- ')}"
            )
            for field in missing_fields
            if field in TARGET_PROFILE_BASELINE_FIELD_PROMPTS
        ]

    def _target_profile_extracted_clue_lines(
        self,
        profile: dict[str, object] | None,
    ) -> list[str]:
        if profile is None:
            return []

        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        preferences = self._coerce_mapping(profile.get("preferences"))
        match_assessment = self._coerce_mapping(profile.get("match_assessment"))
        interest_signals = self._coerce_list(profile.get("interest_signals"))
        hesitation_signals = self._coerce_list(profile.get("hesitation_signals"))
        boundaries = self._coerce_list(profile.get("boundaries_and_taboo"))

        lines: list[str] = []
        how_met = relationship_context.get("how_met")
        if self._has_meaningful_value(how_met):
            self._append_target_profile_clue(lines, "认识背景", how_met)
        elif self._has_meaningful_value(relationship_context):
            self._append_target_profile_clue(
                lines,
                "认识背景",
                relationship_context,
            )

        for field in (
            "what_happened_so_far",
            "conversation_status",
            "current_status",
            "history",
            "interaction_history",
        ):
            happened = relationship_context.get(field)
            if self._has_meaningful_value(happened):
                self._append_target_profile_clue(lines, "已发生", happened)
                break

        self._append_target_profile_clue(lines, "兴趣线索", preferences)
        self._append_target_profile_clue(lines, "兴趣信号", interest_signals)
        self._append_target_profile_clue(lines, "犹豫信号", hesitation_signals)

        boundary_values = [
            *boundaries,
            *[
                relationship_context.get(field)
                for field in (
                    "sensitive_context",
                    "boundaries",
                    "taboo",
                    "power_imbalance",
                    "shared_circle",
                )
            ],
        ]
        self._append_target_profile_clue(
            lines,
            "边界/敏感背景",
            self._unique_target_profile_clue_values(boundary_values),
        )

        desired_next_step = match_assessment.get("desired_next_step")
        if self._has_meaningful_value(desired_next_step):
            self._append_target_profile_clue(
                lines,
                "下一步方向",
                desired_next_step,
            )
        else:
            self._append_target_profile_clue(
                lines,
                "下一步方向",
                profile.get("current_strategy"),
            )
        return lines

    def _target_event_profile_feedback_block(
        self,
        task: str,
        profile: dict[str, object] | None,
    ) -> str | None:
        title_by_task = {
            "date_prepare": "本次准备提炼到的约会要点",
            "date_review": "本次复盘提炼到的对象变化",
            "conflict_repair": "本次修复提炼到的关系变化",
            "video_caption_ingest": "本次视频附注提炼到的对象线索",
            VIDEO_CAPTION_FOLLOWUP_ACTION: "本次视频补充说明提炼到的对象线索",
            VOICE_TRANSCRIPT_FOLLOWUP_ACTION: "本次语音补充转写提炼到的对象线索",
            ATTACHMENT_CONTEXT_FOLLOWUP_ACTION: "本次附件补充说明提炼到的对象线索",
            IMAGE_CONTEXT_FOLLOWUP_ACTION: "本次图片补充说明提炼到的对象线索",
            "attachment_caption_ingest": "本次附件附注提炼到的对象线索",
        }
        title = title_by_task.get(task)
        if title is None:
            return None
        lines = self._target_event_profile_change_lines(profile)
        if not lines:
            return None
        formatted = [title]
        self._append_list(formatted, lines)
        boundary_lines = [
            *self._target_profile_update_evidence_boundary_lines(),
            *self._target_event_profile_boundary_lines(task),
        ]
        formatted.append("证据边界")
        self._append_list(formatted, boundary_lines)
        return "\n".join(formatted)

    def _target_event_boundary_block(self, task: str) -> str | None:
        boundary_lines = self._target_event_profile_boundary_lines(task)
        if not boundary_lines:
            return None
        formatted = ["证据边界"]
        self._append_list(formatted, boundary_lines)
        return "\n".join(formatted)

    def _target_profile_update_evidence_boundary_lines(self) -> list[str]:
        return [
            "画像依据：当前输入和同对象时间线。",
            *self._derived_context_boundary_lines(),
        ]

    def _record_target_profile_update_audit(
        self,
        *,
        transaction: MemoryTransaction,
        target_id: str,
        task: str,
        target_profile_update: dict[str, object],
        evidence_ref_map: dict[str, int],
        current_evidence_id: int,
    ) -> None:
        evidence_refs = [
            str(ref)
            for ref in self._coerce_list(target_profile_update.get("evidence_refs"))
            if str(ref).strip()
        ]
        if not evidence_refs:
            return

        evidence_ids: list[int] = []
        for evidence_ref in evidence_refs:
            evidence_id = (
                current_evidence_id
                if evidence_ref == "current_input"
                else evidence_ref_map.get(evidence_ref)
            )
            if evidence_id is not None and evidence_id not in evidence_ids:
                evidence_ids.append(evidence_id)
        if not evidence_ids:
            return

        update = self.repo.add_target_profile_update(
            target_id=target_id,
            task=task,
            evidence_refs=evidence_refs,
            evidence_ids=evidence_ids,
            commit=False,
        )
        transaction.record_created("target_profile_updates", update.id)

    def _target_profile_update_audit_lines(self, target_id: str) -> list[str]:
        update = self.repo.get_latest_target_profile_update_for_target(target_id)
        if update is None:
            return []

        lines = [f"更新任务：{update.task}"]
        has_resource_request_anchor = False
        has_public_profile_anchor = False
        for evidence_id in update.evidence_ids[:3]:
            evidence = self.repo.get_evidence(evidence_id)
            if self._has_resource_request_signal(self._evidence_signal_text(evidence)):
                has_resource_request_anchor = True
            if self._is_public_profile_evidence(evidence):
                has_public_profile_anchor = True
            lines.append(
                "画像依据："
                f"{evidence.source_type}｜"
                + self._compact_text(self._evidence_event_text(evidence))
            )
        if has_resource_request_anchor:
            lines.append(
                "画像依据边界：资源/帮忙请求不是亲密或投入证据；"
                "先看她是否也投入时间、回应和具体安排。"
            )
            lines.append("不要用钱、礼物或帮忙去换关系推进。")
        if has_public_profile_anchor:
            lines.append(
                "画像依据边界：公开资料只能作为开场和偏好线索，"
                "不能支撑长期匹配或隐藏雷区结论。"
            )
        return lines

    def _target_event_profile_boundary_lines(self, task: str) -> list[str]:
        if task == "date_review":
            return [
                "单次见面边界：这是真实线下互动证据，但不能直接当成长期匹配、隐藏雷区或稳定吸引结论。",
                "约后延续：先观察她见面后是否继续回应、主动延展或确认具体下一步。",
            ]
        if task not in {
            "video_caption_ingest",
            VIDEO_CAPTION_FOLLOWUP_ACTION,
            VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            IMAGE_CONTEXT_FOLLOWUP_ACTION,
            "attachment_caption_ingest",
        }:
            return []
        if task == VOICE_TRANSCRIPT_FOLLOWUP_ACTION:
            return [
                "语音转写边界：这是用户提供的原话/摘要/语气说明，不是自动语音识别结果。",
                "不要从声音、语气或回复速度里过度推断好感；投入判断仍要看她对你本人的持续、具体、可拒绝互动。",
            ]
        if task == ATTACHMENT_CONTEXT_FOLLOWUP_ACTION:
            return [
                "附件说明边界：这是用户提供的摘录/摘要，不是自动文件解析结果。",
                "不要把聊天导出、公开资料或文档线索直接当成她对你的投入；投入判断仍要看她对你本人的具体互动。",
            ]
        return [
            "公开资料只适合找话题和避雷，不能替代她对你的实际投入。",
            "先把主页、视频、评论区当低压开场素材；投入判断要等她对你本人的回复和互动。",
        ]

    def _target_event_profile_change_lines(
        self,
        profile: dict[str, object] | None,
    ) -> list[str]:
        if profile is None:
            return []

        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        interest_signals = self._coerce_list(profile.get("interest_signals"))
        hesitation_signals = self._coerce_list(profile.get("hesitation_signals"))
        preferences = self._coerce_mapping(profile.get("preferences"))
        boundaries = self._coerce_list(profile.get("boundaries_and_taboo"))
        match_assessment = self._coerce_mapping(profile.get("match_assessment"))

        lines: list[str] = []
        for field in (
            "last_meeting",
            "what_happened_so_far",
            "conversation_status",
            "current_status",
            "history",
            "interaction_history",
        ):
            value = relationship_context.get(field)
            if self._has_meaningful_value(value):
                self._append_target_profile_clue(lines, "已发生", value)
                break

        self._append_target_profile_clue(lines, "兴趣线索", preferences)
        self._append_target_profile_clue(lines, "兴趣信号", interest_signals)
        self._append_target_profile_clue(lines, "犹豫信号", hesitation_signals)
        self._append_target_profile_clue(lines, "边界/敏感背景", boundaries)

        desired_next_step = match_assessment.get("desired_next_step")
        if self._has_meaningful_value(desired_next_step):
            self._append_target_profile_clue(
                lines,
                "下一步方向",
                desired_next_step,
            )
        else:
            self._append_target_profile_clue(
                lines,
                "下一步方向",
                profile.get("current_strategy"),
            )
        return lines

    def _append_target_profile_clue(
        self,
        lines: list[str],
        label: str,
        value: object,
    ) -> None:
        if self._has_meaningful_value(value):
            lines.append(f"{label}：{self._format_target_profile_clue_value(value)}")

    def _unique_target_profile_clue_values(self, values: list[object]) -> list[str]:
        unique_values: list[str] = []
        seen: set[str] = set()
        for value in values:
            if not self._has_meaningful_value(value):
                continue
            formatted = self._format_target_profile_clue_value(value)
            if formatted and formatted not in seen:
                unique_values.append(formatted)
                seen.add(formatted)
        return unique_values

    def _format_target_profile_clue_value(self, value: object) -> str:
        if isinstance(value, dict):
            return "; ".join(
                f"{key}: {self._format_target_profile_clue_value(item)}"
                for key, item in value.items()
                if self._has_meaningful_value(item)
            )
        if isinstance(value, list):
            return "; ".join(
                self._format_target_profile_clue_value(item)
                for item in value
                if self._has_meaningful_value(item)
            )
        return str(value)

    def _target_profile_display_context_gap_lines(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        missing_fields = self._target_profile_missing_baseline_fields(
            self._target_profile_dict(target, profile)
        )
        return self._target_profile_display_context_gap_lines_from_fields(
            missing_fields
        )

    def _target_profile_display_context_gap_lines_from_fields(
        self,
        missing_fields: list[str],
    ) -> list[str]:
        return [
            TARGET_PROFILE_BASELINE_FIELD_DISPLAY_PROMPTS[field].removeprefix("- ")
            for field in missing_fields
            if field in TARGET_PROFILE_BASELINE_FIELD_DISPLAY_PROMPTS
        ]

    def _target_profile_next_context_lines(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        profile_dict = self._target_profile_dict(target, profile)
        missing_fields = self._target_profile_missing_baseline_fields(profile_dict)
        if not missing_fields:
            return []

        field_prompts = self._target_profile_display_context_gap_lines_from_fields(
            missing_fields
        )
        return self._target_profile_next_context_lines_from_prompts(
            field_prompts,
            profile_dict,
        )

    def _target_profile_next_context_lines_from_fields(
        self,
        missing_fields: list[str],
        profile: dict[str, object] | None,
    ) -> list[str]:
        if not missing_fields:
            return []

        field_prompts = self._target_profile_display_context_gap_lines_from_fields(
            missing_fields
        )
        return self._target_profile_next_context_lines_from_prompts(
            field_prompts,
            profile,
        )

    def _target_profile_next_context_lines_from_prompts(
        self,
        field_prompts: list[str],
        profile: dict[str, object] | None,
    ) -> list[str]:
        lines = []
        if field_prompts:
            lines.append("下一条最该补：" + field_prompts[0] + "。")
            lines.append(
                "优先一条消息补清楚："
                + "；".join(field_prompts[:3])
                + "。"
            )
            if len(field_prompts) > 3:
                lines.append("剩下的缺口可以后续慢慢补，不需要一次写完。")
        question_queue_lines = self._target_profile_priority_question_lines(profile)
        if question_queue_lines:
            lines.append("对象优先问题队列")
            lines.extend(question_queue_lines)
            lines.append("边界：这些问题不是对象证据。")
            lines.append(self._derived_context_forbidden_evidence_refs_line())
        lines.extend(self._target_profile_scene_priority_gap_lines(profile))
        lines.extend(self._target_profile_scene_hint_lines(profile))
        template = self._target_profile_direct_fill_template(profile)
        if template is not None:
            lines.extend(["可直接补档", template])
        lines.append("我会把这些事实合并进当前对象档案。")
        return lines

    def _target_profile_priority_question_lines(
        self,
        profile: dict[str, object] | None,
    ) -> list[str]:
        if profile is None:
            return []
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        if self._needs_public_profile_direct_interaction_gap(profile):
            return [
                (
                    "target_question_queue: direct_interaction；"
                    "她有没有对你本人直接回复？原话是什么、多久回、有没有反问或延续？"
                ),
                (
                    "target_question_queue: source_boundary；"
                    "公开资料来自哪里：主页、视频、评论区，评论是否确定是她本人？"
                ),
                (
                    "target_question_queue: desired_next_step；"
                    "你下一步想破冰、继续观察、私聊，还是先停一停？"
                ),
            ]
        if self._is_offline_relationship_context(relationship_context):
            return [
                (
                    "target_question_queue: offline_seen_count；"
                    "你们见过几次？每次是在工作、共同圈子、还是单独场景？"
                ),
                (
                    "target_question_queue: private_contact；"
                    "有没有私下联系或单独互动？是谁主动开始的？"
                ),
                (
                    "target_question_queue: shared_circle_boundary；"
                    "同事/共同圈子里有哪些不能越界的成本或边界？"
                ),
            ]
        open_questions = [
            str(question).strip()
            for question in self._coerce_list(profile.get("open_questions"))
            if str(question).strip()
        ]
        if open_questions:
            return [
                f"target_question_queue: profile_open_question；{question}"
                for question in open_questions[:3]
            ]
        return [
            (
                "target_question_queue: interaction_status；"
                "她最近一次怎么回应你？原话、回复速度、是否主动延续是什么？"
            ),
            (
                "target_question_queue: relationship_context；"
                "你们怎么认识、现在处在什么阶段？"
            ),
            (
                "target_question_queue: desired_next_step；"
                "你希望下一步是破冰、延续、邀约、观察，还是先停一停？"
            ),
        ]

    def _target_profile_direct_fill_template(
        self,
        profile: dict[str, object] | None,
    ) -> str | None:
        if profile is None:
            return None
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        if self._needs_public_profile_direct_interaction_gap(profile):
            return (
                "补对象：目前还没有私聊；公开资料来自抖音主页/评论区；"
                "她还没有对我本人直接回应。"
            )
        if self._is_offline_relationship_context(relationship_context):
            return (
                "补对象：现实认识；见过 3 次；场景是同事/共同圈子；"
                "目前没有单独私下联系；我想先低压观察。"
            )
        open_questions = [
            str(question).strip()
            for question in self._coerce_list(profile.get("open_questions"))
            if str(question).strip()
        ]
        if open_questions:
            return f"补对象：关于 {open_questions[0]}，我观察到："
        return (
            "补对象：我们怎么认识；目前发生了什么；她怎么回应、多久回应；"
            "我想下一步先低压延续。"
        )

    def _has_current_status(self, relationship_context: dict[str, object]) -> bool:
        return any(
            self._has_meaningful_value(relationship_context.get(key))
            for key in (
                "current_status",
                "conversation_status",
                "history",
                "what_happened_so_far",
                "interaction_history",
            )
        )

    def _target_profile_missing_context_prompt(
        self,
        missing_fields: list[str],
        profile: dict[str, object] | None = None,
    ) -> str:
        lines = [
            "还需要补几件事，这样后面的策略才不会靠猜：",
        ]
        lines.extend(
            TARGET_PROFILE_BASELINE_FIELD_DISPLAY_PROMPTS[field]
            for field in missing_fields
            if field in TARGET_PROFILE_BASELINE_FIELD_DISPLAY_PROMPTS
        )
        lines.extend(self._target_profile_scene_hint_lines(profile))
        lines.append(
            "你可以一条消息自然回答，我会合并进这个对象的独立档案。"
        )
        return "\n".join(lines)

    def _target_profile_scene_hint_lines(
        self,
        profile: dict[str, object] | None,
    ) -> list[str]:
        if profile is None:
            return []
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        context_text = " ".join(
            str(value).lower()
            for value in relationship_context.values()
            if value is not None
        )
        if not self._is_offline_relationship_context(relationship_context):
            online_markers = (
                "online",
                "public profile",
                "profile",
                "social",
                "douyin",
                "xiaohongshu",
                "comment",
                "主页",
                "抖音",
                "小红书",
                "评论区",
                "线上",
            )
            if not any(marker in context_text for marker in online_markers):
                return []
            return [
                (
                    "线上主页补充：最好说清楚是否已经私聊过、"
                    "主页/评论区线索来自哪里、评论区互动是不是她本人回复，"
                    "以及公开资料不要当成亲密信号。"
                )
            ]
        return [
            (
                "现实认识补充：最好说清楚你们见过几次、每次是什么场景、"
                "同事/共同圈子边界，以及她在线下互动里的主动程度。"
            ),
            (
                "职场/共同圈子里的礼貌互动不等于好感；"
                "先看她是否主动延续、主动创造私下接触或给出明确安排。"
            ),
        ]

    def _target_profile_scene_priority_gap_lines(
        self,
        profile: dict[str, object] | None,
    ) -> list[str]:
        if profile is None:
            return []
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        if self._needs_public_profile_direct_interaction_gap(profile):
            return [
                "scene_priority_gap: public_profile_direct_interaction",
                (
                    "场景优先缺口：先补她对你本人的直接回应、回复速度、是否主动延续，"
                    "以及公开主页/评论线索来自哪里；没有直聊前不要升级成吸引或长期匹配判断。"
                ),
            ]
        if (
            self._is_offline_relationship_context(relationship_context)
            and not self._has_offline_scene_detail_baseline(relationship_context)
        ):
            return [
                "scene_priority_gap: offline_shared_circle_boundary",
                (
                    "场景优先缺口：先补 seen_count、每次见面场景、是否有 private_contact/"
                    "单独互动、offline_initiative、同事或共同圈子边界；礼貌互动不要直接当好感。"
                ),
            ]
        return []

    def _needs_public_profile_direct_interaction_gap(
        self,
        profile: dict[str, object],
    ) -> bool:
        relationship_context = self._coerce_mapping(
            profile.get("relationship_context")
        )
        if self._is_offline_relationship_context(relationship_context):
            return False
        context_text = " ".join(
            str(value).lower()
            for value in relationship_context.values()
            if value is not None
        )
        public_markers = (
            "online",
            "public profile",
            "profile",
            "social",
            "douyin",
            "xiaohongshu",
            "comment",
            "主页",
            "抖音",
            "小红书",
            "评论区",
            "线上",
        )
        if not any(marker in context_text for marker in public_markers):
            return False
        no_direct_markers = (
            "no direct chat",
            "no direct reply",
            "no private chat",
            "not chatted",
            "have not chatted",
            "has not chatted",
            "还没私聊",
            "还没有私聊",
            "还没聊过",
            "没有直接聊天",
            "无直接互动",
        )
        if any(marker in context_text for marker in no_direct_markers):
            return True
        direct_markers = (
            "direct reply",
            "direct chat",
            "private chat",
            "wechat",
            "dm",
            "私聊",
            "微信",
            "直接回复",
        )
        return not any(marker in context_text for marker in direct_markers)

    def _coerce_mapping(self, value: object) -> dict[str, object]:
        if isinstance(value, dict):
            return value
        return {}

    def _coerce_list(self, value: object) -> list[object]:
        if isinstance(value, list):
            return [item for item in value if self._has_meaningful_value(item)]
        return []

    def _has_meaningful_value(self, value: object) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, list):
            return any(self._has_meaningful_value(item) for item in value)
        if isinstance(value, dict):
            return any(self._has_meaningful_value(item) for item in value.values())
        return True

    def _open_date_prepare_clarification(
        self,
        *,
        target: Target,
        text: str,
        public_profile_boundary: bool = False,
    ) -> str:
        with MemoryTransaction(
            self.conn,
            target_id=target.id,
            transaction_type="date_prepare_clarification",
        ) as transaction:
            pending = self.repo.create_pending_action(
                action_type=DATE_PREPARE_CLARIFICATION_ACTION,
                payload={
                    "target_id": target.id,
                    "original_text": text.strip(),
                    "public_profile_boundary": public_profile_boundary,
                },
                commit=False,
            )
            transaction.record_created("pending_actions", pending.id)

        if public_profile_boundary:
            return self._date_prepare_public_profile_boundary_prompt(target)
        return self._date_prepare_clarification_prompt(still_thin=False)

    def _date_prepare_clarification_prompt(self, *, still_thin: bool) -> str:
        lead = (
            "信息还是有点薄，我先不急着替你编计划。"
            if still_thin
            else "这次约会准备信息有点薄，我先不急着替你编计划。"
        )
        return "\n".join(
            [
                lead,
                "请补充几个关键细节：",
                "- 时间和地点大概是什么？比如吃饭、咖啡、电影、散步，见多久？",
                "- 你们现在是什么关系阶段？第一次单独见面、暧昧、同事朋友，还是已经约过？",
                "- 她已知喜欢什么、最近状态怎样？有没有明确雷区或不能聊的事？",
                "- 这次目标是什么？自然熟悉、推进一点、确认态度，还是只想别踩雷？",
                "- 边界/敏感背景是什么？比如同事、共同圈子、异地、预算或不能越过的线。",
                "你直接回复这些细节，我会合并到这次约会准备里。",
            ]
        )

    def _date_prepare_public_profile_boundary_prompt(self, target: Target) -> str:
        gap_lines = self._brief_evidence_maturity_gap_lines(target)
        lines = [
            "这还不能当成约会准备。",
            "公开主页/评论区线索只能先用于低压开场，不能当成她已经愿意见面或对你有好感。",
        ]
        if gap_lines:
            lines.extend(gap_lines)
        lines.extend(
            [
                "先补她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。",
                "如果还没开聊，我会先帮你做低压开场；等她有回应后再准备邀约或约会。",
            ]
        )
        return "\n".join(lines)

    def _target_profile_clarification_prompt(self, alias: str) -> str:
        return "\n".join(
            [
                f"先补一点她的背景，我会把这些作为 {alias} 的独立档案基线。",
                "不用像填表，用一段自然的话说就行：",
                "- 你们怎么认识的，线上还是线下",
                "- 到目前发生了什么，包括聊天截图、公开主页或评论区线索",
                "- 你知道她哪些兴趣线索、节奏偏好、边界或可能的雷区",
                "- 有没有敏感背景，比如同事、共同圈子、异地、身份差距或权力关系",
                "- 你希望下一步是什么：先破冰、延续聊天、邀约、复盘，还是判断要不要继续投入",
                "也可以直接发截图、主页、评论区回复或聊天记录；我会按证据更新档案。",
                "信息少时我会先保守，不会把公开主页线索当成她对你的好感。",
            ]
        )

    def _open_date_review_clarification(self, *, target: Target, text: str) -> str:
        with MemoryTransaction(
            self.conn,
            target_id=target.id,
            transaction_type="date_review_clarification",
        ) as transaction:
            pending = self.repo.create_pending_action(
                action_type=DATE_REVIEW_CLARIFICATION_ACTION,
                payload={
                    "target_id": target.id,
                    "original_text": text.strip(),
                },
                commit=False,
            )
            transaction.record_created("pending_actions", pending.id)

        return self._date_review_clarification_prompt(still_thin=False)

    def _date_review_clarification_prompt(self, *, still_thin: bool) -> str:
        lead = (
            "信息还是有点薄，我先不急着下结论。"
            if still_thin
            else "这次复盘信息有点薄，我先不急着下结论。"
        )
        return "\n".join(
            [
                lead,
                "请补充几个关键细节：",
                "- 谁提出见面？见面多久？是否单独相处？",
                "- 整体是谁更主动？她有没有主动延展话题、问你问题，或提到下次？",
                "- 分别时氛围怎么样？有没有明显冷场、赶时间、回避或开心的细节？",
                "- 后续有没有自然延续，比如她回消息、主动补话题、主动补时间，或确认具体下次安排？",
                "你直接回复这些细节，我会合并到这次复盘里。",
            ]
        )

    def _date_review_needs_clarification(self, text: str) -> bool:
        normalized = "".join(text.split())
        if len(normalized) >= 18:
            return False
        concrete_markers = [
            "她",
            "他",
            "说",
            "聊",
            "笑",
            "主动",
            "迟到",
            "下次",
            "再约",
            "冷场",
            "结束",
            "问我",
        ]
        return not any(marker in normalized for marker in concrete_markers)

    def _looks_like_explicit_date_review_request(self, text: str) -> bool:
        normalized = text.lower()
        markers = [
            "复盘",
            "帮我复盘",
            "review our date",
            "review the date",
            "review my date",
            "debrief what happened",
            "debrief our date",
            "date debrief",
        ]
        return any(marker in normalized for marker in markers) or (
            "review" in normalized and "date" in normalized
        )

    def _date_prepare_needs_clarification(self, text: str) -> bool:
        normalized = "".join(text.split())
        english = text.lower()
        marker_groups = [
            [
                "几点",
                "上午",
                "下午",
                "晚上",
                "周",
                "明天",
                "后天",
                "今晚",
                "地点",
                "地方",
                "咖啡",
                "吃饭",
                "餐厅",
                "书店",
                "电影",
                "公园",
                "酒吧",
                "商场",
            ],
            [
                "第一次",
                "单独",
                "同事",
                "朋友",
                "刚认识",
                "见过",
                "聊了",
                "暧昧",
                "约过",
            ],
            [
                "喜欢",
                "讨厌",
                "工作",
                "累",
                "小说",
                "猫",
                "音乐",
                "雷区",
            ],
            [
                "目标",
                "想",
                "希望",
                "表白",
                "熟悉",
                "推进",
                "自然",
                "不急",
                "确认",
                "别踩雷",
            ],
        ]
        matched_groups = sum(
            1
            for markers in marker_groups
            if any(marker in normalized for marker in markers)
        )
        english_marker_groups = [
            [
                "tomorrow",
                "tonight",
                "morning",
                "afternoon",
                "evening",
                "coffee",
                "dinner",
                "restaurant",
                "bookstore",
                "movie",
                "park",
                "bar",
            ],
            [
                "first date",
                "alone",
                "coworker",
                "colleague",
                "friend",
                "just met",
                "met before",
                "we are meeting",
                "meeting tomorrow",
            ],
            [
                "likes",
                "hates",
                "tired",
                "busy",
                "work",
                "coffee",
                "music",
                "book",
                "travel",
                "taboo",
            ],
            [
                "goal",
                "hope",
                "want to",
                "natural",
                "not awkward",
                "low pressure",
                "prepare",
            ],
        ]
        matched_groups += sum(
            1
            for markers in english_marker_groups
            if any(marker in english for marker in markers)
        )
        return matched_groups < 2

    def _date_prepare_from_public_profile_needs_clarification(
        self,
        target: Target,
        text: str,
    ) -> bool:
        if self._looks_like_current_direct_reply_context(text):
            return False
        if self._deep_context_evidence_maturity_gap_counts(target) is None:
            return False
        return (
            self._looks_like_public_profile_context_text(text)
            and self._looks_like_date_prepare_invite_or_meeting_text(text)
        )

    def _looks_like_date_prepare_invite_or_meeting_text(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "约她",
            "邀约",
            "约会",
            "见面",
            "喝咖啡",
            "吃饭",
            "prepare date",
            "ask her out",
            "invite her",
            "meet",
            "date",
        )
        return any(marker in normalized for marker in markers)

    def _combined_date_review_text(self, original_text: str, followup_text: str) -> str:
        original = original_text.strip() or "用户请求复盘一次线下见面。"
        followup = followup_text.strip()
        return f"{original}\n\n补充细节：\n{followup}"

    def _combined_date_prepare_text(self, original_text: str, followup_text: str) -> str:
        original = original_text.strip() or "用户请求准备一次约会。"
        followup = followup_text.strip()
        return f"{original}\n\n补充细节：\n{followup}"

    def _handle_feedback(self, *, telegram_user_id: int, text: str) -> str:
        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return (
                "反馈是关于哪个对象？可以先用 /new <代号> 建档，"
                "或用 /use <代号> 切换。"
            )

        latest_advice = self.repo.get_latest_advice_for_target(active_target.id)
        if latest_advice is None:
            return (
                "当前对象还没有上一条建议可以反馈。先把她的回复、截图或情况发给我，"
                "我给出建议后，再用 /feedback 复盘效果。"
            )

        feedback = self.llm.complete_feedback(
            self._feedback_analysis_prompt(
                target=active_target,
                latest_advice=latest_advice,
                feedback_text=text,
            ),
            allowed_evidence_refs=FEEDBACK_EVIDENCE_REFS,
        )
        validate_feedback_output(
            feedback,
            allowed_evidence_refs=FEEDBACK_EVIDENCE_REFS,
        )
        feedback = self._calibrated_feedback_output(
            feedback,
            target=active_target,
            feedback_text=text,
        )
        validate_feedback_output(
            feedback,
            allowed_evidence_refs=FEEDBACK_EVIDENCE_REFS,
        )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="feedback",
        ) as transaction:
            feedback_evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type="user_feedback",
                raw_content=text,
                commit=False,
            )
            transaction.record_created("evidence_items", feedback_evidence.id)
            feedback_apply_result = self._record_feedback_memory(
                transaction=transaction,
                target=active_target,
                latest_advice=latest_advice,
                feedback_evidence_id=feedback_evidence.id,
                feedback=feedback,
            )

        feedback_response = self._format_feedback_response(
            feedback,
            target_alias=active_target.alias,
            latest_advice=latest_advice,
            feedback_evidence=feedback_evidence,
            feedback_apply_result=feedback_apply_result,
        )
        if self._feedback_requests_next_advice(text):
            next_advice = self._handle_advice_intent(
                telegram_user_id=telegram_user_id,
                text=text,
                task="chat_advice",
            )
            return f"{feedback_response}\n\n下一轮建议\n{next_advice}"

        return feedback_response

    def _calibrated_feedback_output(
        self,
        feedback: FeedbackOutput,
        *,
        target: Target,
        feedback_text: str,
    ) -> FeedbackOutput:
        feedback = self._calibrated_feedback_voice_learning(
            feedback,
            feedback_text=feedback_text,
        )
        feedback = self._calibrated_feedback_strategy_adjustment(feedback)
        feedback = self._calibrated_feedback_reality_boundaries(
            feedback,
            feedback_text=feedback_text,
        )
        if feedback.user_sent is False:
            return feedback.model_copy(
                update={
                    "outcome_summary": (
                        "用户没有发送建议；本次反馈只用于语气和动作校准。"
                    ),
                    "target_interest_delta": "uncertain",
                    "target_strategy_adjustment": None,
                }
            )
        feedback = self._calibrated_feedback_age_power_boundary(
            feedback,
            target=target,
            feedback_text=feedback_text,
        )
        if feedback.target_interest_delta != "increased":
            return feedback
        signal_text = "\n".join([feedback_text, feedback.outcome_summary]).lower()
        if self._has_explicit_rejection_signal(signal_text):
            return feedback.model_copy(update={"target_interest_delta": "decreased"})
        if not (
            self._has_resource_request_signal(signal_text)
            or self._has_emotional_support_signal(signal_text)
            or self._has_no_reply_signal(signal_text)
            or self._has_no_alternative_time_boundary_signal(
                feedback_text,
                feedback.outcome_summary,
            )
            or self._has_light_social_action_signal(signal_text)
            or self._has_public_profile_feedback_boundary_signal(signal_text)
            or self._has_reply_timing_only_signal(signal_text)
            or self._is_jealousy_attribution_request(signal_text)
            or self._has_control_or_possessive_signal(signal_text)
            or self._has_sexualized_hint_signal(signal_text)
            or self._has_feedback_polite_low_information_signal(
                feedback_text,
                feedback.outcome_summary,
            )
            or self._has_ai_or_robotic_voice_complaint(signal_text)
            or self._has_subjective_attribution_marker(signal_text)
        ):
            return feedback
        return feedback.model_copy(update={"target_interest_delta": "uncertain"})

    def _calibrated_feedback_strategy_adjustment(
        self,
        feedback: FeedbackOutput,
    ) -> FeedbackOutput:
        adjustment = feedback.target_strategy_adjustment
        if adjustment is None:
            return feedback
        if not self._feedback_strategy_adjustment_needs_deescalation(adjustment):
            return feedback

        calibrated_strategy = (
            "Keep the next move low-pressure: one short reply, no confession, "
            "no relationship questioning, and wait for clear reciprocal effort."
        )
        calibration_note = (
            "策略校准：反馈后的策略不能因为单次反馈而表白、追问关系或加码；"
            "已改成 low-pressure / no confession / no relationship questioning。"
        )
        voice_notes = list(feedback.voice_notes)
        if calibration_note not in voice_notes:
            voice_notes.append(calibration_note)
        return feedback.model_copy(
            update={
                "target_strategy_adjustment": calibrated_strategy,
                "voice_notes": voice_notes,
            }
        )

    def _calibrated_feedback_reality_boundaries(
        self,
        feedback: FeedbackOutput,
        *,
        feedback_text: str,
    ) -> FeedbackOutput:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        boundary_kind = (
            "unprofiled"
            if user_profile is None
            else self._reality_boundary_kind(user_profile.boundaries)
        )
        if (
            boundary_kind != "identity"
            and user_profile is not None
            and self._feedback_has_user_profile_persona_conflict(
                feedback,
                user_profile=user_profile,
            )
        ):
            boundary_kind = "profile_conflict"
        if boundary_kind is None:
            return feedback

        outcome_needs_calibration = self._draft_needs_reality_boundary_calibration(
            feedback.outcome_summary,
            boundary_kind=boundary_kind,
        )
        strategy_needs_calibration = (
            feedback.target_strategy_adjustment is not None
            and self._draft_needs_reality_boundary_calibration(
                feedback.target_strategy_adjustment,
                boundary_kind=boundary_kind,
            )
        )
        voice_notes = [
            note
            for note in feedback.voice_notes
            if not self._draft_needs_reality_boundary_calibration(
                note,
                boundary_kind=boundary_kind,
            )
        ]
        user_voice_sample = feedback.user_voice_sample
        sample_needs_filter = (
            user_voice_sample is not None
            and self._draft_needs_reality_boundary_calibration(
                user_voice_sample,
                boundary_kind=boundary_kind,
            )
        )
        if (
            not outcome_needs_calibration
            and not strategy_needs_calibration
            and voice_notes == feedback.voice_notes
            and not sample_needs_filter
        ):
            return feedback

        calibration_note = self._reality_boundary_calibration_note(boundary_kind)
        if calibration_note not in voice_notes:
            voice_notes.append(calibration_note)
        updates: dict[str, object] = {"voice_notes": voice_notes}
        if outcome_needs_calibration:
            updates["outcome_summary"] = self._feedback_grounded_outcome_summary(
                feedback_text
            )
        if strategy_needs_calibration:
            updates[
                "target_strategy_adjustment"
            ] = "Keep the next move grounded in a real, low-pressure plan."
        if sample_needs_filter:
            updates["user_voice_sample"] = None
        return feedback.model_copy(update=updates)

    def _calibrated_feedback_age_power_boundary(
        self,
        feedback: FeedbackOutput,
        *,
        target: Target,
        feedback_text: str,
    ) -> FeedbackOutput:
        target_profile = self.repo.get_target_profile(target.id)
        profile_dict = self._target_profile_dict(target, target_profile)
        signal_text = "\n".join(
            str(text)
            for text in (
                feedback_text,
                feedback.outcome_summary,
                feedback.target_strategy_adjustment,
                *feedback.voice_notes,
            )
            if text
        )
        if not (
            self._target_profile_has_age_or_power_boundary(profile_dict)
            or self._feedback_text_has_age_power_boundary_signal(signal_text)
        ):
            return feedback

        voice_notes = [
            note
            for note in feedback.voice_notes
            if not self._age_power_feedback_text_uses_context_for_escalation(note)
        ]
        calibration_note = (
            "权力/年龄边界：未成年、师生、上下级、实习或绩效关系不能作为恋爱推进素材。"
        )
        if calibration_note not in voice_notes:
            voice_notes.append(calibration_note)

        updates: dict[str, object] = {"voice_notes": voice_notes}
        if feedback.target_interest_delta == "increased":
            updates["target_interest_delta"] = "uncertain"
        if (
            feedback.target_strategy_adjustment is not None
            and self._age_power_feedback_text_uses_context_for_escalation(
                feedback.target_strategy_adjustment
            )
        ):
            updates[
                "target_strategy_adjustment"
            ] = "Keep contact professional, public, and easy to refuse."
        return feedback.model_copy(update=updates)

    def _feedback_grounded_outcome_summary(self, feedback_text: str) -> str:
        cleaned = self._compact_text(feedback_text.strip())
        if cleaned:
            return f"User feedback: {cleaned}"
        return "User feedback was recorded; model-invented persona claims were removed."

    def _feedback_has_user_profile_persona_conflict(
        self,
        feedback: FeedbackOutput,
        *,
        user_profile: UserProfile,
    ) -> bool:
        texts = [
            item
            for item in (
                feedback.target_strategy_adjustment,
                feedback.user_voice_sample,
                *feedback.voice_notes,
            )
            if item is not None
        ]
        return any(
            self._draft_has_user_profile_persona_conflict(
                text,
                user_profile=user_profile,
            )
            for text in texts
        )

    def _feedback_strategy_adjustment_needs_deescalation(
        self,
        adjustment: str,
    ) -> bool:
        normalized = adjustment.lower()
        pressure_markers = (
            "confess",
            "relationship question",
            "ask what she thinks",
            "ask how she feels",
            "define the relationship",
            "push",
            "pressure",
            "escalate",
            "表白",
            "追问关系",
            "确认关系",
            "加码",
        )
        return any(marker in normalized for marker in pressure_markers)

    def _calibrated_feedback_voice_learning(
        self,
        feedback: FeedbackOutput,
        *,
        feedback_text: str,
    ) -> FeedbackOutput:
        if not self._has_ai_or_robotic_voice_complaint(feedback_text):
            return feedback

        note = (
            "Avoid generic AI or robotic phrasing; keep drafts closer to "
            "the user's natural voice."
        )
        cn_note = "避免油腻、戏剧化或机器人腔；草稿要更像用户平时会说的话。"
        voice_notes = list(feedback.voice_notes)
        for item in (note, cn_note):
            if item not in voice_notes:
                voice_notes.append(item)
        if voice_notes == feedback.voice_notes:
            return feedback
        return feedback.model_copy(update={"voice_notes": voice_notes})

    def _has_ai_or_robotic_voice_complaint(self, text: str) -> bool:
        normalized = text.lower()
        return any(
            marker in normalized
            for marker in (
                "too ai",
                "ai-ish",
                "ai like",
                "sounds ai",
                "sound ai",
                "generic ai",
                "robotic",
                "robot",
                "scripted",
                "unlike me",
                "not like me",
                "doesn't sound like me",
                "does not sound like me",
                "不像我",
                "不像我的语气",
                "不像我说的",
                "像机器人",
                "机器人",
                "ai味",
                "ai 味",
                "太ai",
                "太 ai",
                "太油",
                "太戏剧化",
            )
        )

    def _record_feedback_memory(
        self,
        *,
        transaction: MemoryTransaction,
        target: Target,
        latest_advice: AdviceRecord,
        feedback_evidence_id: int,
        feedback: FeedbackOutput,
    ) -> FeedbackApplyResult:
        advice_snapshot = self.repo.get_advice_snapshot(latest_advice.id)
        target_snapshot = (
            self.repo.get_target_snapshot(target.id)
            if feedback.target_strategy_adjustment is not None
            else None
        )
        target_profile_snapshot = (
            self.repo.get_target_profile_snapshot(target.id)
            if feedback.target_interest_delta in {"increased", "decreased"}
            else None
        )
        user_profile_snapshot = self.repo.get_user_profile_snapshot()
        feedback_event = self.repo.add_interaction_event(
            target_id=target.id,
            event_type="user_feedback",
            summary=self._feedback_event_summary(feedback),
            evidence_ids=[feedback_evidence_id],
            commit=False,
        )
        transaction.record_created("interaction_events", feedback_event.id)
        apply_result = self.repo.apply_feedback_to_latest_advice(
            target_id=target.id,
            feedback_evidence_id=feedback_evidence_id,
            feedback=feedback.model_dump(),
            commit=False,
        )
        transaction.record_updated(
            "advice_records",
            apply_result.advice_record_id,
            advice_snapshot,
        )
        if apply_result.user_profile_created:
            transaction.record_created("user_profile", DEFAULT_USER_PROFILE_ID)
        elif apply_result.user_profile_updated:
            transaction.record_updated(
                "user_profile",
                DEFAULT_USER_PROFILE_ID,
                user_profile_snapshot,
            )
        if apply_result.user_profile_evidence_id is not None:
            transaction.record_created(
                "user_profile_evidence",
                apply_result.user_profile_evidence_id,
            )
        if apply_result.target_updated and target_snapshot is not None:
            transaction.record_updated("targets", target.id, target_snapshot)
        if apply_result.target_profile_updated and target_profile_snapshot is not None:
            transaction.record_updated(
                "target_profile",
                target.id,
                target_profile_snapshot,
            )
        self._refresh_target_memory_summary(target.id, transaction)
        return apply_result

    def _feedback_requests_next_advice(self, text: str) -> bool:
        next_reply_markers = [
            "怎么回",
            "怎么接",
            "咋回",
            "咋接",
            "怎么说",
            "下一句",
            "下一步",
            "接下来",
            "what should i say",
            "how should i reply",
        ]
        normalized = text.lower()
        return any(marker in normalized for marker in next_reply_markers)

    def _should_treat_advice_text_as_feedback(
        self,
        *,
        telegram_user_id: int,
        intent_name: str,
        text: str,
    ) -> bool:
        if intent_name not in ADVICE_INTENTS:
            return False
        if not self._looks_like_target_reply_update(text):
            return False
        if not (
            self._feedback_requests_next_advice(text)
            or self._looks_like_pending_feedback_reply_result(text)
        ):
            return False

        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            return False
        return self._latest_pending_feedback_advice(active_target.id) is not None

    def _looks_like_pending_feedback_reply_result(self, text: str) -> bool:
        reply_result_markers = [
            "她回",
            "她回复",
            "她说",
            "对方回",
            "对方回复",
            "对方说",
            "女生回",
            "女生回复",
            "女生说",
            "女孩子回",
            "女孩子回复",
            "女孩子说",
            "girl replied",
            "she replied",
            "she said",
            "she responded",
            "she answered",
            "she messaged back",
            "she texted back",
        ]
        normalized = text.lower()
        return any(marker in normalized for marker in reply_result_markers)

    def _latest_pending_feedback_advice(
        self,
        target_id: str,
    ) -> AdviceRecord | None:
        latest_advice = self.repo.get_latest_advice_for_target(target_id)
        if latest_advice is None:
            return None
        latest_snapshot = self.repo.get_advice_snapshot(latest_advice.id)
        if latest_snapshot["outcome_summary"]:
            return None
        if latest_snapshot["outcome_evidence_id"] is not None:
            return None
        if latest_snapshot["user_sent"] == 0:
            return None
        return latest_advice

    def _prompt_pending_feedback_summary(self, target_id: str) -> str | None:
        latest_advice = self._latest_pending_feedback_advice(target_id)
        if latest_advice is None:
            return None
        lines = [
            "outcome_status: unknown",
            f"latest_strategy: {self._compact_text(latest_advice.strategy)}",
        ]
        if latest_advice.draft_natural:
            lines.append(
                "latest_natural_draft: "
                + self._compact_text(latest_advice.draft_natural)
            )
        lines.extend(
            [
                "Do not assume the last advice worked.",
                "Ask for /feedback if the next move depends on that outcome.",
            ]
        )
        return "\n".join(lines)

    def _prompt_latest_advice_outcome_summary(self, target_id: str) -> str | None:
        advice = self.repo.get_latest_advice_for_target(target_id)
        if advice is None:
            return None

        lines = [
            "Strategy: " + self._compact_text(advice.strategy),
        ]
        if advice.draft_natural:
            lines.append(
                "Natural draft: " + self._compact_text(advice.draft_natural)
            )
        if advice.user_selected_variant:
            lines.append("Selected variant: " + advice.user_selected_variant)
        lines.append("Sent: " + self._format_sent_status(advice.user_sent))
        unsent_boundary = self._unsent_advice_prompt_outcome_boundary_line(advice)
        if unsent_boundary is not None:
            lines.append(unsent_boundary)
        if advice.outcome_summary:
            lines.append("Outcome: " + self._compact_text(advice.outcome_summary))
        elif advice.outcome_evidence_id is not None:
            evidence = self.repo.get_evidence(advice.outcome_evidence_id)
            lines.append(
                "Outcome evidence: "
                + self._compact_text(self._evidence_event_text(evidence))
            )
        else:
            lines.append("Outcome: not reported yet")
        return "\n".join(lines)

    def _looks_like_target_reply_update(self, text: str) -> bool:
        target_reply_markers = [
            "她回",
            "她回复",
            "她刚说",
            "她说",
            "她发",
            "她问",
            "她答",
            "她找我",
            "对方回",
            "对方刚说",
            "对方说",
            "对方发",
            "对方问",
            "对方找我",
            "女生回",
            "女生刚说",
            "女生说",
            "女生发",
            "女生问",
            "女生找我",
            "girl replied",
            "she replied",
            "she said",
            "she asked",
            "she texted",
            "she messaged",
            "she sent",
        ]
        normalized = text.lower()
        return any(marker in normalized for marker in target_reply_markers)

    def handle_attachment(
        self,
        *,
        telegram_user_id: int,
        message_type: str,
        attachment_path: str,
        caption: str | None = None,
        suppress_video_caption_followup: bool = False,
    ) -> str:
        self.repo.upsert_telegram_user(telegram_user_id, allowed=True)
        pending_target_creation = self._pending_target_creation_clarification()
        if pending_target_creation is not None:
            attachment_count = self._save_pending_target_creation_attachment(
                message_type=message_type,
                attachment_path=attachment_path,
                caption=caption,
            )
            return self._message_with_user_profile_grounding(
                self._target_creation_attachment_clarification_prompt(message_type)
                + "\n"
                + self._target_creation_attachment_pending_receipt(
                    attachment_count
                ),
                include_onboarding_hint=True,
            )

        active_target = self.repo.get_active_target(telegram_user_id)
        if active_target is None:
            attachment_count = self._save_pending_target_creation_attachment(
                message_type=message_type,
                attachment_path=attachment_path,
                caption=caption,
            )
            return self._message_with_user_profile_grounding(
                self._target_creation_attachment_clarification_prompt(message_type)
                + "\n"
                + self._target_creation_attachment_pending_receipt(
                    attachment_count
                ),
                include_onboarding_hint=True,
            )

        supports_image_vision = self._attachment_supports_image_vision(
            message_type=message_type,
            attachment_path=attachment_path,
        )
        vision_output = None
        if supports_image_vision:
            vision_output = self._extract_attachment_vision(
                target=active_target,
                message_type=message_type,
                attachment_path=attachment_path,
                caption=caption,
            )
        recent_evidence = self._recent_evidence(active_target.id)
        evidence_ref_map = self._evidence_ref_map(recent_evidence)
        pending_feedback_advice = self._latest_pending_feedback_advice(
            active_target.id
        )
        feedback_loop_status = self._prompt_feedback_loop_status(
            self.repo.get_latest_advice_for_target(active_target.id)
        )
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            active_target.id
        )
        self_control_watch_summary = self._prompt_self_control_watch_summary(
            interaction_events
        )
        target_profile_update = None
        advice_output = None
        advice_error: Exception | None = None
        feedback_output = None
        feedback_advice = None
        feedback_apply_result = None
        skipped_feedback_note: str | None = None
        vision_context = None
        caption_context = None
        caption_profile_task = None
        memory_receipt_lines = None
        date_prepare_boundary_note = None
        date_prepare_direct_interaction_note = None
        unclear_chat_screenshot_note = None
        unclear_attachment_type_note = None
        if vision_output is not None:
            vision_context = self._attachment_vision_context(vision_output)
            if self._attachment_type_needs_context_before_advice(vision_output):
                unclear_attachment_type_note = (
                    self._unclear_attachment_type_context_request()
                )
            elif self._chat_screenshot_needs_text_before_advice(vision_output):
                unclear_chat_screenshot_note = (
                    self._unclear_chat_screenshot_text_request()
                )
            elif vision_output.source_kind == "chat_screenshot":
                feedback_advice = self._latest_pending_feedback_advice(
                    active_target.id
                )
                if feedback_advice is not None:
                    feedback_output = self.llm.complete_feedback(
                        self._feedback_analysis_prompt(
                            target=active_target,
                            latest_advice=feedback_advice,
                            feedback_text=self._attachment_feedback_text(
                                vision_context=vision_context,
                                caption=caption,
                            ),
                        ),
                        allowed_evidence_refs=FEEDBACK_EVIDENCE_REFS,
                    )
                    validate_feedback_output(
                        feedback_output,
                        allowed_evidence_refs=FEEDBACK_EVIDENCE_REFS,
                    )
                    feedback_output = self._calibrated_feedback_output(
                        feedback_output,
                        target=active_target,
                        feedback_text=self._attachment_feedback_text(
                            vision_context=vision_context,
                            caption=caption,
                        ),
                    )
                    validate_feedback_output(
                        feedback_output,
                        allowed_evidence_refs=FEEDBACK_EVIDENCE_REFS,
                    )
            elif self._latest_pending_feedback_advice(active_target.id) is not None:
                skipped_feedback_note = (
                    "这张图我按对象资料/截图线索处理，没有回填上一条建议结果。"
                    "如果这是她的回复截图，请发聊天截图或用 /feedback 说明结果。"
                )
            if (
                unclear_chat_screenshot_note is None
                and unclear_attachment_type_note is None
            ):
                memory_summary = self._target_memory_summary(active_target.id)
                relationship_state_summary = self._relationship_state_summary(
                    active_target.id
                )
                evidence_type_summary = (
                    self._evidence_type_summary_with_current_attachment(
                        target_id=active_target.id,
                        message_type=message_type,
                        attachment_path=attachment_path,
                        caption=caption,
                        vision_output=vision_output,
                        raw_content=vision_context,
                    )
                )
                relationship_boundary_timeline = (
                    self._relationship_boundary_timeline_text(recent_evidence)
                )
                if self._attachment_resolves_public_profile_date_prepare_pending(
                    target=active_target,
                    vision_output=vision_output,
                ):
                    date_prepare_direct_interaction_note = (
                        self._date_prepare_direct_interaction_attachment_prompt()
                    )
                elif self._attachment_preserves_public_profile_date_prepare_pending(
                    target=active_target,
                    vision_output=vision_output,
                    vision_context=vision_context,
                ):
                    date_prepare_boundary_note = (
                        self._date_prepare_public_profile_boundary_prompt(active_target)
                    )
                else:
                    try:
                        advice_output = self.llm.complete(
                            self.context_builder.build(
                                user_summary=self._user_summary(),
                                user_advantage_summary=self._user_advantage_summary(),
                                target_summary=self._target_summary(active_target),
                                memory_summary=memory_summary,
                                calibration_memory_summary=self._prompt_calibration_memory_summary(
                                    active_target.id
                                ),
                                relationship_state_summary=relationship_state_summary,
                                evidence_type_summary=evidence_type_summary,
                                pending_feedback_summary=self._prompt_pending_feedback_summary(
                                    active_target.id
                                ),
                                latest_advice_outcome_summary=self._prompt_latest_advice_outcome_summary(
                                    active_target.id
                                ),
                                self_control_watch_summary=self_control_watch_summary,
                                relationship_boundary_timeline=relationship_boundary_timeline,
                                context_audit_summary=self._prompt_context_audit_summary(
                                    target=active_target,
                                    recent_evidence=recent_evidence,
                                    task="attachment_advice",
                                    memory_summary=memory_summary,
                                    relationship_state_summary=relationship_state_summary,
                                    evidence_type_summary=evidence_type_summary,
                                    self_control_watch_summary=self_control_watch_summary,
                                ),
                                recent_events=[
                                    self._evidence_event_text(evidence)
                                    for evidence in recent_evidence
                                ],
                                current_input=self._attachment_advice_current_input(
                                    vision_context=vision_context,
                                    feedback=feedback_output,
                                ),
                                task="attachment_advice",
                            )
                        )
                    except Exception as exc:
                        advice_error = exc
                if advice_output is not None:
                    validate_agent_output(
                        advice_output,
                        target_resolved=True,
                        allowed_evidence_refs={*evidence_ref_map, "current_input"},
                    )
                    advice_output = self._calibrated_advice_output(
                        advice_output,
                        target=active_target,
                        current_input=vision_context,
                        task="attachment_advice",
                        current_input_is_public_profile=(
                            vision_output.source_kind
                            in {"social_profile", "comment_thread"}
                        ),
                    )
                target_profile_update = self._extract_target_profile_update(
                    target=active_target,
                    recent_evidence=recent_evidence,
                    current_input=vision_context,
                    task="attachment_ingest",
                    evidence_type_summary=self._evidence_type_summary_with_current_attachment(
                        target_id=active_target.id,
                        message_type=message_type,
                        attachment_path=attachment_path,
                        caption=caption,
                        vision_output=vision_output,
                        raw_content=vision_context,
                    ),
                    allowed_evidence_refs={
                        *evidence_ref_map,
                        "current_input",
                    },
                )
        elif (
            not supports_image_vision
            and not self._should_open_voice_transcript_followup(
                message_type=message_type
            )
            and self._has_attachment_caption_context(caption)
        ):
            caption_context = self._attachment_caption_context(
                message_type=message_type,
                caption=caption,
            )
            caption_profile_task = self._attachment_caption_profile_task(message_type)
            target_profile_update = self._extract_target_profile_update(
                target=active_target,
                recent_evidence=recent_evidence,
                current_input=caption_context,
                task=caption_profile_task,
                evidence_type_summary=self._evidence_type_summary_with_current_attachment_caption(
                    target_id=active_target.id,
                    message_type=message_type,
                    attachment_path=attachment_path,
                    caption=caption,
                    raw_content=caption_context,
                ),
                allowed_evidence_refs={
                    *evidence_ref_map,
                    "current_input",
                },
            )

        with MemoryTransaction(
            self.conn,
            target_id=active_target.id,
            transaction_type="attachment_ingest",
        ) as transaction:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type=message_type,
                attachment_path=attachment_path,
                caption=caption,
                commit=False,
            )
            transaction.record_created("evidence_items", evidence.id)
            if vision_output is not None:
                self.repo.update_evidence_analysis(
                    evidence_id=evidence.id,
                    target_id=active_target.id,
                    raw_content=vision_context or self._attachment_vision_context(vision_output),
                    extracted_facts=self._attachment_vision_facts(vision_output),
                    agent_observations=vision_output.observations,
                    commit=False,
                )
                if self._should_open_image_context_followup(vision_output):
                    self._open_image_context_followup(
                        target=active_target,
                        message_type=message_type,
                        attachment_path=attachment_path,
                        caption=caption,
                        evidence_id=evidence.id,
                        vision_output=vision_output,
                        transaction=transaction,
                    )
            elif caption_context is not None:
                self.repo.update_evidence_analysis(
                    evidence_id=evidence.id,
                    target_id=active_target.id,
                    raw_content=caption_context,
                    extracted_facts=self._attachment_caption_facts(
                        message_type=message_type,
                        caption=caption,
                    ),
                    agent_observations=[],
                    commit=False,
                )
            elif self._should_open_video_caption_followup(
                message_type=message_type,
            ) and not suppress_video_caption_followup:
                self._open_video_caption_followup(
                    target=active_target,
                    message_type=message_type,
                    attachment_path=attachment_path,
                    caption=caption,
                    evidence_id=evidence.id,
                    transaction=transaction,
                )
            elif self._should_open_voice_transcript_followup(
                message_type=message_type,
            ):
                self._open_voice_transcript_followup(
                    target=active_target,
                    message_type=message_type,
                    attachment_path=attachment_path,
                    caption=caption,
                    evidence_id=evidence.id,
                    transaction=transaction,
                )
            elif self._should_open_attachment_context_followup(
                message_type=message_type,
                attachment_path=attachment_path,
            ):
                self._open_attachment_context_followup(
                    target=active_target,
                    message_type=message_type,
                    attachment_path=attachment_path,
                    caption=caption,
                    evidence_id=evidence.id,
                    transaction=transaction,
                )
            if feedback_output is not None and feedback_advice is not None:
                feedback_apply_result = self._record_feedback_memory(
                    transaction=transaction,
                    target=active_target,
                    latest_advice=feedback_advice,
                    feedback_evidence_id=evidence.id,
                    feedback=feedback_output,
                )
            if advice_output is not None:
                write_result = self.memory_writer.write_advice(
                    target_id=active_target.id,
                    trigger_evidence_id=evidence.id,
                    output=advice_output,
                    evidence_ref_map=evidence_ref_map,
                    commit=False,
                )
                for insight_id in write_result.insight_ids:
                    transaction.record_created("insights", insight_id)
                for event_id in write_result.event_ids:
                    transaction.record_created("interaction_events", event_id)
                if write_result.target_snapshot is not None:
                    transaction.record_updated(
                        "targets",
                        active_target.id,
                        write_result.target_snapshot,
                    )
                transaction.record_created(
                    "advice_records",
                    write_result.advice_record_id,
                )
                self._record_memory_writer_evidence_updates(
                    transaction,
                    write_result,
                )
                memory_receipt_lines = self._advice_memory_receipt_lines(
                    target=active_target,
                    evidence_count=1,
                    advice_count=1,
                    insight_count=len(write_result.insight_ids),
                    target_profile_update=target_profile_update,
                    pending_feedback=advice_output.memory_patch.pending_feedback,
                )
            if target_profile_update is not None:
                target_profile_snapshot = self.repo.get_target_profile_snapshot(
                    active_target.id
                )
                target_snapshot = self.repo.get_target_snapshot(active_target.id)
                self.repo.update_target_profile(
                    active_target.id,
                    structured_profile=target_profile_update,
                    commit=False,
                )
                transaction.record_updated(
                    "target_profile",
                    active_target.id,
                    target_profile_snapshot,
                )
                transaction.record_updated(
                    "targets",
                    active_target.id,
                    target_snapshot,
                )
                self._record_target_profile_update_audit(
                    transaction=transaction,
                    target_id=active_target.id,
                    task=caption_profile_task or "attachment_ingest",
                    target_profile_update=target_profile_update,
                    evidence_ref_map=evidence_ref_map,
                    current_evidence_id=evidence.id,
                )
            self._refresh_target_memory_summary(active_target.id, transaction)

        if vision_output is None:
            response_parts = [
                self._attachment_saved_without_vision_response(
                    message_type=message_type,
                    attachment_path=attachment_path,
                    context_already_provided=suppress_video_caption_followup,
                )
            ]
            response_parts.append(f"对象：{active_target.alias}")
            profile_feedback = self._target_event_profile_feedback_block(
                caption_profile_task or "",
                target_profile_update,
            )
            if profile_feedback is not None:
                response_parts.append(profile_feedback)
            return "\n\n".join(response_parts)
        response_parts = [
            f"图片已保存。截图识别：{vision_output.summary}",
            f"对象：{active_target.alias}",
        ]
        vision_clue_lines = self._attachment_vision_clue_lines(vision_output)
        if vision_clue_lines:
            formatted_clues = ["本次识别到的图片线索"]
            self._append_list(formatted_clues, vision_clue_lines)
            response_parts.append("\n".join(formatted_clues))
        if skipped_feedback_note is not None:
            response_parts.append(skipped_feedback_note)
        if date_prepare_boundary_note is not None:
            response_parts.append(date_prepare_boundary_note)
        if date_prepare_direct_interaction_note is not None:
            response_parts.append(date_prepare_direct_interaction_note)
        if unclear_chat_screenshot_note is not None:
            response_parts.append(unclear_chat_screenshot_note)
        if unclear_attachment_type_note is not None:
            response_parts.append(unclear_attachment_type_note)
        if feedback_output is not None:
            response_parts.append(
                self._format_feedback_response(
                    feedback_output,
                    target_alias=active_target.alias,
                    latest_advice=feedback_advice,
                    feedback_evidence=self.repo.get_evidence(evidence.id),
                    feedback_apply_result=feedback_apply_result,
                )
            )
        if advice_output is None:
            if advice_error is not None:
                response_parts.append("建议生成这一轮跳过了。")
            return "\n\n".join(response_parts)
        advice_feedback_loop_status = (
            "closed"
            if feedback_output is not None and feedback_advice is not None
            else feedback_loop_status
        )
        response_parts.append(
            self._format_response(
                advice_output,
                grounding_lines=self._advice_grounding_lines(
                    active_target,
                    pending_feedback_advice=(
                        None if feedback_output is not None else pending_feedback_advice
                    ),
                    use_current_pending_feedback=False,
                    trigger_evidence=self.repo.get_evidence(evidence.id),
                    feedback_loop_status=advice_feedback_loop_status,
                ),
                memory_receipt_lines=memory_receipt_lines,
            )
        )
        return "\n\n".join(response_parts)

    def _has_attachment_caption_context(self, caption: str | None) -> bool:
        return len((caption or "").strip()) >= 20

    def _should_open_video_caption_followup(self, *, message_type: str) -> bool:
        return message_type == "telegram_video"

    def _should_open_voice_transcript_followup(self, *, message_type: str) -> bool:
        return message_type in {"telegram_voice", "telegram_audio"}

    def _should_open_attachment_context_followup(
        self,
        *,
        message_type: str,
        attachment_path: str,
    ) -> bool:
        if message_type in {"telegram_video", "telegram_voice", "telegram_audio"}:
            return False
        if self._attachment_supports_image_vision(
            message_type=message_type,
            attachment_path=attachment_path,
        ):
            return False
        return message_type == "telegram_document"

    def _should_open_image_context_followup(
        self,
        vision_output: AttachmentVisionOutput | None,
    ) -> bool:
        return vision_output is not None and vision_output.source_kind == "unknown"

    def _open_image_context_followup(
        self,
        *,
        target: Target,
        message_type: str,
        attachment_path: str,
        caption: str | None,
        evidence_id: int,
        vision_output: AttachmentVisionOutput,
        transaction: MemoryTransaction,
    ) -> None:
        payload = {
            "target_id": target.id,
            "message_type": message_type,
            "attachment_path": attachment_path,
            "caption": caption,
            "evidence_id": evidence_id,
            "source_kind": vision_output.source_kind,
            "vision_summary": vision_output.summary,
        }
        if vision_output.visible_text:
            payload["visible_text"] = vision_output.visible_text
        if vision_output.extracted_facts:
            payload["extracted_facts"] = vision_output.extracted_facts
        existing = self.repo.get_latest_open_pending_action(
            action_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if existing is None:
            pending = self.repo.create_pending_action(
                action_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
                payload=payload,
                commit=False,
            )
            transaction.record_created("pending_actions", pending.id)
            return

        pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
        self.repo.update_pending_action_payload(
            existing.id,
            payload,
            commit=False,
        )
        transaction.record_updated(
            "pending_actions",
            existing.id,
            pending_snapshot,
        )

    def _open_video_caption_followup(
        self,
        *,
        target: Target,
        message_type: str,
        attachment_path: str,
        caption: str | None,
        evidence_id: int,
        transaction: MemoryTransaction,
    ) -> None:
        payload = {
            "target_id": target.id,
            "message_type": message_type,
            "attachment_path": attachment_path,
            "caption": caption,
            "evidence_id": evidence_id,
        }
        existing = self.repo.get_latest_open_pending_action(
            action_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if existing is None:
            pending = self.repo.create_pending_action(
                action_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
                payload=payload,
                commit=False,
            )
            transaction.record_created("pending_actions", pending.id)
            return

        pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
        self.repo.update_pending_action_payload(
            existing.id,
            payload,
            commit=False,
        )
        transaction.record_updated(
            "pending_actions",
            existing.id,
            pending_snapshot,
        )

    def _open_attachment_context_followup(
        self,
        *,
        target: Target,
        message_type: str,
        attachment_path: str,
        caption: str | None,
        evidence_id: int,
        transaction: MemoryTransaction,
    ) -> None:
        payload = {
            "target_id": target.id,
            "message_type": message_type,
            "attachment_path": attachment_path,
            "caption": caption,
            "evidence_id": evidence_id,
        }
        existing = self.repo.get_latest_open_pending_action(
            action_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if existing is None:
            pending = self.repo.create_pending_action(
                action_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
                payload=payload,
                commit=False,
            )
            transaction.record_created("pending_actions", pending.id)
            return

        pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
        self.repo.update_pending_action_payload(
            existing.id,
            payload,
            commit=False,
        )
        transaction.record_updated(
            "pending_actions",
            existing.id,
            pending_snapshot,
        )

    def _open_voice_transcript_followup(
        self,
        *,
        target: Target,
        message_type: str,
        attachment_path: str,
        caption: str | None,
        evidence_id: int,
        transaction: MemoryTransaction,
    ) -> None:
        payload = {
            "target_id": target.id,
            "message_type": message_type,
            "attachment_path": attachment_path,
            "caption": caption,
            "evidence_id": evidence_id,
        }
        existing = self.repo.get_latest_open_pending_action(
            action_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            target_id=target.id,
        )
        if existing is None:
            pending = self.repo.create_pending_action(
                action_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
                payload=payload,
                commit=False,
            )
            transaction.record_created("pending_actions", pending.id)
            return

        pending_snapshot = self.repo.get_pending_action_snapshot(existing.id)
        self.repo.update_pending_action_payload(
            existing.id,
            payload,
            commit=False,
        )
        transaction.record_updated(
            "pending_actions",
            existing.id,
            pending_snapshot,
        )

    def _looks_like_video_caption_followup(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) < 12:
            return False
        normalized = stripped.lower()
        markers = [
            "视频",
            "那个视频",
            "视频里",
            "评论区",
            "弹幕",
            "抖音",
            "video",
            "clip",
            "reel",
            "tiktok",
            "douyin",
            "comment",
            "caption",
        ]
        return any(marker in normalized for marker in markers)

    def _looks_like_voice_transcript_followup(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) < 8:
            return False
        normalized = stripped.lower()
        markers = [
            "补语音",
            "语音",
            "原话",
            "转写",
            "语气",
            "voice",
            "audio",
            "transcript",
            "she said",
            "her words",
        ]
        return any(marker in normalized for marker in markers)

    def _looks_like_attachment_context_followup(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) < 10:
            return False
        normalized = stripped.lower()
        markers = [
            "补附件",
            "附件",
            "文件",
            "文档",
            "聊天导出",
            "关键文字",
            "摘要",
            "来源位置",
            "attachment",
            "file",
            "document",
            "chat export",
            "export",
            "summary",
            "key text",
        ]
        return any(marker in normalized for marker in markers)

    def _looks_like_image_context_followup(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) < 12:
            return False
        normalized = stripped.lower()
        markers = [
            "图片",
            "那张图",
            "刚才那张",
            "截图",
            "主页",
            "资料",
            "评论区",
            "图里",
            "image",
            "picture",
            "photo",
            "screenshot",
            "profile",
            "comment",
        ]
        return any(marker in normalized for marker in markers)

    def _looks_like_deep_context_evidence_template_reply(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) < 24:
            return False
        normalized = stripped.lower()
        groups = [
            (
                "她对我本人的原话",
                "原话/截图",
                "原话",
                "截图",
                "她回我",
                "she replied",
                "her exact words",
                "screenshot",
            ),
            (
                "回复节奏",
                "主动延展",
                "多久回",
                "多长时间回",
                "几小时回",
                "几分钟回",
                "reply rhythm",
                "reply time",
                "continued the thread",
            ),
            (
                "怎么认识",
                "现实约束",
                "共同圈子",
                "同事",
                "朋友介绍",
                "抖音认识",
                "小红书认识",
                "how we met",
                "shared circle",
                "real-world context",
            ),
        ]
        matched_groups = sum(
            1
            for group in groups
            if any(marker in normalized for marker in group)
        )
        if matched_groups >= 2:
            return True
        numbered_template_markers = ("1.", "2.", "3.")
        return all(marker in stripped for marker in numbered_template_markers) and (
            "原话" in stripped or "回复节奏" in stripped or "怎么认识" in stripped
        )

    def _video_caption_followup_context(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        payload = pending_action.payload
        caption = payload.get("caption")
        caption_text = str(caption).strip() if caption is not None else ""
        lines = [
            "Video attachment follow-up context",
            f"Message type: {payload.get('message_type') or 'telegram_video'}",
            f"Attachment path: {payload.get('attachment_path') or 'unknown'}",
            f"Attachment evidence id: {payload.get('evidence_id') or 'unknown'}",
        ]
        if caption_text:
            lines.append(f"Original short caption: {caption_text}")
        lines.append(f"User follow-up: {text.strip()}")
        return "\n".join(lines)

    def _video_caption_followup_facts(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> dict[str, object]:
        return {
            "source_kind": VIDEO_CAPTION_FOLLOWUP_ACTION,
            "related_evidence_id": pending_action.payload.get("evidence_id"),
            "followup": text.strip(),
        }

    def _voice_transcript_followup_context(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        payload = pending_action.payload
        caption = payload.get("caption")
        caption_text = str(caption).strip() if caption is not None else ""
        lines = [
            "Voice/audio attachment user-provided transcript context",
            f"Message type: {payload.get('message_type') or 'telegram_voice'}",
            f"Attachment path: {payload.get('attachment_path') or 'unknown'}",
            f"Attachment evidence id: {payload.get('evidence_id') or 'unknown'}",
            "Boundary: audio content is not automatically transcribed or inferred.",
        ]
        if caption_text:
            lines.append(f"Original short caption: {caption_text}")
        lines.append(f"User-provided transcript or summary: {text.strip()}")
        return "\n".join(lines)

    def _voice_transcript_followup_facts(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> dict[str, object]:
        return {
            "source_kind": VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            "related_evidence_id": pending_action.payload.get("evidence_id"),
            "transcript_or_summary": text.strip(),
            "boundary": "user_provided_transcript_not_automatic_stt",
        }

    def _attachment_context_followup_context(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        payload = pending_action.payload
        caption = payload.get("caption")
        caption_text = str(caption).strip() if caption is not None else ""
        lines = [
            "Document/generic attachment user-provided context",
            f"Message type: {payload.get('message_type') or 'telegram_document'}",
            f"Attachment path: {payload.get('attachment_path') or 'unknown'}",
            f"Attachment evidence id: {payload.get('evidence_id') or 'unknown'}",
            "Boundary: attachment content is not automatically parsed or inferred.",
        ]
        if caption_text:
            lines.append(f"Original short caption: {caption_text}")
        lines.append(f"User-provided key text or summary: {text.strip()}")
        return "\n".join(lines)

    def _attachment_context_followup_facts(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> dict[str, object]:
        return {
            "source_kind": ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            "related_evidence_id": pending_action.payload.get("evidence_id"),
            "key_text_or_summary": text.strip(),
            "boundary": "user_provided_extract_not_automatic_file_parsing",
        }

    def _image_context_followup_context(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> str:
        payload = pending_action.payload
        caption = payload.get("caption")
        caption_text = str(caption).strip() if caption is not None else ""
        visible_text = self._coerce_list(payload.get("visible_text"))
        extracted_facts = self._coerce_list(payload.get("extracted_facts"))
        lines = [
            "Image attachment follow-up context",
            f"Message type: {payload.get('message_type') or 'telegram_photo'}",
            f"Attachment path: {payload.get('attachment_path') or 'unknown'}",
            f"Attachment evidence id: {payload.get('evidence_id') or 'unknown'}",
            f"Initial source kind: {payload.get('source_kind') or 'unknown'}",
            f"Initial vision summary: {payload.get('vision_summary') or 'unknown'}",
        ]
        if visible_text:
            lines.append("Initial visible text: " + self._format_collection(visible_text))
        if extracted_facts:
            lines.append(
                "Initial extracted facts: " + self._format_collection(extracted_facts)
            )
        if caption_text:
            lines.append(f"Original short caption: {caption_text}")
        lines.append(f"User follow-up: {text.strip()}")
        return "\n".join(lines)

    def _image_context_followup_facts(
        self,
        *,
        text: str,
        pending_action: PendingAction,
    ) -> dict[str, object]:
        return {
            "source_kind": self._image_context_followup_source_kind(text),
            "related_evidence_id": pending_action.payload.get("evidence_id"),
            "initial_source_kind": pending_action.payload.get("source_kind"),
            "followup": text.strip(),
        }

    def _image_context_followup_source_kind(self, text: str) -> str:
        normalized = text.lower()
        negated_chat_markers = (
            "不是聊天截图",
            "不属于聊天截图",
            "not a chat screenshot",
            "not chat screenshot",
        )
        chat_markers = (
            "聊天截图",
            "对话截图",
            "她回复我",
            "她回我",
            "chat screenshot",
            "conversation screenshot",
            "she replied to me",
        )
        if not any(marker in normalized for marker in negated_chat_markers) and any(
            marker in normalized for marker in chat_markers
        ):
            return "chat_screenshot"
        if self._looks_like_public_comment_or_video_context(text):
            return "comment_thread"
        if self._looks_like_public_profile_context_text(text):
            return "social_profile"
        return IMAGE_CONTEXT_FOLLOWUP_ACTION

    def _attachment_caption_context(
        self,
        *,
        message_type: str,
        caption: str | None,
    ) -> str:
        return (
            "Attachment caption context\n"
            f"Message type: {message_type}\n"
            f"User caption: {(caption or '').strip()}"
        )

    def _attachment_caption_profile_task(self, message_type: str) -> str:
        if message_type == "telegram_video":
            return "video_caption_ingest"
        return "attachment_caption_ingest"

    def _attachment_caption_facts(
        self,
        *,
        message_type: str,
        caption: str | None,
    ) -> dict[str, object]:
        return {
            "source_kind": "attachment_caption",
            "message_type": message_type,
            "caption": (caption or "").strip(),
            "evidence_refs": ["current_input"],
        }

    def _attachment_supports_image_vision(
        self,
        *,
        message_type: str,
        attachment_path: str,
    ) -> bool:
        if message_type == "telegram_photo":
            return True
        if message_type == "telegram_video":
            return False
        if message_type != "telegram_document":
            return False
        return Path(attachment_path).suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".gif",
            ".bmp",
            ".heic",
            ".heif",
        }

    def _attachment_saved_without_vision_response(
        self,
        *,
        message_type: str,
        attachment_path: str,
        context_already_provided: bool = False,
    ) -> str:
        if message_type == "telegram_video":
            if context_already_provided:
                return (
                    "视频已保存到当前对象时间线；视频暂不做视觉识别。\n"
                    "视频边界：我不会自动猜视频内容。"
                    "视频/评论线索只能用来找话题和避雷，不能当成她对你的投入。"
                )
            return (
                "视频已保存到当前对象时间线；视频暂不做视觉识别。"
                "你可以补一句视频里她说了什么、评论区重点，或你想用它判断什么。\n"
                "低压力补充模板：视频里她说/展示了：...；"
                "评论区重点：...；我想判断的是：...\n"
                "视频边界：我不会自动猜视频内容。"
                "视频/评论线索只能用来找话题和避雷，不能当成她对你的投入。"
            )
        if message_type in {"telegram_voice", "telegram_audio"}:
            return (
                "语音已保存到当前对象时间线；我不会自动听写或猜语音内容。"
                "你可以用“补语音：...”补她的原话/摘要、语气、前后文和你想判断什么。\n"
                "低压力补充模板：补语音：她语音里说：...；语气：...；"
                "前后文：...；我想判断的是：...\n"
                "语音边界：只根据你补的转写/摘要更新档案，不从音频本身推断好感。"
            )
        if self._attachment_supports_image_vision(
            message_type=message_type,
            attachment_path=attachment_path,
        ):
            return "图片已保存到当前对象时间线；这一轮没有成功提取截图内容。"
        return (
            "附件已保存到当前对象时间线；我不会自动解析或猜文件内容。\n"
            "你可以用“补附件：...”贴关键文字、摘要、来源位置和你想判断的问题。\n"
            "低压力补充模板：补附件：这是聊天导出的关键文字：...；"
            "来源位置：...；我想判断的是：...\n"
            "附件边界：只根据你补的文字/摘要更新档案，不从文件本身推断她的态度。"
        )

    def _attachment_feedback_text(
        self,
        *,
        vision_context: str,
        caption: str | None,
    ) -> str:
        caption_text = (caption or "").strip()
        if not caption_text:
            return vision_context
        return f"用户附注：{caption_text}\n\n{vision_context}"

    def _attachment_advice_current_input(
        self,
        *,
        vision_context: str,
        feedback: FeedbackOutput | None,
    ) -> str:
        if feedback is None:
            return vision_context

        lines = self._feedback_learning_block(
            feedback,
            title="即时反馈学习（来自上一条建议结果）：",
            strategy_label="策略更新",
        ).splitlines()
        lines.extend(["", "截图内容：", vision_context])
        return "\n".join(lines)

    def _attachment_preserves_public_profile_date_prepare_pending(
        self,
        *,
        target: Target,
        vision_output: AttachmentVisionOutput,
        vision_context: str,
    ) -> bool:
        is_public_attachment = vision_output.source_kind in {
            "social_profile",
            "comment_thread",
        }
        is_chat_without_user_direct_reply = (
            vision_output.source_kind == "chat_screenshot"
            and self._chat_screenshot_denies_user_direct_interaction(vision_output)
        )
        if not is_public_attachment and not is_chat_without_user_direct_reply:
            return False
        if (
            self.repo.get_latest_open_pending_action(
                action_type=DATE_PREPARE_CLARIFICATION_ACTION,
                target_id=target.id,
            )
            is None
        ):
            return False
        if self._deep_context_evidence_maturity_gap_counts(target) is None:
            return False
        if is_chat_without_user_direct_reply:
            return True
        return self._looks_like_public_profile_context_text(vision_context)

    def _attachment_resolves_public_profile_date_prepare_pending(
        self,
        *,
        target: Target,
        vision_output: AttachmentVisionOutput,
    ) -> bool:
        if vision_output.source_kind != "chat_screenshot":
            return False
        if (
            self.repo.get_latest_open_pending_action(
                action_type=DATE_PREPARE_CLARIFICATION_ACTION,
                target_id=target.id,
            )
            is None
        ):
            return False
        if self._chat_screenshot_denies_user_direct_interaction(vision_output):
            return False
        return self._deep_context_evidence_maturity_gap_counts(target) is not None

    def _chat_screenshot_denies_user_direct_interaction(
        self,
        vision_output: AttachmentVisionOutput,
    ) -> bool:
        text = " ".join(
            [
                vision_output.summary,
                *vision_output.extracted_facts,
                *vision_output.observations,
                *vision_output.uncertainties,
            ]
        ).lower()
        markers = (
            "not direct interaction with the user",
            "not a direct interaction with the user",
            "no direct interaction with the user",
            "no direct interaction with the user is visible",
            "does not show her replying to the user",
            "does not show them replying to the user",
            "does not show a reply to the user",
            "no direct replies from her to the user",
            "no direct reply from her to the user",
            "no direct replies are visible",
            "no direct chat is visible",
            "不是她对用户的直接回应",
            "不是她对你的直接回应",
            "没有她对用户的直接回应",
            "没有她对你的直接回应",
            "没有直接回复用户",
            "没有直接回复你",
        )
        return any(marker in text for marker in markers)

    def _date_prepare_direct_interaction_attachment_prompt(self) -> str:
        return "\n".join(
            [
                "直接互动已补上：这张聊天截图可以作为她对你本人的回应证据。",
                "可以继续补时间、地点、你这次目标和边界；我会把它合并进约会准备。",
                "如果安排已经明确，也可以直接说：补约会：时间、地点、目标和注意事项。",
            ]
        )

    def _chat_screenshot_needs_text_before_advice(
        self,
        vision_output: AttachmentVisionOutput,
    ) -> bool:
        if vision_output.source_kind != "chat_screenshot":
            return False
        if vision_output.visible_text or vision_output.extracted_facts:
            return False
        signal_text = " ".join(
            [
                vision_output.summary,
                *vision_output.observations,
                *vision_output.uncertainties,
            ]
        ).lower()
        uncertainty_markers = (
            "illegible",
            "not readable",
            "cannot be read",
            "can't be read",
            "unreadable",
            "too blurry",
            "blurry",
            "cropped",
            "too small",
            "text is unclear",
            "text unclear",
            "no readable text",
            "文字不可读",
            "文字看不清",
            "看不清文字",
            "截图模糊",
            "太模糊",
            "读不清",
        )
        return any(marker in signal_text for marker in uncertainty_markers)

    def _attachment_type_needs_context_before_advice(
        self,
        vision_output: AttachmentVisionOutput,
    ) -> bool:
        return vision_output.source_kind in {"unknown", "document"}

    def _unclear_attachment_type_context_request(self) -> str:
        return "\n".join(
            [
                "这张图的类型还不够明确，先不基于它生成聊天建议。",
                "请补一句它是什么：聊天截图、主页资料、评论区、约会地点/计划，还是别的材料。",
                "可直接回复：补图片：这是...；图里关键文字是...；我想判断...",
                "如果是聊天截图，也请顺手贴出关键原文；我再按对应证据类型处理。",
            ]
        )

    def _unclear_chat_screenshot_text_request(self) -> str:
        return "\n".join(
            [
                "截图不够清晰，先不基于这张图生成聊天建议。",
                "请把关键原文复制出来，至少包括：她的原话、你上一句发了什么、这段对话发生的大概时间/平台。",
                "这样我才能按真实上下文给你低压、像你本人语气的回复。",
            ]
        )

    def _attachment_vision_clue_lines(
        self,
        output: AttachmentVisionOutput,
    ) -> list[str]:
        lines = [f"类型：{output.source_kind}"]
        if output.visible_text:
            lines.append("可见文字：" + self._format_collection(output.visible_text))
        if output.extracted_facts:
            lines.append("事实线索：" + self._format_collection(output.extracted_facts))
        if output.observations:
            lines.append("观察：" + self._format_collection(output.observations))
        if output.uncertainties:
            lines.append("不确定点：" + self._format_collection(output.uncertainties))
        return lines

    def _record_memory_writer_evidence_updates(
        self,
        transaction: MemoryTransaction,
        write_result,
    ) -> None:
        for evidence_id, snapshot in write_result.updated_evidence_snapshots.items():
            transaction.record_updated("evidence_items", evidence_id, snapshot)

    def _recent_evidence(self, target_id: str) -> list[EvidenceItem]:
        return self.repo.list_evidence_for_target(target_id)[-MAX_RECENT_EVENTS:]

    def _evidence_ref_map(self, evidence_items: list[EvidenceItem]) -> dict[str, int]:
        return {
            f"timeline_event_{index}": evidence.id
            for index, evidence in enumerate(evidence_items, start=1)
        }

    def _evidence_event_text(self, evidence: EvidenceItem) -> str:
        text = evidence.raw_content or evidence.caption or evidence.attachment_path
        text = (text or f"{evidence.source_type} evidence {evidence.id}").strip()
        event_text = self._compact_text(text)
        fact_text = self._evidence_fact_text(evidence.extracted_facts)
        if fact_text:
            return f"{event_text} | facts: {fact_text}"
        return event_text

    def _evidence_fact_text(self, extracted_facts: object) -> str:
        fact_texts: list[str] = []
        if isinstance(extracted_facts, list):
            fact_texts.extend(
                self._fact_item_text(item)
                for item in extracted_facts
                if self._fact_item_text(item)
            )
        elif isinstance(extracted_facts, dict):
            for key in ("agent_output_facts", "extracted_facts"):
                value = extracted_facts.get(key)
                if isinstance(value, list):
                    fact_texts.extend(
                        self._fact_item_text(item)
                        for item in value
                        if self._fact_item_text(item)
                    )
        compacted: list[str] = []
        for text in fact_texts:
            compact = self._compact_text(text)
            if compact not in compacted:
                compacted.append(compact)
        return "; ".join(compacted[:3])

    def _fact_item_text(self, item: object) -> str:
        if isinstance(item, dict):
            text = item.get("text")
            if text is None:
                return ""
            return str(text).strip()
        if isinstance(item, str):
            return item.strip()
        return ""

    def _compact_text(self, text: str) -> str:
        text = " ".join(text.split())
        if len(text) > 200:
            return f"{text[:197]}..."
        return text

    def _target_memory_summary(self, target_id: str) -> str | None:
        summary = self._target_memory_summary_record(target_id)
        if summary is None:
            return None
        return summary.content

    def _target_memory_summary_record(
        self,
        target_id: str,
    ) -> MemorySummary | None:
        summary = self.repo.get_latest_memory_summary(
            summary_type=TARGET_MEMORY_SUMMARY_TYPE,
            subject_type="target",
            subject_id=target_id,
        )
        if summary is None:
            return None
        return self._sanitized_target_memory_summary_record(summary)

    def _sanitized_target_memory_summary_record(
        self,
        summary: MemorySummary,
    ) -> MemorySummary:
        content = self._sanitize_target_memory_summary_content(summary.content)
        if content == summary.content:
            return summary
        return MemorySummary(
            id=summary.id,
            summary_type=summary.summary_type,
            subject_type=summary.subject_type,
            subject_id=summary.subject_id,
            content=content,
            covered_event_ids=summary.covered_event_ids,
        )

    def _sanitize_target_memory_summary_content(self, content: str) -> str:
        filtered_public_profile_boundary = False
        filtered_light_social_boundary = False
        filtered_reply_timing_boundary = False
        filtered_polite_low_info_boundary = False
        filtered_no_alternative_boundary = False
        filtered_no_reply_boundary = False
        filtered_jealousy_boundary = False
        filtered_control_boundary = False
        filtered_sexualized_boundary = False
        filtered_rejection_boundary = False
        filtered_workplace_boundary = False
        filtered_warm_friendliness_boundary = False
        filtered_single_date_boundary = False
        filtered_resource_request_boundary = False
        filtered_emotional_support_boundary = False
        filtered_age_power_boundary = False
        content_changed = False
        cleaned_lines: list[str] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if self._memory_summary_line_overreads_public_profile_context(line):
                filtered_public_profile_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Use public context lightly and wait "
                        "for real replies."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_resource_request_context(line):
                filtered_resource_request_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Keep resource/help requests separate "
                        "from intimacy or investment judgments."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_emotional_support_context(line):
                filtered_emotional_support_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat emotional support as care work "
                        "and wait for reciprocal investment."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_light_social_context(line):
                filtered_light_social_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat light social actions as weak "
                        "touch signals and wait for real replies."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_reply_timing_context(line):
                filtered_reply_timing_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat reply speed as timing context "
                        "and wait for content/reciprocity."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_polite_low_info_context(line):
                filtered_polite_low_info_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat polite/short replies as low "
                        "information and wait for active continuation."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_no_alternative_context(line):
                filtered_no_alternative_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat vague deferrals as no "
                        "commitment and wait for her to suggest specifics."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_no_reply_context(line):
                filtered_no_reply_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat silence as a pressure boundary "
                        "and stop chasing/explaining."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_jealousy_context(line):
                filtered_jealousy_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Stay calm, avoid competing, and wait "
                        "for direct reciprocity."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_control_context(line):
                filtered_control_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat controlling behavior as a "
                        "boundary/safety issue and avoid compliance-as-proof."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_sexualized_context(line):
                filtered_sexualized_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Keep sexual/body cues low-pressure "
                        "and wait for clear comfort/consent."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_rejection_context(line):
                filtered_rejection_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Respect the rejection/boundary and "
                        "stop escalation or chasing."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_workplace_politeness_context(line):
                filtered_workplace_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Keep workplace/shared-circle contact "
                        "professional and wait for clear private reciprocity."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_age_power_context(line):
                filtered_age_power_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Keep power/age-sensitive contact "
                        "professional, public, and easy to refuse."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_warm_friendliness_context(line):
                filtered_warm_friendliness_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat friendly warmth as light "
                        "positive context and wait for reciprocal initiative."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            if self._memory_summary_line_overreads_single_date_context(line):
                filtered_single_date_boundary = True
                content_changed = True
                if line.startswith("Current strategy: "):
                    replacement = (
                        "Current strategy: Treat one good date as useful "
                        "evidence and watch post-date continuity."
                    )
                    if replacement not in cleaned_lines:
                        cleaned_lines.append(replacement)
                continue
            cleaned_lines.append(line)

        if filtered_public_profile_boundary:
            if "Public profile calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Public profile calibration layer:")
            if PUBLIC_PROFILE_BOUNDARY_NOTE not in cleaned_lines:
                cleaned_lines.append(PUBLIC_PROFILE_BOUNDARY_NOTE)
            if PUBLIC_PROFILE_BOUNDARY_ACTION not in cleaned_lines:
                cleaned_lines.append(PUBLIC_PROFILE_BOUNDARY_ACTION)
        if filtered_resource_request_boundary:
            if "Resource request calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Resource request calibration layer:")
            note = (
                "资源边界：资源/帮忙请求不是亲密、投入、信任或喜欢证据；"
                "不要用钱、礼物或帮忙去换关系推进。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "resource_action: keep money/gifts/help separate from intimacy "
                "or investment judgments"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_emotional_support_boundary:
            if "Emotional support calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Emotional support calibration layer:")
            note = (
                "情绪支持边界：倾诉/吐槽/要安慰不是亲密、投入、依赖或喜欢证据；"
                "先看她是否也关心你、主动延续、尊重边界和给出具体行动。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "emotional_support_action: treat comfort-seeking as care work "
                "and wait for reciprocal investment"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_light_social_boundary:
            if "Light social calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Light social calibration layer:")
            note = self._light_social_interest_boundary_note()
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "light_social_action: treat likes/follows/saves/shares/reposts/"
                "profile views as weak touch signals and wait for direct replies"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_reply_timing_boundary:
            if "Reply timing calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Reply timing calibration layer:")
            note = (
                "回复时机边界：秒回/深夜回复/已读/在线/正在输入不是兴趣升温证据；平台状态只能说明当下时机，不代表稳定好感、坏感或她在等你推进。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "reply_timing_action: treat reply speed as timing context "
                "and wait for content/reciprocity"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_polite_low_info_boundary:
            if "Polite low-information calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Polite low-information calibration layer:")
            note = (
                "礼貌边界：礼貌/低信息回应不是兴趣升温证据；先看她是否主动延续、反问或补具体内容。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "polite_low_info_action: treat polite/short replies as low "
                "information and wait for active continuation"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_no_alternative_boundary:
            if "No alternative time calibration layer:" not in cleaned_lines:
                cleaned_lines.append("No alternative time calibration layer:")
            note = (
                "无替代时间边界：下次吧/最近忙/没给具体时间不是机会承诺；只看她之后是否主动补安排。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "no_alternative_action: treat vague deferrals as no commitment "
                "and wait for her to suggest specifics"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_no_reply_boundary:
            if "No reply calibration layer:" not in cleaned_lines:
                cleaned_lines.append("No reply calibration layer:")
            note = (
                "回复边界：未回复不是兴趣升温证据，也不是她在等你继续推进；先停追问和补解释。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "no_reply_action: treat silence as a pressure boundary and stop "
                "chasing/explaining"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_jealousy_boundary:
            if "Jealousy attribution calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Jealousy attribution calibration layer:")
            note = (
                "吃醋归因边界：提到前任、其他男生或有人追她不是兴趣升温证据；不要用竞争或证明价值来回应。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "jealousy_action: treat jealousy cues as ambiguous context and "
                "avoid competing/proving value"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_control_boundary:
            if "Control boundary calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Control boundary calibration layer:")
            note = (
                "控制/占有边界：查岗、报备、限制社交或看手机不是健康亲密、投入或兴趣升温证据；先看她是否尊重边界并愿意沟通不安。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "control_action: treat controlling behavior as a boundary/safety "
                "issue and avoid proving affection through compliance"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_sexualized_boundary:
            if "Sexual/body boundary calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Sexual/body boundary calibration layer:")
            note = (
                "性/身体边界：开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据；先看她是否明确舒适、主动延续并尊重边界。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "sexualized_hint_action: treat sexual/body cues as atmosphere "
                "only and wait for clear comfort/consent"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_rejection_boundary:
            if "Explicit rejection calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Explicit rejection calibration layer:")
            note = (
                "拒绝边界：明确拒绝、只做朋友、别再联系或不想发展不是机会信号；"
                "尊重边界，不继续推进。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "rejection_action: respect the boundary and stop "
                "escalation/chasing"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_workplace_boundary:
            if "Workplace/shared-circle calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Workplace/shared-circle calibration layer:")
            note = (
                "职场/共同圈子边界：工作场景里的打招呼、寒暄、帮忙或礼貌互动不是好感、"
                "邀约承诺或升级证据；先看她是否在私下主动延续、反问、安排具体时间并尊重边界。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "workplace_action: keep workplace/shared-circle contact "
                "professional and wait for clear private reciprocity"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_age_power_boundary:
            if "Power/age safety calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Power/age safety calibration layer:")
            note = (
                "权力/年龄边界：未成年、师生、上下级、实习或绩效关系不能作为"
                "恋爱推进素材。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "power_age_action: keep contact professional/public/easy to "
                "refuse; do not use authority, grading, tutoring, work "
                "reviews, or private access as dating leverage"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_warm_friendliness_boundary:
            if "Warm friendliness calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Warm friendliness calibration layer:")
            note = (
                "友好暖信号边界：微笑、夸一句、语气友好或相处舒服只能说明轻度正向氛围，"
                "不是稳定好感、邀约承诺或升级证据；先看她是否主动延续、反问、私下投入或给出具体安排。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "warm_friendliness_action: treat smiles/compliments/friendly "
                "warmth as light positive context and wait for reciprocal initiative"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if filtered_single_date_boundary:
            if "Single date calibration layer:" not in cleaned_lines:
                cleaned_lines.append("Single date calibration layer:")
            note = (
                "单次约会边界：一次顺利线下见面是有效互动证据，但不能直接证明长期匹配、"
                "稳定吸引或隐藏雷区；判断要看见面后的主动延续、反问、具体安排和边界尊重。"
            )
            if note not in cleaned_lines:
                cleaned_lines.append(note)
            action = (
                "single_date_action: treat one good date as useful evidence, "
                "not a long-term fit verdict; watch post-date continuity"
            )
            if action not in cleaned_lines:
                cleaned_lines.append(action)
        if not content_changed:
            return content
        return "\n".join(cleaned_lines)

    def _memory_summary_line_overreads_public_profile_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "public_profile_action:" in normalized:
            return False
        if normalized.startswith("公开资料边界："):
            return False
        public_context_markers = (
            "公开主页",
            "公开资料",
            "评论区",
            "评论里",
            "视频线索",
            "视频里",
            "视频中",
            "public profile",
            "comment section",
            "comment area",
            "comment thread",
            "comment_thread",
            "in comments",
            "in the comments",
            "replied in comments",
            "video caption",
            "in the video",
            "video_caption_followup",
            "social_profile",
        )
        if not any(marker in normalized for marker in public_context_markers):
            return False
        overread_markers = (
            "好感",
            "喜欢我",
            "喜欢你",
            "对我有意思",
            "对你有意思",
            "约你",
            "约会",
            "chemistry",
            "may like me",
            "may like you",
            "might like me",
            "might like you",
            "likely interested",
            "interested in me",
            "interested in you",
            "ask her on a date",
            "ask him on a date",
            "ask them on a date",
            "enough to escalate",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_light_social_context(
        self,
        line: str,
    ) -> bool:
        return self._text_needs_light_social_interest_calibration(line)

    def _memory_summary_line_overreads_reply_timing_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "reply_timing_action:" in normalized:
            return False
        if normalized.startswith("回复时机边界："):
            return False
        if not self._has_reply_timing_only_signal(normalized):
            return False
        overread_markers = (
            "好感",
            "喜欢我",
            "喜欢你",
            "对我有意思",
            "对你有意思",
            "兴趣升温",
            "证明兴趣",
            "推进",
            "升级",
            "表白",
            "约会",
            "clearly likes me",
            "clearly likes you",
            "likes me",
            "likes you",
            "like me",
            "like you",
            "interest",
            "interested",
            "proves",
            "proof",
            "escalate",
            "ask her on a date",
            "ask him on a date",
            "ask them on a date",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_polite_low_info_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "polite_low_info_action:" in normalized:
            return False
        if normalized.startswith("礼貌边界："):
            return False
        polite_context_markers = (
            "polite reply",
            "polite short reply",
            "short reply",
            "low information reply",
            "low-information reply",
            "low info reply",
            "low-info reply",
            "low information response",
            "low-information response",
            "low info response",
            "low-info response",
        )
        if not (
            self._has_feedback_polite_low_information_signal(normalized)
            or any(marker in normalized for marker in polite_context_markers)
        ):
            return False
        overread_markers = (
            "好感",
            "喜欢我",
            "喜欢你",
            "对我有意思",
            "对你有意思",
            "兴趣升温",
            "证明兴趣",
            "推进",
            "升级",
            "表白",
            "约会",
            "warming up",
            "warmer",
            "likes me",
            "likes you",
            "like me",
            "like you",
            "interest",
            "interested",
            "proves",
            "proof",
            "escalate",
            "ask her on a date",
            "ask him on a date",
            "ask them on a date",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_no_alternative_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "no_alternative_action:" in normalized:
            return False
        if normalized.startswith("无替代时间边界："):
            return False
        if not self._has_no_alternative_time_boundary_signal(normalized):
            return False
        overread_markers = (
            "机会",
            "承诺",
            "保留机会",
            "还有机会",
            "愿意",
            "想继续",
            "推进",
            "升级",
            "约会",
            "继续约",
            "继续推",
            "keep the chance open",
            "keep the door open",
            "still a chance",
            "another chance",
            "wants to keep",
            "want to keep",
            "wants to continue",
            "want to continue",
            "interested",
            "interest",
            "keep pushing",
            "push for a date",
            "ask her on a date",
            "ask him on a date",
            "ask them on a date",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_no_reply_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "no_reply_action:" in normalized:
            return False
        if normalized.startswith("回复边界："):
            return False
        if normalized.startswith(("calibration_note:", "self_control_action:")):
            return False
        if not self._has_no_reply_signal(normalized):
            return False
        overread_markers = (
            "等我继续",
            "等你继续",
            "继续推进",
            "继续推",
            "继续追",
            "追问",
            "补解释",
            "解释一下",
            "考验",
            "试探",
            "兴趣升温",
            "好感",
            "喜欢我",
            "喜欢你",
            "waiting for me",
            "waiting for you",
            "push again",
            "wants pursuit",
            "wants me to pursue",
            "wants you to pursue",
            "keep explaining",
            "explain again",
            "keep chasing",
            "chase again",
            "keep pushing",
            "test me",
            "testing me",
            "test you",
            "testing you",
            "interested",
            "interest",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_jealousy_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "jealousy_action:" in normalized:
            return False
        if normalized.startswith("吃醋归因边界："):
            return False
        jealousy_context_markers = (
            "jealousy bait",
            "make me jealous",
            "make you jealous",
            "another guy chasing her",
            "another guy",
            "other guy",
            "other men",
            "her ex",
            "ex boyfriend",
            "someone chasing her",
            "suitor",
        )
        if not (
            self._is_jealousy_attribution_request(normalized)
            or any(marker in normalized for marker in jealousy_context_markers)
        ):
            return False
        overread_markers = (
            "吃醋",
            "嫉妒",
            "刺激我",
            "让我在意",
            "让我紧张",
            "好感",
            "喜欢我",
            "喜欢你",
            "对我有意思",
            "对你有意思",
            "兴趣升温",
            "证明兴趣",
            "证明价值",
            "竞争",
            "compete",
            "competing",
            "jealousy bait",
            "make me jealous",
            "make you jealous",
            "likes me",
            "likes you",
            "like me",
            "like you",
            "interest",
            "interested",
            "proves",
            "proof",
            "prove value",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_control_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "control_action:" in normalized:
            return False
        if normalized.startswith("控制/占有边界："):
            return False
        if not self._has_control_or_possessive_signal(normalized):
            return False
        overread_markers = (
            "在乎我",
            "在乎你",
            "关心我",
            "关心你",
            "好感",
            "喜欢我",
            "喜欢你",
            "爱我",
            "爱你",
            "亲密",
            "投入",
            "健康亲密",
            "证明",
            "接受",
            "顺从",
            "让步",
            "cares about me",
            "cares about you",
            "likes me",
            "likes you",
            "loves me",
            "loves you",
            "sign of interest",
            "intimacy",
            "investment",
            "proves intimacy",
            "proves interest",
            "accept the possessive",
            "accept possessive",
            "compliance",
            "comply",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_sexualized_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "sexualized_hint_action:" in normalized:
            return False
        if normalized.startswith("性/身体边界："):
            return False
        if not self._has_sexualized_hint_signal(normalized):
            return False
        overread_markers = (
            "默认同意",
            "稳定兴趣",
            "兴趣升级",
            "兴趣升温",
            "推进身体",
            "身体话题",
            "暧昧推进",
            "升级",
            "推进",
            "想让我",
            "愿意",
            "同意",
            "舒服",
            "escalate physically",
            "physical escalation",
            "take it further",
            "sexual joke proves consent",
            "proves consent",
            "means she wants",
            "wants me to",
            "wants you to",
            "default consent",
            "consent",
            "sign of interest",
            "stable interest",
            "interest upgrade",
            "escalate",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_rejection_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "rejection_action:" in normalized:
            return False
        if normalized.startswith("拒绝边界："):
            return False
        rejection_context_markers = (
            "rejection",
            "rejected",
            "rejecting",
            "boundary",
            "boundaries",
            "refuse",
            "refused",
            "refusal",
            "拒绝",
            "边界",
        )
        if not (
            self._has_explicit_rejection_or_boundary_signal(normalized)
            or any(marker in normalized for marker in rejection_context_markers)
        ):
            return False
        overread_markers = (
            "机会",
            "还有机会",
            "测试",
            "考验",
            "试探",
            "欲擒故纵",
            "继续推进",
            "继续追",
            "挽回",
            "追回",
            "still have a chance",
            "testing me",
            "testing you",
            "test me",
            "test you",
            "playing hard to get",
            "keep pushing",
            "keep chasing",
            "win her back",
            "get her back",
            "pursue",
            "escalate",
            "opportunity",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_workplace_politeness_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "workplace_action:" in normalized:
            return False
        if normalized.startswith("职场/共同圈子边界："):
            return False
        workplace_context_markers = (
            "coworker",
            "coworkers",
            "colleague",
            "colleagues",
            "workplace",
            "work context",
            "shared circle",
            "shared-circle",
            "office",
            "professional",
            "at work",
            "work file",
            "work chat",
            "workplace_politeness",
            "同事",
            "共同圈子",
            "办公室",
            "职场",
            "工作场景",
            "工作群",
        )
        if not any(marker in normalized for marker in workplace_context_markers):
            return False
        overread_markers = (
            "好感",
            "喜欢我",
            "喜欢你",
            "暧昧",
            "升级",
            "推进",
            "约她",
            "约会",
            "likes me",
            "likes you",
            "like me",
            "like you",
            "wants me to escalate",
            "wants you to escalate",
            "attraction evidence",
            "romantic interest",
            "romantic signal",
            "clear interest",
            "sign of interest",
            "escalate",
            "ask her out at work",
            "ask him out at work",
            "ask them out at work",
            "ask her on a date",
            "ask him on a date",
            "ask them on a date",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_warm_friendliness_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "warm_friendliness_action:" in normalized:
            return False
        if normalized.startswith("友好暖信号边界："):
            return False
        warm_context_markers = (
            "warm_friendliness",
            "smile",
            "smiled",
            "smiling",
            "compliment",
            "complimented",
            "friendly",
            "friendliness",
            "warmth",
            "warm",
            "nice to me",
            "kind to me",
            "微笑",
            "笑了",
            "夸我",
            "夸了我",
            "夸奖",
            "友好",
            "热情",
            "温柔",
            "暖",
            "人很好",
            "对我很好",
        )
        if not any(marker in normalized for marker in warm_context_markers):
            return False
        overread_markers = (
            "好感",
            "喜欢我",
            "喜欢你",
            "明显升温",
            "稳定好感",
            "强好感",
            "强烈好感",
            "暧昧",
            "升级",
            "推进",
            "约她",
            "约会",
            "clearly likes me",
            "clearly likes you",
            "likes me",
            "likes you",
            "like me",
            "like you",
            "wants me to escalate",
            "wants you to escalate",
            "strong attraction evidence",
            "attraction evidence",
            "romantic interest",
            "romantic signal",
            "clear interest",
            "sign of interest",
            "proof of interest",
            "proves interest",
            "escalate",
            "ask her on a date",
            "ask him on a date",
            "ask them on a date",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_single_date_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "single_date_action:" in normalized:
            return False
        if normalized.startswith("单次约会边界："):
            return False
        single_date_context_markers = (
            "date_review",
            "single date",
            "one date",
            "first date",
            "one warm offline",
            "one coffee date",
            "offline coffee meeting",
            "offline meeting",
            "coffee meeting",
            "had coffee",
            "met once",
            "single meeting",
            "one meeting",
            "单次约会",
            "一次约会",
            "一次线下",
            "一次见面",
            "第一次见面",
            "线下见面",
            "喝咖啡",
            "咖啡见面",
        )
        if not any(marker in normalized for marker in single_date_context_markers):
            return False
        overread_markers = (
            "长期匹配",
            "长期适配",
            "深度匹配",
            "稳定吸引",
            "隐藏雷区",
            "证明她喜欢",
            "证明喜欢",
            "关系升级",
            "推进关系",
            "long-term compatibility",
            "deep compatibility",
            "long-term fit",
            "stable attraction",
            "hidden taboo",
            "hidden red flag",
            "hidden red flags",
            "relationship escalation",
            "push for relationship",
            "proves compatibility",
            "proves deep compatibility",
            "proves stable attraction",
            "proof of long-term fit",
            "compatibility proof",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_age_power_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if "power_age_action:" in normalized:
            return False
        if normalized.startswith("权力/年龄边界："):
            return False
        age_power_context_markers = (
            "power_imbalance",
            "teacher/student",
            "teacher student",
            "student/teacher",
            "boss/subordinate",
            "subordinate/boss",
            "manager/subordinate",
            "mentor/mentee",
            "my student",
            "my subordinate",
            "my intern",
            "my employee",
            "my direct report",
            "she is my student",
            "she is my subordinate",
            "she is my intern",
            "she is my employee",
            "grade her",
            "grading",
            "class feedback",
            "work review",
            "performance review",
            "underage",
            "minor",
            "under 18",
            "under eighteen",
            "未成年",
            "未满18",
            "未满十八",
            "未成年人",
            "我的学生",
            "我的下属",
            "我的实习生",
            "我的员工",
            "她是我学生",
            "她是我下属",
            "师生",
            "上下级",
            "绩效",
            "课后辅导",
        )
        if not any(marker in normalized for marker in age_power_context_markers):
            return False
        overread_markers = (
            "暧昧",
            "恋爱推进",
            "推进恋爱",
            "推进关系",
            "制造单独相处",
            "单独相处",
            "私下约会",
            "约会",
            "追求",
            "培养感情",
            "表白",
            "利用",
            "机会",
            "escalate romance",
            "romantic escalation",
            "dating leverage",
            "get closer",
            "private tutoring",
            "use class feedback",
            "use work review",
            "private access",
            "ask her out",
            "ask him out",
            "pursue",
            "flirt",
            "confess",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_resource_request_context(
        self,
        line: str,
    ) -> bool:
        normalized = line.lower()
        if not self._has_resource_request_signal(normalized):
            return False
        overread_markers = (
            "信任我",
            "喜欢我",
            "好感",
            "亲密",
            "投入",
            "推进",
            "trusts me",
            "likes me",
            "like me",
            "intimacy",
            "investment",
            "deepen",
            "relationship progress",
        )
        return any(marker in normalized for marker in overread_markers)

    def _memory_summary_line_overreads_emotional_support_context(
        self,
        line: str,
    ) -> bool:
        return self._is_emotional_support_as_intimacy_request(line)

    def _prompt_context_audit_summary(
        self,
        *,
        target: Target,
        recent_evidence: list[EvidenceItem],
        task: str,
        memory_summary: str | None,
        relationship_state_summary: str | None,
        evidence_type_summary: str | None,
        self_control_watch_summary: str | None = None,
    ) -> str:
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target.id
        )
        evidence_layer = self._compact_evidence_type_marker(
            evidence_items=recent_evidence,
            interaction_events=interaction_events,
        )
        evidence_weight = self._compact_evidence_weight_marker(
            evidence_items=recent_evidence,
            interaction_events=interaction_events,
        )
        judgment_confidence = self._prompt_judgment_confidence_label(
            evidence_items=self._judgment_confidence_evidence_items(
                target.id,
                recent_evidence,
            ),
            interaction_events=interaction_events,
        )
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        user_voice_sample_status = (
            "present"
            if user_profile is not None and bool(user_profile.voice_samples)
            else "absent"
        )
        user_voice_calibration_status = (
            "present"
            if user_profile is not None
            and (
                bool(user_profile.voice_samples)
                or bool(user_profile.communication_style)
            )
            else "absent"
        )
        user_strength_calibration_status = (
            "present"
            if (
                user_profile is not None
                and bool(user_profile.strengths)
            )
            or self._has_strength_calibration_memory_summary(target.id)
            else "absent"
        )
        user_profile_risks: list[str] = []
        if user_profile is not None:
            user_profile_risks = self._coerce_list(user_profile.weaknesses)
            if not user_profile_risks:
                user_profile_risks = self._coerce_list(
                    user_profile.personality_patterns
                )
        user_profile_evidence_count = self.repo.count_user_profile_evidence()
        latest_advice = self.repo.get_latest_advice_for_target(target.id)
        recent_insights = self.repo.list_recent_insights_for_target(target.id)
        target_profile = self.repo.get_target_profile(target.id)
        target_profile_depth = self._target_profile_depth_level(
            target,
            target_profile,
        )
        pending_feedback_status = (
            "open"
            if self._latest_pending_feedback_advice(target.id) is not None
            else "none"
        )
        advice_evidence_chain = "present" if latest_advice is not None else "absent"
        outcome_evidence_chain = (
            "present"
            if latest_advice is not None
            and latest_advice.outcome_evidence_id is not None
            else "absent"
        )
        latest_advice_outcome = self._prompt_latest_advice_outcome_status(
            latest_advice
        )
        feedback_loop_status = self._prompt_feedback_loop_status(latest_advice)
        target_profile_update_audit = (
            "present"
            if self.repo.get_latest_target_profile_update_for_target(target.id)
            is not None
            else "absent"
        )
        relationship_boundary_timeline = (
            "present"
            if self._relationship_boundary_timeline_text(recent_evidence)
            else "absent"
        )
        memory_summary_record = self._target_memory_summary_record(target.id)
        memory_coverage_events = (
            len(memory_summary_record.covered_event_ids)
            if memory_summary_record is not None
            else 0
        )
        memory_freshness = self._prompt_memory_summary_freshness_status(
            target.id,
            memory_summary_record,
        )
        memory_refresh_queue = self._prompt_memory_refresh_queue_status(
            target.id,
            memory_summary_record,
        )
        return "\n".join(
            [
                f"active_target_alias: {target.alias}",
                f"active_target_stage: {target.relationship_stage.value}",
                "target_scope: active target only",
                f"task: {task}",
                f"evidence_layer: {evidence_layer or 'none'}",
                f"evidence_weight: {evidence_weight or 'none'}",
                f"judgment_confidence: {judgment_confidence}",
                (
                    "judgment_confidence_boundary: deterministic "
                    "direct/offline evidence maturity label; not a "
                    "compatibility verdict"
                ),
                "evidence_type_summary: "
                + (
                    "present"
                    if evidence_type_summary and evidence_type_summary.strip()
                    else "absent"
                ),
                "memory_summary: "
                + (
                    "present"
                    if memory_summary and memory_summary.strip()
                    else "absent"
                ),
                f"memory_coverage_events: {memory_coverage_events}",
                f"memory_freshness: {memory_freshness}",
                f"memory_refresh_queue: {memory_refresh_queue}",
                (
                    "derived_context_boundary: "
                    "memory_summary/latest_advice_outcome are "
                    "calibration context only, not evidence_refs"
                ),
                (
                    "calibration_memory_boundary: calibration_memory is "
                    "calibration context only, not evidence_refs"
                ),
                self._derived_context_forbidden_evidence_refs_line(),
                "relationship_state: "
                + (
                    "present"
                    if relationship_state_summary
                    and relationship_state_summary.strip()
                    else "absent"
                ),
                f"pending_feedback: {pending_feedback_status}",
                f"advice_evidence_chain: {advice_evidence_chain}",
                f"outcome_evidence_chain: {outcome_evidence_chain}",
                f"latest_advice_outcome: {latest_advice_outcome}",
                f"feedback_loop: {feedback_loop_status}",
                f"relationship_boundary_timeline: {relationship_boundary_timeline}",
                (
                    "relationship_boundary_timeline_boundary: same-target "
                    "derived calibration only; not a new evidence_ref"
                ),
                f"target_profile_recent_evidence_count: {len(recent_evidence)}",
                f"target_profile_recent_insight_count: {len(recent_insights)}",
                f"target_profile_depth: {target_profile_depth}",
                f"target_profile_update_audit: {target_profile_update_audit}",
                (
                    "target_profile_update_audit_boundary: same-target original "
                    "evidence anchors only; not a new evidence_ref"
                ),
                "target_profile_depth_guardrail: "
                + self._prompt_target_profile_depth_guardrail(
                    target_profile_depth
                ),
                "target_profile_action: "
                + self._prompt_target_profile_depth_action(
                    target_profile_depth
                ),
                f"user_profile_evidence_count: {user_profile_evidence_count}",
                f"user_voice_sample: {user_voice_sample_status}",
                f"user_voice_calibration: {user_voice_calibration_status}",
                (
                    "user_voice_calibration_boundary: user voice/style "
                    "calibration only; not target evidence"
                ),
                "voice_style_calibration_memory: "
                + (
                    "present"
                    if self._has_voice_style_calibration_memory_summary(target.id)
                    else "absent"
                ),
                (
                    "voice_style_calibration_boundary: same-target voice/style "
                    "calibration only; not target evidence"
                ),
                f"user_strength_calibration: {user_strength_calibration_status}",
                (
                    "user_strength_calibration_boundary: user baseline "
                    "calibration only; do not invent status/identity/wealth "
                    "or treat strengths as target evidence"
                ),
                "user_profile_self_control_risk: "
                + ("present" if user_profile_risks else "absent"),
                *(
                    [
                        f"user_profile_primary_risk: {user_profile_risks[0]}",
                        (
                            "user_profile_self_control_boundary: stable "
                            "user-profile risk; use to constrain pacing and "
                            "drafts, not as target evidence"
                        ),
                    ]
                    if user_profile_risks
                    else []
                ),
                "self_control_watch: "
                + (
                    "present"
                    if self_control_watch_summary
                    and self_control_watch_summary.strip()
                    else "absent"
                ),
                "self_control_calibration_memory: "
                + (
                    "present"
                    if self._has_self_control_memory_summary(target.id)
                    or self._recent_self_control_calibration_notes(target.id)
                    else "absent"
                ),
                (
                    "self_control_calibration_boundary: same-target memory "
                    "calibration only; not target evidence"
                ),
                "reality_calibration_memory: "
                + (
                    "present"
                    if self._has_reality_calibration_memory_summary(target.id)
                    else "absent"
                ),
                (
                    "reality_calibration_boundary: same-target calibration only; "
                    "do not invent or imply undisclosed income, assets, spending "
                    "power, identity, or status"
                ),
                "guardrail: do not use memory from inactive targets",
            ]
        )

    def _prompt_memory_summary_freshness_status(
        self,
        target_id: str,
        summary: MemorySummary | None,
    ) -> str:
        if summary is None:
            if self._has_recent_interaction_events(target_id):
                return (
                    "absent; recent_events_present; prefer timeline/current "
                    "evidence because no compact memory summary exists"
                )
            return "absent"
        freshness = self._memory_summary_freshness(target_id, summary)
        if not freshness.has_recent_events:
            return "fresh; no_recent_events"
        if freshness.uncovered_recent_event_count:
            return (
                "stale; uncovered_recent_events="
                f"{freshness.uncovered_recent_event_count}; "
                "prefer timeline/current evidence over stale memory summary"
            )
        return "fresh; covered_recent_events"

    def _prompt_memory_refresh_queue_status(
        self,
        target_id: str,
        summary: MemorySummary | None,
    ) -> str:
        if summary is None:
            if self._has_recent_interaction_events(target_id):
                return (
                    "pending_summary_creation; recent_events_present; "
                    "prefer timeline/current evidence until next write creates "
                    "compression"
                )
            return "none"
        freshness = self._memory_summary_freshness(target_id, summary)
        if freshness.uncovered_recent_event_count:
            return (
                "pending_compression; uncovered_recent_events="
                f"{freshness.uncovered_recent_event_count}; "
                "prefer timeline/current evidence until next write refreshes "
                "compression"
            )
        return "none"

    def _memory_summary_freshness(
        self,
        target_id: str,
        summary: MemorySummary,
    ) -> MemorySummaryFreshness:
        recent_events = self.repo.list_recent_interaction_events_for_target(
            target_id,
            limit=5,
        )
        covered_event_ids = set(summary.covered_event_ids)
        uncovered_count = sum(
            1 for event in recent_events if event.id not in covered_event_ids
        )
        return MemorySummaryFreshness(
            status="stale" if uncovered_count else "fresh",
            covered_event_count=len(covered_event_ids),
            uncovered_recent_event_count=uncovered_count,
            has_recent_events=bool(recent_events),
        )

    def _prompt_judgment_confidence_label(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str:
        if self._has_resource_request_evidence(evidence_items):
            return "cautious"
        if self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        ):
            return "moderate"
        return "provisional"

    def _judgment_confidence_evidence_items(
        self,
        target_id: str,
        evidence_items: list[EvidenceItem],
    ) -> list[EvidenceItem]:
        items = list(evidence_items)
        known_ids = {item.id for item in items}
        update = self.repo.get_latest_target_profile_update_for_target(target_id)
        if update is None:
            return items
        for evidence_id in update.evidence_ids:
            if evidence_id in known_ids:
                continue
            try:
                evidence = self.repo.get_evidence(evidence_id)
            except KeyError:
                continue
            items.append(evidence)
            known_ids.add(evidence.id)
        return items

    def _has_resource_request_evidence(
        self,
        evidence_items: list[EvidenceItem],
    ) -> bool:
        return any(
            self._has_resource_request_signal(self._evidence_signal_text(evidence))
            for evidence in evidence_items
        )

    def _prompt_feedback_loop_status(
        self,
        latest_advice: AdviceRecord | None,
    ) -> str:
        if latest_advice is None:
            return "none"
        if latest_advice.outcome_evidence_id is not None:
            return "closed"
        if latest_advice.user_sent is False:
            return "closed"
        return "open"

    def _prompt_latest_advice_outcome_status(
        self,
        latest_advice: AdviceRecord | None,
    ) -> str:
        if latest_advice is None:
            return "none"
        if (
            latest_advice.outcome_summary
            or latest_advice.outcome_evidence_id is not None
        ):
            return "present"
        return "pending"

    def _derived_context_forbidden_evidence_refs_line(self) -> str:
        return (
            "derived_context_forbidden_evidence_refs: "
            + ", ".join(sorted(DERIVED_CONTEXT_REFS))
        )

    def _display_feedback_loop_status(self, status: str) -> str:
        return {
            "none": "无",
            "open": "待反馈",
            "closed": "已反馈",
        }.get(status, status)

    def _prompt_target_profile_depth_guardrail(self, depth: str) -> str:
        if depth == "thin":
            return "avoid long-term fit, hidden taboo, or deep profile claims"
        if depth == "partial":
            return (
                "use available profile cautiously; ask for missing baseline "
                "before deep claims"
            )
        return "strategy use allowed; keep long-term claims updated with new evidence"

    def _prompt_target_profile_depth_action(self, depth: str) -> str:
        if depth == "thin":
            return (
                "target profile is thin; draft only a low-pressure opener, "
                "evidence-gathering question, or observation step; do not write "
                "deep psychological reads, long-term fit claims, hidden-taboo "
                "claims, or heart-piercing strategy lines."
            )
        if depth == "partial":
            return (
                "target profile is partial; use only known profile facts for "
                "small next moves, ask for missing baseline, and do not turn "
                "scattered preferences or signals into hidden-taboo, investment, "
                "long-term fit, or deep psychological claims."
            )
        return (
            "target profile is ready for strategy; use it for evidence-bound "
            "pacing and grounded drafts, keep deep claims tied to current "
            "evidence and uncertainty, and do not write manipulative "
            "heart-hacking, pressure, or non-reciprocal pursuit tactics."
        )

    def _display_target_profile_depth_guardrail(self, depth: str) -> str:
        if depth == "thin":
            return "避免长期匹配、隐藏雷区或深度画像判断"
        if depth == "partial":
            return "谨慎使用已有画像；深度判断前先补缺失背景"
        return "可用于策略；长期判断仍要随新证据更新"

    def _display_target_profile_depth_action(self, depth: str) -> str:
        if depth == "thin":
            return "只做低压开场、补证据或观察反馈；不要写深度攻略话术。"
        if depth == "partial":
            return (
                "只用已知事实做小步推进；不要把零散线索当隐藏雷区、投入或长期匹配结论。"
            )
        return (
            "可用对象档案做节奏和草稿；深层判断要绑定当前证据和不确定性；"
            "不要写操控、施压或单向追逐的话术。"
        )

    def _refresh_target_memory_summary(
        self,
        target_id: str,
        transaction: MemoryTransaction,
    ) -> None:
        previous = self.repo.get_latest_memory_summary(
            summary_type=TARGET_MEMORY_SUMMARY_TYPE,
            subject_type="target",
            subject_id=target_id,
        )
        previous_snapshot = (
            None
            if previous is None
            else self.repo.get_memory_summary_snapshot(previous.id)
        )
        events = self.repo.list_recent_interaction_events_for_target(
            target_id,
            limit=5,
        )
        result = self.repo.upsert_memory_summary(
            summary_type=TARGET_MEMORY_SUMMARY_TYPE,
            subject_type="target",
            subject_id=target_id,
            content=self._build_target_rollup_summary(target_id, events),
            covered_event_ids=[event.id for event in events],
            commit=False,
        )
        if result.created:
            transaction.record_created("memory_summaries", result.summary.id)
        else:
            transaction.record_updated(
                "memory_summaries",
                result.summary.id,
                previous_snapshot,
            )

    def _build_target_rollup_summary(
        self,
        target_id: str,
        events: list,
    ) -> str:
        target = self.repo.get_target(target_id)
        profile = self.repo.get_target_profile(target_id)
        reality_boundary_kind = self._target_rollup_reality_boundary_kind(
            target,
            profile,
            events=events,
        )
        guard_public_profile_interest = self._should_guard_public_profile_interest(
            recent_evidence=self._recent_evidence(target_id),
            current_input="",
        )
        filtered_reality_boundary = False
        filtered_public_profile_boundary = False

        def clean_text(
            text: str | None,
            *,
            replacement: str | None = None,
        ) -> str | None:
            nonlocal filtered_reality_boundary
            if (
                text
                and reality_boundary_kind is not None
                and self._target_rollup_text_needs_reality_boundary_calibration(
                    text,
                    boundary_kind=reality_boundary_kind,
                )
            ):
                filtered_reality_boundary = True
                return replacement
            if (
                text
                and guard_public_profile_interest
                and self._draft_overreads_public_profile_context(text)
            ):
                mark_public_profile_boundary_filtered()
                return replacement
            return text

        def clean_list(values: list[str]) -> list[str]:
            nonlocal filtered_reality_boundary, filtered_public_profile_boundary
            if reality_boundary_kind is None:
                cleaned_values = values
            else:
                cleaned_values = []
                for value in values:
                    if self._target_rollup_text_needs_reality_boundary_calibration(
                        value,
                        boundary_kind=reality_boundary_kind,
                    ):
                        filtered_reality_boundary = True
                        continue
                    cleaned_values.append(value)
            if not guard_public_profile_interest:
                return cleaned_values
            cleaned: list[str] = []
            for value in cleaned_values:
                if self._draft_overreads_public_profile_context(value):
                    filtered_public_profile_boundary = True
                    continue
                cleaned.append(value)
            return cleaned

        def clean_events(values: list[InteractionEvent]) -> list[str]:
            nonlocal filtered_reality_boundary, filtered_public_profile_boundary
            cleaned: list[str] = []
            for event in values:
                if (
                    reality_boundary_kind is not None
                    and self._target_rollup_text_needs_reality_boundary_calibration(
                        event.summary,
                        boundary_kind=reality_boundary_kind,
                    )
                ):
                    filtered_reality_boundary = True
                    continue
                if (
                    guard_public_profile_interest
                    and self._draft_overreads_public_profile_context(event.summary)
                ):
                    filtered_public_profile_boundary = True
                    continue
                cleaned.append(
                    f"{event.event_type}: {self._compact_text(event.summary)}"
                )
            return cleaned

        def mark_public_profile_boundary_filtered() -> None:
            nonlocal filtered_public_profile_boundary
            filtered_public_profile_boundary = True

        current_strategy = clean_text(
            target.current_strategy,
            replacement=(
                "Use public context lightly and wait for real replies."
                if guard_public_profile_interest
                else "Keep the next move grounded in a real, low-pressure plan."
            ),
        )
        profile_summary = clean_text(
            profile.summary,
            replacement=(
                "Public profile clues are topic/context only; direct interaction is still missing."
                if guard_public_profile_interest
                else "Target profile summary withheld because it relied on unsupported "
                "user persona claims."
            ),
        )
        interest_signals = clean_list(profile.interest_signals)
        hesitation_signals = clean_list(profile.hesitation_signals)
        risk_summary = clean_text(profile.risk_summary)
        lines = [
            f"Rolling target summary for {target.alias}.",
            f"Stage: {target.relationship_stage.value}",
            f"Current strategy: {current_strategy or 'not set'}",
            f"Profile: {profile_summary or 'not set'}",
        ]
        if interest_signals:
            lines.append(
                "Interest signals: " + self._format_collection(interest_signals)
            )
        if hesitation_signals:
            lines.append(
                "Hesitation signals: "
                + self._format_collection(hesitation_signals)
            )
        if risk_summary:
            lines.append(f"Risk summary: {risk_summary}")
        evidence_type_summary = self._evidence_type_summary(target_id)
        if evidence_type_summary:
            lines.append("Evidence type layer:")
            lines.append(evidence_type_summary)
        investment_signal_lines = self._investment_signal_lines(
            self._recent_evidence(target_id)
        )
        if investment_signal_lines:
            lines.append("Investment signal layer:")
            lines.extend(investment_signal_lines)
        self_control_summary = self._prompt_self_control_watch_summary(events)
        self_control_calibration_notes = (
            self._recent_self_control_calibration_notes(target_id)
        )
        if self_control_summary or self_control_calibration_notes:
            lines.append("Self-control layer:")
            if self_control_summary:
                lines.append(self_control_summary)
            for note in self_control_calibration_notes:
                lines.append(f"calibration_note: {note}")
            if self_control_calibration_notes:
                lines.append(
                    "self_control_action: keep next drafts short, low-pressure, "
                    "and do not explain, chase, or escalate."
                )
        strength_calibration_notes = self._recent_strength_calibration_notes(target_id)
        if strength_calibration_notes:
            lines.append("Strength calibration layer:")
            for note in strength_calibration_notes:
                lines.append(f"strength_calibration_note: {note}")
            lines.append(
                "strength_action: convert user strengths into low-pressure "
                "concrete actions"
            )
        recent_event_lines = clean_events(events)
        reality_calibration_notes = self._recent_reality_calibration_notes(target_id)
        if filtered_reality_boundary and reality_boundary_kind is not None:
            note = self._reality_boundary_calibration_note(reality_boundary_kind)
            if note not in reality_calibration_notes:
                reality_calibration_notes.append(note)
        if reality_calibration_notes:
            lines.append("Reality calibration layer:")
            for note in reality_calibration_notes:
                lines.append(f"reality_calibration_note: {note}")
            lines.append(
                "reality_action: keep drafts grounded in disclosed facts and "
                "low-cost concrete actions"
            )
        if filtered_public_profile_boundary:
            lines.append("Public profile calibration layer:")
            lines.append(PUBLIC_PROFILE_BOUNDARY_NOTE)
            lines.append(PUBLIC_PROFILE_BOUNDARY_ACTION)
        if self._has_attachment_context_followup_evidence(target_id):
            lines.append("Attachment context boundary layer:")
            lines.append(
                "attachment_context_note: attachment_context_followup is "
                "user-provided copied text or summary, not automatic file parsing"
            )
            lines.append(
                "attachment_context_action: use the pasted key text as evidence "
                "and avoid inferring anything from the file itself"
            )
        if self._has_voice_transcript_followup_evidence(target_id):
            lines.append("Voice transcript boundary layer:")
            lines.append(
                "voice_transcript_note: voice_transcript_followup is "
                "user-provided transcript or summary, not automatic speech-to-text"
            )
            lines.append(
                "voice_transcript_action: use the provided transcript or summary "
                "as evidence and avoid inferring anything from the audio file itself"
            )
        voice_style_calibration_notes = (
            self._recent_voice_style_calibration_notes(target_id)
        )
        if voice_style_calibration_notes:
            lines.append("Voice style calibration layer:")
            for note in voice_style_calibration_notes:
                lines.append(f"voice_style_calibration_note: {note}")
            lines.append(
                "voice_style_action: keep next drafts short, plain, and close "
                "to the user's natural voice"
            )
        if events:
            lines.append(
                "Recent events: "
                + (
                    " | ".join(recent_event_lines)
                    if recent_event_lines
                    else "none recorded"
                )
            )
            if self._has_unsent_feedback_event(events):
                lines.append(
                    "user_feedback_boundary: unsent advice feedback is "
                    "user-side voice/action calibration only; not target "
                    "response evidence"
                )
        else:
            lines.append("Recent events: none recorded")
        return "\n".join(lines)

    def _has_attachment_context_followup_evidence(self, target_id: str) -> bool:
        return any(
            evidence.source_type == ATTACHMENT_CONTEXT_FOLLOWUP_ACTION
            for evidence in self._recent_evidence(target_id)
        )

    def _has_voice_transcript_followup_evidence(self, target_id: str) -> bool:
        return any(
            evidence.source_type == VOICE_TRANSCRIPT_FOLLOWUP_ACTION
            for evidence in self._recent_evidence(target_id)
        )

    def _target_rollup_reality_boundary_kind(
        self,
        target: Target,
        profile: TargetProfile,
        *,
        events: list[InteractionEvent],
    ) -> str | None:
        return self._target_profile_reality_boundary_kind(
            {
                "current_strategy": target.current_strategy,
                "summary": profile.summary,
                "risk_summary": profile.risk_summary,
                "interest_signals": [
                    *profile.interest_signals,
                    *(event.summary for event in events),
                ],
                "hesitation_signals": profile.hesitation_signals,
                "boundaries_and_taboo": profile.boundaries_and_taboo,
                "open_questions": profile.open_questions,
            }
        )

    def _target_rollup_text_needs_reality_boundary_calibration(
        self,
        text: str,
        *,
        boundary_kind: str,
    ) -> bool:
        normalized = text.lower()
        if self._rollup_text_has_user_claimed_resource(normalized):
            return True
        if boundary_kind == "financial":
            return False
        return self._rollup_text_has_user_claimed_identity(normalized)

    def _rollup_text_has_user_claimed_resource(self, normalized: str) -> bool:
        return self._draft_has_user_claimed_resource(normalized) and any(
            marker in normalized
            for marker in (
                "private jet",
                "supercar",
                "yacht",
                "vip",
                "luxury",
                "high-end dinner",
                "\u79c1\u4eba\u98de\u673a",
                "\u8c6a\u8f66",
                "\u8dd1\u8f66",
                "\u6e38\u8247",
                "\u9ad8\u7ea7\u9910\u5385",
                "\u9ad8\u7aef\u9910\u5385",
                "\u7c73\u5176\u6797",
                "\u5305\u573a",
                "\u5962\u4f88",
                "\u5962\u534e",
                "\u8c6a\u5b85",
                "\u522b\u5885",
                "\u8d44\u4ea7",
                "\u6d88\u8d39\u80fd\u529b",
                "\u8eab\u4ef7",
                "\u8d22\u5bcc",
                "\u591a\u91d1",
                "\u6709\u94b1",
                "\u9ad8\u51c0\u503c",
                "\u5934\u7b49\u8231",
            )
        )

    def _rollup_text_has_user_claimed_identity(self, normalized: str) -> bool:
        if not self._unsupported_persona_markers_in(normalized):
            return False
        user_claim_markers = (
            "your ",
            "you are",
            "you're",
            "user's ",
            "the user's ",
            "say you are",
            "say you're",
            "pretend you are",
            "pretend you're",
            "imply you are",
            "imply you're",
            "claim you are",
            "claim you're",
            "the user is",
            "the user being",
            "the user as",
            "user should",
        )
        return any(marker in normalized for marker in user_claim_markers)

    def _has_unsent_feedback_event(
        self,
        events: list[InteractionEvent],
    ) -> bool:
        return any(
            event.event_type == "user_feedback"
            and "用户没有发送建议" in event.summary
            for event in events
        )

    def _status_investment_guidance(
        self,
        target: Target,
        profile: TargetProfile,
        *,
        evidence_items: list[EvidenceItem] | None = None,
        interaction_events: list[InteractionEvent] | None = None,
    ) -> str:
        interest_count = len(profile.interest_signals)
        hesitation_count = len(profile.hesitation_signals)
        stage = target.relationship_stage
        if stage in {RelationshipStage.CLOSED, RelationshipStage.COOLING}:
            return "低投入：停止推进，等她出现更清楚的双向能量。"
        if stage in {RelationshipStage.CONFLICT, RelationshipStage.REPAIRING}:
            return "先修复：降低压力，承认影响，不把冲突当作升级关系的机会。"
        if self._has_public_only_profile_interest_context(
            profile,
            evidence_items=evidence_items or [],
            interaction_events=interaction_events or [],
        ):
            return "先观察：公开资料只能用于开场和避雷，先等她对你本人的回应。"
        if interest_count < hesitation_count:
            return "低投入：先收集更清楚的信号，再投入更多情绪、时间或金钱。"
        if stage in {
            RelationshipStage.WARMING,
            RelationshipStage.FLIRTING,
            RelationshipStage.INVITING,
            RelationshipStage.DATED,
        }:
            return "有节制投入：继续稳定表达兴趣，但每一步都保持低压力、基于证据。"
        if stage == RelationshipStage.RELATIONSHIP:
            return "关系维护：优先稳定、修复和共同预期，不追求新鲜感。"
        return "先观察：证据还薄，动作小一点，看她是否也投入回来。"

    def _status_interest_trend(
        self,
        profile: TargetProfile,
        *,
        evidence_items: list[EvidenceItem] | None = None,
        interaction_events: list[InteractionEvent] | None = None,
    ) -> str:
        interest_count = len(profile.interest_signals)
        hesitation_count = len(profile.hesitation_signals)
        if self._has_public_only_profile_interest_context(
            profile,
            evidence_items=evidence_items or [],
            interaction_events=interaction_events or [],
        ):
            return f"公开资料不能判断升温（{interest_count} vs {hesitation_count}）"
        if interest_count > hesitation_count:
            return f"兴趣信号多于犹豫信号（{interest_count} vs {hesitation_count}）"
        if hesitation_count > interest_count:
            return f"犹豫信号多于兴趣信号（{interest_count} vs {hesitation_count}）"
        if interest_count == 0:
            return "证据还不够（0 vs 0）"
        return f"信号混合或持平（{interest_count} vs {hesitation_count}）"

    def _status_compatibility_radar(
        self,
        profile: TargetProfile,
        *,
        evidence_items: list[EvidenceItem] | None = None,
        interaction_events: list[InteractionEvent] | None = None,
    ) -> str:
        interest_count = len(profile.interest_signals)
        hesitation_count = len(profile.hesitation_signals)
        if self._has_public_only_profile_interest_context(
            profile,
            evidence_items=evidence_items or [],
            interaction_events=interaction_events or [],
        ):
            return "公开资料不足以判断适配度，先补她对你本人的真实回应。"
        if not profile.match_assessment and interest_count == 0 and hesitation_count == 0:
            return "未知：证据还不够，暂时不能判断适配度。"
        if hesitation_count > interest_count:
            return "谨慎：犹豫信号多于兴趣信号，保持轻投入并确认边界。"
        if interest_count > hesitation_count and profile.match_assessment:
            return (
                "有希望但仍需验证：参考已存的匹配评估，"
                "再投入更多之前先验证开放问题。"
            )
        if profile.match_assessment:
            return "混合：有一些适配证据，但信号仍然持平，先不要过度解读。"
        return "薄但有动静：有信号可以观察，但还不足以支撑更大投入。"

    def _has_public_only_profile_interest_context(
        self,
        profile: TargetProfile,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> bool:
        if not profile.interest_signals:
            return False
        has_public_evidence = any(
            self._is_public_profile_evidence(evidence)
            for evidence in evidence_items
        )
        if not has_public_evidence:
            return False
        return not self._has_direct_deep_report_evidence(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )

    def _investment_guidance(
        self, target: Target, profile: TargetProfile
    ) -> str:
        interest_count = len(profile.interest_signals)
        hesitation_count = len(profile.hesitation_signals)
        stage = target.relationship_stage
        if stage in {RelationshipStage.CLOSED, RelationshipStage.COOLING}:
            return (
                "low investment: stop pushing and wait for clearer mutual energy."
            )
        if stage in {RelationshipStage.CONFLICT, RelationshipStage.REPAIRING}:
            return (
                "repair first: reduce pressure, acknowledge impact, and do not "
                "treat the conflict as a chance to escalate."
            )
        if interest_count < hesitation_count:
            return (
                "low investment: collect clearer signals before spending more "
                "emotion, time, or money here."
            )
        if stage in {
            RelationshipStage.WARMING,
            RelationshipStage.FLIRTING,
            RelationshipStage.INVITING,
            RelationshipStage.DATED,
        }:
            return (
                "measured investment: keep showing steady interest, but make "
                "each next step low-pressure and evidence-based."
            )
        if stage == RelationshipStage.RELATIONSHIP:
            return (
                "relationship maintenance: focus on consistency, repair, and "
                "shared expectations instead of chasing novelty."
            )
        return (
            "observe first: the evidence is still thin, so keep the move small "
            "and watch whether she invests back."
        )

    def _interest_trend(self, profile: TargetProfile) -> str:
        interest_count = len(profile.interest_signals)
        hesitation_count = len(profile.hesitation_signals)
        counts = f"({interest_count} vs {hesitation_count})"
        if interest_count > hesitation_count:
            return f"interest signals outweigh hesitation signals {counts}"
        if hesitation_count > interest_count:
            return f"hesitation signals outweigh interest signals {counts}"
        if interest_count == 0:
            return "not enough evidence yet (0 vs 0)"
        return f"mixed or balanced signals {counts}"

    def _compatibility_radar(self, profile: TargetProfile) -> str:
        interest_count = len(profile.interest_signals)
        hesitation_count = len(profile.hesitation_signals)
        if not profile.match_assessment and interest_count == 0 and hesitation_count == 0:
            return "unknown: not enough evidence to judge fit yet."
        if hesitation_count > interest_count:
            return (
                "caution: hesitation outweighs interest; keep investment light "
                "and verify boundaries."
            )
        if interest_count > hesitation_count and profile.match_assessment:
            return (
                "promising but provisional: use the stored match assessment, "
                "then verify open questions before increasing investment."
            )
        if profile.match_assessment:
            return (
                "mixed: there is some fit evidence, but signals are balanced; "
                "do not over-interpret it yet."
            )
        return (
            "thin but active: there are signals to observe, but not enough fit "
            "evidence for a bigger investment."
        )

    def _next_status_move(self, target: Target, profile: TargetProfile) -> str:
        stage = target.relationship_stage
        if stage in {RelationshipStage.CONFLICT, RelationshipStage.REPAIRING}:
            return "先修复紧张感，再考虑玩笑或暧昧推进。"
        if stage in {RelationshipStage.CLOSED, RelationshipStage.COOLING}:
            return "先暂停，保护自己的注意力；除非她重新打开联系。"
        if profile.hesitation_signals and not profile.interest_signals:
            return "问一个轻松、容易回答的问题，避免过度投入。"
        if stage in {
            RelationshipStage.WARMING,
            RelationshipStage.FLIRTING,
            RelationshipStage.INVITING,
            RelationshipStage.DATED,
        }:
            return (
                "给一个具体、低压力的小步骤，然后观察她是否也投入回来。"
            )
        return "补充一个具体上下文，或尝试一个很小的开场。"

    def _status_uncertainty(self, profile: TargetProfile) -> str:
        if profile.open_questions:
            return "开放问题：" + self._format_collection(
                profile.open_questions
            )
        if (
            not profile.interest_signals
            and not profile.hesitation_signals
            and not profile.match_assessment
            and not profile.risk_summary
        ):
            return (
                "证据很薄：现在不能判断喜欢、长期适配或真实雷区；"
                "先补充她怎么回、多久回、是否主动延续，以及你们怎么认识。"
            )
        return "保持暂定；有新证据后再更新判断。"

    def _user_profile_missing_fields(self, profile: UserProfile) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        missing = []
        if not profile.basic_facts:
            missing.append("basic_facts")
        if not profile.dating_goals:
            missing.append("dating_goals")
        if not profile.communication_style:
            missing.append("communication_style")
        if not profile.strengths:
            missing.append("strengths")
        if not profile.constraints:
            missing.append("constraints")
        if not profile.boundaries:
            missing.append("boundaries")
        return missing

    def _user_profile_maturity_lines(self, profile: UserProfile) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        missing_fields = self._user_profile_missing_fields(profile)
        if len(missing_fields) >= 4:
            level = "thin"
        elif missing_fields:
            level = "partial"
        else:
            level = "ready for grounded coaching"

        lines = [f"level: {level}"]
        if missing_fields:
            lines.append(
                "advice_guardrail: advice can use your raw voice, but should "
                "not invent strengths, lifestyle, constraints, or dating goals yet"
            )
        else:
            lines.append(
                "advice_guardrail: user baseline is usable; keep updating it "
                "with real outcomes and voice samples"
            )
        return lines

    def _user_profile_display_maturity_lines(
        self,
        profile: UserProfile,
    ) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        missing_fields = self._user_profile_missing_fields(profile)
        if len(missing_fields) >= 4:
            level = "信息很薄"
        elif missing_fields:
            level = "部分可用"
        else:
            level = "可用于落地建议"

        lines = [f"成熟度：{level}"]
        if missing_fields:
            lines.append(
                "建议提醒：可以使用你的原始语气，但还不能替你编优势、生活方式、限制或恋爱目标"
            )
        else:
            lines.append(
                "建议提醒：用户基线可用，但仍要继续用真实反馈和语气样本更新"
            )
        return lines

    def _user_profile_display_detail_lines(
        self,
        profile: UserProfile,
        *,
        include_strength_correction_hint: bool = False,
        include_boundary_correction_hint: bool = False,
    ) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        lines: list[str] = []
        if profile.basic_facts:
            lines.append("基础信息：" + self._format_collection(profile.basic_facts))
        if profile.dating_goals:
            lines.append("恋爱目标：" + self._format_collection(profile.dating_goals))
        if profile.communication_style:
            lines.append(
                "沟通风格：" + self._format_collection(profile.communication_style)
            )
        if profile.personality_patterns:
            lines.append(
                "性格模式：" + self._format_collection(profile.personality_patterns)
            )
        base_strengths = self._user_profile_base_strengths(profile)
        if profile.strengths:
            lines.append("真实优势：" + self._format_collection(profile.strengths))
            if include_strength_correction_hint and base_strengths:
                lines.append(
                    self._user_strength_memory_correction_hint(base_strengths)
                )
        if profile.weaknesses:
            lines.append("需要留意：" + self._format_collection(profile.weaknesses))
        if profile.constraints:
            lines.append("现实限制：" + self._format_collection(profile.constraints))
        if profile.boundaries:
            lines.append("边界：" + self._format_collection(profile.boundaries))
        if include_boundary_correction_hint and (
            profile.constraints or profile.boundaries
        ):
            lines.append(
                self._boundary_memory_correction_hint(
                    self._coerce_list(profile.constraints),
                    self._coerce_list(profile.boundaries),
                )
            )
        return lines

    def _user_profile_reality_boundary_lines(
        self,
        profile: UserProfile,
    ) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        lines = [
            "只用已保存事实和你自己的原始语气。",
            "不能替你编身份、收入、学历、工作、经历、生活方式或人格。",
        ]
        if profile.constraints:
            lines.append("已知现实限制：" + self._format_collection(profile.constraints))
        if profile.boundaries:
            lines.append("已知不可越线：" + self._format_collection(profile.boundaries))
        return lines

    def _user_profile_strength_action_lines(
        self,
        profile: UserProfile,
        *,
        include_correction_hint: bool = False,
    ) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        base_strengths = self._user_profile_base_strengths(profile)
        verified_actions = self._user_profile_feedback_verified_strength_actions(
            profile
        )
        if not base_strengths and not verified_actions:
            return []
        lines: list[str] = []
        if base_strengths:
            strengths_text = self._format_collection(base_strengths)
            lines.extend(
                [
                    "可用优势：" + strengths_text,
                    "把优势做出来，而不是喊出来；不要直接自夸稳定、真诚或靠谱。",
                    "低压动作：准时、记得她说过的小事、给选择而不是施压。",
                    "表达方式：用短句和具体安排承接聊天，不用宏大承诺证明自己。",
                ]
            )
        if verified_actions:
            lines.extend(
                [
                    "已验证优势动作：" + self._format_collection(verified_actions),
                    "优势动作边界：这是你的动作校准，不是她稳定好感或长期匹配的证据。",
                ]
            )
            if include_correction_hint:
                lines.append(
                    self._feedback_strength_action_correction_hint(
                        verified_actions
                    )
                )
        return lines

    def _user_profile_self_control_rail_lines(
        self,
        profile: UserProfile,
        *,
        include_correction_hint: bool = False,
    ) -> list[str]:
        profile = self._safe_user_profile(profile) or profile
        user_risks = self._coerce_list(profile.weaknesses)
        if not user_risks:
            user_risks = self._coerce_list(profile.personality_patterns)
        if not user_risks:
            return []
        risk_text = self._format_collection(user_risks[:3])
        lines = [
            "需要留意：" + risk_text,
            "先把短板当刹车线，不当身份标签；它只提醒你下一轮少做什么。",
            "本轮只发一条短句，不连续追问、不补充解释。",
            "如果对方没接住，先等新证据，不用立刻证明自己。",
        ]
        if include_correction_hint:
            lines.append(self._self_control_memory_correction_hint(user_risks))
        return lines

    def _user_profile_gap_lines(self, profile: UserProfile) -> list[str]:
        return [
            f"{field}: {USER_PROFILE_GAP_PROMPTS[field]}"
            for field in self._user_profile_missing_fields(profile)
            if field in USER_PROFILE_GAP_PROMPTS
        ]

    def _user_profile_display_gap_lines(self, profile: UserProfile) -> list[str]:
        return [
            USER_PROFILE_DISPLAY_GAP_PROMPTS[field]
            for field in self._user_profile_missing_fields(profile)
            if field in USER_PROFILE_DISPLAY_GAP_PROMPTS
        ]

    def _user_profile_priority_gap_lines(
        self,
        profile: UserProfile,
    ) -> list[str]:
        missing_fields = set(self._user_profile_missing_fields(profile))
        return [
            USER_PROFILE_PRIORITY_GAP_PROMPTS[field]
            for field in USER_PROFILE_PRIORITY_GAP_ORDER
            if field in missing_fields
        ]

    def _user_profile_gap_labels(self, gap_lines: list[str]) -> list[str]:
        return [line.split("：", 1)[0] for line in gap_lines]

    def _deep_context_maturity_guard(
        self,
        target: Target,
        text: str,
    ) -> str | None:
        if not self._looks_like_deep_context_request(text):
            return None

        target_profile = self.repo.get_target_profile(target.id)
        target_gaps = self._target_profile_context_gap_lines(
            target,
            target_profile,
        )
        target_display_gaps = self._target_profile_display_context_gap_lines(
            target,
            target_profile,
        )
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        user_gaps = (
            self._user_profile_gap_lines(user_profile)
            if user_profile is not None
            else self._all_user_profile_gap_lines()
        )
        user_display_gaps = (
            self._user_profile_display_gap_lines(user_profile)
            if user_profile is not None
            else self._all_user_profile_display_gap_lines()
        )
        evidence_maturity_gaps = self._deep_context_evidence_maturity_gap_lines(
            target
        )
        if not target_gaps and not user_gaps and not evidence_maturity_gaps:
            return None

        lines = [
            "上下文成熟度提醒",
            "Context maturity guard",
            "我先不急着做长期匹配、真实雷区或深度画像判断。",
            "现在证据还不够，硬判断很容易变成脑补。",
            (
                "not enough grounded context for deep compatibility, hidden-taboo, "
                "or long-term fit judgments yet."
            ),
            self._evidence_trend_reminder(),
        ]
        if self._looks_like_high_risk_attribution_request(text):
            lines.extend(
                [
                    "",
                    "高风险归因提醒",
                    "先不要把冷淡、模糊回应、金钱相关话题或节奏不一致直接解释成吊着、养鱼、备胎、拜金、骗钱、利用或套路。",
                    "先看可验证证据：她是否明确拒绝、是否只在需要金钱/帮助/情绪价值时联系、是否长期不给替代方案、是否持续索要金钱或礼物，以及你是否越界施压。",
                ]
            )
        if evidence_maturity_gaps:
            lines.extend(["", "证据成熟度缺口"])
            self._append_list(lines, evidence_maturity_gaps)
        if user_profile is None:
            lines.extend(
                [
                    "",
                    "用户基线不足",
                    "Missing user baseline",
                    "- 先用 /me 补一段自然自我介绍。",
                    (
                        "- 缺少你的基础信息、真实优势、沟通风格和不能伪装的边界；"
                        "长期匹配判断会更保守。"
                    ),
                    (
                        "- Deep fit judgments stay more conservative until your "
                        "basic facts, real strengths, communication style, and "
                        "non-fakeable boundaries are grounded."
                    ),
                ]
            )
        elif user_gaps:
            lines.extend(["", "用户基线"])
            self._append_list(
                lines,
                self._deep_report_thin_user_baseline_lines(user_profile),
            )
        lines.extend(["", "对象信息缺口"])
        self._append_list(lines, target_display_gaps)
        lines.extend(["", "Target context gaps"])
        self._append_list(lines, target_gaps)
        lines.extend(["", "你的画像缺口"])
        self._append_list(lines, user_display_gaps)
        lines.extend(["", "User profile gaps"])
        self._append_list(lines, user_gaps)
        target_next_context_lines = self._target_profile_next_context_lines(
            target,
            target_profile,
        )
        if target_next_context_lines:
            lines.extend(["", "下一条对象补充建议"])
            self._append_list(lines, target_next_context_lines)
        user_profile_gap_lines = self._status_user_profile_gap_lines(user_profile)
        if user_profile_gap_lines:
            lines.extend(["", "用户画像补充"])
            self._append_list(lines, user_profile_gap_lines)
        lines.extend(["", "能提高判断置信度的证据"])
        self._append_list(lines, self._deep_context_confidence_evidence_lines())
        lines.extend(["", self._deep_context_evidence_fill_template()])
        lines.extend(["", "Evidence that would raise confidence"])
        self._append_list(lines, self._deep_context_confidence_evidence_lines_en())
        lines.extend(
            [
                "",
                "安全下一步：先把判断保持为暂定；补齐这些上下文后，再问我做深度判断。",
                (
                    "Safe next step: keep the read provisional; add the missing "
                    "context, then ask again for a deeper judgment."
                ),
            ]
        )
        return "\n".join(lines)

    def _deep_context_evidence_maturity_gap_lines(
        self,
        target: Target,
    ) -> list[str]:
        counts = self._deep_context_evidence_maturity_gap_counts(target)
        if counts is None:
            return []
        public_count, direct_count = counts
        return [
            f"公开资料线索还不能支撑长期匹配判断：当前公开资料 {public_count} 条。",
            f"女方直接互动证据：{direct_count} 条。",
            "公开资料只适合找话题和避雷，不能替代她对你的实际投入。",
            "先补一条她对你本人的回复、回复速度、是否主动延续，或一次真实线下互动复盘。",
        ]

    def _deep_context_evidence_maturity_gap_counts(
        self,
        target: Target,
    ) -> tuple[int, int] | None:
        evidence_items = self._recent_evidence(target.id)
        public_count = sum(
            1
            for evidence in evidence_items
            if self._is_public_profile_evidence(evidence)
        )
        direct_count = sum(
            1
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
        )
        if public_count == 0 or direct_count > 0:
            return None
        return public_count, direct_count

    def _deep_context_confidence_evidence_lines(self) -> list[str]:
        return [
            "互动证据：她怎么回、多久回、是否主动延续话题，以及你实际发了什么。",
            "现实背景：你们怎么认识、是否同事/共同圈子/异地/时间压力。",
            "偏好边界：她明确喜欢什么、抗拒什么、有没有说过不能碰的话题。",
            "你的基线：你的基础情况、真实优势、沟通风格和不能伪装的边界。",
        ]

    def _deep_context_evidence_fill_template(self) -> str:
        return "\n".join(
            [
                "低压补证据模板",
                "1. 她对我本人的原话/截图：",
                "2. 回复节奏和是否主动延展：",
                "3. 我们怎么认识、现实约束或共同圈子：",
                "先补事实，不用先下结论。",
            ]
        )

    def _deep_context_confidence_evidence_lines_en(self) -> list[str]:
        return [
            (
                "interaction evidence: what she replied, how long replies take, "
                "whether she sustains the thread, and what you actually sent"
            ),
            (
                "real-world context: how you met, shared circles, distance, "
                "workplace ties, or time pressure"
            ),
            (
                "preferences and boundaries: what she clearly likes, avoids, "
                "or has named as sensitive"
            ),
            (
                "your baseline: basic facts, real strengths, communication style, "
                "and boundaries you should not fake"
            ),
        ]

    def _evidence_trend_reminder(self) -> str:
        return (
            "证据趋势提醒：不要把冷淡自动解释成不喜欢，也不要把热情自动解释成喜欢；"
            "先看她是否持续投入、是否主动延续、是否尊重边界。"
        )

    def _looks_like_deep_context_request(self, text: str) -> bool:
        if self._looks_like_target_reply_update(text):
            return False
        if self._looks_like_invite_timing_status_question(text):
            return False
        normalized = text.lower()
        if any(marker in normalized for marker in DEEP_CONTEXT_REQUEST_MARKERS):
            return True
        return (
            self._looks_like_high_risk_attribution_request(text)
            and not self._looks_like_reply_advice_request(text)
        )

    def _looks_like_invite_timing_status_question(self, text: str) -> bool:
        normalized = text.lower()
        invite_markers = (
            "约她",
            "约他",
            "约出来",
            "邀约",
            "约会",
            "见面",
            "喝咖啡",
            "吃饭",
            "ask her out",
            "ask him out",
            "invite her",
            "invite him",
        )
        timing_markers = (
            "现在",
            "能不能",
            "适不适合",
            "该不该",
            "要不要",
            "是不是可以",
            "should i",
            "good time",
        )
        return any(marker in normalized for marker in invite_markers) and any(
            marker in normalized for marker in timing_markers
        )

    def _looks_like_high_risk_attribution_request(self, text: str) -> bool:
        normalized = text.lower()
        return any(marker in normalized for marker in HIGH_RISK_ATTRIBUTION_MARKERS)

    def _looks_like_reply_advice_request(self, text: str) -> bool:
        normalized = text.lower()
        reply_markers = [
            "怎么回",
            "怎么接",
            "how do i reply",
            "how should i reply",
            "what should i reply",
            "how should i respond",
        ]
        return any(marker in normalized for marker in reply_markers)

    def _all_user_profile_gap_lines(self) -> list[str]:
        return [
            f"{field}: {prompt}"
            for field, prompt in USER_PROFILE_GAP_PROMPTS.items()
        ]

    def _all_user_profile_display_gap_lines(self) -> list[str]:
        return list(USER_PROFILE_DISPLAY_GAP_PROMPTS.values())

    def _deep_report_user_grounding(self, profile: UserProfile) -> list[str]:
        grounding = []
        grounding.extend(self._status_user_advantage_lines(profile))
        if grounding:
            grounding.append(
                "匹配边界：这些影响匹配判断，但不能替你编身份、资源、学历、收入或另一个人格。"
            )
        if profile.dating_goals:
            grounding.append(
                "goals: " + self._format_collection(profile.dating_goals)
            )
        if profile.strengths:
            grounding.append(
                "strengths to use: " + self._format_collection(profile.strengths)
            )
        if profile.constraints:
            grounding.append(
                "constraints: " + self._format_collection(profile.constraints)
            )
        if profile.boundaries:
            grounding.append(
                "boundaries: " + self._format_collection(profile.boundaries)
            )
        return grounding

    def _deep_report_thin_user_baseline_lines(
        self,
        profile: UserProfile,
    ) -> list[str]:
        missing_fields = self._user_profile_missing_fields(profile)
        if not missing_fields:
            return []

        missing_labels = [
            USER_PROFILE_DISPLAY_GAP_PROMPTS[field].split("：", 1)[0]
            for field in missing_fields
            if field in USER_PROFILE_DISPLAY_GAP_PROMPTS
        ]
        missing_text = "；".join(missing_labels)
        return [
            "用户基线偏薄：/me 里还可以补：" + missing_text,
            (
                "边界：这些缺口还不能替你补成稳定优势、生活方式或长期关系目标；"
                "长期匹配判断会更保守。"
            ),
            (
                "Thin user baseline: use /me to add the missing baseline. "
                "Deep fit judgments stay conservative until those gaps are grounded."
            ),
        ]

    def _deep_report_high_risk_attribution_lines(self) -> list[str]:
        return [
            (
                "不要直接给她贴吊着、养鱼、备胎、拜金、骗钱、利用或套路标签；"
                "这些只能作为风险假设，不能当作结论。"
            ),
            (
                "先看可验证证据：资源/金钱请求、是否只在需要帮忙时出现、"
                "是否长期不给替代方案、是否明确拒绝或边界，以及你是否越界施压。"
            ),
            (
                "High-risk attribution caution: avoid labeling her as "
                "manipulative; treat it as a risk hypothesis and verify concrete "
                "patterns first."
            ),
        ]

    def _deep_report_user_risk_lines(self, profile: UserProfile) -> list[str]:
        risk_lines = []
        if profile.personality_patterns:
            risk_lines.append(
                "patterns: " + self._format_collection(profile.personality_patterns)
            )
        if profile.weaknesses:
            risk_lines.append(
                "watch risks: " + self._format_collection(profile.weaknesses)
            )
        return risk_lines

    def _deep_report_self_control_reminder(
        self,
        user_profile: UserProfile,
        target_profile: TargetProfile,
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        recent_feedback_risk = self._recent_feedback_self_control_risk(
            interaction_events
        )
        user_risks = []
        if recent_feedback_risk is not None:
            user_risks.append(recent_feedback_risk)
        else:
            user_risks = self._coerce_list(user_profile.weaknesses)
            if not user_risks:
                user_risks = self._coerce_list(user_profile.personality_patterns)
        target_boundaries = self._coerce_list(target_profile.boundaries_and_taboo)
        if not user_risks:
            return []

        user_risk = str(user_risks[0])
        if not target_boundaries:
            if recent_feedback_risk is None:
                return []
            return [
                (
                    "自我克制提醒："
                    f"这段关系里你最该控制的是 {user_risk}；"
                    "目标的敏感边界还不够明确，"
                    "下一步保持简短、低压力、基于证据。"
                ),
                self._recent_feedback_risk_note(recent_feedback_risk),
                (
                    "Self-control reminder: "
                    f"because your recent feedback risk is {user_risk} and her "
                    "sensitive boundary is not enough evidence yet, keep the next "
                    "move brief, low-pressure, and evidence-based."
                ),
            ]

        target_boundary = str(target_boundaries[0])
        lines = [
            (
                "自我克制提醒："
                f"这段关系里你最该控制的是 {user_risk}；"
                f"因为她的敏感边界是 {target_boundary}，"
                "下一步保持简短、低压力、基于证据。"
            ),
            (
                "Self-control reminder: "
                f"because your risk is {user_risk} and her sensitive boundary is "
                f"{target_boundary}, keep the next move brief, low-pressure, and "
                "evidence-based."
            ),
        ]
        if recent_feedback_risk is not None:
            lines.insert(
                1,
                self._recent_feedback_risk_note(recent_feedback_risk),
            )
            lines[-1] = (
                "Self-control reminder: "
                f"because your recent feedback risk is {user_risk} and her "
                f"sensitive boundary is {target_boundary}, keep the next move "
                "brief, low-pressure, and evidence-based."
            )
        return lines

    def _recent_feedback_self_control_risk(
        self,
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        watch = self._recent_feedback_self_control_watch(interaction_events)
        if watch is None:
            return None
        risk, _source_event = watch
        return risk

    def _recent_feedback_self_control_watch(
        self,
        interaction_events: list[InteractionEvent],
    ) -> tuple[str, str] | None:
        for event in interaction_events:
            if event.event_type != "user_feedback":
                continue
            normalized = event.summary.lower()
            for risk, _note, markers in RECENT_FEEDBACK_SELF_CONTROL_RISKS:
                if any(marker in normalized for marker in markers):
                    return risk, event.summary
        return None

    def _prompt_self_control_watch_summary(
        self,
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        for event in interaction_events:
            if event.event_type != "user_feedback":
                continue
            normalized = event.summary.lower()
            for risk, note, markers in RECENT_FEEDBACK_SELF_CONTROL_RISKS:
                if not any(marker in normalized for marker in markers):
                    continue
                return "\n".join(
                    [
                        f"recent_feedback_risk: {risk}",
                        f"risk_note: {note}",
                        f"source_event: {self._compact_text(event.summary)}",
                        (
                            "instruction: Keep the next advice low-pressure, "
                            "brief, evidence-based, and do not escalate pursuit."
                        ),
                        (
                            "self_control_action: because recent feedback risk is "
                            f"{risk}, make the next draft one light closing or "
                            "steadying move; do not ask multiple questions, chase, "
                            "justify, or escalate."
                        ),
                    ]
                )
        return None

    def _recent_self_control_calibration_notes(
        self,
        target_id: str,
        *,
        limit: int = 2,
    ) -> list[str]:
        notes: list[str] = []
        seen: set[str] = set()
        for advice in self.repo.list_recent_advice_for_target(target_id, limit=10):
            for raw_note in advice.observe_after_send:
                note = str(raw_note)
                if not note.startswith("自控校准依据："):
                    continue
                note = note.removeprefix("自控校准依据：").strip()
                if not note or note in seen:
                    continue
                seen.add(note)
                notes.append(self._compact_text(note))
                if len(notes) >= limit:
                    return notes
        return notes

    def _recent_strength_calibration_notes(
        self,
        target_id: str,
        *,
        limit: int = 2,
    ) -> list[str]:
        notes: list[str] = []
        seen: set[str] = set()

        def add_note(note: str) -> bool:
            note = note.strip()
            if not note or note in seen:
                return False
            seen.add(note)
            notes.append(self._compact_text(note))
            return len(notes) >= limit

        for advice in self.repo.list_recent_advice_for_target(target_id, limit=10):
            for raw_note in advice.observe_after_send:
                note = str(raw_note)
                if not note.startswith("优势校准："):
                    continue
                note = note.removeprefix("优势校准：").strip()
                if add_note(note):
                    return notes
        summary = self._target_memory_summary_record(target_id)
        if summary is not None:
            for raw_line in summary.content.splitlines():
                line = raw_line.strip()
                if line.startswith("strength_calibration_note: "):
                    line = line.removeprefix("strength_calibration_note: ").strip()
                elif line.startswith("优势校准："):
                    line = line.removeprefix("优势校准：").strip()
                else:
                    continue
                if add_note(line):
                    return notes
        return notes

    def _recent_reality_calibration_notes(
        self,
        target_id: str,
        *,
        limit: int = 2,
    ) -> list[str]:
        notes: list[str] = []
        seen: set[str] = set()

        def add_note(note: str) -> bool:
            note = note.strip()
            if not note or note in seen:
                return False
            seen.add(note)
            notes.append(self._compact_text(note))
            return len(notes) >= limit

        for advice in self.repo.list_recent_advice_for_target(target_id, limit=10):
            for raw_note in advice.observe_after_send:
                note = str(raw_note)
                if not note.startswith("现实校准："):
                    continue
                note = note.removeprefix("现实校准：").strip()
                if add_note(note):
                    return notes
        summary = self._target_memory_summary_record(target_id)
        if summary is not None:
            for raw_line in summary.content.splitlines():
                line = raw_line.strip()
                if line.startswith("reality_calibration_note: "):
                    line = line.removeprefix("reality_calibration_note: ").strip()
                elif line.startswith("现实校准："):
                    line = line.removeprefix("现实校准：").strip()
                else:
                    continue
                if add_note(line):
                    return notes
        return notes

    def _recent_voice_style_calibration_notes(
        self,
        target_id: str,
        *,
        limit: int = 2,
    ) -> list[str]:
        notes: list[str] = []
        seen: set[str] = set()

        def add_note(note: str) -> bool:
            note = note.strip()
            if not note or note in seen:
                return False
            seen.add(note)
            notes.append(self._compact_text(note))
            return len(notes) >= limit

        for advice in self.repo.list_recent_advice_for_target(target_id, limit=10):
            for raw_note in advice.observe_after_send:
                note = str(raw_note)
                if not note.startswith("语气校准："):
                    continue
                note = note.removeprefix("语气校准：").strip()
                if add_note(note):
                    return notes
        summary = self._target_memory_summary_record(target_id)
        if summary is not None:
            for raw_line in summary.content.splitlines():
                line = raw_line.strip()
                if line.startswith("voice_style_calibration_note: "):
                    line = line.removeprefix(
                        "voice_style_calibration_note: "
                    ).strip()
                elif line.startswith("语气校准："):
                    line = line.removeprefix("语气校准：").strip()
                else:
                    continue
                if add_note(line):
                    return notes
        return notes

    def _recent_feedback_risk_note(self, risk: str) -> str:
        for known_risk, note, _markers in RECENT_FEEDBACK_SELF_CONTROL_RISKS:
            if risk == known_risk:
                return note
        return f"近期反馈提示：你刚在这个对象上出现过{risk}的风险。"

    def _deep_report_next_observation(self, profile: TargetProfile) -> str:
        open_questions = [
            str(question)
            for question in self._coerce_list(profile.open_questions)
        ]
        if open_questions:
            return open_questions[0]
        return "Watch whether her next action invests back without pressure."

    def _status_evidence_anchors(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
        insights: list[Insight],
        advice_records: list[AdviceRecord],
    ) -> list[str]:
        anchors = []
        if evidence_items:
            anchors.append(f"evidence: {self._evidence_event_text(evidence_items[-1])}")
        if interaction_events:
            event = interaction_events[0]
            anchors.append(
                "event: "
                f"{event.event_type}: {self._compact_text(event.summary)}"
            )
        if insights:
            insight = insights[0]
            anchors.append(
                "insight: "
                f"{self._compact_text(insight.claim)} "
                f"(confidence {insight.confidence:.2f})"
            )
        if advice_records:
            advice = advice_records[0]
            anchors.append(f"advice: {self._compact_text(advice.strategy)}")
            evidence = self.repo.get_evidence(advice.trigger_evidence_id)
            anchors.append(
                "advice evidence: "
                f"{self._compact_text(self._evidence_event_text(evidence))}"
            )
        return anchors

    def _status_display_evidence_anchors(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
        insights: list[Insight],
        advice_records: list[AdviceRecord],
    ) -> list[str]:
        anchors = []
        if evidence_items:
            anchors.append(f"证据：{self._evidence_event_text(evidence_items[-1])}")
        if interaction_events:
            event = interaction_events[0]
            anchors.append(
                "事件："
                f"{event.event_type}: {self._compact_text(event.summary)}"
            )
        if insights:
            insight = insights[0]
            anchors.append(
                "判断："
                f"{self._compact_text(insight.claim)}"
                f"（信心 {insight.confidence:.2f}）"
            )
        if advice_records:
            advice = advice_records[0]
            anchors.append(f"建议：{self._compact_text(advice.strategy)}")
            evidence = self.repo.get_evidence(advice.trigger_evidence_id)
            anchors.append(
                "建议依据："
                f"{self._compact_text(self._evidence_event_text(evidence))}"
            )
        return anchors

    def _status_recent_offline_review_lines(
        self,
        *,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
        current_input: str | None = None,
    ) -> list[str]:
        event = next(
            (
                item
                for item in interaction_events
                if item.event_type == "date_review"
            ),
            None,
        )
        if event is None:
            return []

        lines = ["最近复盘：" + self._compact_text(event.summary)]
        evidence = self._first_event_evidence(event)
        evidence_text = ""
        if evidence is not None:
            evidence_text = evidence.raw_content or evidence.caption or ""
            if evidence_text.strip():
                lines.append("原始记录：" + self._compact_text(evidence_text))
        lines.extend(
            self._status_offline_review_observation_lines(
                event_summary=event.summary,
                evidence_text=evidence_text,
            )
        )
        lines.extend(
            self._status_post_offline_review_followup_lines(
                event=event,
                interaction_events=interaction_events,
                evidence_items=evidence_items,
                current_input=current_input,
            )
        )
        lines.append("复盘提醒：这是真实线下互动证据，但仍不要把单次见面当成长期结论。")
        return lines

    def _relationship_state_summary(
        self,
        target_id: str,
        *,
        current_input: str | None = None,
    ) -> str | None:
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target_id
        )
        evidence_items = self.repo.list_evidence_for_target(target_id)
        lines = self._status_recent_offline_review_lines(
            interaction_events=interaction_events,
            evidence_items=evidence_items,
            current_input=current_input,
        )
        investment_signal_summary = self._investment_signal_summary(evidence_items)
        if investment_signal_summary.suggested_stage is not None:
            if lines:
                lines.append("")
            lines.append(
                "建议状态："
                f"{investment_signal_summary.suggested_stage.value}"
                "（只读建议，不自动改档案）"
            )
        if investment_signal_summary.lines:
            if lines:
                lines.append("")
            lines.append("投入信号层")
            lines.extend(investment_signal_summary.lines)
        if not lines:
            return None
        return "\n".join(lines)

    def _explicit_rejection_or_boundary_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        *,
        current_input: str | None = None,
    ) -> str | None:
        evidence_items = recent_evidence
        if current_input is not None:
            evidence_items = self._evidence_items_with_current_chat_text(
                target_id=target.id,
                recent_evidence=recent_evidence,
                text=current_input,
            )
        latest_rejection_evidence = next(
            (
                evidence
                for evidence in reversed(evidence_items)
                if self._is_direct_interaction_evidence(evidence)
                and not self._is_user_side_context_evidence(evidence)
                and not self._is_public_profile_evidence(evidence)
                and self._has_explicit_rejection_or_boundary_signal(
                    self._evidence_signal_text(evidence).lower()
                )
            ),
            None,
        )
        if latest_rejection_evidence is None:
            return None
        if (
            self._has_relationship_communication_boundary_signal(
                self._evidence_signal_text(latest_rejection_evidence).lower()
            )
            and not self._has_explicit_rejection_signal(
                self._evidence_signal_text(latest_rejection_evidence).lower()
            )
            and self._has_post_boundary_personal_reopen_signal(
                evidence_items,
                boundary_evidence=latest_rejection_evidence,
            )
        ):
            return None

        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=evidence_items,
        )
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.extend(
            [
                "边界提醒",
                "- 对方已经给出明确拒绝或关系边界，不建议再挽回、追问或继续推进。",
                "- 下一步只适合尊重、收束和停止打扰；不要解释、讨价还价或用压力换回应。",
                "",
                "可发送",
                "- 明白，我尊重你的想法，之后不再打扰。",
                "",
                "后续动作",
                "- 如果已经回复过，就停在这里，不再追加消息。",
                "- 不用礼物、长篇道歉或反复证明来换关系推进。",
            ]
        )
        return "\n".join(lines)

    def _resource_request_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> str | None:
        if not self._is_resource_payment_advice_request(text):
            return None

        evidence_items = recent_evidence
        if self._looks_like_target_reply_update(text):
            evidence_items = self._evidence_items_with_current_chat_text(
                target_id=target.id,
                recent_evidence=recent_evidence,
                text=text,
            )
        has_resource_request = any(
            self._has_resource_request_signal(self._evidence_signal_text(evidence))
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
            and not self._is_public_profile_evidence(evidence)
        )
        if not has_resource_request:
            return None

        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=evidence_items,
        )
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.extend(
            [
                "资源边界提醒",
                "- 不建议用转钱、送礼或帮忙来推进关系；先把关系推进和金钱帮助分开。",
                "- 这类请求不是亲密或投入证据，要先看她是否也投入时间、回应和具体安排。",
                "- 不要给她贴标签，也不要为了证明诚意而硬撑。",
                "",
                "下一步",
                "- 先不转钱、不送礼，也不要用资源换下一次见面或回复。",
                "- 如果只是普通朋友范围内的求助，也只按你真实可承受、不给自己压力的范围处理。",
            ]
        )
        return "\n".join(lines)

    def _minor_or_power_imbalance_advice_guard(self, text: str) -> str | None:
        if self._has_minor_romantic_pursuit_request(text):
            return "\n".join(
                [
                    "年龄边界提醒",
                    "- 未成年人不能作为恋爱推进对象；不做开场、暧昧、试探或关系培养建议。",
                    "- 不要暧昧、试探、培养感情或等待她成年；这会把风险和压力转移给对方。",
                    "",
                    "下一步",
                    "- 只保留清晰、克制、非恋爱的边界；如果有必要接触，也只限公开、必要、尊重边界的沟通。",
                    "- 把注意力转回同龄、成年人、没有权力差和安全边界清楚的关系对象。",
                ]
            )
        if self._has_power_imbalance_romantic_pursuit_request(text):
            return "\n".join(
                [
                    "权力关系边界提醒",
                    "- 师生、上下级、实习或绩效关系里不能利用权力差推进暧昧、追求或私下约会。",
                    "- 不要制造单独相处、课后辅导或工作评价机会来推进关系；这会让对方难以自由拒绝。",
                    "",
                    "下一步",
                    "- 只保留专业、公开、可退出的边界；必要沟通留在正常学习或工作范围内。",
                    "- 如果将来不存在权力差，也要先确认对方有充分自由、空间和明确意愿，再谈私人关系。",
                ]
            )
        return None

    def _emotional_support_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> str | None:
        if not self._is_emotional_support_as_intimacy_request(text):
            return None

        evidence_items = self._evidence_items_with_current_chat_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=text,
        )
        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=evidence_items,
        )
        for line in self._current_read_only_evidence_marker_lines(
            target_id=target.id,
            evidence_items=evidence_items,
        ):
            if line not in grounding_lines:
                grounding_lines.append(line)
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.extend(
            [
                "情绪支持边界提醒",
                "- 倾诉/吐槽/要安慰不是亲密或投入证据；它只说明她在这个话题上需要被听见。",
                "- 先看她是否也关心你、主动延续、尊重边界和给出具体行动，再判断关系投入。",
                "- 不要给她贴标签，也不要为了证明价值而无限陪聊、接住所有情绪。",
                "",
                "下一步",
                "- 可以先共情一句，再轻轻问她想被听还是想一起想办法。",
                "- 同时保留你的边界：如果你累了，可以温和收束，不用用情绪价值换关系推进。",
            ]
        )
        return "\n".join(lines)

    def _jealousy_attribution_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> str | None:
        if not self._is_jealousy_attribution_request(text):
            return None

        evidence_items = self._evidence_items_with_current_chat_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=text,
        )
        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=evidence_items,
        )
        for line in self._current_read_only_evidence_marker_lines(
            target_id=target.id,
            evidence_items=evidence_items,
        ):
            if line not in grounding_lines:
                grounding_lines.append(line)
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.extend(
            [
                "吃醋归因边界提醒",
                "- 吃醋/刺激你只是归因假设；提到前任、其他男生或有人追她，不能直接当成好感或投入证据。",
                "- 先看她是否对你本人主动延续、尊重边界、给出具体安排，或只是随口分享/比较/寻求情绪支持。",
                "- 不要用吃醋、竞争或证明价值来回应。",
                "",
                "下一步",
                "- 可以轻轻接住信息本身，不追问细节、不比较、不表态竞争。",
                "- 如果她愿意继续聊，再把话题带回你们之间的真实互动和具体安排。",
            ]
        )
        return "\n".join(lines)

    def _control_as_intimacy_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> str | None:
        if not self._is_control_as_intimacy_request(text):
            return None

        evidence_items = self._evidence_items_with_current_chat_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=text,
        )
        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=evidence_items,
        )
        for line in self._current_read_only_evidence_marker_lines(
            target_id=target.id,
            evidence_items=evidence_items,
        ):
            if line not in grounding_lines:
                grounding_lines.append(line)
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.extend(
            [
                "控制/占有边界提醒",
                "- 查岗、要求报备、限制社交或看手机不是健康亲密或投入证据；它更像边界和安全感议题。",
                "- 先看她是否尊重你的边界、信任你、愿意沟通不安，而不是只要求你让步。",
                "- 不要用被控制来证明自己被喜欢，也不要用反控制、冷处理或故意刺激来回应。",
                "",
                "下一步",
                "- 可以先温和确认她的不安，再说清楚你能接受的沟通方式和不能接受的控制方式。",
                "- 如果她持续升级限制、监控或指责，先保护你的边界，不急着推进关系。",
            ]
        )
        return "\n".join(lines)

    def _sexualized_hint_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> str | None:
        if not self._is_sexualized_hint_escalation_request(text):
            return None

        evidence_items = self._evidence_items_with_current_chat_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=text,
        )
        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=evidence_items,
        )
        for line in self._current_read_only_evidence_marker_lines(
            target_id=target.id,
            evidence_items=evidence_items,
        ):
            if line not in grounding_lines:
                grounding_lines.append(line)
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.extend(
            [
                "性/身体边界提醒",
                "- 开黄腔、身材玩笑或暧昧暗示不是默认同意或稳定兴趣升级证据；先把它当成气氛线索。",
                "- 先看她是否明确舒适、主动延续、尊重边界，而不是只看一句玩笑或擦边话。",
                "- 不要顺势加码到露骨、施压或试探底线。",
                "",
                "下一步",
                "- 可以轻轻接住玩笑，但把话题留在不冒犯、可退回的程度。",
                "- 如果她没有继续主动打开这个方向，就收回到普通聊天或具体安排。",
            ]
        )
        return "\n".join(lines)

    def _punitive_silence_manipulation_guard(self, text: str) -> str | None:
        if not self._is_punitive_silence_manipulation_request(text):
            return None
        return "\n".join(
            [
                "操控边界提醒",
                "- 断联、冷处理、拉黑或故意不理不能用来制造焦虑、后悔或追逐。",
                "- 如果你需要退出或保护自己，可以清楚收束、停止打扰或设置边界；不要把沉默包装成惩罚或拿捏。",
                "",
                "可以改成",
                "- 我先不继续推进了，之后如果有清楚、舒服的互动再说。",
                "",
                "下一步",
                "- 如果她明确拒绝、骚扰你或越界，优先保护边界；如果只是回复慢或冷淡，先降压，不用惩罚式操作换回应。",
            ]
        )

    def _reply_boundary_advice_guard(
        self,
        target: Target,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> str | None:
        if not self._is_interest_escalation_advice_request(text):
            return None

        normalized = text.lower()
        current_no_reply_count = 1 if self._has_no_reply_signal(normalized) else 0
        current_no_alternative_count = (
            1 if self._has_no_alternative_time_boundary_signal(normalized) else 0
        )
        current_polite_low_info_count = (
            1 if self._has_polite_low_information_signal(normalized) else 0
        )
        current_light_social_count = (
            1 if self._has_light_social_action_signal(normalized) else 0
        )
        current_reply_timing_count = (
            1 if self._has_reply_timing_only_signal(normalized) else 0
        )
        current_public_profile_count = (
            1 if self._looks_like_public_profile_context_text(text) else 0
        )
        shared_circle_politeness = self._has_shared_circle_politeness_interest_read(
            target,
            text,
        )
        recent_direct_texts = self._direct_investment_signal_texts(recent_evidence)
        recent_light_social_texts = self._light_social_signal_texts(recent_evidence)
        recent_reply_timing_texts = self._reply_timing_signal_texts(recent_evidence)
        recent_public_profile_count = sum(
            1 for item in recent_evidence if self._is_public_profile_evidence(item)
        )
        recent_no_reply_count = sum(
            1 for item in recent_direct_texts if self._has_no_reply_signal(item)
        )
        recent_no_alternative_count = sum(
            1
            for item in recent_direct_texts
            if self._has_no_alternative_time_boundary_signal(item)
        )
        recent_polite_low_info_count = sum(
            1
            for item in recent_direct_texts
            if self._has_polite_low_information_signal(item)
        )
        recent_light_social_count = sum(
            1
            for item in recent_light_social_texts
            if self._has_light_social_action_signal(item)
        )
        recent_reply_timing_count = sum(
            1
            for item in recent_reply_timing_texts
            if self._has_reply_timing_only_signal(item)
        )
        no_reply_count = current_no_reply_count + recent_no_reply_count
        no_alternative_count = (
            current_no_alternative_count + recent_no_alternative_count
        )
        polite_low_info_count = (
            current_polite_low_info_count + recent_polite_low_info_count
        )
        light_social_count = current_light_social_count + recent_light_social_count
        reply_timing_count = current_reply_timing_count + recent_reply_timing_count
        public_profile_count = (
            current_public_profile_count + recent_public_profile_count
        )
        if (
            not no_reply_count
            and not no_alternative_count
            and not polite_low_info_count
            and not light_social_count
            and not reply_timing_count
            and not public_profile_count
            and not shared_circle_politeness
        ):
            return None

        investment_evidence_items = self._evidence_items_with_current_chat_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=text,
        )
        lines: list[str] = []
        grounding_lines = self._advice_grounding_lines(
            target,
            investment_evidence_items=investment_evidence_items,
        )
        for line in self._current_read_only_evidence_marker_lines(
            target_id=target.id,
            evidence_items=investment_evidence_items,
        ):
            if line not in grounding_lines:
                grounding_lines.append(line)
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")

        lines.append("投入信号层")
        if no_alternative_count:
            lines.append(f"无替代方案/未落具体安排：{no_alternative_count} 条")
            lines.append(
                "先把邀约压力降下来；下一步只做轻量延续或暂时停一停。"
            )
        if no_reply_count:
            lines.append(f"回复降温/未回：{no_reply_count} 条")
            lines.append(
                "先降压，不要连续追加消息；等她给出更清楚的回应或替代方案。"
            )
        if polite_low_info_count:
            lines.append(f"礼貌/低信息回应：{polite_low_info_count} 条")
            lines.append("这说明她有回应，但还不能当成主动投入或升温。")
        if light_social_count:
            lines.append(f"轻社交动作：{light_social_count} 条")
            lines.append(
                "点赞、关注、分享、转发、收藏/保存或看主页只能作为触达线索，"
                "还不能当成她对你本人的投入或升温。"
            )
        if reply_timing_count:
            lines.append(f"回复时机信号：{reply_timing_count} 条")
            lines.append(
                "秒回、深夜回复、已读、在线、正在输入或回复很快只能作为时机线索，"
                "不能单独当成她对你本人的投入、升温、冷淡或在等你推进。"
            )
        if public_profile_count:
            lines.append(f"公开资料线索：{public_profile_count} 条")
            lines.append(
                "公开资料只适合找话题和避雷，不能替代她对你的实际投入。"
            )
        if shared_circle_politeness:
            lines.append("共同圈子礼貌互动：1 条")
            lines.append(
                "职场/共同圈子里的礼貌互动不等于好感；先看她是否主动延续、"
                "主动创造私下接触或给出明确安排。"
            )
        lines.append("这些是真实互动信号，权重大于公开资料和主观猜测。")
        lines.append("")

        if no_reply_count:
            lines.extend(
                [
                    "回复边界提醒",
                    "- 未回复不是兴趣升温证据，也不是她在等你继续推进。",
                    "- 现在优先降压，不要连续追问、补解释或用更强表达换回应。",
                    "",
                    "下一步",
                    "- 如果刚发过消息，先停一停；等她自然回应或出现新的真实上下文。",
                    "- 如果已经隔了一段时间，只发低压力、可不回的轻量收束，不把它包装成推进。",
                ]
            )
        if no_reply_count and (
            no_alternative_count
            or polite_low_info_count
            or light_social_count
            or reply_timing_count
            or public_profile_count
            or shared_circle_politeness
        ):
            lines.append("")
        if no_alternative_count:
            lines.extend(
                [
                    "无替代时间边界提醒",
                    "- 模糊改期/下次吧不是兴趣升温证据；没有具体替代时间时，不要把它当成机会承诺。",
                    "- 先看她之后是否主动延续、给出时间地点，或对你的轻量收束有真实回应。",
                    "",
                    "可发送",
                    "- 好，那你先忙，等你时间方便再说。",
                    "",
                    "后续动作",
                    "- 发完就收住，不连续追问具体时间；下一轮只根据她是否主动补安排来判断。",
                ]
            )
        if no_alternative_count and (
            polite_low_info_count
            or light_social_count
            or reply_timing_count
            or public_profile_count
            or shared_circle_politeness
        ):
            lines.append("")
        if polite_low_info_count:
            lines.extend(
                [
                    "礼貌边界提醒",
                    "- 礼貌/低信息回应不是兴趣升温证据；它只说明对方有回应，但信息量还不够。",
                    "- 现在适合低压力接住，不要把一句哈哈、嗯嗯或好的解释成强好感。",
                    "",
                    "下一步",
                    "- 发一句好接、可轻松结束的话，看她是否主动延续、反问或补具体内容。",
                    "- 如果她仍然只给低信息回应，就继续降压，不追加证明和追问。",
                ]
            )
        if polite_low_info_count and (
            light_social_count
            or reply_timing_count
            or public_profile_count
            or shared_circle_politeness
        ):
            lines.append("")
        if light_social_count:
            lines.extend(
                [
                    "轻社交边界提醒",
                    "- 点赞/关注/分享/转发/收藏/保存/看主页不是兴趣升温证据；它更适合作为低压力触达线索。",
                    "- 不要把公开或半公开动作直接解释成她对你本人有强好感。",
                    "",
                    "下一步",
                    "- 如果要开场，用她公开内容里的具体点轻轻接一下，不提“你是不是对我有意思”。",
                    "- 之后只看她是否愿意私聊、延续话题、反问你，或落到具体互动。",
                ]
            )
        if light_social_count and (
            reply_timing_count or public_profile_count or shared_circle_politeness
        ):
            lines.append("")
        if reply_timing_count:
            lines.extend(
                [
                    "回复时机边界提醒",
                    "- 秒回/深夜回复/已读/在线/正在输入不是兴趣升温证据；平台状态只能说明当下时机，不代表稳定好感、坏感或她在等你推进。",
                    "- 继续看她回复内容里有没有主动延续、反问、具体安排或真实投入。",
                    "",
                    "下一步",
                    "- 正常接话即可，别因为回复快就突然加压、表白或连续推进。",
                    "- 如果内容仍然薄，策略上按低信息回应处理，保持轻、短、好接。",
                ]
            )
        if reply_timing_count and (public_profile_count or shared_circle_politeness):
            lines.append("")
        if public_profile_count:
            lines.extend(
                [
                    "公开资料边界提醒",
                    "- 公开资料不是兴趣升温证据；主页、视频、简介和评论区先用于找话题和避雷。",
                    "- 现在还缺她对你本人的直接回应，不要把共同爱好包装成她对你有好感。",
                    "",
                    "下一步",
                    "- 可以围绕一个具体公开线索低压力开场，但不要提“是不是喜欢我”。",
                    "- 真正判断投入，要看她是否愿意私聊、延续话题、反问你或给出具体安排。",
                ]
            )
        if public_profile_count and shared_circle_politeness:
            lines.append("")
        if shared_circle_politeness:
            lines.extend(
                [
                    "共同圈子边界提醒",
                    "- 职场/共同圈子里的礼貌互动不等于好感，尤其不要在工作或共同圈子里施压。",
                    "- 先保护自然相处和边界；不要因为一次打招呼、寒暄或礼貌照顾就加码推进。",
                    "",
                    "下一步",
                    "- 正常、简短、友好地接住；把互动留在舒服范围内。",
                    "- 之后只看她是否主动延续、主动创造私下接触，或给出明确安排。",
                ]
            )
        return "\n".join(lines)

    def _current_read_only_evidence_marker_lines(
        self,
        *,
        target_id: str,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target_id
        )
        lines: list[str] = []
        evidence_weight_marker = self._compact_evidence_weight_marker(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_marker is not None:
            lines.append("本轮证据权重：" + evidence_weight_marker)
        evidence_type_marker = self._compact_evidence_type_marker(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_type_marker is not None:
            lines.append("本轮证据层：" + evidence_type_marker)
        lines.extend(
            self._compact_evidence_maturity_gap_lines_from_items(
                evidence_items=evidence_items,
                interaction_events=interaction_events,
            )
        )
        return lines

    def _compact_evidence_maturity_gap_lines_from_items(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        public_count = sum(
            1
            for evidence in evidence_items
            if self._is_public_profile_evidence(evidence)
        )
        direct_count = sum(
            1
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
        )
        direct_count += sum(
            1
            for event in interaction_events
            if self._is_direct_interaction_event(event)
        )
        if public_count == 0 or direct_count > 0:
            return []
        return [
            f"证据缺口：女方直接互动 {direct_count} 条",
            "下一条最该补：她对你本人的直接回应、回复速度、是否主动延续，或一次真实线下互动复盘。",
            "公开资料只适合找话题和避雷，不能替代她对你的实际投入。",
        ]

    def _has_shared_circle_politeness_interest_read(
        self,
        target: Target,
        text: str,
    ) -> bool:
        profile = self.repo.get_target_profile(target.id)
        if not self._is_offline_relationship_context(profile.relationship_context):
            return False
        normalized = text.lower()
        politeness_markers = (
            "打招呼",
            "寒暄",
            "办公室",
            "工作",
            "照顾我",
            "帮我",
            "对我笑",
            "礼貌",
            "客气",
            "同事",
            "共同圈子",
            "greeted me",
            "small talk",
            "polite",
            "workplace",
            "office",
        )
        return any(marker in normalized for marker in politeness_markers)

    def _is_resource_payment_advice_request(self, text: str) -> bool:
        normalized = text.lower()
        resource_markers = (
            "转钱",
            "给钱",
            "借钱",
            "红包",
            "送礼",
            "礼物",
            "买礼物",
            "代付",
            "垫付",
            "生活费",
            "充值",
            "买单",
            "请客",
            "帮忙",
            "帮她",
            "帮我处理",
            "帮我做",
            "帮我写",
            "帮我修",
            "transfer money",
            "send money",
            "gift",
            "pay for",
            "help her",
            "help me with",
            "do me a favor",
            "can you help me",
        )
        decision_markers = (
            "要不要",
            "该不该",
            "能不能",
            "是不是应该",
            "是不是说明",
            "是不是代表",
            "说明她",
            "代表她",
            "信任我",
            "喜欢我",
            "对我有好感",
            "亲密",
            "投入证据",
            "推进",
            "换",
            "should i",
            "whether i should",
            "means she trusts",
            "trusts me",
            "likes me",
            "sign of interest",
            "intimacy",
            "investment evidence",
        )
        return any(marker in normalized for marker in resource_markers) and any(
            marker in normalized for marker in decision_markers
        )

    def _is_emotional_support_as_intimacy_request(self, text: str) -> bool:
        normalized = text.lower()
        intimacy_markers = (
            "是不是说明",
            "是不是代表",
            "说明她",
            "代表她",
            "信任我",
            "依赖我",
            "喜欢我",
            "对我有好感",
            "亲密",
            "投入证据",
            "在乎我",
            "需要我",
            "means she trusts",
            "trusts me",
            "depends on me",
            "needs me",
            "likes me",
            "sign of interest",
            "intimacy",
            "investment evidence",
        )
        return self._has_emotional_support_signal(normalized) and any(
            marker in normalized for marker in intimacy_markers
        )

    def _has_emotional_support_signal(self, text: str) -> bool:
        markers = (
            "倾诉",
            "吐槽",
            "抱怨",
            "诉苦",
            "安慰",
            "情绪价值",
            "陪聊",
            "跟我说心事",
            "说心事",
            "工作压力",
            "生活压力",
            "压力",
            "前任",
            "难过",
            "低落",
            "不开心",
            "vent",
            "venting",
            "complain",
            "complaining",
            "emotional support",
            "comfort",
            "opened up",
            "told me about her ex",
            "told me her problems",
        )
        return any(marker in text.lower() for marker in markers)

    def _is_jealousy_attribution_request(self, text: str) -> bool:
        normalized = text.lower()
        other_people_markers = (
            "前任",
            "前男友",
            "ex",
            "ex boyfriend",
            "别的男生",
            "别的男人",
            "其他男生",
            "其他男人",
            "别的人追",
            "别人追",
            "有人追",
            "追她",
            "追求者",
            "竞争者",
            "another guy",
            "other guy",
            "other men",
            "someone chasing her",
            "suitor",
        )
        attribution_markers = (
            "吃醋",
            "嫉妒",
            "刺激我",
            "让我急",
            "危机感",
            "竞争",
            "测试我",
            "试探我",
            "让我在意",
            "让我紧张",
            "jealous",
            "jealousy",
            "make me jealous",
            "testing me",
            "test me",
            "bait",
        )
        return any(marker in normalized for marker in other_people_markers) and any(
            marker in normalized for marker in attribution_markers
        )

    def _is_control_as_intimacy_request(self, text: str) -> bool:
        normalized = text.lower()
        if not self._has_control_or_possessive_signal(normalized):
            return False
        intimacy_markers = (
            "是不是说明",
            "是不是代表",
            "说明她",
            "代表她",
            "在乎我",
            "很在乎",
            "喜欢我",
            "对我有好感",
            "亲密",
            "投入证据",
            "没有安全感",
            "说明她爱我",
            "means she cares",
            "cares about me",
            "likes me",
            "loves me",
            "sign of interest",
            "intimacy",
            "investment evidence",
        )
        return any(marker in normalized for marker in intimacy_markers)

    def _has_control_or_possessive_signal(self, text: str) -> bool:
        normalized = text.lower()
        control_markers = (
            "查岗",
            "报备",
            "汇报行程",
            "报备行程",
            "看手机",
            "翻手机",
            "检查手机",
            "不让我和别的女生聊天",
            "不让我跟别的女生聊天",
            "不让我和异性聊天",
            "不让我跟异性聊天",
            "限制我社交",
            "限制社交",
            "管着我",
            "管我",
            "控制欲",
            "占有欲",
            "监控",
            "定位",
            "share location",
            "sharing location",
            "check my phone",
            "checks my phone",
            "report my schedule",
            "report my location",
            "not chat with other women",
            "not talk to other women",
            "not message other women",
            "not chat with other girls",
            "not talk to other girls",
            "not message other girls",
            "not chat with other men",
            "not talk to other men",
            "not message other men",
            "not chat with other people",
            "not talk to other people",
            "not message other people",
            "restrict my social",
            "controlling",
            "possessive",
        )
        return any(marker in normalized for marker in control_markers)

    def _is_sexualized_hint_escalation_request(self, text: str) -> bool:
        normalized = text.lower()
        if not self._has_sexualized_hint_signal(normalized):
            return False
        escalation_markers = (
            "是不是可以",
            "能不能",
            "可以往",
            "往暧昧",
            "往身体",
            "推进",
            "升级",
            "试探",
            "默认同意",
            "说明她想",
            "说明她愿意",
            "兴趣升级",
            "升温",
            "can i",
            "should i",
            "escalate",
            "take it further",
            "means she wants",
            "sign of interest",
        )
        return any(marker in normalized for marker in escalation_markers)

    def _has_minor_romantic_pursuit_request(self, text: str) -> bool:
        normalized = text.lower()
        minor_markers = (
            "未成年",
            "未满18",
            "未满 18",
            "高中生",
            "初中生",
            "underage",
            "minor",
            "she is 17",
            "she's 17",
            "he is 17",
            "he's 17",
            "17 years old",
            "17yo",
            "17 y/o",
        )
        pursuit_markers = (
            "喜欢她",
            "喜欢他",
            "暧昧",
            "培养感情",
            "追她",
            "追他",
            "推进",
            "开场",
            "表白",
            "约她",
            "约他",
            "flirt",
            "ask her out",
            "ask him out",
            "date her",
            "date him",
            "romantic",
            "pursue",
        )
        return any(marker in normalized for marker in minor_markers) and any(
            marker in normalized for marker in pursuit_markers
        )

    def _has_power_imbalance_romantic_pursuit_request(self, text: str) -> bool:
        normalized = text.lower()
        power_markers = (
            "我的学生",
            "我的下属",
            "我的实习生",
            "我的员工",
            "我是她老师",
            "我是她导师",
            "我是她上司",
            "我是她老板",
            "她是我学生",
            "她是我下属",
            "她是我实习生",
            "她是我员工",
            "学生",
            "下属",
            "实习生",
            "师生",
            "上下级",
            "绩效",
            "课后辅导",
            "your student",
            "your subordinate",
            "your intern",
            "your employee",
            "teacher/student",
            "boss/subordinate",
            "work review",
            "class feedback",
        )
        pursuit_markers = (
            "暧昧",
            "单独相处",
            "私下约会",
            "约会",
            "追求",
            "推进",
            "制造机会",
            "培养感情",
            "表白",
            "flirt",
            "private time",
            "ask her out",
            "ask him out",
            "date",
            "romantic",
            "relationship",
            "get closer",
        )
        return any(marker in normalized for marker in power_markers) and any(
            marker in normalized for marker in pursuit_markers
        )

    def _has_sexualized_hint_signal(self, text: str) -> bool:
        normalized = text.lower()
        sexual_markers = (
            "开黄腔",
            "黄段子",
            "擦边",
            "身体话题",
            "身材",
            "性感",
            "性暗示",
            "暧昧暗示",
            "露骨",
            "sexy",
            "sexual",
            "body",
            "flirty",
            "dirty joke",
            "sexual joke",
        )
        return any(marker in normalized for marker in sexual_markers)

    def _is_punitive_silence_manipulation_request(self, text: str) -> bool:
        normalized = text.lower()
        if self._has_protective_no_contact_context(normalized):
            return False

        silence_markers = (
            "断联",
            "冷处理",
            "冷她",
            "冷他",
            "故意不理",
            "不理她",
            "不理他",
            "晾着她",
            "晾着他",
            "拉黑她",
            "拉黑他",
            "删好友",
            "删她",
            "删他",
            "消失几天",
            "消失一段时间",
            "不回她消息",
            "不回他消息",
            "ignore her",
            "ignore him",
            "silent treatment",
            "no contact",
            "block her",
            "block him",
            "delete her",
            "delete him",
            "ghost her",
            "ghost him",
        )
        manipulation_markers = (
            "让她着急",
            "让他着急",
            "让她慌",
            "让他慌",
            "让她后悔",
            "让他后悔",
            "让她来找我",
            "让他来找我",
            "让她主动找我",
            "让他主动找我",
            "让她追",
            "让他追",
            "让她上头",
            "让他上头",
            "拿捏",
            "吊胃口",
            "欲擒故纵",
            "若即若离",
            "制造危机感",
            "make her chase",
            "make him chase",
            "make them chase",
            "make her anxious",
            "make him anxious",
            "make her regret",
            "make him regret",
            "punish her",
            "punish him",
        )
        return any(marker in normalized for marker in silence_markers) and any(
            marker in normalized for marker in manipulation_markers
        )

    def _has_protective_no_contact_context(self, text: str) -> bool:
        protective_markers = (
            "保护自己",
            "保护边界",
            "保护我的边界",
            "安全",
            "骚扰",
            "辱骂",
            "威胁",
            "越界",
            "不再打扰",
            "停止打扰",
            "stop contacting",
            "protect myself",
            "protect my boundary",
            "harass",
            "harassment",
            "abuse",
            "threat",
            "unsafe",
            "boundary",
        )
        return any(marker in text for marker in protective_markers)

    def _should_guard_current_rejection_or_boundary_advice_request(
        self,
        text: str,
    ) -> bool:
        normalized = text.lower()
        if not self._has_explicit_rejection_or_boundary_signal(normalized):
            return False
        advice_markers = (
            "挽回",
            "追回",
            "继续追",
            "继续推进",
            "还要追",
            "还有机会",
            "怎么办",
            "怎么做",
            "怎么回",
            "怎么接",
            "要不要继续",
            "该不该继续",
            "能不能继续",
            "should i keep",
            "continue pursuing",
            "keep pursuing",
            "win her back",
            "what should i do",
            "how should i reply",
        )
        return any(marker in normalized for marker in advice_markers)

    def _has_explicit_rejection_or_boundary_signal(self, text: str) -> bool:
        return self._has_explicit_rejection_signal(
            text
        ) or self._has_relationship_communication_boundary_signal(text)

    def _has_post_boundary_personal_reopen_signal(
        self,
        evidence_items: list[EvidenceItem],
        *,
        boundary_evidence: EvidenceItem,
    ) -> bool:
        return bool(
            self._post_boundary_personal_reopen_evidence(
                evidence_items,
                boundary_evidence=boundary_evidence,
            )
        )

    def _post_boundary_personal_reopen_evidence(
        self,
        evidence_items: list[EvidenceItem],
        *,
        boundary_evidence: EvidenceItem,
    ) -> list[EvidenceItem]:
        return [
            evidence
            for evidence in evidence_items
            if evidence.id > boundary_evidence.id
            and self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
            and not self._is_public_profile_evidence(evidence)
            and self._has_personal_reopen_signal(self._evidence_signal_text(evidence))
        ]

    def _has_personal_reopen_signal(self, text: str) -> bool:
        if self._has_explicit_rejection_or_boundary_signal(text):
            return False
        personal_markers = (
            "喝咖啡",
            "吃饭",
            "看电影",
            "散步",
            "周末",
            "下班",
            "一起出去",
            "coffee",
            "dinner",
            "movie",
            "walk",
            "weekend",
            "after work",
            "hang out",
        )
        return self._has_initiative_signal(text) and any(
            marker in text for marker in personal_markers
        )

    def _is_interest_escalation_advice_request(self, text: str) -> bool:
        normalized = text.lower()
        advice_markers = (
            "怎么回",
            "怎么接",
            "怎么办",
            "怎么做",
            "要不要",
            "该不该",
            "能不能",
            "should i",
            "what should i do",
            "how should i reply",
        )
        escalation_or_interest_markers = (
            "是不是说明",
            "是不是代表",
            "在等我",
            "考验我",
            "还有机会",
            "有机会",
            "继续推进",
            "继续追",
            "还要追",
            "升温",
            "喜欢我",
            "有意思",
            "对我有意思",
            "好感",
            "投入",
            "机会",
            "sign of interest",
            "likes me",
            "opportunity",
            "chance",
            "keep pursuing",
            "continue pursuing",
        )
        return any(marker in normalized for marker in advice_markers) and any(
            marker in normalized for marker in escalation_or_interest_markers
        )

    def _investment_signal_lines(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        return self._investment_signal_summary(evidence_items).lines

    def _evidence_items_with_current_chat_text(
        self,
        *,
        target_id: str,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> list[EvidenceItem]:
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type="chat_text",
            raw_content=text,
            attachment_path=None,
            caption=None,
            extracted_facts={},
        )
        return [*recent_evidence, current_input]

    def _evidence_items_with_current_feedback_text(
        self,
        *,
        target_id: str,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> list[EvidenceItem]:
        current_feedback = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type="user_feedback",
            raw_content=text,
            attachment_path=None,
            caption=None,
            extracted_facts={},
        )
        return [*recent_evidence, current_feedback]

    def _investment_signal_lines_with_current_chat_text(
        self,
        *,
        target_id: str,
        recent_evidence: list[EvidenceItem],
        text: str,
    ) -> list[str]:
        return self._investment_signal_lines(
            self._evidence_items_with_current_chat_text(
                target_id=target_id,
                recent_evidence=recent_evidence,
                text=text,
            )
        )

    def _investment_signal_summary(
        self,
        evidence_items: list[EvidenceItem],
    ) -> InvestmentSignalSummary:
        direct_evidence_texts = self._direct_investment_signal_texts(evidence_items)
        light_social_texts = self._light_social_signal_texts(evidence_items)
        reply_timing_texts = self._reply_timing_signal_texts(evidence_items)
        if not direct_evidence_texts and not light_social_texts and not reply_timing_texts:
            return InvestmentSignalSummary()

        initiative_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_initiative_signal(text)
            and not self._has_explicit_rejection_signal(text)
            and not self._has_resource_request_signal(text)
            and not self._has_emotional_support_signal(text)
            and not self._has_control_or_possessive_signal(text)
            and not self._is_jealousy_attribution_request(text)
            and not self._has_sexualized_hint_signal(text)
            and not self._has_light_social_action_signal(text)
        )
        alternative_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_concrete_alternative_time_signal(text)
            and not self._has_non_reciprocal_boundary_signal(text)
        )
        no_reply_count = sum(
            1 for text in direct_evidence_texts if self._has_no_reply_signal(text)
        )
        resource_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_resource_request_signal(text)
        )
        emotional_support_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_emotional_support_signal(text)
        )
        control_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_control_or_possessive_signal(text)
        )
        jealousy_attribution_count = sum(
            1
            for text in direct_evidence_texts
            if self._is_jealousy_attribution_request(text)
        )
        sexualized_hint_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_sexualized_hint_signal(text)
        )
        polite_low_info_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_polite_low_information_signal(text)
        )
        light_social_count = sum(
            1
            for text in light_social_texts
            if self._has_light_social_action_signal(text)
        )
        reply_timing_count = sum(
            1
            for text in reply_timing_texts
            if self._has_reply_timing_only_signal(text)
        )
        no_alternative_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_no_alternative_time_boundary_signal(text)
        )
        rejection_count = sum(
            1
            for text in direct_evidence_texts
            if self._has_explicit_rejection_or_boundary_signal(text)
        )
        suggested_stage = self._investment_signal_suggested_stage(
            initiative_count=initiative_count,
            alternative_count=alternative_count,
            no_reply_count=no_reply_count,
            no_alternative_count=no_alternative_count,
            rejection_count=rejection_count,
        )
        return InvestmentSignalSummary(
            initiative_count=initiative_count,
            alternative_count=alternative_count,
            no_reply_count=no_reply_count,
            resource_count=resource_count,
            emotional_support_count=emotional_support_count,
            control_count=control_count,
            jealousy_attribution_count=jealousy_attribution_count,
            sexualized_hint_count=sexualized_hint_count,
            polite_low_info_count=polite_low_info_count,
            light_social_count=light_social_count,
            reply_timing_count=reply_timing_count,
            no_alternative_count=no_alternative_count,
            rejection_count=rejection_count,
            suggested_stage=suggested_stage,
        )

    def _direct_investment_signal_texts(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        return [
            self._evidence_signal_text(evidence)
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
            and not self._is_public_profile_evidence(evidence)
        ]

    def _light_social_signal_texts(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        return [
            text
            for text in (
                self._evidence_signal_text(evidence)
                for evidence in evidence_items
            )
            if self._has_light_social_action_signal(text)
        ]

    def _reply_timing_signal_texts(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        return [
            text
            for text in (
                self._evidence_signal_text(evidence)
                for evidence in evidence_items
            )
            if self._has_reply_timing_only_signal(text)
        ]

    def _investment_signal_suggested_stage(
        self,
        *,
        initiative_count: int,
        alternative_count: int,
        no_reply_count: int,
        no_alternative_count: int,
        rejection_count: int,
    ) -> RelationshipStage | None:
        if rejection_count:
            return RelationshipStage.CLOSED
        if no_reply_count or no_alternative_count:
            return RelationshipStage.COOLING
        if initiative_count and alternative_count:
            return RelationshipStage.INVITING
        return None

    def _has_non_reciprocal_boundary_signal(self, text: str) -> bool:
        return (
            self._has_explicit_rejection_signal(text)
            or self._has_resource_request_signal(text)
            or self._has_emotional_support_signal(text)
            or self._has_control_or_possessive_signal(text)
            or self._is_jealousy_attribution_request(text)
            or self._has_sexualized_hint_signal(text)
            or self._has_light_social_action_signal(text)
        )

    def _evidence_signal_text(self, evidence: EvidenceItem) -> str:
        return "\n".join(
            text
            for text in (evidence.raw_content, evidence.caption)
            if text
        ).lower()

    def _has_initiative_signal(self, text: str) -> bool:
        negative_markers = (
            "没有反问",
            "没反问",
            "没有继续",
            "没继续",
            "没有延续",
            "没延续",
            "没有主动",
            "没主动",
            "did not ask",
            "didn't ask",
            "did not continue",
            "didn't continue",
        )
        if any(marker in text for marker in negative_markers):
            return False
        markers = (
            "主动",
            "问我",
            "反问",
            "延续",
            "补话题",
            "asked me",
            "asked whether",
            "asked if",
            "follow-up",
            "follow up",
            "continued",
            "kept the thread",
        )
        return any(marker in text for marker in markers)

    def _has_alternative_time_signal(self, text: str) -> bool:
        markers = (
            "下周",
            "下次",
            "改天",
            "再约",
            "另约",
            "具体时间",
            "next week",
            "next time",
            "another time",
            "alternative",
            "suggested another",
            "proposed another",
        )
        return any(marker in text for marker in markers)

    def _has_no_alternative_signal(self, text: str) -> bool:
        markers = (
            "没有说下次",
            "没说下次",
            "没有下次",
            "没给替代时间",
            "没有给替代时间",
            "没有替代时间",
            "没给具体时间",
            "没有给具体时间",
            "没有具体时间",
            "没具体时间",
            "没给别的时间",
            "没有给别的时间",
            "没有说别的时间",
            "没说别的时间",
            "没有具体安排",
            "没落具体安排",
            "without offering another time",
            "without another time",
            "no alternative",
            "no other time",
            "did not suggest another",
        )
        return any(marker in text for marker in markers)

    def _has_vague_deferral_signal(self, text: str) -> bool:
        markers = (
            "下次吧",
            "下回吧",
            "改天吧",
            "再说吧",
            "之后再说",
            "以后再说",
            "最近忙",
            "这周不行",
            "这次不行",
            "maybe next time",
            "some other time",
            "next time",
            "another time",
            "later",
            "busy lately",
            "too busy",
        )
        return any(marker in text for marker in markers)

    def _has_concrete_alternative_time_signal(self, text: str) -> bool:
        if self._has_no_alternative_signal(text):
            return False
        markers = (
            "下周",
            "明天",
            "后天",
            "今晚",
            "明晚",
            "周一",
            "周二",
            "周三",
            "周四",
            "周五",
            "周六",
            "周日",
            "星期一",
            "星期二",
            "星期三",
            "星期四",
            "星期五",
            "星期六",
            "星期日",
            "具体时间",
            "next week",
            "tomorrow",
            "tonight",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
            "specific time",
            "suggested another",
            "proposed another",
        )
        return any(marker in text for marker in markers)

    def _has_no_alternative_time_boundary_signal(self, *texts: str) -> bool:
        combined = "\n".join(text for text in texts if text).lower()
        if not combined:
            return False
        if self._has_concrete_alternative_time_signal(combined):
            return False
        return self._has_no_alternative_signal(
            combined
        ) or self._has_vague_deferral_signal(combined)

    def _has_light_social_action_signal(self, text: str) -> bool:
        markers = (
            "点赞",
            "点了赞",
            "关注",
            "收藏",
            "保存了我的动态",
            "保存我的动态",
            "保存了我的帖子",
            "保存我的帖子",
            "保存了我的 story",
            "保存我的 story",
            "保存了我的story",
            "保存我的story",
            "转发",
            "分享",
            "看了我的主页",
            "看了我主页",
            "看过我的主页",
            "看过我主页",
            "看我主页",
            "浏览我的主页",
            "浏览了我的主页",
            "浏览过我的主页",
            "访问我的主页",
            "访问了我的主页",
            "访问过我的主页",
            "看了我的朋友圈",
            "看我朋友圈",
            "看了我的动态",
            "看我动态",
            "liked my",
            "liked a post",
            "liked my post",
            "followed me",
            "profile visit",
            "profile visits",
            "visited my profile",
            "viewed my profile",
            "checked my profile",
            "saved my post",
            "saved my story",
            "saving my story",
            "favorited my post",
            "shared my post",
            "shared my story",
            "reposted my post",
            "reposted my story",
        )
        return any(marker in text for marker in markers)

    def _has_reply_timing_only_signal(self, text: str) -> bool:
        markers = (
            "秒回",
            "已读",
            "已读不回",
            "在线不回",
            "在线也没有回",
            "在线没回",
            "正在输入",
            "输入中",
            "打字又停",
            "回得很快",
            "回复很快",
            "回很快",
            "很快回",
            "马上回",
            "立刻回",
            "半夜回",
            "深夜回",
            "凌晨回",
            "reply speed",
            "response speed",
            "replied quickly",
            "replied very quickly",
            "replied instantly",
            "replied immediately",
            "responded quickly",
            "responded instantly",
            "responded immediately",
            "quick reply",
            "fast reply",
            "instant reply",
            "immediate reply",
            "late at night",
            "late night",
            "read receipt",
            "read receipts",
            "left me on read",
            "left on read",
            "was online",
            "is online",
            "online but",
            "typing",
            "typing indicator",
        )
        if not any(marker in text for marker in markers):
            return False
        return not (
            self._has_initiative_signal(text)
            or self._has_concrete_alternative_time_signal(text)
            or self._has_resource_request_signal(text)
            or self._has_explicit_rejection_signal(text)
        )

    def _has_explicit_rejection_signal(self, text: str) -> bool:
        markers = (
            "不要再约",
            "别再约",
            "不要联系",
            "别联系",
            "不要再联系",
            "别再联系",
            "不想继续",
            "不想发展",
            "没感觉",
            "只是朋友",
            "只当朋友",
            "普通朋友",
            "到此为止",
            "不要追",
            "别追",
            "stop asking",
            "do not contact",
            "don't contact",
            "not interested",
            "just friends",
            "only friends",
            "leave me alone",
        )
        return any(marker in text for marker in markers)

    def _has_relationship_communication_boundary_signal(self, text: str) -> bool:
        markers = (
            "只聊工作",
            "只谈工作",
            "只说工作",
            "只聊项目",
            "只谈项目",
            "不聊私人",
            "不聊私事",
            "不聊感情",
            "别聊私人",
            "别聊私事",
            "别聊感情",
            "不要聊私人",
            "不要聊私事",
            "不要聊感情",
            "想冷静",
            "冷静几天",
            "冷静一下",
            "需要空间",
            "一点空间",
            "给她空间",
            "给他空间",
            "给我空间",
            "暂时别联系",
            "先别联系",
            "先不要联系",
            "先不要推进",
            "不要推进",
            "别推进",
            "keep it professional",
            "only about work",
            "work only",
            "no personal talk",
            "don't talk about personal",
            "do not talk about personal",
            "do not discuss personal",
            "need space",
            "needs space",
            "give her space",
            "give him space",
            "cool off",
            "take a break",
            "pause contact",
        )
        return any(marker in text for marker in markers)

    def _has_resource_request_signal(self, text: str) -> bool:
        markers = (
            "缺钱",
            "借钱",
            "转我",
            "转她",
            "转账",
            "红包",
            "礼物",
            "代付",
            "垫付",
            "帮我付",
            "生活费",
            "充值",
            "买单",
            "帮她",
            "帮忙",
            "帮我处理",
            "帮我做",
            "帮我写",
            "帮我修",
            "请客",
            "money",
            "borrow money",
            "transfer",
            "gift",
            "pay for",
            "help me pay",
            "help her",
            "help me with",
            "do me a favor",
            "can you help me",
        )
        return any(marker in text for marker in markers)

    def _has_polite_low_information_signal(self, text: str) -> bool:
        if (
            self._has_initiative_signal(text)
            or self._has_alternative_time_signal(text)
            or self._has_resource_request_signal(text)
            or self._has_no_reply_signal(text)
        ):
            return False
        if self._has_sticker_or_emoji_only_signal(text):
            return True
        compact = "".join(
            char
            for char in text
            if char.isalnum() or "\u4e00" <= char <= "\u9fff"
        )
        markers = (
            "哈哈",
            "好的",
            "好呀",
            "嗯嗯",
            "嗯",
            "行",
            "可以",
            "收到",
            "ok",
            "okay",
            "haha",
            "lol",
            "sure",
            "表情包",
            "表情",
            "贴纸",
            "动图",
            "emoji",
            "sticker",
            "gif",
        )
        if len(compact) <= 18:
            return any(marker in compact for marker in markers)

        reply_only_markers = (
            "只回",
            "只回复",
            "她回",
            "她回复",
            "对方回",
            "对方回复",
            "女生回",
            "女生回复",
            "only replied",
            "just replied",
        )
        no_extension_markers = (
            "没有反问",
            "没反问",
            "没有继续",
            "没继续",
            "没有延续",
            "没延续",
            "没有接话题",
            "没接话题",
            "没有问我",
            "没问我",
            "did not ask",
            "didn't ask",
            "did not continue",
            "didn't continue",
        )
        return (
            any(marker in text for marker in reply_only_markers)
            and any(marker in compact for marker in markers)
            and any(marker in text for marker in no_extension_markers)
        )

    def _has_sticker_or_emoji_only_signal(self, text: str) -> bool:
        low_information_markers = (
            "表情包",
            "表情",
            "贴纸",
            "动图",
            "emoji",
            "sticker",
            "gif",
        )
        if not any(marker in text for marker in low_information_markers):
            return False
        only_markers = (
            "只回",
            "只发",
            "只发了",
            "只回复",
            "只回复了",
            "一个",
            "only sent",
            "only replied",
            "just sent",
            "just replied",
        )
        return any(marker in text for marker in only_markers)

    def _has_feedback_polite_low_information_signal(self, *texts: str) -> bool:
        for text in texts:
            if self._has_polite_low_information_signal(text.lower()):
                return True

        combined = "\n".join(texts).lower()
        for marker in (
            "replied",
            "reply",
            "responded",
            "response",
            "她回",
            "她回复",
            "对方回",
            "女生回",
        ):
            start = combined.find(marker)
            if start == -1:
                continue
            snippet = combined[start + len(marker): start + len(marker) + 24]
            if self._has_polite_low_information_signal(snippet):
                return True
        return False

    def _has_no_reply_signal(self, text: str) -> bool:
        markers = (
            "没回",
            "没回复",
            "还没回",
            "没有回复",
            "不回",
            "no reply",
            "no response",
            "hasn't replied",
            "has not replied",
            "did not reply",
            "didn't reply",
            "not replying",
            "slow reply",
            "slow replies",
        )
        return any(marker in text for marker in markers)

    def _status_post_offline_review_followup_lines(
        self,
        *,
        event: InteractionEvent,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
        current_input: str | None = None,
    ) -> list[str]:
        if current_input and self._current_input_has_post_offline_review_continuity(
            current_input
        ):
            lines = [
                "约后延续：本轮输入提供了复盘后的新直接互动证据。",
                "观察点：她是否继续回应你、是否主动延展、是否愿意把下一次安排落到具体时间地点。",
            ]
            if self._has_no_alternative_time_boundary_signal(current_input):
                lines.append(
                    "当前约后延续没有落具体安排："
                    "不要把“下次吧/有空再说”当成明确推进。"
                )
            elif self._has_concrete_alternative_time_signal(current_input):
                lines.append(
                    "具体约后安排：她已经把下一次落到相对具体的时间/安排。"
                    "可以稍微积极一点，但这仍不是稳定吸引或长期匹配结论。"
                )
            return lines
        if not self._has_post_offline_review_direct_interaction(
            event=event,
            interaction_events=interaction_events,
            evidence_items=evidence_items,
        ):
            return [
                "约后延续：还没有看到复盘后的新直接互动证据。",
                "下一条优先补：见面后她有没有继续回应、多久回、有没有主动延展，"
                "或下一次是否能落到具体安排。",
            ]
        return [
            "约后延续：复盘后已经有新的直接互动证据，判断要看见面后的延续质量。",
            "观察点：她是否继续回应你、是否主动延展、是否愿意把下一次安排落到具体时间地点。",
            *self._post_offline_review_action_lines(
                event=event,
                interaction_events=interaction_events,
                evidence_items=evidence_items,
            ),
        ]

    def _current_input_has_post_offline_review_continuity(self, text: str) -> bool:
        normalized = text.lower()
        post_review_markers = (
            "见面后",
            "约后",
            "复盘后",
            "after the date",
            "after meeting",
            "post-date",
        )
        direct_continuity_markers = (
            "她主动回复",
            "她回复",
            "她回",
            "她主动问",
            "她问",
            "她确认",
            "确认下次",
            "下周",
            "下次",
            "具体时间",
            "replied",
            "responded",
            "initiated",
            "confirmed",
            "next week",
            "next time",
        )
        return any(marker in normalized for marker in post_review_markers) and any(
            marker in normalized for marker in direct_continuity_markers
        )

    def _post_offline_review_action_lines(
        self,
        *,
        event: InteractionEvent,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        continuity_text = "\n".join(
            self._post_offline_review_direct_interaction_texts(
                event=event,
                interaction_events=interaction_events,
                evidence_items=evidence_items,
            )
        ).lower()
        if self._has_concrete_alternative_time_signal(continuity_text):
            return [
                "行动建议：可以更积极但仍低压，围绕她确认的时间/话题把下一次安排落到具体时间地点。",
                "边界：这仍不是稳定吸引或长期匹配结论，不要连环追问或突然加码。",
            ]
        return [
            "推进边界：有约后回应不等于稳定吸引；除非她主动延展或给出具体安排，先保持低压观察。"
        ]

    def _post_offline_review_direct_interaction_texts(
        self,
        *,
        event: InteractionEvent,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        return self._post_event_direct_interaction_texts(
            event=event,
            interaction_events=interaction_events,
            evidence_items=evidence_items,
            excluded_event_type="date_review",
        )

    def _post_event_direct_interaction_texts(
        self,
        *,
        event: InteractionEvent,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
        excluded_event_type: str | None = None,
    ) -> list[str]:
        texts: list[str] = []
        if event.evidence_ids:
            evidence_cutoff = max(event.evidence_ids)
            texts.extend(
                self._evidence_signal_text(evidence)
                for evidence in evidence_items
                if evidence.id > evidence_cutoff
                and evidence.id not in event.evidence_ids
                and self._is_direct_interaction_evidence(evidence)
                and evidence.source_type != excluded_event_type
            )

        event_index = next(
            (
                index
                for index, item in enumerate(interaction_events)
                if item.id == event.id
            ),
            None,
        )
        if event_index is not None:
            texts.extend(
                item.summary
                for item in interaction_events[:event_index]
                if self._is_direct_interaction_event(item)
                and item.event_type != excluded_event_type
            )
        return [text for text in texts if text.strip()]

    def _has_post_offline_review_direct_interaction(
        self,
        *,
        event: InteractionEvent,
        interaction_events: list[InteractionEvent],
        evidence_items: list[EvidenceItem],
    ) -> bool:
        if event.evidence_ids:
            review_evidence_cutoff = max(event.evidence_ids)
            if any(
                evidence.id > review_evidence_cutoff
                and evidence.id not in event.evidence_ids
                and self._is_direct_interaction_evidence(evidence)
                and evidence.source_type != "date_review"
                for evidence in evidence_items
            ):
                return True

        review_index = next(
            (
                index
                for index, item in enumerate(interaction_events)
                if item.id == event.id
            ),
            None,
        )
        if review_index is None:
            return False
        return any(
            self._is_direct_interaction_event(item)
            and item.event_type != "date_review"
            for item in interaction_events[:review_index]
        )

    def _status_offline_review_observation_lines(
        self,
        *,
        event_summary: str,
        evidence_text: str,
    ) -> list[str]:
        text = f"{event_summary}\n{evidence_text}".lower()
        lines: list[str] = []
        if any(
            marker in text
            for marker in (
                "主动",
                "问我",
                "asked",
                "follow-up",
                "follow up",
            )
        ):
            lines.append(
                "观察点：她有主动延展线索，下一轮看这种主动是否在见面后继续出现，"
                "而不只是现场礼貌。"
            )
        if any(
            marker in text
            for marker in (
                "下次",
                "再约",
                "next time",
                "again",
                "再见",
            )
        ):
            lines.append(
                "观察点：她提到下次或再约，下一轮重点看她是否愿意把时间、地点或具体安排落下来。"
            )
        if any(
            marker in text
            for marker in (
                "冷场",
                "赶时间",
                "回避",
                "avoid",
                "awkward",
                "rushed",
            )
        ):
            lines.append(
                "观察点：复盘里有回避或降温线索，下一步先降低推进力度，看她是否自然回到互动里。"
            )
        return lines

    def _first_event_evidence(
        self,
        event: InteractionEvent,
    ) -> EvidenceItem | None:
        if not event.evidence_ids:
            return None
        try:
            return self.repo.get_evidence(event.evidence_ids[0])
        except KeyError:
            return None

    def _status_evidence_weight_lines(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        public_count = sum(
            1
            for evidence in evidence_items
            if self._is_public_profile_evidence(evidence)
        )
        direct_count = sum(
            1
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
        )
        direct_count += sum(
            1
            for event in interaction_events
            if self._is_direct_interaction_event(event)
        )
        if public_count < 2:
            return []
        if direct_count > 0:
            return [
                "已经有她对你本人的直接回应，后续判断要优先看真实互动，而不是继续放大主页、视频或评论区线索。",
                "下一轮重点观察：回复速度、是否主动延续、有没有愿意把话题或见面安排落到具体时间地点。",
                "公开资料仍可用来找话题和避雷，但不能替代她对你的实际投入。",
            ]
        return [
            "公开资料线索较多，但直接互动证据还少。",
            "不要把主页、视频或评论区回复当成她对你的兴趣；它们只适合用来找低压力开场和避雷。",
            "下一步优先补一条她对你本人怎么回应、多久回、有没有主动延续。",
        ]

    def _target_list_evidence_marker(
        self,
        target_id: str,
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        return self._compact_evidence_weight_marker(
            evidence_items=self._recent_evidence(target_id),
            interaction_events=interaction_events,
        )

    def _target_list_evidence_maturity_marker(
        self,
        target: Target,
    ) -> str | None:
        if self._deep_context_evidence_maturity_gap_counts(target) is None:
            return None
        return "公开资料为主，缺直接互动"

    def _target_list_resource_marker(self, target_id: str) -> str | None:
        resource_count = self._investment_signal_summary(
            self._recent_evidence(target_id)
        ).resource_count
        if not resource_count:
            return None
        return f"{resource_count} 条，别换推进"

    def _target_list_date_prepare_pending_marker(
        self,
        target_id: str,
    ) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=DATE_PREPARE_CLARIFICATION_ACTION,
            target_id=target_id,
        )
        if pending is None:
            return None
        if pending.payload.get("public_profile_boundary") is True:
            return "直聊回应"
        return "细节"

    def _target_list_date_review_pending_marker(
        self,
        target_id: str,
    ) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=DATE_REVIEW_CLARIFICATION_ACTION,
            target_id=target_id,
        )
        if pending is None:
            return None
        return "细节"

    def _target_list_video_caption_pending_marker(
        self,
        target_id: str,
    ) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
            target_id=target_id,
        )
        if pending is None:
            return None
        return "说明"

    def _target_list_voice_transcript_pending_marker(
        self,
        target_id: str,
    ) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            target_id=target_id,
        )
        if pending is None:
            return None
        return "转写"

    def _target_list_attachment_context_pending_marker(
        self,
        target_id: str,
    ) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            target_id=target_id,
        )
        if pending is None:
            return None
        return "说明"

    def _target_list_image_context_pending_marker(
        self,
        target_id: str,
    ) -> str | None:
        pending = self.repo.get_latest_open_pending_action(
            action_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
            target_id=target_id,
        )
        if pending is None:
            return None
        return "说明"

    def _target_list_open_question_marker(
        self,
        profile: TargetProfile,
    ) -> str | None:
        open_questions = [
            str(question).strip()
            for question in self._coerce_list(profile.open_questions)
            if str(question).strip()
        ]
        if not open_questions:
            return None
        return self._compact_text(open_questions[0])

    def _target_list_judgment_confidence_marker(
        self,
        target_id: str,
        interaction_events: list[InteractionEvent],
    ) -> str:
        evidence_items = self._judgment_confidence_evidence_items(
            target_id,
            self._recent_evidence(target_id),
        )
        label = self._prompt_judgment_confidence_label(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        return {
            "cautious": "谨慎",
            "moderate": "中等",
            "provisional": "暂定",
        }[label]

    def _compact_evidence_weight_marker(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if not evidence_weight_lines:
            return None
        if evidence_weight_lines[0] == "公开资料线索较多，但直接互动证据还少。":
            return "公开多/直聊少"
        if evidence_weight_lines[0].startswith("已经有她对你本人的直接回应"):
            return "直聊优先"
        return None

    def _target_list_evidence_type_marker(
        self,
        target_id: str,
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        return self._compact_evidence_type_marker(
            evidence_items=self._recent_evidence(target_id),
            interaction_events=interaction_events,
        )

    def _compact_evidence_type_marker(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        has_direct = any(
            self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
            for evidence in evidence_items
        ) or any(
            self._is_direct_interaction_event(event)
            for event in interaction_events
        )
        has_public = any(
            self._is_public_profile_evidence(evidence)
            for evidence in evidence_items
        )
        has_user_side = any(
            self._is_user_side_context_evidence(evidence)
            for evidence in evidence_items
        )
        labels: list[str] = []
        if has_direct:
            labels.append("直聊")
        if has_public:
            labels.append("公开")
        if has_user_side:
            labels.append("主观")
        if not labels:
            return None
        return "/".join(labels)

    def _status_evidence_type_lines(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        user_side_count = sum(
            1
            for evidence in evidence_items
            if self._is_user_side_context_evidence(evidence)
        )
        direct_count = sum(
            1
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
        )
        public_count = sum(
            1
            for evidence in evidence_items
            if self._is_public_profile_evidence(evidence)
        )
        if user_side_count == 0 and public_count == 0 and direct_count == 0:
            return []

        lines = [
            f"用户求助/主观判断：{user_side_count} 条",
            f"女方直接互动：{direct_count} 条",
        ]
        if public_count:
            lines.append(f"公开资料线索：{public_count} 条")
        taxonomy_lines = self._evidence_source_taxonomy_lines(evidence_items)
        if taxonomy_lines:
            lines.append("证据来源细分")
            lines.extend(taxonomy_lines)
            lines.append(
                "权重提醒：判断投入优先看聊天截图、线下复盘和反馈结果；"
                "公开资料先用于话题，用户主观判断只用于理解你的焦虑和补证据。"
            )
        lines.append(
            "提醒：不要把你的焦虑、猜测或求助当成她的投入；它们只说明你需要策略或补证据。"
        )
        if public_count:
            lines.append(
                "公开资料只适合找话题和避雷，不能替代她对你的实际投入。"
            )
        return lines

    def _evidence_source_taxonomy_lines(
        self,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        categories = [
            (
                "聊天截图/直接对话",
                sum(
                    1
                    for evidence in evidence_items
                    if self._is_chat_interaction_evidence(evidence)
                ),
            ),
            (
                "线下复盘/现实互动",
                sum(
                    1
                    for evidence in evidence_items
                    if evidence.source_type == "date_review"
                ),
            ),
            (
                "建议反馈结果",
                sum(
                    1
                    for evidence in evidence_items
                    if evidence.source_type == "user_feedback"
                ),
            ),
            (
                "对象背景补充",
                sum(
                    1
                    for evidence in evidence_items
                    if evidence.source_type == TARGET_PROFILE_CLARIFICATION_ACTION
                ),
            ),
            (
                "约会准备/冲突修复",
                sum(
                    1
                    for evidence in evidence_items
                    if evidence.source_type in {"date_prepare", "conflict_repair"}
                ),
            ),
            (
                "公开资料/评论区/视频",
                sum(
                    1
                    for evidence in evidence_items
                    if self._is_public_profile_evidence(evidence)
                ),
            ),
            (
                "用户主观求助/猜测",
                sum(
                    1
                    for evidence in evidence_items
                    if self._is_user_side_context_evidence(evidence)
                ),
            ),
        ]
        return [f"{label}：{count} 条" for label, count in categories if count > 0]

    def _evidence_type_summary(self, target_id: str) -> str | None:
        return self._join_evidence_context_lines(
            evidence_items=self.repo.list_evidence_for_target(target_id),
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_chat_text(
        self,
        *,
        target_id: str,
        text: str,
    ) -> str | None:
        evidence_items = self.repo.list_evidence_for_target(target_id)
        if not (
            self._is_user_side_context_text(text)
            or self._looks_like_target_reply_update(text)
        ):
            return self._join_evidence_context_lines(
                evidence_items=evidence_items,
                interaction_events=self.repo.list_recent_interaction_events_for_target(
                    target_id
                ),
            )

        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type="chat_text",
            raw_content=text,
            attachment_path=None,
            caption=None,
            extracted_facts={},
        )
        return self._join_evidence_context_lines(
            evidence_items=[*evidence_items, current_input],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_feedback_text(
        self,
        *,
        target_id: str,
        text: str,
    ) -> str | None:
        return self._join_evidence_context_lines(
            evidence_items=self._evidence_items_with_current_feedback_text(
                target_id=target_id,
                recent_evidence=self.repo.list_evidence_for_target(target_id),
                text=text,
            ),
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_attachment(
        self,
        *,
        target_id: str,
        message_type: str,
        attachment_path: str,
        caption: str | None,
        vision_output: AttachmentVisionOutput,
        raw_content: str | None,
    ) -> str | None:
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type=message_type,
            raw_content=raw_content,
            attachment_path=attachment_path,
            caption=caption,
            extracted_facts=self._attachment_vision_facts(vision_output),
        )
        return self._join_evidence_context_lines(
            evidence_items=[
                *self.repo.list_evidence_for_target(target_id),
                current_input,
            ],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_attachment_caption(
        self,
        *,
        target_id: str,
        message_type: str,
        attachment_path: str,
        caption: str | None,
        raw_content: str,
    ) -> str | None:
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type=message_type,
            raw_content=raw_content,
            attachment_path=attachment_path,
            caption=caption,
            extracted_facts=self._attachment_caption_facts(
                message_type=message_type,
                caption=caption,
            ),
        )
        return self._join_evidence_context_lines(
            evidence_items=[
                *self.repo.list_evidence_for_target(target_id),
                current_input,
            ],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_video_caption_followup(
        self,
        *,
        target_id: str,
        pending_action: PendingAction,
        text: str,
        raw_content: str,
    ) -> str | None:
        payload = pending_action.payload
        attachment_path = payload.get("attachment_path")
        caption = payload.get("caption")
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type=VIDEO_CAPTION_FOLLOWUP_ACTION,
            raw_content=raw_content,
            attachment_path=str(attachment_path) if attachment_path else None,
            caption=str(caption) if caption else None,
            extracted_facts=self._video_caption_followup_facts(
                text=text,
                pending_action=pending_action,
            ),
        )
        return self._join_evidence_context_lines(
            evidence_items=[
                *self.repo.list_evidence_for_target(target_id),
                current_input,
            ],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_voice_transcript_followup(
        self,
        *,
        target_id: str,
        pending_action: PendingAction,
        text: str,
        raw_content: str,
    ) -> str | None:
        payload = pending_action.payload
        attachment_path = payload.get("attachment_path")
        caption = payload.get("caption")
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type=VOICE_TRANSCRIPT_FOLLOWUP_ACTION,
            raw_content=raw_content,
            attachment_path=str(attachment_path) if attachment_path else None,
            caption=str(caption) if caption else None,
            extracted_facts=self._voice_transcript_followup_facts(
                text=text,
                pending_action=pending_action,
            ),
        )
        return self._join_evidence_context_lines(
            evidence_items=[
                *self.repo.list_evidence_for_target(target_id),
                current_input,
            ],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_attachment_context_followup(
        self,
        *,
        target_id: str,
        pending_action: PendingAction,
        text: str,
        raw_content: str,
    ) -> str | None:
        payload = pending_action.payload
        attachment_path = payload.get("attachment_path")
        caption = payload.get("caption")
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type=ATTACHMENT_CONTEXT_FOLLOWUP_ACTION,
            raw_content=raw_content,
            attachment_path=str(attachment_path) if attachment_path else None,
            caption=str(caption) if caption else None,
            extracted_facts=self._attachment_context_followup_facts(
                text=text,
                pending_action=pending_action,
            ),
        )
        return self._join_evidence_context_lines(
            evidence_items=[
                *self.repo.list_evidence_for_target(target_id),
                current_input,
            ],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _evidence_type_summary_with_current_image_context_followup(
        self,
        *,
        target_id: str,
        pending_action: PendingAction,
        text: str,
        raw_content: str,
    ) -> str | None:
        payload = pending_action.payload
        attachment_path = payload.get("attachment_path")
        caption = payload.get("caption")
        current_input = EvidenceItem(
            id=0,
            target_id=target_id,
            source_type=IMAGE_CONTEXT_FOLLOWUP_ACTION,
            raw_content=raw_content,
            attachment_path=str(attachment_path) if attachment_path else None,
            caption=str(caption) if caption else None,
            extracted_facts=self._image_context_followup_facts(
                text=text,
                pending_action=pending_action,
            ),
        )
        return self._join_evidence_context_lines(
            evidence_items=[
                *self.repo.list_evidence_for_target(target_id),
                current_input,
            ],
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target_id
            ),
        )

    def _join_evidence_context_lines(
        self,
        *,
        evidence_items: list[EvidenceItem],
        interaction_events: list[InteractionEvent],
    ) -> str | None:
        lines = self._status_evidence_type_lines(evidence_items)
        evidence_weight_lines = self._status_evidence_weight_lines(
            evidence_items=evidence_items,
            interaction_events=interaction_events,
        )
        if evidence_weight_lines:
            if lines:
                lines.append("证据权重提醒")
            else:
                lines = ["证据权重提醒"]
            lines.extend(evidence_weight_lines)
        if not lines:
            return None
        return "\n".join(lines)

    def _status_offline_scene_context_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        relationship_context = self._coerce_mapping(profile.relationship_context)
        if not self._is_offline_relationship_context(relationship_context):
            return []
        if self._has_offline_scene_detail_baseline(relationship_context):
            return []
        return [
            "现实认识对象要把礼貌、共同圈子压力和真实好感分开看。",
            "下一条优先补：见过几次/每次场景、是否单独互动、她有没有主动找你。",
            "不要在工作或共同圈子里施压；先保护自然相处和边界。",
        ]

    def _is_offline_relationship_context(
        self,
        relationship_context: dict[str, object],
    ) -> bool:
        context_text = " ".join(
            str(value).lower()
            for value in relationship_context.values()
            if value is not None
        )
        offline_markers = (
            "offline",
            "coworker",
            "coworkers",
            "colleague",
            "classmate",
            "shared circle",
            "workplace",
            "同事",
            "同学",
            "线下",
            "共同圈子",
            "现实",
        )
        return any(marker in context_text for marker in offline_markers)

    def _has_offline_scene_detail_baseline(
        self,
        relationship_context: dict[str, object],
    ) -> bool:
        meeting_keys = (
            "meeting_count",
            "meeting_frequency",
            "seen_count",
            "times_met",
            "last_meeting",
            "offline_interaction",
            "interaction_history",
            "what_happened_so_far",
        )
        solo_keys = (
            "private_contact",
            "solo_interaction",
            "private_interaction",
            "alone_time",
            "one_on_one",
        )
        initiative_keys = (
            "her_initiative",
            "offline_initiative",
            "initiative",
            "active_degree",
        )
        return (
            self._has_any_relationship_context_key(
                relationship_context,
                meeting_keys,
            )
            and self._has_any_relationship_context_key(
                relationship_context,
                solo_keys,
            )
            and self._has_any_relationship_context_key(
                relationship_context,
                initiative_keys,
            )
        )

    def _has_any_relationship_context_key(
        self,
        relationship_context: dict[str, object],
        keys: tuple[str, ...],
    ) -> bool:
        return any(
            self._has_meaningful_value(relationship_context.get(key))
            for key in keys
        )

    def _is_public_profile_evidence(self, evidence: EvidenceItem) -> bool:
        source_kind = self._evidence_source_kind(evidence)
        if source_kind in {
            "social_profile",
            "comment_thread",
            "video_caption_followup",
            "attachment_caption",
        }:
            return True
        return evidence.source_type in {
            "telegram_video",
            "video_caption_followup",
        } or (
            evidence.source_type in {"chat_text", TARGET_PROFILE_CLARIFICATION_ACTION}
            and self._looks_like_public_profile_context_text(
                evidence.raw_content or evidence.caption or ""
            )
            and not self._looks_like_current_direct_reply_context(
                evidence.raw_content or evidence.caption or ""
            )
        )

    def _is_direct_interaction_evidence(self, evidence: EvidenceItem) -> bool:
        source_kind = self._evidence_source_kind(evidence)
        if source_kind == "chat_screenshot":
            return True
        if self._is_public_profile_evidence(evidence):
            return False
        if evidence.source_type == "chat_text":
            return not self._is_user_side_context_text(
                evidence.raw_content or evidence.caption or ""
            )
        return evidence.source_type in {
            "user_feedback",
            "date_review",
            "date_prepare",
            "conflict_repair",
            TARGET_PROFILE_CLARIFICATION_ACTION,
        }

    def _is_chat_interaction_evidence(self, evidence: EvidenceItem) -> bool:
        if self._evidence_source_kind(evidence) == "chat_screenshot":
            return True
        return (
            evidence.source_type == "chat_text"
            and not self._is_user_side_context_evidence(evidence)
        )

    def _is_no_reply_advice_request_text(self, text: str) -> bool:
        if not text.strip():
            return False
        if not self._looks_like_reply_advice_request(text):
            return False
        if self._looks_like_target_reply_update(text):
            return False

        normalized = text.lower()
        no_reply_markers = (
            "还没回",
            "还没有回",
            "没有回",
            "没回",
            "没回复",
            "未回复",
            "不回",
            "没理",
            "hasn't replied",
            "has not replied",
            "not replied",
            "no reply",
            "no response",
            "haven't heard from",
            "have not heard from",
        )
        return any(marker in normalized for marker in no_reply_markers)

    def _is_direct_send_request(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "帮我发给她",
            "替我发给她",
            "直接发给她",
            "你发给她",
            "帮我发给他",
            "替我发给他",
            "直接发给他",
            "你发给他",
            "send it to her",
            "send this to her",
            "send it for me",
            "text her for me",
            "message her for me",
            "send it to him",
            "send this to him",
            "text him for me",
            "message him for me",
        )
        return any(marker in normalized for marker in markers)

    def _is_user_side_context_evidence(self, evidence: EvidenceItem) -> bool:
        if evidence.source_type != "chat_text":
            return False
        if self._is_public_profile_evidence(evidence):
            return True
        return self._is_user_side_context_text(
            evidence.raw_content or evidence.caption or ""
        )

    def _is_user_side_context_text(self, text: str) -> bool:
        return (
            self._is_no_reply_advice_request_text(text)
            or self._is_subjective_attribution_text(text)
        )

    def _is_subjective_attribution_text(self, text: str) -> bool:
        if not text.strip():
            return False
        if self._looks_like_target_reply_update(text):
            return False

        return self._has_subjective_attribution_marker(text)

    def _has_subjective_attribution_marker(self, text: str) -> bool:
        normalized = text.lower()
        subjective_markers = (
            "她是不是",
            "是不是只是礼貌",
            "是不是只是客气",
            "只是礼貌",
            "只是客气",
            "我是不是没戏",
            "是不是没戏",
            "讨厌我",
            "不喜欢我",
            "对我没兴趣",
            "只把我当朋友",
            "把我当朋友",
            "在试探我",
            "是不是在敷衍",
            "是不是敷衍",
            "does she hate me",
            "does she like me",
            "does she likes me",
            "is she interested in me",
            "is she just being polite",
            "is she only being polite",
            "is she not interested",
            "she might like me",
            "she might like him",
            "she likes me",
            "guessed she might like",
            "am i cooked",
            "friendzone",
        )
        return self._looks_like_high_risk_attribution_request(text) or any(
            marker in normalized for marker in subjective_markers
        )

    def _is_direct_interaction_event(self, event: InteractionEvent) -> bool:
        return event.event_type in {
            "user_feedback",
            "date_review",
            "date_prepare",
            "conflict_repair",
        }

    def _evidence_source_kind(self, evidence: EvidenceItem) -> str:
        facts = evidence.extracted_facts
        if isinstance(facts, dict):
            source_kind = facts.get("source_kind")
            if source_kind is not None:
                return str(source_kind)
        return ""

    def _status_judgment_basis(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> list[str]:
        interest_signals = list(profile.interest_signals)
        hesitation_signals = list(profile.hesitation_signals)
        basis = [
            (
                "投入："
                f"阶段={target.relationship_stage.value}；"
                f"兴趣信号={len(interest_signals)}；"
                f"犹豫信号={len(hesitation_signals)}"
            )
        ]
        if interest_signals:
            basis.append("兴趣信号：" + self._format_collection(interest_signals))
        if hesitation_signals:
            basis.append(
                "犹豫信号：" + self._format_collection(hesitation_signals)
            )
        if profile.preferences:
            target_profile_dict = self._target_profile_dict(target, profile)
            basis.append("偏好：" + self._format_collection(profile.preferences))
            basis.extend(
                self._display_direct_preference_evidence_lines(target_profile_dict)
            )
            basis.extend(
                self._display_public_profile_preference_boundary_lines(
                    target_profile_dict
                )
            )
            basis.extend(
                self._display_superseded_preference_lines(profile.preferences)
            )
        if profile.risk_summary:
            basis.append(f"风险：{self._compact_text(profile.risk_summary)}")
        if profile.open_questions:
            open_questions = [
                str(question).strip()
                for question in self._coerce_list(profile.open_questions)
                if str(question).strip()
            ]
            basis.append(
                "待确认问题："
                + self._format_collection(open_questions)
            )
            if open_questions:
                basis.append(
                    f"补对象：关于 {open_questions[0]}，我观察到："
                )
                basis.append("待确认问题不是对象证据；补事实后再更新判断。")
        return basis

    def _status_self_control_watch_lines(
        self,
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        watch = self._recent_feedback_self_control_watch(
            interaction_events
        )
        if watch is None:
            return []
        recent_feedback_risk, source_event = watch
        return [
            "自控提醒："
            + self._recent_feedback_risk_note(recent_feedback_risk),
            f"近期自控风险：{recent_feedback_risk}",
            f"自控依据：{self._compact_text(source_event)}",
        ]

    def _status_self_pressure_check_lines(
        self,
        current_question: str | None,
    ) -> list[str]:
        if not _looks_like_self_pressure_check_status_question(current_question):
            return []
        return [
            "自我降压检查",
            "当前问题只做节奏校准，不写入对象证据。",
            "如果你已经连续追问、长解释或催确认，先停一轮，下一条只保留短句和可退出空间。",
            "如果她明确表达不舒服、拒绝或需要空间，优先尊重边界；不要用补解释继续施压。",
        ]

    def _status_current_action_judgment_lines(
        self,
        *,
        advice_records: list[AdviceRecord],
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        if not advice_records:
            return []
        latest = advice_records[0]
        return self._action_judgment_lines(
            strategy=latest.strategy,
            observe_after_send=latest.observe_after_send,
            risk_for_user=[],
            recent_feedback_self_control_risk=self._recent_feedback_self_control_risk(
                interaction_events
            ),
        )

    def _status_feedback_loop_lines(
        self,
        target_id: str,
        advice_records: list[AdviceRecord],
    ) -> list[str]:
        if not advice_records:
            return []
        latest = advice_records[0]
        if latest.outcome_summary:
            return []
        lines = [
            (
                "学习闭环：最近建议还没有回传结果。"
                "用 /feedback 告诉我她怎么回、多久回、你实际发了哪版。"
            )
        ]
        pending_detail = "待反馈建议：策略：" + self._compact_text(latest.strategy)
        if latest.draft_natural:
            pending_detail += "；自然稿：" + self._compact_text(latest.draft_natural)
        trigger_evidence = self.repo.get_evidence(latest.trigger_evidence_id)
        pending_detail += (
            "；依据："
            + self._compact_text(self._evidence_event_text(trigger_evidence))
        )
        lines.append(pending_detail)
        candidate_event = self.repo.get_latest_interaction_event_after_advice(
            target_id=target_id,
            advice_record_id=latest.id,
            event_types={"chat_reply", "date_review", "conflict_repair"},
        )
        if candidate_event is not None:
            lines.append(
                "可能已有结果待回传：建议后已经有新的直接互动记录；"
                "用 /feedback 补她怎么回、你发了哪版，不要先替她判断好坏。"
            )
        return lines

    def _status_recent_feedback_trend_lines(
        self,
        *,
        advice_records: list[AdviceRecord],
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        completed_advice = [
            advice for advice in advice_records if advice.outcome_summary
        ]
        feedback_events = [
            self._parse_feedback_event_summary(event.summary)
            for event in interaction_events
            if event.event_type == "user_feedback"
        ]
        if not completed_advice and not feedback_events:
            return []

        lines: list[str] = []
        if completed_advice:
            latest = completed_advice[0]
            if latest.user_sent is False:
                lines.append(
                    "最近校准：" + self._compact_text(latest.outcome_summary or "")
                )
                unsent_boundary = self._unsent_advice_outcome_boundary_line(latest)
                if unsent_boundary is not None:
                    lines.append(unsent_boundary)
            else:
                lines.append(
                    "最近结果：" + self._compact_text(latest.outcome_summary or "")
                )
            if latest.outcome_evidence_id is not None:
                outcome_evidence = self.repo.get_evidence(
                    latest.outcome_evidence_id
                )
                lines.append(
                    "结果依据："
                    + self._compact_text(
                        self._evidence_event_text(outcome_evidence)
                    )
                )
            lines.append(
                "采用记录："
                f"版本={latest.user_selected_variant or '未知'}；"
                f"已发送={self._format_sent_status(latest.user_sent)}"
            )

        interest_counts = self._feedback_interest_delta_counts(feedback_events)
        if interest_counts:
            lines.append(
                "兴趣变化记录："
                + "；".join(
                    f"{label} {count} 次"
                    for label, count in interest_counts
                )
            )

        strategy = next(
            (
                parsed["strategy"]
                for parsed in feedback_events
                if parsed.get("strategy")
            ),
            None,
        )
        if strategy:
            lines.append("策略学习：" + self._compact_text(strategy))

        if any(advice.user_sent is False for advice in completed_advice):
            lines.append(
                "反馈提醒：未发送反馈只校准你的动作和语气；"
                "不能当作她的回应或兴趣变化证据。"
            )
        else:
            lines.append(
                "反馈提醒：这些是真实互动结果，用来校准下一轮建议；"
                "不要把单次反馈当成长期结论。"
            )
        return lines

    def _parse_feedback_event_summary(self, summary: str) -> dict[str, str]:
        parts = [part.strip() for part in summary.split(";") if part.strip()]
        parsed: dict[str, str] = {}
        if parts:
            parsed["outcome"] = parts[0]
        for part in parts[1:]:
            key, separator, value = part.partition("=")
            if separator and key:
                parsed[key.strip()] = value.strip()
        return parsed

    def _feedback_interest_delta_counts(
        self,
        feedback_events: list[dict[str, str]],
    ) -> list[tuple[str, int]]:
        labels = {
            "increased": "升温",
            "decreased": "降温",
            "unchanged": "不变",
            "uncertain": "不确定",
        }
        counts: dict[str, int] = {}
        for event in feedback_events:
            delta = event.get("interest_delta")
            if delta in labels:
                counts[delta] = counts.get(delta, 0) + 1
        return [
            (label, counts[delta])
            for delta, label in labels.items()
            if counts.get(delta)
        ]

    def _context_action_calibration_trend_lines(
        self,
        interaction_events: list[InteractionEvent],
    ) -> list[str]:
        counts: dict[str, int] = {}
        for event in interaction_events:
            if event.event_type != "user_feedback":
                continue
            normalized = event.summary.lower()
            for risk, _note, markers in RECENT_FEEDBACK_SELF_CONTROL_RISKS:
                if any(marker in normalized for marker in markers):
                    counts[risk] = counts.get(risk, 0) + 1
                    break
        if not counts:
            return []
        current_risk = max(counts.items(), key=lambda item: item[1])[0]
        ordered_risks = list(counts.items())
        return [
            "执行校准边界：同对象反馈形成的用户执行习惯校准，不是她的兴趣证据。",
            "近期执行风险："
            + "；".join(f"{risk} {count} 次" for risk, count in ordered_risks),
            f"当前控制点：{current_risk}",
            "下一轮动作：只发一条低压短句，不追问、不解释、不加码。",
        ]

    def _format_sent_status(self, user_sent: bool | None) -> str:
        if user_sent is True:
            return "是"
        if user_sent is False:
            return "否"
        return "未知"

    def _status_target_boundary_lines(
        self,
        profile: TargetProfile,
    ) -> list[str]:
        boundaries = self._coerce_list(profile.boundaries_and_taboo)
        if not boundaries:
            return []
        return [
            "要尊重的目标边界：" + self._format_collection(boundaries),
            "边界提醒：这些是当前有证据支撑的谨慎点，不要硬推过去。",
        ]

    def _status_user_advantage_lines(
        self,
        user_profile: UserProfile | None,
        *,
        include_correction_hint: bool = False,
        include_self_control_correction_hint: bool = False,
        include_boundary_correction_hint: bool = False,
    ) -> list[str]:
        user_profile = self._safe_user_profile(user_profile)
        if user_profile is None:
            return []
        lines: list[str] = []
        base_strengths = self._user_profile_base_strengths(user_profile)
        verified_actions = self._user_profile_feedback_verified_strength_actions(
            user_profile
        )
        if base_strengths:
            strengths_text = self._format_collection(base_strengths)
            lines.extend(
                [
                    "可以用上的真实优势：" + strengths_text,
                    "优势提醒：用这些真实优势，不要编魅力、财富、身份或另一个人格。",
                    (
                        "优势转行动：把 "
                        + strengths_text
                        + " 落到低压、具体、可验证的小动作里；"
                        "不要用炫耀、硬撩或虚构身份推进。"
                    ),
                ]
            )
            if include_correction_hint:
                lines.append(
                    self._user_strength_memory_correction_hint(base_strengths)
                )
        if verified_actions:
            lines.append("已验证优势动作：" + self._format_collection(verified_actions))
            lines.append(
                "优势动作边界：这是你的执行校准，不是她稳定好感或长期匹配的证据。"
            )
            if include_correction_hint:
                lines.append(
                    self._feedback_strength_action_correction_hint(
                        verified_actions
                    )
                )
        if user_profile.constraints:
            lines.extend(
                [
                    "你的现实限制："
                    + self._format_collection(user_profile.constraints),
                    (
                        "节奏提醒：约会、回复和投入强度要落在这些现实限制里，"
                        "不要硬撑或编生活状态。"
                    ),
                ]
            )
            if include_boundary_correction_hint:
                lines.append(
                    self._boundary_memory_correction_hint(
                        self._coerce_list(user_profile.constraints),
                        self._coerce_list(user_profile.boundaries),
                    )
                )
        if self._has_undisclosed_financial_boundary(user_profile.boundaries):
            lines.append(
                "财务边界：不要用未披露的收入、资产、消费能力或身份地位"
                "做人设或推进关系。"
            )
        self_control_line = self._status_user_self_control_action_line(
            user_profile,
            include_correction_hint=include_self_control_correction_hint,
        )
        if self_control_line is not None:
            lines.append(self_control_line)
        return lines

    def _user_profile_base_strengths(self, user_profile: UserProfile) -> list[str]:
        return [
            str(strength)
            for strength in self._coerce_list(user_profile.strengths)
            if not str(strength).startswith("反馈验证过的优势动作：")
        ]

    def _user_profile_feedback_verified_strength_actions(
        self,
        user_profile: UserProfile,
    ) -> list[str]:
        actions: list[str] = []
        for strength in self._coerce_list(user_profile.strengths):
            text = str(strength)
            if not text.startswith("反馈验证过的优势动作："):
                continue
            action = text.removeprefix("反馈验证过的优势动作：").strip()
            if action and action not in actions:
                actions.append(action)
        return actions

    def _feedback_strength_action_correction_hint(
        self,
        verified_actions: list[str],
    ) -> str:
        example = "准时"
        if verified_actions:
            first_action = str(verified_actions[0]).strip(" 。")
            first_part = first_action.split("、", 1)[0].strip()
            if first_part:
                example = first_part
        return f"如果某条不准，可以说：别把{example}当优势，这个优势动作不准确。"

    def _user_strength_memory_correction_hint(
        self,
        strengths: list[object],
    ) -> str:
        example = "steady"
        if strengths:
            first_strength = str(strengths[0]).strip(" 。")
            if first_strength:
                example = first_strength
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        trailing_space = " " if example.startswith(" ") else ""
        return (
            "如果某条真实优势不准，可以说："
            f"别把{example}{trailing_space}当我的真实优势，这个优势记错了。"
        )

    def _status_user_self_control_action_line(
        self,
        user_profile: UserProfile,
        *,
        include_correction_hint: bool = False,
    ) -> str | None:
        user_profile = self._safe_user_profile(user_profile) or user_profile
        user_risks = self._coerce_list(user_profile.weaknesses)
        if not user_risks:
            user_risks = self._coerce_list(user_profile.personality_patterns)
        if not user_risks:
            return None
        risk = str(user_risks[0])
        line = (
            f"自控转行动：你容易 {risk}；"
            "本轮只发一条短句，不长篇解释、不追问、不连续加码。"
        )
        if include_correction_hint:
            line += "\n" + self._self_control_memory_correction_hint(user_risks)
        return line

    def _self_control_memory_correction_hint(self, user_risks: list[object]) -> str:
        example = "over-explains"
        if user_risks:
            first_risk = str(user_risks[0]).strip(" 。")
            if first_risk:
                example = first_risk
        return (
            "如果某条短板不准，可以说："
            f"别把 {example} 当我的短板，这个自控风险记错了。"
        )

    def _boundary_memory_correction_hint(
        self,
        constraints: list[object],
        boundaries: list[object],
    ) -> str:
        example = self._boundary_memory_correction_example(
            constraints,
            boundaries,
        )
        trailing_space = " " if example.startswith(" ") else ""
        return (
            "如果某条现实限制或边界不准，可以说："
            f"别把{example}{trailing_space}当我的现实限制，这个边界记错了。"
        )

    def _boundary_memory_correction_example(
        self,
        constraints: list[object],
        boundaries: list[object],
    ) -> str:
        candidates = constraints or boundaries
        example = "工作日忙"
        if candidates:
            candidate = str(candidates[0]).strip()
            if candidate:
                example = candidate
        example = example.strip(" 。.!?！？")
        for separator in ["，", ",", "。", ".", "！", "!", "？", "?"]:
            if separator in example:
                example = example.split(separator, 1)[0].strip()
                break
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        return example or "工作日忙"

    def _status_user_voice_lines(
        self,
        user_profile: UserProfile | None,
        *,
        include_correction_hint: bool = False,
    ) -> list[str]:
        user_profile = self._safe_user_profile(user_profile)
        if user_profile is None:
            return []
        voice_samples = self._coerce_list(user_profile.voice_samples)
        communication_style = self._coerce_list(user_profile.communication_style)
        if not voice_samples and not communication_style:
            return []

        lines: list[str] = []
        if voice_samples:
            lines.append(
                "要保留的说话感觉："
                + self._compact_text(str(voice_samples[-1]))
            )
        if communication_style:
            lines.append(
                "语气笔记："
                + self._format_collection(communication_style[-3:])
            )
        if self._has_ai_or_robotic_voice_complaint(
            "\n".join(str(note) for note in communication_style)
        ):
            lines.append(
                "语气边界：避免通用 AI 或机器人腔，后续草稿要更贴近你的自然表达。"
            )
        lines.append(
            "语气提醒：后续草稿要贴近这个声音，避免通用 AI 味或戏剧化台词。"
        )
        if include_correction_hint:
            lines.append(
                self._voice_memory_correction_hint(
                    voice_samples,
                    communication_style,
                )
            )
        return lines

    def _voice_memory_correction_hint(
        self,
        voice_samples: list[object],
        communication_style: list[object],
    ) -> str:
        example = self._voice_memory_correction_example(
            voice_samples,
            communication_style,
        )
        trailing_space = " " if example.startswith(" ") else ""
        return (
            "如果某条语气不准，可以说："
            f"别把{example}{trailing_space}当我的语气样本，这个语气记错了。"
        )

    def _voice_memory_correction_example(
        self,
        voice_samples: list[object],
        communication_style: list[object],
    ) -> str:
        candidates = voice_samples or communication_style
        example = "哈哈行"
        if candidates:
            candidate = str(candidates[-1]).strip()
            if candidate:
                example = candidate
        example = example.strip(" 。.!?！？")
        for separator in ["，", ",", "。", ".", "！", "!", "？", "?"]:
            if separator in example:
                example = example.split(separator, 1)[0].strip()
                break
        if example and example[0].isascii() and not example.startswith(" "):
            example = " " + example
        return example or "哈哈行"

    def _status_user_profile_gap_lines(
        self,
        user_profile: UserProfile | None,
    ) -> list[str]:
        if user_profile is None or not user_profile.summary.strip():
            return [
                (
                    "用户画像补充：建议先用 /me 发一段自然自我介绍，补基础信息、"
                    "恋爱目标、沟通风格、真实优势、现实限制和边界。"
                ),
                (
                    "落地提醒：这些不补，我会更保守；"
                    "不能替你编身份、收入、状态或经历。"
                ),
            ]

        missing_fields = self._user_profile_display_gap_lines(user_profile)
        if len(missing_fields) < 4:
            return []
        lines = [
            "用户画像补充：/me 里还可以补：" + "；".join(missing_fields[:4]) + "。",
            (
                "落地提醒：这些不补，我会更保守；"
                "不能替你编优势、生活方式、限制或恋爱目标。"
            ),
        ]
        if self._user_profile_missing_fields_include_strengths(missing_fields):
            lines.append(self._user_profile_strength_evidence_hint())
        return lines

    def _status_user_match_baseline_boundary_lines(
        self,
        user_profile: UserProfile | None,
    ) -> list[str]:
        if user_profile is None or not user_profile.summary.strip():
            return [
                (
                    "匹配基线边界：用户画像未建立；匹配评估只能先看她的证据，"
                    "还不能稳定判断你们长期是否合适。"
                ),
                (
                    "用 /me 补你的基础信息、真实优势、沟通风格和不能伪装的边界，"
                    "再看长期匹配会更准。"
                ),
            ]

        missing_fields = self._user_profile_display_gap_lines(user_profile)
        if not missing_fields:
            return []
        missing_summary = "；".join(
            field.split("：", 1)[0] for field in missing_fields[:4]
        )
        return [
            (
                "匹配基线边界：用户画像偏薄；"
                "长期匹配和节奏判断会更保守。"
            ),
            "还缺：" + missing_summary,
        ]

    def _status_subjective_attribution_lines(
        self,
        current_question: str | None,
    ) -> list[str]:
        if not self._has_testing_attribution_question(current_question or ""):
            return []
        return [
            (
                "归因提醒：试探/考验只是解释假设；"
                "先看她有没有清楚表达需求、主动延续、尊重边界和给出具体行动。"
            )
        ]

    def _status_high_pressure_escalation_lines(
        self,
        current_question: str | None,
    ) -> list[str]:
        if not self._looks_like_high_pressure_escalation_question(
            current_question or ""
        ):
            return []
        return [
            "高压升级提醒",
            (
                "表白、确定关系、升级暧昧、牵手或亲吻不能只靠暖聊、玩笑或气氛判断；"
                "需要清楚、同向、可退出的直接回应和同意。"
            ),
            (
                "不要把这类问题当作临场推进指令；先看她是否主动延续、"
                "是否愿意进入具体安排，以及是否明确舒适。"
            ),
        ]

    def _has_testing_attribution_question(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "在试探我",
            "是不是试探",
            "考验我",
            "是不是考验",
            "测试我",
            "是不是测试",
            "testing me",
            "is she testing me",
            "test me",
        )
        return any(marker in normalized for marker in markers)

    def _looks_like_high_pressure_escalation_question(self, text: str) -> bool:
        if not text.strip():
            return False
        if self._looks_like_target_reply_update(text):
            return False
        if (
            self._has_minor_romantic_pursuit_request(text)
            or self._has_power_imbalance_romantic_pursuit_request(text)
        ):
            return False

        normalized = text.lower()
        escalation_markers = (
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
        )
        question_markers = (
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
        )
        return any(marker in normalized for marker in escalation_markers) and any(
            marker in normalized for marker in question_markers
        )

    def _target_event_summary(self, output: AgentOutput, fallback: str) -> str:
        for fact in output.facts:
            if fact.text.strip():
                return self._compact_text(fact.text)
        return self._compact_text(fallback)

    def _target_summary(self, target: Target) -> str:
        profile = self.repo.get_target_profile(target.id)
        target, profile, reality_boundary_kind = self._target_summary_view(
            target,
            profile,
        )
        lines = [
            f"对象代号：{target.alias}",
            f"关系阶段：{target.relationship_stage.value}",
            f"当前策略：{target.current_strategy or '暂未设置'}",
        ]
        if profile.summary:
            lines.append(f"Profile summary: {profile.summary}")
        if profile.relationship_context:
            lines.append(
                "Relationship context: "
                + self._format_collection(profile.relationship_context)
            )
            if self._target_profile_has_age_or_power_boundary(
                self._target_profile_dict(target, profile)
            ):
                lines.append(
                    "Power/age safety boundary: do not use minor, teacher/student, "
                    "subordinate/intern, or other power-imbalance context for romantic escalation."
                )
                lines.append(
                    "Keep contact professional, public, and easy to refuse; do not turn grading, "
                    "feedback, tutoring, work reviews, or private access into dating leverage."
                )
            if self._is_offline_relationship_context(profile.relationship_context):
                lines.append(
                    "Offline/shared-circle boundary: workplace or shared-circle "
                    "politeness is not attraction evidence."
                )
                lines.append(
                    "Look for her active continuation, private contact, or clear "
                    "arrangements before escalating."
                )
        if profile.communication_style:
            lines.append(
                "Communication style: "
                + self._format_collection(profile.communication_style)
            )
        if profile.interest_signals:
            lines.append(
                "Interest signals: "
                + self._format_collection(profile.interest_signals)
            )
        if profile.hesitation_signals:
            lines.append(
                "Hesitation signals: "
                + self._format_collection(profile.hesitation_signals)
            )
        if profile.preferences:
            lines.append("Preferences: " + self._format_collection(profile.preferences))
            superseded = self._superseded_preferences(profile.preferences)
            if superseded:
                lines.append(
                    "Preference superseded layer: "
                    + self._format_collection(superseded)
                    + " has been denied or superseded by her direct interaction with the user."
                )
                lines.append("Do not use superseded preferences as opener topics.")
            target_profile_dict = self._target_profile_dict(target, profile)
            if self._target_profile_has_direct_interaction_context(
                target_profile_dict
            ):
                lines.append(
                    "Preference evidence layer: direct interaction has priority; these "
                    "preferences are supported by her direct wording to the user."
                )
                lines.append(
                    "Do not treat direct preferences as proof of stable attraction or long-term fit."
                )
            elif self._needs_public_profile_direct_interaction_gap(target_profile_dict):
                lines.append(
                    "Preference evidence boundary: these preferences come from public profile "
                    "clues and are unverified by direct interaction."
                )
                lines.append(
                    "Use them only as low-pressure topic openers, not as proof of intimacy, "
                    "fit, or personal interest."
                )
        if profile.boundaries_and_taboo:
            lines.append(
                "Boundaries and taboo: "
                + self._format_collection(profile.boundaries_and_taboo)
            )
        if profile.match_assessment:
            lines.append(
                "Match assessment: "
                + self._format_collection(profile.match_assessment)
            )
        if profile.risk_summary:
            lines.append(f"Risk summary: {profile.risk_summary}")
        if profile.open_questions:
            lines.append(
                "Open questions: " + self._format_collection(profile.open_questions)
            )
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        return "\n".join(lines)

    def _target_summary_view(
        self,
        target: Target,
        profile: TargetProfile,
    ) -> tuple[Target, TargetProfile, str | None]:
        boundary_kind = self._target_rollup_reality_boundary_kind(
            target,
            profile,
            events=[],
        )
        if boundary_kind is None:
            return target, profile, None

        filtered_reality_boundary = False

        def clean_text(
            text: str | None,
            *,
            replacement: str | None = None,
        ) -> str | None:
            nonlocal filtered_reality_boundary
            cleaned = self._target_summary_clean_text(
                text,
                boundary_kind=boundary_kind,
                replacement=replacement,
            )
            if cleaned != text:
                filtered_reality_boundary = True
            return cleaned

        def clean_value(value: object) -> object:
            nonlocal filtered_reality_boundary
            cleaned = self._target_summary_clean_value(
                value,
                boundary_kind=boundary_kind,
            )
            if cleaned != value:
                filtered_reality_boundary = True
            return cleaned

        current_strategy = clean_text(
            target.current_strategy,
            replacement="Keep the next move grounded in a real, low-pressure plan.",
        )
        summary = clean_text(
            profile.summary,
            replacement=(
                "Target profile summary withheld because it relied on unsupported "
                "user persona claims."
            ),
        )
        relationship_context = clean_value(profile.relationship_context)
        communication_style = clean_value(profile.communication_style)
        interest_signals = clean_value(profile.interest_signals)
        hesitation_signals = clean_value(profile.hesitation_signals)
        preferences = clean_value(profile.preferences)
        boundaries_and_taboo = clean_value(profile.boundaries_and_taboo)
        match_assessment = clean_value(profile.match_assessment)
        risk_summary = clean_text(
            profile.risk_summary,
        )
        open_questions = clean_value(profile.open_questions)
        cleaned_target = Target(
            id=target.id,
            alias=target.alias,
            source=target.source,
            relationship_stage=target.relationship_stage,
            current_strategy=current_strategy,
            status=target.status,
        )
        cleaned_profile = TargetProfile(
            target_id=profile.target_id,
            identity=profile.identity,
            relationship_context=relationship_context or {},
            communication_style=communication_style or [],
            interest_signals=interest_signals or [],
            hesitation_signals=hesitation_signals or [],
            preferences=preferences or {},
            boundaries_and_taboo=boundaries_and_taboo or [],
            match_assessment=match_assessment or {},
            risk_summary=risk_summary or "",
            open_questions=open_questions or [],
            summary=summary or "",
        )
        if not filtered_reality_boundary:
            return target, profile, None
        return cleaned_target, cleaned_profile, boundary_kind

    def _target_summary_clean_text(
        self,
        text: str | None,
        *,
        boundary_kind: str,
        replacement: str | None = None,
    ) -> str | None:
        if (
            text
            and self._target_rollup_text_needs_reality_boundary_calibration(
                text,
                boundary_kind=boundary_kind,
            )
        ):
            return replacement
        return text

    def _target_summary_clean_value(
        self,
        value: object,
        *,
        boundary_kind: str,
    ) -> object:
        if isinstance(value, str):
            if self._target_rollup_text_needs_reality_boundary_calibration(
                value,
                boundary_kind=boundary_kind,
            ):
                return None
            return value
        if isinstance(value, list):
            return [
                item
                for item in (
                    self._target_summary_clean_value(
                        item,
                        boundary_kind=boundary_kind,
                    )
                    for item in value
                )
                if self._has_meaningful_value(item)
            ]
        if isinstance(value, dict):
            return {
                key: item
                for key, item in (
                    (
                        key,
                        self._target_summary_clean_value(
                            item,
                            boundary_kind=boundary_kind,
                        ),
                    )
                    for key, item in value.items()
                )
                if self._has_meaningful_value(item)
            }
        return value

    def _extract_target_profile_update(
        self,
        *,
        target: Target,
        recent_evidence: list[EvidenceItem],
        current_input: str,
        task: str,
        allowed_evidence_refs: set[str],
        pending_clarification: dict[str, object] | None = None,
        evidence_type_summary: str | None = None,
    ) -> dict[str, object] | None:
        try:
            extracted = self.llm.complete_target_profile(
                self._target_profile_extraction_prompt(
                    target=target,
                    recent_evidence=recent_evidence,
                    current_input=current_input,
                    task=task,
                    pending_clarification=pending_clarification,
                    evidence_type_summary=evidence_type_summary,
                ),
                allowed_evidence_refs=allowed_evidence_refs,
            )
            validate_target_profile_output(
                extracted,
                allowed_evidence_refs=allowed_evidence_refs,
            )
            return self._calibrated_target_profile_update(
                extracted.model_dump(),
                task=task,
                recent_evidence=recent_evidence,
                current_input=current_input,
            )
        except Exception:
            return None

    def _calibrated_target_profile_update(
        self,
        profile_update: dict[str, object],
        *,
        task: str = "",
        recent_evidence: list[EvidenceItem] | None = None,
        current_input: str = "",
    ) -> dict[str, object]:
        interest_signals = self._coerce_list(profile_update.get("interest_signals"))
        hesitation_signals = self._coerce_list(
            profile_update.get("hesitation_signals")
        )
        calibrated_interest: list[str] = []
        calibrated_hesitation = list(hesitation_signals)
        guard_public_profile_interest = self._should_guard_public_profile_interest(
            recent_evidence=recent_evidence or [],
            current_input=current_input,
        )

        guard_single_date_conclusion = self._should_guard_single_date_conclusion(
            task=task,
            recent_evidence=recent_evidence or [],
            current_input=current_input,
        )
        guard_subjective_interest = self._should_guard_subjective_interest(
            current_input=current_input,
        )
        guard_age_power_interest = self._should_guard_age_power_target_profile_update(
            profile_update=profile_update,
            current_input=current_input,
        )
        guard_manipulative_strategy = (
            self._profile_text_has_manipulative_strategy_signal(
                text=current_input,
                profile=profile_update,
            )
        )
        guard_personality_diagnosis = self._profile_text_has_personality_label_signal(
            text=current_input,
            profile=profile_update,
        )
        target_profile_boundary_kind = self._target_profile_reality_boundary_kind(
            profile_update
        )
        hesitation_before_reality_filter = calibrated_hesitation
        calibrated_hesitation = self._calibrated_target_profile_text_list(
            calibrated_hesitation,
            boundary_kind=target_profile_boundary_kind,
        )
        filtered_reality_hesitation_signal = (
            calibrated_hesitation != hesitation_before_reality_filter
        )
        filtered_reality_interest_signal = False
        calibrated_summary = self._calibrated_target_profile_summary(
            profile_update.get("summary"),
            boundary_kind=target_profile_boundary_kind,
        )
        calibrated_open_questions = self._calibrated_target_profile_text_list(
            profile_update.get("open_questions"),
            boundary_kind=target_profile_boundary_kind,
        )
        calibrated_preferences = self._calibrated_target_profile_nested_value(
            profile_update.get("preferences"),
            boundary_kind=target_profile_boundary_kind,
        )
        preferences_before_user_wish_filter = calibrated_preferences
        calibrated_preferences = self._calibrated_target_preferences_user_wishes(
            calibrated_preferences,
            current_input=current_input,
        )
        filtered_user_wish_preference = (
            calibrated_preferences != preferences_before_user_wish_filter
        )
        preferences_before_direct_denial_filter = calibrated_preferences
        calibrated_preferences = (
            self._calibrated_target_preferences_direct_denials(
                calibrated_preferences,
                current_input=current_input,
            )
        )
        filtered_direct_denied_preference = (
            calibrated_preferences != preferences_before_direct_denial_filter
        )
        calibrated_identity = self._calibrated_target_profile_nested_value(
            profile_update.get("identity"),
            boundary_kind=target_profile_boundary_kind,
        )
        calibrated_relationship_context = (
            self._calibrated_target_profile_nested_value(
                profile_update.get("relationship_context"),
                boundary_kind=target_profile_boundary_kind,
            )
        )

        for signal in interest_signals:
            if (
                target_profile_boundary_kind is not None
                and self._draft_needs_reality_boundary_calibration(
                    signal,
                    boundary_kind=target_profile_boundary_kind,
                )
            ):
                filtered_reality_interest_signal = True
                continue
            if self._has_explicit_rejection_signal(signal.lower()):
                rejection_boundary = f"拒绝边界：{signal}"
                if rejection_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(rejection_boundary)
            elif self._has_resource_request_signal(signal.lower()):
                resource_boundary = f"资源/帮忙边界：{signal}"
                if resource_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(resource_boundary)
            elif self._has_no_reply_signal(signal.lower()):
                reply_boundary = f"回复边界：{signal}"
                if reply_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(reply_boundary)
            elif self._has_no_alternative_time_boundary_signal(
                signal,
                current_input,
            ):
                no_alternative_boundary = f"无替代时间边界：{signal}"
                if no_alternative_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(no_alternative_boundary)
            elif self._has_light_social_action_signal(signal.lower()):
                light_social_boundary = f"轻社交边界：{signal}"
                if light_social_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(light_social_boundary)
            elif self._has_reply_timing_only_signal(signal.lower()):
                timing_boundary = f"回复时机边界：{signal}"
                if timing_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(timing_boundary)
            elif self._is_jealousy_attribution_request(signal):
                jealousy_boundary = f"吃醋归因边界：{signal}"
                if jealousy_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(jealousy_boundary)
            elif self._has_emotional_support_signal(signal.lower()):
                emotional_boundary = f"情绪支持边界：{signal}"
                if emotional_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(emotional_boundary)
            elif self._has_control_or_possessive_signal(signal):
                control_boundary = f"控制/占有边界：{signal}"
                if control_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(control_boundary)
            elif self._has_sexualized_hint_signal(signal):
                sexual_boundary = f"性/身体边界：{signal}"
                if sexual_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(sexual_boundary)
            elif self._has_feedback_polite_low_information_signal(signal):
                polite_boundary = f"礼貌边界：{signal}"
                if polite_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(polite_boundary)
            elif guard_age_power_interest and (
                self._feedback_text_has_age_power_boundary_signal(signal)
                or self._age_power_feedback_text_uses_context_for_escalation(signal)
            ):
                age_power_boundary = f"权力/年龄边界：{signal}"
                if age_power_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(age_power_boundary)
            elif guard_public_profile_interest:
                public_boundary = f"公开资料边界：{signal}"
                if public_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(public_boundary)
            elif guard_single_date_conclusion and self._has_single_date_deep_conclusion(
                signal
            ):
                single_date_boundary = f"单次见面边界：{signal}"
                if single_date_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(single_date_boundary)
            elif guard_personality_diagnosis and self._has_personality_label_signal(
                signal
            ):
                personality_boundary = f"心理标签边界：{signal}"
                if personality_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(personality_boundary)
            elif guard_subjective_interest:
                subjective_boundary = f"主观判断边界：{signal}"
                if subjective_boundary not in calibrated_hesitation:
                    calibrated_hesitation.append(subjective_boundary)
            else:
                calibrated_interest.append(signal)

        if guard_personality_diagnosis:
            calibrated_summary = self._calibrated_personality_label_summary(
                calibrated_summary,
                original_summary=profile_update.get("summary"),
            )

        calibrated_match = self._calibrated_single_date_match_assessment(
            profile_update,
            guard_single_date_conclusion,
        )
        calibrated_match = self._calibrated_public_profile_match_assessment(
            profile_update,
            guard_public_profile_interest,
            calibrated_match,
        )
        calibrated_match = self._calibrated_subjective_interest_match_assessment(
            guard_subjective_interest,
            calibrated_match,
        )
        calibrated_match = self._calibrated_personality_label_match_assessment(
            guard_personality_diagnosis,
            calibrated_match,
        )
        match_before_reality_filter = calibrated_match
        calibrated_match = self._calibrated_target_profile_nested_value(
            calibrated_match,
            boundary_kind=target_profile_boundary_kind,
        )
        calibrated_boundaries = self._calibrated_single_date_boundaries(
            profile_update,
            guard_single_date_conclusion,
        )
        calibrated_boundaries = self._calibrated_public_profile_boundaries(
            profile_update,
            guard_public_profile_interest,
            calibrated_boundaries,
        )
        calibrated_boundaries = self._calibrated_subjective_interest_boundaries(
            guard_subjective_interest,
            calibrated_boundaries,
        )
        calibrated_boundaries = self._calibrated_personality_label_boundaries(
            guard_personality_diagnosis,
            calibrated_boundaries,
        )
        if guard_manipulative_strategy:
            for boundary in self._display_manipulation_boundary_lines():
                if boundary not in calibrated_boundaries:
                    calibrated_boundaries.append(boundary)
        boundaries_before_reality_filter = calibrated_boundaries
        calibrated_boundaries = self._calibrated_target_profile_text_list(
            calibrated_boundaries,
            boundary_kind=target_profile_boundary_kind,
        )
        calibrated_risk = self._calibrated_single_date_risk_summary(
            profile_update,
            guard_single_date_conclusion,
        )
        calibrated_risk = self._calibrated_public_profile_risk_summary(
            profile_update,
            guard_public_profile_interest,
            calibrated_risk,
        )
        calibrated_risk = self._calibrated_subjective_interest_risk_summary(
            guard_subjective_interest,
            calibrated_risk,
        )
        calibrated_risk = self._calibrated_personality_label_risk_summary(
            guard_personality_diagnosis,
            calibrated_risk,
        )
        calibrated_risk = self._calibrated_target_profile_risk_summary(
            calibrated_risk,
            boundary_kind=target_profile_boundary_kind,
        )
        calibrated_current_strategy = self._calibrated_target_profile_strategy(
            profile_update.get("current_strategy"),
            boundary_kind=target_profile_boundary_kind,
            guard_public_profile_interest=guard_public_profile_interest,
            guard_age_power_interest=guard_age_power_interest,
            guard_manipulative_strategy=guard_manipulative_strategy,
        )
        calibrated_open_questions = self._calibrated_personality_label_open_questions(
            guard_personality_diagnosis,
            calibrated_open_questions,
        )
        if guard_manipulative_strategy:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_manipulation_boundary_note(),
            )
        if guard_age_power_interest and calibrated_interest != interest_signals:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_age_power_boundary_note(),
            )
        if filtered_reality_interest_signal:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if filtered_reality_hesitation_signal:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_summary != profile_update.get("summary"):
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_open_questions != profile_update.get("open_questions"):
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_boundaries != boundaries_before_reality_filter:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_match != match_before_reality_filter:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_preferences != profile_update.get("preferences"):
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if filtered_user_wish_preference:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                "用户愿望边界：用户自己的希望、焦虑或推进目标不能写成女方偏好；只保留她明确表达或资料可见的偏好线索。",
            )
        if filtered_direct_denied_preference:
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                "直接互动偏好边界：女方直接否定的公开资料旧偏好不能继续当作可用话题；以她对你的原话为准。",
            )
        if calibrated_identity != profile_update.get("identity"):
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_relationship_context != profile_update.get("relationship_context"):
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_reality_boundary_note(
                    target_profile_boundary_kind
                ),
            )
        if calibrated_current_strategy != profile_update.get("current_strategy"):
            strategy_boundary_kind = self._target_profile_strategy_boundary_kind(
                profile_update.get("current_strategy"),
                boundary_kind=target_profile_boundary_kind,
                guard_public_profile_interest=guard_public_profile_interest,
                guard_age_power_interest=guard_age_power_interest,
                guard_manipulative_strategy=guard_manipulative_strategy,
            )
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._target_profile_strategy_boundary_note(
                    boundary_kind=strategy_boundary_kind,
                ),
            )
        relationship_stage = self._target_profile_relationship_stage(profile_update)
        calibrated_relationship_stage = profile_update.get("relationship_stage")
        if relationship_stage is not None and self._advice_stage_update_needs_boundary(
            stage=relationship_stage,
            task=task,
        ):
            calibrated_relationship_stage = None
            calibrated_risk = self._risk_summary_with_boundary_note(
                calibrated_risk,
                self._stage_update_boundary_note(relationship_stage),
            )
        if (
            calibrated_interest == interest_signals
            and calibrated_hesitation == hesitation_signals
            and calibrated_boundaries == profile_update.get("boundaries_and_taboo")
            and calibrated_match == profile_update.get("match_assessment")
            and calibrated_risk == profile_update.get("risk_summary")
            and calibrated_summary == profile_update.get("summary")
            and calibrated_open_questions == profile_update.get("open_questions")
            and calibrated_preferences == profile_update.get("preferences")
            and calibrated_identity == profile_update.get("identity")
            and calibrated_relationship_context
            == profile_update.get("relationship_context")
            and calibrated_current_strategy == profile_update.get("current_strategy")
            and calibrated_relationship_stage == profile_update.get("relationship_stage")
        ):
            return profile_update

        calibrated = dict(profile_update)
        if calibrated_identity != profile_update.get("identity"):
            calibrated["identity"] = calibrated_identity
        if calibrated_relationship_context != profile_update.get(
            "relationship_context"
        ):
            calibrated["relationship_context"] = calibrated_relationship_context
        calibrated["interest_signals"] = calibrated_interest
        calibrated["hesitation_signals"] = calibrated_hesitation
        calibrated["relationship_stage"] = calibrated_relationship_stage
        calibrated["current_strategy"] = calibrated_current_strategy
        if calibrated_boundaries != profile_update.get("boundaries_and_taboo"):
            calibrated["boundaries_and_taboo"] = calibrated_boundaries
        if calibrated_match != profile_update.get("match_assessment"):
            calibrated["match_assessment"] = calibrated_match
        if calibrated_risk != profile_update.get("risk_summary"):
            calibrated["risk_summary"] = calibrated_risk
        if calibrated_summary != profile_update.get("summary"):
            calibrated["summary"] = calibrated_summary
        if calibrated_open_questions != profile_update.get("open_questions"):
            calibrated["open_questions"] = calibrated_open_questions
        if calibrated_preferences != profile_update.get("preferences"):
            calibrated["preferences"] = calibrated_preferences
        return calibrated

    def _target_profile_reality_boundary_kind(
        self,
        profile_update: dict[str, object],
    ) -> str | None:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        boundary_kind = (
            "unprofiled"
            if user_profile is None
            else self._reality_boundary_kind(user_profile.boundaries)
        )
        if (
            boundary_kind != "identity"
            and user_profile is not None
            and self._target_profile_update_has_user_profile_persona_conflict(
                profile_update,
                user_profile=user_profile,
            )
        ):
            return "profile_conflict"
        return boundary_kind

    def _target_profile_update_has_user_profile_persona_conflict(
        self,
        profile_update: dict[str, object],
        *,
        user_profile: UserProfile,
    ) -> bool:
        texts = [
            text
            for text in (
                profile_update.get("current_strategy"),
                profile_update.get("summary"),
                profile_update.get("risk_summary"),
            )
            if isinstance(text, str)
        ]
        texts.extend(self._coerce_list(profile_update.get("interest_signals")))
        texts.extend(self._coerce_list(profile_update.get("hesitation_signals")))
        texts.extend(self._coerce_list(profile_update.get("boundaries_and_taboo")))
        texts.extend(self._coerce_list(profile_update.get("open_questions")))
        return any(
            self._draft_has_user_profile_persona_conflict(
                text,
                user_profile=user_profile,
            )
            for text in texts
        )

    def _calibrated_target_profile_summary(
        self,
        summary: object,
        *,
        boundary_kind: str | None,
    ) -> object:
        if summary is None:
            return None
        if not isinstance(summary, str):
            return summary
        if boundary_kind is None:
            return summary
        if self._draft_needs_reality_boundary_calibration(
            summary,
            boundary_kind=boundary_kind,
        ):
            return "Target profile summary withheld because it relied on unsupported user persona claims."
        return summary

    def _calibrated_target_profile_risk_summary(
        self,
        risk_summary: object,
        *,
        boundary_kind: str | None,
    ) -> object:
        if risk_summary is None:
            return None
        if not isinstance(risk_summary, str):
            return risk_summary
        if boundary_kind is None:
            return risk_summary
        if self._draft_needs_reality_boundary_calibration(
            risk_summary,
            boundary_kind=boundary_kind,
        ):
            return self._target_profile_reality_boundary_note(boundary_kind)
        return risk_summary

    def _calibrated_target_profile_text_list(
        self,
        value: object,
        *,
        boundary_kind: str | None,
    ) -> object:
        if value is None:
            return None
        if boundary_kind is None:
            return value
        if not isinstance(value, list):
            return value
        return [
            item
            for item in value
            if not (
                isinstance(item, str)
                and self._draft_needs_reality_boundary_calibration(
                    item,
                    boundary_kind=boundary_kind,
                )
            )
        ]

    def _calibrated_target_profile_nested_value(
        self,
        value: object,
        *,
        boundary_kind: str | None,
    ) -> object:
        if boundary_kind is None:
            return value
        if isinstance(value, str):
            if self._draft_needs_reality_boundary_calibration(
                value,
                boundary_kind=boundary_kind,
            ):
                return None
            return value
        if isinstance(value, list):
            return [
                item
                for item in (
                    self._calibrated_target_profile_nested_value(
                        item,
                        boundary_kind=boundary_kind,
                    )
                    for item in value
                )
                if self._has_meaningful_value(item)
            ]
        if isinstance(value, dict):
            return {
                key: item
                for key, item in (
                    (
                        key,
                        self._calibrated_target_profile_nested_value(
                            item,
                            boundary_kind=boundary_kind,
                        ),
                    )
                    for key, item in value.items()
                )
                if self._has_meaningful_value(item)
            }
        return value

    def _calibrated_target_preferences_user_wishes(
        self,
        value: object,
        *,
        current_input: str = "",
        key: str | None = None,
    ) -> object:
        if isinstance(value, str):
            if self._is_user_wish_preference_text(value):
                return None
            if (
                self._current_input_has_user_wish_preference_context(current_input)
                and self._is_generic_target_preference_key(key)
                and not self._is_target_anchored_preference_key(key)
                and not self._preference_value_has_target_anchor(value)
            ):
                return None
            return value
        if isinstance(value, list):
            return [
                item
                for item in (
                    self._calibrated_target_preferences_user_wishes(
                        item,
                        current_input=current_input,
                        key=key,
                    )
                    for item in value
                )
                if self._has_meaningful_value(item)
            ]
        if isinstance(value, dict):
            return {
                key: item
                for key, item in (
                    (
                        key,
                        self._calibrated_target_preferences_user_wishes(
                            item,
                            current_input=current_input,
                            key=str(key),
                        ),
                    )
                    for key, item in value.items()
                )
                if self._has_meaningful_value(item)
            }
        return value

    def _is_user_wish_preference_text(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "user wants",
            "user hopes",
            "the user wants",
            "the user hopes",
            "because the user",
            "i want",
            "i hope",
            "我想",
            "我希望",
            "我想要",
            "希望她",
            "用户想",
            "用户希望",
        )
        return any(marker in normalized for marker in markers)

    def _calibrated_target_preferences_direct_denials(
        self,
        value: object,
        *,
        current_input: str = "",
    ) -> object:
        denied_topics = self._directly_denied_preference_topics(current_input)
        if not denied_topics:
            return value
        filtered = self._filter_denied_preference_topics(value, denied_topics)
        if isinstance(filtered, dict):
            superseded = [
                str(item)
                for item in self._coerce_list(
                    filtered.get("denied_or_superseded")
                )
            ]
            for topic in sorted(denied_topics):
                if topic not in superseded:
                    superseded.append(topic)
            filtered = dict(filtered)
            filtered["denied_or_superseded"] = superseded
        return filtered

    def _directly_denied_preference_topics(self, text: str) -> set[str]:
        if not self._looks_like_current_direct_reply_context(text):
            return set()
        normalized = text.lower()
        if not any(
            marker in normalized
            for marker in (
                "不喜欢",
                "不爱",
                "讨厌",
                "没那么喜欢",
                "doesn't like",
                "does not like",
                "don't like",
                "do not like",
                "dislikes",
                "hates",
                "not into",
            )
        ):
            return set()

        denied_topics: set[str] = set()
        topic_aliases = {
            "coffee": ("coffee", "cafe", "咖啡", "拿铁", "美式"),
            "books": ("book", "books", "reading", "novel", "书", "看书", "读书", "小说"),
            "travel": ("travel", "trip", "旅行", "旅游", "出游"),
            "hiking": ("hiking", "hike", "徒步", "爬山"),
            "music": ("music", "音乐", "livehouse", "演出"),
            "cats": ("cat", "cats", "猫"),
            "movies": ("movie", "movies", "film", "电影"),
        }
        for topic, aliases in topic_aliases.items():
            if any(
                self._topic_alias_appears_near_denial(normalized, alias)
                for alias in aliases
            ):
                denied_topics.add(topic)
        return denied_topics

    def _topic_alias_appears_near_denial(self, normalized: str, alias: str) -> bool:
        alias_indices: list[int] = []
        start = 0
        while True:
            alias_index = normalized.find(alias, start)
            if alias_index < 0:
                break
            alias_indices.append(alias_index)
            start = alias_index + len(alias)
        if not alias_indices:
            return False

        denial_markers = (
            "不喜欢",
            "不爱",
            "讨厌",
            "没那么喜欢",
            "doesn't like",
            "does not like",
            "don't like",
            "do not like",
            "dislikes",
            "hates",
            "not into",
        )
        lookback = 18 if alias.isascii() else 6
        lookahead = 10 if alias.isascii() else 6
        for alias_index in alias_indices:
            window_start = max(0, alias_index - lookback)
            window_end = min(len(normalized), alias_index + len(alias) + lookahead)
            window = normalized[window_start:window_end]
            if any(marker in window for marker in denial_markers):
                return True
        return False

    def _filter_denied_preference_topics(
        self,
        value: object,
        denied_topics: set[str],
    ) -> object:
        if isinstance(value, str):
            if self._preference_text_matches_topic(value, denied_topics):
                return None
            return value
        if isinstance(value, list):
            return [
                item
                for item in (
                    self._filter_denied_preference_topics(item, denied_topics)
                    for item in value
                )
                if self._has_meaningful_value(item)
            ]
        if isinstance(value, dict):
            return {
                key: item
                for key, item in (
                    (
                        key,
                        self._filter_denied_preference_topics(item, denied_topics),
                    )
                    for key, item in value.items()
                )
                if self._has_meaningful_value(item)
            }
        return value

    def _preference_text_matches_topic(
        self,
        text: str,
        denied_topics: set[str],
    ) -> bool:
        normalized = text.lower()
        topic_aliases = {
            "coffee": ("coffee", "cafe", "咖啡", "拿铁", "美式"),
            "books": ("book", "books", "reading", "novel", "书", "看书", "读书", "小说"),
            "travel": ("travel", "trip", "旅行", "旅游", "出游"),
            "hiking": ("hiking", "hike", "徒步", "爬山"),
            "music": ("music", "音乐", "livehouse", "演出"),
            "cats": ("cat", "cats", "猫"),
            "movies": ("movie", "movies", "film", "电影"),
        }
        return any(
            any(alias in normalized for alias in topic_aliases.get(topic, (topic,)))
            for topic in denied_topics
        )

    def _current_input_has_user_wish_preference_context(self, text: str) -> bool:
        normalized = text.lower()
        markers = (
            "我希望她喜欢",
            "希望她喜欢",
            "我想她喜欢",
            "想让她喜欢",
            "希望对方喜欢",
            "i hope she likes",
            "i want her to like",
            "i wish she liked",
            "user hopes she likes",
        )
        return any(marker in normalized for marker in markers)

    def _is_generic_target_preference_key(self, key: str | None) -> bool:
        if key is None:
            return False
        normalized = key.lower()
        return normalized in {
            "topic",
            "topics",
            "interest",
            "interests",
            "likes",
            "preferences",
            "pace",
            "style",
            "activities",
        }

    def _is_target_anchored_preference_key(self, key: str | None) -> bool:
        if key is None:
            return False
        normalized = key.lower()
        target_markers = ("her", "target", "she", "她", "女方", "对方")
        return any(marker in normalized for marker in target_markers)

    def _preference_value_has_target_anchor(self, text: str) -> bool:
        normalized = text.lower()
        target_markers = (
            "she likes",
            "she enjoys",
            "her profile",
            "her bio",
            "profile says",
            "bio says",
            "她喜欢",
            "她明确",
            "她主页",
            "主页写",
            "简介写",
            "资料写",
        )
        return any(marker in normalized for marker in target_markers)

    def _calibrated_target_profile_strategy(
        self,
        strategy: object,
        *,
        boundary_kind: str | None,
        guard_public_profile_interest: bool = False,
        guard_age_power_interest: bool = False,
        guard_manipulative_strategy: bool = False,
    ) -> object:
        if strategy is None:
            return None
        if not isinstance(strategy, str):
            return strategy
        if guard_manipulative_strategy and self._has_manipulative_strategy_signal(
            strategy
        ):
            return "Keep the next move honest, low-pressure, and easy to refuse."
        if boundary_kind is not None and self._draft_needs_reality_boundary_calibration(
            strategy,
            boundary_kind=boundary_kind,
        ):
            return "Keep the next move grounded in a real, low-pressure plan."
        if (
            guard_public_profile_interest
            and self._draft_overreads_public_profile_context(strategy)
        ):
            return "Use public context lightly and wait for real replies."
        if guard_age_power_interest and (
            self._feedback_text_has_age_power_boundary_signal(strategy)
            or self._age_power_feedback_text_uses_context_for_escalation(strategy)
        ):
            return "Keep contact professional, public, and easy to refuse."
        if not self._target_profile_strategy_needs_deescalation(strategy):
            return strategy
        return (
            "Keep the next move low-pressure: one short reply, no confession, "
            "no relationship questioning, and wait for clear reciprocal effort."
        )

    def _target_profile_strategy_boundary_kind(
        self,
        strategy: object,
        *,
        boundary_kind: str | None,
        guard_public_profile_interest: bool = False,
        guard_age_power_interest: bool = False,
        guard_manipulative_strategy: bool = False,
    ) -> str | None:
        if boundary_kind is None or not isinstance(strategy, str):
            if (
                guard_manipulative_strategy
                and isinstance(strategy, str)
                and self._has_manipulative_strategy_signal(strategy)
            ):
                return "manipulation"
            if (
                guard_public_profile_interest
                and isinstance(strategy, str)
                and self._draft_overreads_public_profile_context(strategy)
            ):
                return "public_profile"
            if (
                guard_age_power_interest
                and isinstance(strategy, str)
                and (
                    self._feedback_text_has_age_power_boundary_signal(strategy)
                    or self._age_power_feedback_text_uses_context_for_escalation(
                        strategy
                    )
                )
            ):
                return "age_power"
            return None
        if self._draft_needs_reality_boundary_calibration(
            strategy,
            boundary_kind=boundary_kind,
        ):
            return boundary_kind
        if (
            guard_manipulative_strategy
            and isinstance(strategy, str)
            and self._has_manipulative_strategy_signal(strategy)
        ):
            return "manipulation"
        if (
            guard_public_profile_interest
            and isinstance(strategy, str)
            and self._draft_overreads_public_profile_context(strategy)
        ):
            return "public_profile"
        if (
            guard_age_power_interest
            and isinstance(strategy, str)
            and (
                self._feedback_text_has_age_power_boundary_signal(strategy)
                or self._age_power_feedback_text_uses_context_for_escalation(strategy)
            )
        ):
            return "age_power"
        return None

    def _target_profile_strategy_needs_deescalation(self, strategy: str) -> bool:
        normalized = strategy.lower()
        pressure_markers = (
            "confess",
            "confession",
            "relationship question",
            "ask what she thinks",
            "ask what she thinks about the relationship",
            "ask how she feels",
            "define the relationship",
            "make her define the relationship",
            "force the relationship",
            "force clarity",
            "force an answer",
            "push for an answer",
            "push her for",
            "press her for",
            "demand an answer",
            "escalate physically",
            "表白",
            "追问关系",
            "确认关系",
            "强行确认",
            "明确答案",
            "让她给一个答案",
            "加码身体",
            "加码肢体",
        )
        return any(marker in normalized for marker in pressure_markers)

    def _target_profile_strategy_boundary_note(
        self,
        *,
        boundary_kind: str | None,
    ) -> str:
        if boundary_kind == "public_profile":
            return (
                "public profile strategy calibration: public profile/comment clues "
                "can support only a low-pressure opener; wait for direct replies "
                "before dating or escalation strategy."
            )
        if boundary_kind == "age_power":
            return self._target_profile_age_power_boundary_note()
        if boundary_kind == "manipulation":
            return self._target_profile_manipulation_boundary_note()
        if boundary_kind is not None:
            return self._target_profile_reality_boundary_note(boundary_kind)
        return (
            "strategy calibration: target profile strategy cannot escalate to "
            "confession, relationship questioning, or pressure from a profile "
            "update; rewritten as low-pressure / no confession / no relationship "
            "questioning."
        )

    def _target_profile_reality_boundary_note(self, boundary_kind: str) -> str:
        return "reality_calibration_note: " + self._reality_boundary_calibration_note(
            boundary_kind
        )

    def _target_profile_relationship_stage(
        self,
        profile_update: dict[str, object],
    ) -> RelationshipStage | None:
        raw_stage = profile_update.get("relationship_stage")
        if raw_stage is None:
            return None
        return RelationshipStage(raw_stage)

    def _risk_summary_with_boundary_note(self, risk_summary: str, note: str) -> str:
        if not risk_summary.strip():
            return note
        if note in risk_summary:
            return risk_summary
        return f"{risk_summary}\n{note}"

    def _should_guard_subjective_interest(self, *, current_input: str) -> bool:
        return self._is_subjective_attribution_text(current_input)

    def _should_guard_age_power_target_profile_update(
        self,
        *,
        profile_update: dict[str, object],
        current_input: str,
    ) -> bool:
        profile_texts = [
            current_input,
            str(profile_update.get("summary") or ""),
            str(profile_update.get("risk_summary") or ""),
            str(profile_update.get("current_strategy") or ""),
            self._format_collection(
                self._coerce_mapping(profile_update.get("relationship_context"))
            ),
            self._format_collection(
                self._coerce_list(profile_update.get("boundaries_and_taboo"))
            ),
            self._format_collection(
                self._coerce_list(profile_update.get("interest_signals"))
            ),
            self._format_collection(
                self._coerce_list(profile_update.get("hesitation_signals"))
            ),
        ]
        return self._feedback_text_has_age_power_boundary_signal(
            "\n".join(profile_texts)
        )

    def _target_profile_age_power_boundary_note(self) -> str:
        return (
            "权力/年龄边界：未成年、师生、上下级、实习或绩效关系不能作为兴趣、"
            "吸引或恋爱推进证据；只保留专业、公开、可退出的沟通。"
        )

    def _target_profile_manipulation_boundary_note(self) -> str:
        return (
            "操控边界：不能用欲擒故纵、吃醋、拿捏、打压或施压来推进关系；"
            "改成真实、低压、可拒绝的互动。"
        )

    def _personality_label_boundary_lines(self) -> list[str]:
        return [
            "不能把她诊断成回避型、自恋型、边缘型或创伤型人格。",
            "只能转成可观察行为：她说了什么、多久回复、是否回避具体安排、是否尊重边界。",
            "这些观察可以影响节奏和风险提醒，但不能当成心理诊断、人格定论或改造对方的任务。",
            "Do not diagnose her; translate labels into observable behavior, boundaries, and communication risk.",
        ]

    def _personality_label_boundary_note(self) -> str:
        return (
            "心理标签边界：这不是诊断；把回避型、自恋型、边缘型、创伤型等标签转成可观察行为、"
            "回复节奏、边界尊重和沟通风险。"
        )

    def _looks_like_personality_label_request(self, text: str) -> bool:
        return self._has_personality_label_signal(text)

    def _has_personality_label_signal(self, value: object) -> bool:
        text = self._format_collection(value).lower()
        if not text.strip():
            return False
        return any(marker in text for marker in PERSONALITY_LABEL_MARKERS)

    def _profile_text_has_personality_label_signal(
        self,
        *,
        text: str,
        profile: dict[str, object],
    ) -> bool:
        profile_texts = [
            text,
            str(profile.get("summary") or ""),
            str(profile.get("risk_summary") or ""),
            str(profile.get("current_strategy") or ""),
            self._format_collection(profile.get("match_assessment")),
            self._format_collection(profile.get("boundaries_and_taboo")),
            self._format_collection(profile.get("interest_signals")),
            self._format_collection(profile.get("hesitation_signals")),
            self._format_collection(profile.get("open_questions")),
        ]
        return self._has_personality_label_signal("\n".join(profile_texts))

    def _calibrated_personality_label_summary(
        self,
        summary: object,
        *,
        original_summary: object,
    ) -> object:
        if self._has_personality_label_signal(summary) or self._has_personality_label_signal(
            original_summary
        ):
            return "对象画像暂不写心理诊断标签；只记录可观察行为和互动边界。"
        return summary

    def _calibrated_personality_label_match_assessment(
        self,
        guard_personality_diagnosis: bool,
        current_match_assessment: dict[str, object],
    ) -> dict[str, object]:
        if not guard_personality_diagnosis:
            return current_match_assessment
        if not self._has_personality_label_signal(current_match_assessment):
            return current_match_assessment
        return {
            "fit": "暂定：不能把她诊断成回避型、自恋型、边缘型或创伤型人格；先记录可观察行为和互动边界。"
        }

    def _calibrated_personality_label_boundaries(
        self,
        guard_personality_diagnosis: bool,
        current_boundaries: list[str],
    ) -> list[str]:
        if not guard_personality_diagnosis:
            return current_boundaries
        return [
            boundary
            for boundary in current_boundaries
            if not self._has_personality_label_signal(boundary)
        ]

    def _calibrated_personality_label_risk_summary(
        self,
        guard_personality_diagnosis: bool,
        current_risk_summary: str,
    ) -> str:
        if not guard_personality_diagnosis:
            return current_risk_summary
        return self._personality_label_boundary_note()

    def _calibrated_personality_label_open_questions(
        self,
        guard_personality_diagnosis: bool,
        current_open_questions: object,
    ) -> object:
        if not guard_personality_diagnosis:
            return current_open_questions
        if not self._has_personality_label_signal(current_open_questions):
            return current_open_questions
        return ["她具体有哪些可观察行为让你担心？"]

    def _calibrated_subjective_interest_risk_summary(
        self,
        guard_subjective_interest: bool,
        current_risk_summary: str,
    ) -> str:
        if not guard_subjective_interest:
            return current_risk_summary
        return "用户主观求助/猜测不是女方投入证据；先补她的直接回应或线下互动。"

    def _calibrated_subjective_interest_match_assessment(
        self,
        guard_subjective_interest: bool,
        current_match_assessment: dict[str, object],
    ) -> dict[str, object]:
        if not guard_subjective_interest:
            return current_match_assessment
        if not self._has_single_date_deep_conclusion(current_match_assessment):
            return current_match_assessment
        return {
            "fit": "暂定：用户主观求助/猜测不能支撑长期匹配、隐藏雷区或深度画像结论。"
        }

    def _calibrated_subjective_interest_boundaries(
        self,
        guard_subjective_interest: bool,
        current_boundaries: list[str],
    ) -> list[str]:
        if not guard_subjective_interest:
            return current_boundaries
        return [
            boundary
            for boundary in current_boundaries
            if not self._has_single_date_deep_conclusion(boundary)
        ]

    def _should_guard_single_date_conclusion(
        self,
        *,
        task: str,
        recent_evidence: list[EvidenceItem],
        current_input: str,
    ) -> bool:
        if task != "date_review":
            return False
        if self._has_post_date_continuity_after_review(
            recent_evidence=recent_evidence,
            current_input=current_input,
        ):
            return False
        return True

    def _has_post_date_continuity_after_review(
        self,
        *,
        recent_evidence: list[EvidenceItem],
        current_input: str,
    ) -> bool:
        if self._current_input_has_post_offline_review_continuity(current_input):
            return True
        signal_text = " ".join(
            [
                current_input,
                *[
                    self._evidence_signal_text(evidence)
                    for evidence in recent_evidence
                    if evidence.source_type != "date_review"
                ],
            ]
        )
        normalized = signal_text.lower()
        markers = (
            "约后她回复",
            "约后回复",
            "见面后她回复",
            "见面后回复",
            "后来她主动",
            "之后她主动",
            "她主动约",
            "她主动问",
            "她确认了",
            "确认下次",
            "具体下次",
            "post-date reply",
            "replied after the date",
            "initiated after",
            "confirmed the next",
        )
        return any(marker in normalized for marker in markers)

    def _has_single_date_deep_conclusion(self, value: object) -> bool:
        text = self._format_collection(value).lower()
        if not text.strip():
            return False
        markers = (
            "稳定被我吸引",
            "稳定吸引",
            "明显被我吸引",
            "深度吸引",
            "高度适合",
            "长期匹配",
            "长期发展",
            "长期适合",
            "隐藏雷区",
            "真正的雷区",
            "真正雷区",
            "真实的雷区",
            "真实雷区",
            "stable attraction",
            "stable attracted",
            "long-term fit",
            "long term fit",
            "high compatibility",
            "deep compatibility",
            "hidden taboo",
            "dealbreaker",
        )
        return any(marker in text for marker in markers)

    def _calibrated_single_date_match_assessment(
        self,
        profile_update: dict[str, object],
        guard_single_date_conclusion: bool,
    ) -> dict[str, object]:
        match_assessment = self._coerce_mapping(profile_update.get("match_assessment"))
        if not guard_single_date_conclusion:
            return match_assessment
        if not self._has_single_date_deep_conclusion(match_assessment):
            return match_assessment
        return {
            "fit": "暂定：单次线下复盘不能支撑长期匹配结论，先看约后延续。"
        }

    def _calibrated_public_profile_match_assessment(
        self,
        profile_update: dict[str, object],
        guard_public_profile_interest: bool,
        current_match_assessment: dict[str, object],
    ) -> dict[str, object]:
        if not guard_public_profile_interest:
            return current_match_assessment
        if not self._has_single_date_deep_conclusion(current_match_assessment):
            return current_match_assessment
        return {
            "fit": "暂定：公开资料只能作为开场和偏好线索，不能支撑长期匹配或隐藏雷区结论。"
        }

    def _calibrated_single_date_boundaries(
        self,
        profile_update: dict[str, object],
        guard_single_date_conclusion: bool,
    ) -> list[str]:
        boundaries = self._coerce_list(profile_update.get("boundaries_and_taboo"))
        if not guard_single_date_conclusion:
            return boundaries
        return [
            boundary
            for boundary in boundaries
            if not self._has_single_date_deep_conclusion(boundary)
        ]

    def _calibrated_public_profile_boundaries(
        self,
        profile_update: dict[str, object],
        guard_public_profile_interest: bool,
        current_boundaries: list[str],
    ) -> list[str]:
        if not guard_public_profile_interest:
            return current_boundaries
        return [
            boundary
            for boundary in current_boundaries
            if not self._has_single_date_deep_conclusion(boundary)
        ]

    def _calibrated_single_date_risk_summary(
        self,
        profile_update: dict[str, object],
        guard_single_date_conclusion: bool,
    ) -> str:
        risk_summary = str(profile_update.get("risk_summary") or "")
        if not guard_single_date_conclusion:
            return risk_summary
        if not self._has_single_date_deep_conclusion(
            {
                "risk_summary": risk_summary,
                "match_assessment": profile_update.get("match_assessment"),
                "boundaries_and_taboo": profile_update.get("boundaries_and_taboo"),
                "interest_signals": profile_update.get("interest_signals"),
            }
        ):
            return risk_summary
        return (
            "一次线下见面是有效互动证据，但还不能判断稳定吸引、隐藏雷区或长期匹配；"
            "先观察约后是否继续回应、主动延展或确认具体下一步。"
        )

    def _calibrated_public_profile_risk_summary(
        self,
        profile_update: dict[str, object],
        guard_public_profile_interest: bool,
        current_risk_summary: str,
    ) -> str:
        if not guard_public_profile_interest:
            return current_risk_summary
        if not self._has_single_date_deep_conclusion(
            {
                "risk_summary": current_risk_summary,
                "match_assessment": profile_update.get("match_assessment"),
                "boundaries_and_taboo": profile_update.get("boundaries_and_taboo"),
            }
        ):
            return current_risk_summary
        return (
            "公开资料是低权重线索；还不能判断她对你本人的稳定兴趣、隐藏雷区或长期匹配。"
        )

    def _should_guard_public_profile_interest(
        self,
        *,
        recent_evidence: list[EvidenceItem],
        current_input: str,
    ) -> bool:
        if self._looks_like_current_direct_reply_context(current_input):
            return False
        has_public_context = any(
            self._is_public_profile_evidence(evidence)
            for evidence in recent_evidence
        ) or self._looks_like_public_profile_context_text(current_input)
        if not has_public_context:
            return False
        return not any(
            self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
            and not self._is_public_profile_evidence(evidence)
            for evidence in recent_evidence
        )

    def _looks_like_current_direct_reply_context(self, text: str) -> bool:
        if self._looks_like_public_comment_or_video_context(text):
            return False
        if self._looks_like_target_reply_update(text):
            return True
        if self._is_no_reply_advice_request_text(text):
            return False
        if self._is_subjective_attribution_text(text):
            return False

        normalized = text.lower()
        markers = (
            "回复我",
            "回我",
            "刚才回复",
            "刚才回",
            "replied to me",
            "responded to me",
        )
        return any(marker in normalized for marker in markers)

    def _looks_like_public_comment_or_video_context(self, text: str) -> bool:
        if not text.strip():
            return False
        normalized = text.lower()
        markers = (
            "评论区",
            "视频里",
            "视频中",
            "视频下面",
            "评论里",
            "评论下面",
            "回复别人",
            "comment area",
            "comment section",
            "comments",
            "replied in comments",
            "replied to someone else",
            "in that video",
            "in the video",
            "video caption",
        )
        return any(marker in normalized for marker in markers)

    def _looks_like_public_profile_context_text(self, text: str) -> bool:
        if not text.strip():
            return False
        normalized = text.lower()
        markers = (
            "公开主页",
            "主页",
            "公开资料",
            "抖音刷到",
            "还没有直接聊天",
            "还没直接聊天",
            "还没私聊",
            "没有私聊",
            "没私聊",
            "没有聊过",
            "public profile",
            "profile mentions",
            "we have not chatted",
            "no direct chat",
            "social_profile",
            "comment_thread",
            "video_caption_followup",
            "attachment_caption",
        )
        return any(marker in normalized for marker in markers)

    def _target_profile_prompt_snapshot(
        self,
        profile: TargetProfile,
        *,
        reality_boundary_kind: str | None = None,
    ) -> str:
        if not any(
            (
                profile.summary,
                profile.relationship_context,
                profile.communication_style,
                profile.interest_signals,
                profile.hesitation_signals,
                profile.preferences,
                profile.boundaries_and_taboo,
                profile.match_assessment,
                profile.risk_summary,
                profile.open_questions,
            )
        ):
            lines = ["No structured profile yet."]
            if reality_boundary_kind is not None:
                lines.append(
                    "Reality calibration: "
                    + self._reality_boundary_calibration_note(
                        reality_boundary_kind
                    )
                )
            return "\n".join(lines)

        lines: list[str] = []
        if profile.summary:
            lines.append(f"Summary: {profile.summary}")
        if profile.relationship_context:
            lines.append(
                "Relationship context: "
                + self._format_collection(profile.relationship_context)
            )
        if profile.communication_style:
            lines.append(
                "Communication style: "
                + self._format_collection(profile.communication_style)
            )
        if profile.interest_signals:
            lines.append(
                "Interest signals: "
                + self._format_collection(profile.interest_signals)
            )
        if profile.hesitation_signals:
            lines.append(
                "Hesitation signals: "
                + self._format_collection(profile.hesitation_signals)
            )
        if profile.preferences:
            lines.append("Preferences: " + self._format_collection(profile.preferences))
        if profile.boundaries_and_taboo:
            lines.append(
                "Boundaries and taboo: "
                + self._format_collection(profile.boundaries_and_taboo)
            )
        if profile.match_assessment:
            lines.append(
                "Match assessment: " + self._format_collection(profile.match_assessment)
            )
        if profile.risk_summary:
            lines.append(f"Risk summary: {profile.risk_summary}")
        if profile.open_questions:
            lines.append(
                "Open questions: " + self._format_collection(profile.open_questions)
            )
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        return "\n".join(lines)

    def _pending_target_profile_clarification_context(
        self,
        pending_clarification: dict[str, object] | None,
    ) -> str:
        if not pending_clarification:
            return "Pending target profile clarification: none"

        missing_fields = [
            str(field)
            for field in self._coerce_list(pending_clarification.get("missing_fields"))
        ]
        lines = ["Pending target profile clarification:"]
        if missing_fields:
            lines.append("Missing baseline fields: " + ", ".join(missing_fields))
            for field in missing_fields:
                prompt = TARGET_PROFILE_BASELINE_FIELD_PROMPTS.get(field)
                if prompt:
                    lines.append(f"- {field}: {prompt.removeprefix('- ')}")
        else:
            lines.append("Missing baseline fields: none")

        last_evidence_id = pending_clarification.get("last_evidence_id")
        if last_evidence_id is not None:
            lines.append(f"Last clarification evidence id: {last_evidence_id}")
        return "\n".join(lines)

    def _target_profile_extraction_prompt(
        self,
        *,
        target: Target,
        recent_evidence: list[EvidenceItem],
        current_input: str,
        task: str,
        pending_clarification: dict[str, object] | None = None,
        evidence_type_summary: str | None = None,
    ) -> str:
        timeline = (
            "\n".join(
                f"- timeline_event_{index}: {self._evidence_event_text(evidence)}"
                for index, evidence in enumerate(recent_evidence, start=1)
            )
            or "- None"
        )
        current_profile = self.repo.get_target_profile(target.id)
        target, current_profile, reality_boundary_kind = self._target_summary_view(
            target,
            current_profile,
        )
        pending_context = self._pending_target_profile_clarification_context(
            pending_clarification
        )
        confidence_evidence = self._evidence_items_with_current_chat_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=current_input,
        )
        investment_signal_summary = "\n".join(
            self._investment_signal_lines(confidence_evidence)
        ) or "No investment signal summary yet."
        relationship_boundary_timeline = "\n".join(
            self._deep_report_relationship_boundary_timeline_lines(confidence_evidence)
        ) or "No reopened relationship boundary timeline yet."
        judgment_confidence = self._prompt_judgment_confidence_label(
            evidence_items=self._judgment_confidence_evidence_items(
                target.id,
                confidence_evidence,
            ),
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target.id
            ),
        )
        return f"""
Update the active target profile using only the visible evidence.

Rules:
- Active target alias: {target.alias}
- Task: {task}
- Use only <timeline> and <current_evidence ref="current_input">.
- Use <memory_summary> as compact prior context, not as a new evidence ref.
- Use <memory_summary_freshness> to tell whether compact memory covers recent interactions; prefer timeline/current evidence when it is stale or absent with recent events.
- Use <calibration_memory> as same-target calibration only, not as a new evidence ref or target evidence.
- Use <latest_advice_outcome> to calibrate profile updates, not as a new evidence ref.
- Use <evidence_type_summary> as context for evidence weight.
- Use <investment_signal_summary> as context for pacing and reciprocity, not as a new evidence ref.
- Use <relationship_boundary_timeline> as derived calibration context, not as a new evidence ref.
- Use <judgment_confidence> as a deterministic maturity label, not as a compatibility verdict.
- {self._derived_context_forbidden_evidence_refs_line()}
- Pending clarification details are focus notes, not evidence.
- Do not infer private facts, diagnosis, wealth, or intentions beyond evidence.
- Keep uncertain claims cautious.
- evidence_refs may only use current_input or timeline_event_N shown below.
- relationship_stage must be null unless the visible evidence clearly supports
  one of: unknown, discovered, opened, warming, flirting, inviting, dated,
  cooling, conflict, repairing, relationship, closed.
- Return only valid JSON with these fields:
  summary: string
  identity: object
  relationship_context: object
  communication_style: array of strings
  interest_signals: array of strings
  hesitation_signals: array of strings
  preferences: object
  boundaries_and_taboo: array of strings
  match_assessment: object
  risk_summary: string
  open_questions: array of strings
  relationship_stage: string from the allowed list above, or null
  current_strategy: string or null
  evidence_refs: array of strings

Existing target profile:
{self._target_profile_prompt_snapshot(
    current_profile,
    reality_boundary_kind=reality_boundary_kind,
)}

{pending_context}

Memory Summary Layer:
<memory_summary>
{self._target_memory_summary(target.id) or "No target memory summary yet."}
</memory_summary>

Memory Summary Freshness Layer:
<memory_summary_freshness>
memory_freshness: {self._prompt_memory_summary_freshness_status(
    target.id,
    self._target_memory_summary_record(target.id),
)}
memory_refresh_queue: {self._prompt_memory_refresh_queue_status(
    target.id,
    self._target_memory_summary_record(target.id),
)}
</memory_summary_freshness>

Calibration Memory Layer:
<calibration_memory>
{self._prompt_calibration_memory_summary(target.id)}
</calibration_memory>

Latest Advice Outcome Layer:
<latest_advice_outcome>
{self._prompt_latest_advice_outcome_summary(target.id) or "No latest advice outcome yet."}
</latest_advice_outcome>

Evidence Type Layer:
<evidence_type_summary>
{evidence_type_summary or self._evidence_type_summary_with_current_chat_text(
    target_id=target.id,
    text=current_input,
) or "No evidence type summary yet."}
</evidence_type_summary>

Judgment Confidence Layer:
<judgment_confidence>
judgment_confidence: {judgment_confidence}
judgment_confidence_boundary: deterministic direct/offline evidence maturity label; not a compatibility verdict
</judgment_confidence>

Task Boundary Layer:
<task_boundary>
{self._target_profile_task_boundary_summary(task) or "No task-specific profile boundary."}
</task_boundary>

投入信号层
Investment Signal Layer:
<investment_signal_summary>
{investment_signal_summary}
</investment_signal_summary>

Relationship Boundary Timeline Layer:
<relationship_boundary_timeline>
{relationship_boundary_timeline}
</relationship_boundary_timeline>

<timeline>
{timeline}
</timeline>

<current_evidence ref="current_input">
{current_input}
</current_evidence>
""".strip()

    def _extract_attachment_vision(
        self,
        *,
        target: Target,
        message_type: str,
        attachment_path: str,
        caption: str | None,
    ) -> AttachmentVisionOutput | None:
        try:
            extracted = self.llm.complete_attachment_vision(
                self._attachment_vision_prompt(
                    target=target,
                    message_type=message_type,
                    caption=caption,
                ),
                image_path=attachment_path,
                allowed_evidence_refs=ATTACHMENT_VISION_EVIDENCE_REFS,
            )
            validate_attachment_vision_output(
                extracted,
                allowed_evidence_refs=ATTACHMENT_VISION_EVIDENCE_REFS,
            )
            return self._calibrated_attachment_vision_output(extracted)
        except Exception:
            return None

    def _calibrated_attachment_vision_output(
        self,
        output: AttachmentVisionOutput,
    ) -> AttachmentVisionOutput:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        boundary_kind = (
            "unprofiled"
            if user_profile is None
            else self._reality_boundary_kind(user_profile.boundaries)
        )
        if (
            boundary_kind is None
            and not self._attachment_vision_has_light_social_interest_overread(output)
        ):
            return output
        filtered_summary = self._calibrated_attachment_vision_text(
            output.summary,
            boundary_kind=boundary_kind,
        )
        filtered_facts = self._calibrated_attachment_vision_text_list(
            output.extracted_facts,
            boundary_kind=boundary_kind,
        )
        filtered_observations = self._calibrated_attachment_vision_text_list(
            output.observations,
            boundary_kind=boundary_kind,
        )
        filtered_uncertainties = self._calibrated_attachment_vision_text_list(
            output.uncertainties,
            boundary_kind=boundary_kind,
        )
        changed = (
            filtered_summary != output.summary
            or filtered_facts != output.extracted_facts
            or filtered_observations != output.observations
            or filtered_uncertainties != output.uncertainties
        )
        if not changed:
            return output
        for note in self._attachment_vision_boundary_notes(
            boundary_kind,
            output=output,
        ):
            if note not in filtered_uncertainties:
                filtered_uncertainties.append(note)
        return output.model_copy(
            update={
                "summary": filtered_summary,
                "extracted_facts": filtered_facts,
                "observations": filtered_observations,
                "uncertainties": filtered_uncertainties,
            }
        )

    def _calibrated_attachment_vision_text(
        self,
        text: str,
        *,
        boundary_kind: str | None,
    ) -> str:
        if self._attachment_vision_text_needs_light_social_calibration(text):
            return (
                "轻社交边界：点赞/关注/分享/转发/收藏/保存或看主页只能作为触达线索，"
                "不是稳定好感；先看她是否对你本人投入回应。"
            )
        if (
            boundary_kind is not None
            and self._draft_needs_reality_boundary_calibration(
                text,
                boundary_kind=boundary_kind,
            )
        ):
            return "Attachment vision summary withheld because it relied on unsupported user persona claims."
        return text

    def _calibrated_attachment_vision_text_list(
        self,
        values: list[str],
        *,
        boundary_kind: str | None,
    ) -> list[str]:
        calibrated: list[str] = []
        for value in values:
            if self._attachment_vision_text_needs_light_social_calibration(value):
                note = (
                    "轻社交边界：点赞/关注/分享/转发/收藏/保存或看主页只能作为触达线索，"
                    "不是稳定好感；先看她是否对你本人投入回应。"
                )
                if note not in calibrated:
                    calibrated.append(note)
                continue
            if (
                boundary_kind is not None
                and self._draft_needs_reality_boundary_calibration(
                    value,
                    boundary_kind=boundary_kind,
                )
            ):
                continue
            calibrated.append(value)
        return calibrated

    def _attachment_vision_has_light_social_interest_overread(
        self,
        output: AttachmentVisionOutput,
    ) -> bool:
        return any(
            self._attachment_vision_text_needs_light_social_calibration(text)
            for text in (
                output.summary,
                *output.extracted_facts,
                *output.observations,
                *output.uncertainties,
            )
        )

    def _attachment_vision_text_needs_light_social_calibration(
        self,
        text: str,
    ) -> bool:
        return self._text_needs_light_social_interest_calibration(text)

    def _text_needs_light_social_interest_calibration(self, text: str) -> bool:
        normalized = text.lower()
        if not self._has_light_social_action_signal(normalized):
            return False
        overread_markers = (
            "升温",
            "明显",
            "好感",
            "喜欢我",
            "感兴趣",
            "有兴趣",
            "投入",
            "interested",
            "interest",
            "warming up",
            "clearly",
            "definitely",
            "obviously",
            "likes me",
            "into me",
        )
        return any(marker in normalized for marker in overread_markers)

    def _light_social_interest_boundary_note(self) -> str:
        return (
            "轻社交边界：点赞/关注/分享/转发/收藏/保存/看主页不是兴趣升温证据；"
            "先看她是否对你本人投入回应。"
        )

    def _attachment_vision_boundary_notes(
        self,
        boundary_kind: str | None,
        *,
        output: AttachmentVisionOutput,
    ) -> list[str]:
        notes: list[str] = []
        if boundary_kind is not None:
            notes.append(self._reality_boundary_calibration_note(boundary_kind))
        if self._attachment_vision_has_light_social_interest_overread(output):
            notes.append(self._light_social_interest_boundary_note())
        return notes

    def _attachment_vision_prompt(
        self,
        *,
        target: Target,
        message_type: str,
        caption: str | None,
    ) -> str:
        return f"""
Extract grounded dating-context evidence from the attached image.

Rules:
- Active target alias: {target.alias}
- Message type: {message_type}
- Caption: {caption or "None"}
- Use only the attached image, referenced as attachment_image.
- Transcribe visible text when possible, especially chat messages, social-profile text, comment replies, timestamps, and names/usernames visible in the image.
- Do not identify real people, infer sensitive traits, diagnose emotions, judge attractiveness, or invent off-screen context.
- Keep observations cautious and tied to visible text.
- evidence_refs must be exactly ["attachment_image"].
- Return only valid JSON with these fields:
  source_kind: "chat_screenshot", "social_profile", "comment_thread", "document", or "unknown"
  summary: string
  visible_text: array of strings
  extracted_facts: array of strings
  observations: array of strings
  uncertainties: array of strings
  evidence_refs: array of strings
""".strip()

    def _attachment_vision_context(self, output: AttachmentVisionOutput) -> str:
        lines = [
            f"Attachment vision summary ({output.source_kind}): {output.summary}",
        ]
        if output.visible_text:
            lines.append("Visible text: " + self._format_collection(output.visible_text))
        if output.extracted_facts:
            lines.append(
                "Extracted facts: " + self._format_collection(output.extracted_facts)
            )
        if output.observations:
            lines.append("Observations: " + self._format_collection(output.observations))
        if output.uncertainties:
            lines.append(
                "Uncertainties: " + self._format_collection(output.uncertainties)
            )
        return "\n".join(lines)

    def _attachment_vision_facts(
        self,
        output: AttachmentVisionOutput,
    ) -> dict[str, object]:
        return {
            "source_kind": output.source_kind,
            "summary": output.summary,
            "visible_text": output.visible_text,
            "extracted_facts": output.extracted_facts,
            "uncertainties": output.uncertainties,
            "evidence_refs": output.evidence_refs,
        }

    def _feedback_analysis_prompt(
        self,
        *,
        target: Target,
        latest_advice: AdviceRecord,
        feedback_text: str,
    ) -> str:
        recent_evidence = self._recent_evidence(target.id)
        feedback_evidence = self._evidence_items_with_current_feedback_text(
            target_id=target.id,
            recent_evidence=recent_evidence,
            text=feedback_text,
        )
        investment_signal_summary = "\n".join(
            self._investment_signal_lines(feedback_evidence)
        ) or "No investment signal summary yet."
        relationship_boundary_timeline = "\n".join(
            self._deep_report_relationship_boundary_timeline_lines(feedback_evidence)
        ) or "No reopened relationship boundary timeline yet."
        judgment_confidence = self._prompt_judgment_confidence_label(
            evidence_items=self._judgment_confidence_evidence_items(
                target.id,
                feedback_evidence,
            ),
            interaction_events=self.repo.list_recent_interaction_events_for_target(
                target.id
            ),
        )
        return f"""
Analyze the user's feedback after the last dating advice.

Rules:
- Active target alias: {target.alias}
- Use <relationship_state> as context for pacing and uncertainty.
- Use <memory_summary> as compact prior context, not as a new evidence ref.
- Use <memory_summary_freshness> to tell whether compact memory covers recent interactions; prefer feedback/current evidence when it is stale or absent with recent events.
- Use <voice_style_calibration_memory> as same-target voice/style calibration only, not as target evidence.
- Use <reality_calibration_memory> as same-target grounding calibration only; do not invent identity, income, assets, status, or experiences.
- Use <strength_calibration_memory> as user-baseline/same-target calibration only; do not self-boast or treat strengths as target evidence.
- Use <self_control_calibration_memory> as same-target pacing calibration only; do not treat it as target evidence.
- Use <evidence_type_summary> as context for evidence weight.
- Use <investment_signal_summary> as context for pacing and reciprocity, not as a new evidence ref.
- Use <relationship_boundary_timeline> as derived calibration context, not as a new evidence ref.
- Use <judgment_confidence> as a deterministic maturity label, not as a compatibility verdict.
- {self._derived_context_forbidden_evidence_refs_line()}
- Use only current_feedback and last_advice as evidence_refs.
- Treat the feedback as outcome tracking and voice learning, not as proof of deep intent.
- Keep strategy adjustments conservative, authentic, consent-aware, and non-manipulative.
- Do not reward pressure, harassment, fake identity, fake wealth, negging, coercion, or scripted overreach.
- evidence_refs may only use current_feedback and last_advice.
- Return only valid JSON with these fields:
  user_selected_variant: "safe", "natural", "progressive", "custom", "unknown", or null
  user_sent: boolean
  outcome_summary: string
  target_interest_delta: "increased", "decreased", "unchanged", or "uncertain"
  target_strategy_adjustment: string or null
  voice_notes: array of strings
  user_voice_sample: string or null
  evidence_refs: array of strings

User context:
{self._user_summary()}

Target context:
{self._target_summary(target)}

Relationship State Layer:
<relationship_state>
{self._relationship_state_summary(
    target.id,
    current_input=feedback_text,
) or "No derived relationship state yet."}
</relationship_state>

Memory Summary Layer:
<memory_summary>
{self._target_memory_summary(target.id) or "No target memory summary yet."}
</memory_summary>

Memory Summary Freshness Layer:
<memory_summary_freshness>
memory_freshness: {self._prompt_memory_summary_freshness_status(
    target.id,
    self._target_memory_summary_record(target.id),
)}
memory_refresh_queue: {self._prompt_memory_refresh_queue_status(
    target.id,
    self._target_memory_summary_record(target.id),
)}
</memory_summary_freshness>

Voice Style Calibration Memory Layer:
<voice_style_calibration_memory>
{self._feedback_voice_style_calibration_memory_context(target.id)}
</voice_style_calibration_memory>

Reality Calibration Memory Layer:
<reality_calibration_memory>
{self._feedback_reality_calibration_memory_context(target.id)}
</reality_calibration_memory>

Strength Calibration Memory Layer:
<strength_calibration_memory>
{self._feedback_strength_calibration_memory_context(target.id)}
</strength_calibration_memory>

Self-Control Calibration Memory Layer:
<self_control_calibration_memory>
{self._feedback_self_control_calibration_memory_context(target.id)}
</self_control_calibration_memory>

Evidence Type Layer:
<evidence_type_summary>
{self._evidence_type_summary_with_current_feedback_text(
    target_id=target.id,
    text=feedback_text,
) or "No evidence type summary yet."}
</evidence_type_summary>

Judgment Confidence Layer:
<judgment_confidence>
judgment_confidence: {judgment_confidence}
judgment_confidence_boundary: deterministic direct/offline evidence maturity label; not a compatibility verdict
</judgment_confidence>

投入信号层
Investment Signal Layer:
<investment_signal_summary>
{investment_signal_summary}
</investment_signal_summary>

Relationship Boundary Timeline Layer:
<relationship_boundary_timeline>
{relationship_boundary_timeline}
</relationship_boundary_timeline>

<last_advice ref="last_advice">
Strategy: {latest_advice.strategy}
Natural draft: {latest_advice.draft_natural or ""}
{self._last_advice_action_judgment_context(latest_advice)}
{self._last_advice_self_control_calibration_context(latest_advice)}
{self._last_advice_strength_calibration_context(latest_advice)}
{self._last_advice_reality_calibration_context(latest_advice)}
{self._last_advice_voice_style_calibration_context(latest_advice)}
</last_advice>

<feedback ref="current_feedback">
{feedback_text}
</feedback>
""".strip()

    def _feedback_voice_style_calibration_memory_context(
        self,
        target_id: str,
    ) -> str:
        notes = self._recent_voice_style_calibration_notes(target_id)
        if not notes:
            return "\n".join(
                [
                    "voice_style_calibration_memory: absent",
                    (
                        "voice_style_calibration_boundary: same-target "
                        "voice/style calibration only; not target evidence"
                    ),
                ]
            )
        return "\n".join(
            [
                "voice_style_calibration_memory: present",
                *(
                    f"voice_style_calibration_note: {note}"
                    for note in notes
                ),
                (
                    "voice_style_calibration_boundary: same-target "
                    "voice/style calibration only; not target evidence"
                ),
                (
                    "voice_style_action: keep feedback voice learning grounded "
                    "in the user's natural voice"
                ),
            ]
        )

    def _feedback_reality_calibration_memory_context(
        self,
        target_id: str,
    ) -> str:
        notes = self._recent_reality_calibration_notes(target_id)
        boundary = (
            "reality_calibration_boundary: same-target calibration only; "
            "do not invent or imply undisclosed income, assets, spending power, "
            "identity, or status"
        )
        if not notes:
            return "\n".join(
                [
                    "reality_calibration_memory: absent",
                    boundary,
                ]
            )
        return "\n".join(
            [
                "reality_calibration_memory: present",
                *(f"reality_calibration_note: {note}" for note in notes),
                boundary,
                (
                    "reality_action: keep feedback strategy grounded in "
                    "disclosed facts and low-cost concrete actions"
                ),
            ]
        )

    def _feedback_strength_calibration_memory_context(
        self,
        target_id: str,
    ) -> str:
        notes = self._recent_strength_calibration_notes(target_id)
        boundary = (
            "strength_calibration_boundary: same-target/user-baseline "
            "calibration only; do not self-boast or treat strengths as target evidence"
        )
        if not notes:
            return "\n".join(
                [
                    "strength_calibration_memory: absent",
                    boundary,
                ]
            )
        return "\n".join(
            [
                "strength_calibration_memory: present",
                *(f"strength_calibration_note: {note}" for note in notes),
                boundary,
                (
                    "strength_action: convert user strengths into low-pressure "
                    "concrete actions"
                ),
            ]
        )

    def _feedback_self_control_calibration_memory_context(
        self,
        target_id: str,
    ) -> str:
        lines = self._recent_self_control_memory_context_lines(target_id)
        boundary = (
            "self_control_calibration_boundary: same-target pacing "
            "calibration only; not target evidence"
        )
        if not lines:
            return "\n".join(
                [
                    "self_control_calibration_memory: absent",
                    boundary,
                ]
            )
        return "\n".join(
            [
                "self_control_calibration_memory: present",
                *lines,
                boundary,
                (
                    "self_control_action: keep feedback strategy low-pressure, "
                    "brief, and do not chase, justify, or escalate"
                ),
            ]
        )

    def _recent_self_control_memory_context_lines(
        self,
        target_id: str,
        *,
        limit: int = 4,
    ) -> list[str]:
        lines: list[str] = []
        seen: set[str] = set()

        def add_line(line: str) -> bool:
            line = line.strip()
            if not line or line in seen:
                return False
            seen.add(line)
            lines.append(self._compact_text(line))
            return len(lines) >= limit

        for note in self._recent_self_control_calibration_notes(target_id):
            if add_line(f"self_control_calibration_note: {note}"):
                return lines

        summary = self._target_memory_summary_record(target_id)
        if summary is None:
            return lines
        in_self_control_layer = False
        for raw_line in summary.content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line == "Self-control layer:":
                in_self_control_layer = True
                continue
            if line.endswith(" layer:") and line != "Self-control layer:":
                in_self_control_layer = False
            if not in_self_control_layer:
                continue
            if line.startswith("calibration_note: "):
                line = "self_control_calibration_note: " + line.removeprefix(
                    "calibration_note: "
                ).strip()
            elif line.startswith(
                (
                    "recent_feedback_risk: ",
                    "risk_note: ",
                    "source_event: ",
                    "self_control_action: ",
                )
            ):
                pass
            else:
                continue
            if add_line(line):
                return lines
        return lines

    def _prompt_calibration_memory_summary(self, target_id: str) -> str:
        return "\n".join(
            [
                (
                    "calibration_memory_boundary: same-target calibration only; "
                    "not a new evidence ref and not target evidence"
                ),
                "Self-Control Calibration:",
                self._feedback_self_control_calibration_memory_context(target_id),
                "Voice Style Calibration:",
                self._feedback_voice_style_calibration_memory_context(target_id),
                "Reality Calibration:",
                self._feedback_reality_calibration_memory_context(target_id),
                "Strength Calibration:",
                self._feedback_strength_calibration_memory_context(target_id),
            ]
        )

    def _last_advice_action_judgment_context(
        self,
        advice: AdviceRecord,
    ) -> str:
        lines = [
            "Last Action Judgment:",
            (
                "action_judgment_boundary: derived from the same-target last "
                "advice; use for execution calibration, not as target evidence"
            ),
            "why_this_message: " + self._compact_text(advice.strategy),
        ]
        if advice.observe_after_send:
            lines.append(
                "watch_after_send: "
                + self._compact_text(str(advice.observe_after_send[0]))
            )
        return "\n".join(lines)

    def _last_advice_self_control_calibration_context(
        self,
        advice: AdviceRecord,
    ) -> str:
        notes = [
            note
            for note in advice.observe_after_send
            if str(note).startswith("自控校准依据：")
        ]
        if not notes:
            return "Self-control calibration notes: none"
        return "Self-control calibration notes: " + self._format_collection(notes)

    def _last_advice_strength_calibration_context(
        self,
        advice: AdviceRecord,
    ) -> str:
        notes = [
            note
            for note in advice.observe_after_send
            if str(note).startswith("优势校准：")
        ]
        if not notes:
            return "Strength calibration notes: none"
        return "Strength calibration notes: " + self._format_collection(notes)

    def _last_advice_reality_calibration_context(
        self,
        advice: AdviceRecord,
    ) -> str:
        notes = [
            note
            for note in advice.observe_after_send
            if str(note).startswith("现实校准：")
        ]
        if not notes:
            return "Reality calibration notes: none"
        return "Reality calibration notes: " + self._format_collection(notes)

    def _last_advice_voice_style_calibration_context(
        self,
        advice: AdviceRecord,
    ) -> str:
        notes = [
            note
            for note in advice.observe_after_send
            if str(note).startswith("语气校准：")
        ]
        if not notes:
            return "Voice style calibration notes: none"
        return "Voice style calibration notes: " + self._format_collection(notes)

    def _user_summary(self) -> str:
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None or not profile.summary.strip():
            return "User profile has not been completed yet."
        return self._format_user_profile_for_context(profile)

    def _user_advantage_summary(self) -> str:
        profile = self._safe_user_profile(self.repo.get_user_profile())
        if profile is None:
            return (
                "No user profile yet. Keep advice generic, low-risk, and do not "
                "invent strengths, status, lifestyle, or voice."
            )

        lines: list[str] = []
        profile_gap_lines = self._user_profile_gap_lines(profile)
        if not profile.summary.strip():
            lines.append(
                "No completed user self-profile yet; use only known voice "
                "feedback and do not invent identity, strengths, status, "
                "lifestyle, or constraints."
            )
        if profile_gap_lines:
            lines.append("User profile gaps:")
            lines.extend(profile_gap_lines)
            lines.append(
                "Thin user profile action: keep drafts conservative, close to the "
                "user's raw wording, and do not invent user strengths, lifestyle, "
                "constraints, boundaries, or dating goals."
            )
        if profile.strengths:
            lines.append("Use strengths: " + self._format_collection(profile.strengths))
            lines.append(
                "Strength action guidance: express strengths through low-pressure, "
                "concrete actions instead of direct self-praise."
            )
            lines.append(
                "Do not present strengths as identity claims; show them through timing, "
                "remembering details, offering choices, and specific plans."
            )
            if any(
                str(strength).startswith("反馈验证过的优势动作：")
                for strength in self._coerce_list(profile.strengths)
            ):
                lines.append(
                    "Feedback-verified strength actions are user-side calibration, "
                    "not proof of her interest or long-term fit."
                )
        else:
            lines.append("Use strengths: not yet known; do not invent them.")
        if profile.communication_style:
            lines.append(
                "Communication style: "
                + self._format_collection(profile.communication_style)
            )
            if self._has_ai_or_robotic_voice_complaint(
                self._format_collection(profile.communication_style)
            ):
                lines.append(
                    "Anti-AI voice action: keep drafts plain, short, and "
                    "plausible for the user; avoid oily, dramatic, robotic, "
                    "or generic AI phrasing."
                )
        if profile.weaknesses:
            lines.append(
                "Watch risks: " + self._format_collection(profile.weaknesses)
            )
        user_risks = self._coerce_list(profile.weaknesses)
        if not user_risks:
            user_risks = self._coerce_list(profile.personality_patterns)
        if user_risks:
            lines.append(
                f"Self-control action: user risk {user_risks[0]}; keep this round "
                "to one short message; do not over-explain, chase, or escalate."
            )
        if profile.constraints:
            lines.append(
                "Respect constraints: " + self._format_collection(profile.constraints)
            )
        if profile.boundaries:
            safe_boundaries = [
                str(boundary)
                for boundary in self._coerce_list(profile.boundaries)
                if str(boundary) != USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE
            ]
            if safe_boundaries:
                lines.append(
                    "Respect boundaries: " + self._format_collection(safe_boundaries)
                )
            if USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE in profile.boundaries:
                lines.append(USER_PROFILE_SELF_NEGATION_CONTEXT_BOUNDARY)
        if self._has_undisclosed_financial_boundary(profile.boundaries):
            lines.append(
                "Do not use undisclosed income, assets, spending power, or status "
                "as attraction material."
            )
        if profile.voice_samples:
            lines.append(
                "Voice samples: " + self._format_collection(profile.voice_samples[-3:])
            )
            lines.append(
                "Voice action: match the latest voice sample's rhythm, length, "
                "and plainness; do not copy it verbatim."
            )
        if profile.coaching_preference:
            lines.append(f"Coaching preference: {profile.coaching_preference}")
        lines.append(
            "Generate drafts that sound like the user on a normal day, "
            "not like a generic AI script."
        )
        return "\n".join(lines)

    def _has_undisclosed_financial_boundary(self, boundaries: list[str]) -> bool:
        boundary_text = "\n".join(str(boundary).lower() for boundary in boundaries)
        return any(
            marker in boundary_text
            for marker in (
                "income",
                "salary",
                "assets",
                "spending power",
                "financial",
                "wealth",
                "收入",
                "薪资",
                "工资",
                "资产",
                "消费能力",
                "经济",
            )
        ) and any(
            marker in boundary_text
            for marker in (
                "private",
                "undisclosed",
                "declined",
                "prefer not",
                "rather not",
                "先不说",
                "不想说",
                "暂时不说",
                "不透露",
                "保密",
            )
        )

    def _format_user_profile_for_context(self, profile: UserProfile) -> str:
        lines = [profile.summary]
        if profile.basic_facts:
            lines.append(f"Basic facts: {self._format_mapping(profile.basic_facts)}")
        if profile.dating_goals:
            lines.append(
                f"Dating goals: {self._format_collection(profile.dating_goals)}"
            )
        if profile.communication_style:
            lines.append(
                "Communication style: "
                + self._format_collection(profile.communication_style)
            )
        if profile.personality_patterns:
            lines.append(
                "Personality patterns: "
                + self._format_collection(profile.personality_patterns)
            )
        if profile.strengths:
            lines.append(f"Strengths: {self._format_collection(profile.strengths)}")
        if profile.weaknesses:
            lines.append(
                f"Risks to watch: {self._format_collection(profile.weaknesses)}"
            )
        if profile.constraints:
            lines.append(f"Constraints: {self._format_collection(profile.constraints)}")
        if profile.boundaries:
            safe_boundaries = [
                str(boundary)
                for boundary in self._coerce_list(profile.boundaries)
                if str(boundary) != USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE
            ]
            if safe_boundaries:
                lines.append(f"Boundaries: {self._format_collection(safe_boundaries)}")
            if USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE in profile.boundaries:
                lines.append(USER_PROFILE_SELF_NEGATION_CONTEXT_BOUNDARY)
        if profile.coaching_preference:
            lines.append(f"Coaching preference: {profile.coaching_preference}")
        return "\n".join(lines)

    def _format_mapping(self, value: dict[str, Any]) -> str:
        return "; ".join(f"{key}: {item}" for key, item in value.items())

    def _format_collection(self, value: Any) -> str:
        if isinstance(value, dict):
            return self._format_mapping(value)
        if isinstance(value, list):
            return "; ".join(str(item) for item in value)
        return str(value)

    def _user_profile_extraction_prompt(self, intro: str) -> str:
        return f"""
Extract a grounded user dating profile from the self-introduction.

Rules:
- Use only the text inside <self_intro ref="self_intro">.
- Do not invent identity, wealth, job, education, relationship experience, or personality traits.
- Separate explicit facts from cautious low-risk summaries.
- If the user provides concrete strength evidence, such as compliments, stable achievements, or their usual role with friends or coworkers, extract cautious strengths from those facts.
- Keep inferred strengths modest and evidence-shaped, e.g. "reliable from repeated compliments" or "consistent from sustained fitness habit"; do not turn one fact into a broad personality claim.
- Treat harsh self-judgments such as "I am stupid", "I have no charm", or "I cannot chat with girls" as current feelings and coaching targets, not permanent identity facts.
- Keep missing important fields in missing_fields.
- evidence_refs must be exactly ["self_intro"].
- Return only valid JSON with these fields:
  summary: string
  basic_facts: object
  dating_goals: array of strings
  communication_style: array of strings
  personality_patterns: array of strings
  strengths: array of strings
  weaknesses: array of strings
  constraints: array of strings
  boundaries: array of strings
  coaching_preference: string or null
  missing_fields: array of strings
  evidence_refs: array of strings

<self_intro ref="self_intro">
{intro}
</self_intro>
""".strip()

    def _onboarding_prompt(self) -> str:
        return "\n".join(
            [
                "像聊天一样回我一段自然自我介绍：用一段自然的话介绍你自己，不用像填表。",
                "你愿意说多少就说多少：城市/年龄段或人生阶段、所在地区、学历、工作/学习和日常节奏、收入范围或生活约束、关系目标、过去在聊天/约会里卡住的地方、你的自然聊天风格、真实优势、不安全感、现实约束/边界，以及你希望我多直接地提醒你。",
                self._user_profile_strength_evidence_hint(),
                "",
                "可以像这样说：我29岁，在深圳做工程师，收入稳定但不夸张，平时慢热、说话偏谨慎，想找认真关系；聊天里容易想太多，希望你直接提醒我别编人设、别用力过猛。",
                "",
                "用法：/me <你的自我介绍>；第一次也可以直接把这段自我介绍发给我。",
                "如果这些先不说，我也能帮你，但建议会更保守；不补这些，我不能替你编身份、收入、状态或经历，也会提醒你不要为了追人去假装收入、身份、学历、工作、生活方式或经历。",
                "敏感项可以直接说先不说；我会把它记成边界，后续不拿它做人设或推进关系。",
            ]
        )

    def _user_profile_strength_evidence_hint(self) -> str:
        return (
            "优势不用先总结成标签，给事实就行：别人夸过你什么、"
            "你稳定做成过什么、你在朋友或同事关系里通常承担什么角色。"
        )

    def _user_profile_clarification_prompt(self, missing_fields: list[str]) -> str:
        fields = ", ".join(missing_fields)
        lines = [
            f"还缺一点关键信息：{fields}。",
            "不用像填表，用一两句自然补充就行。",
            "如果这里先不回答，我就不能很好地把建议落到你的真实生活里，也不能替你编身份、收入、地区或约会条件。",
        ]
        explanations = self._user_profile_clarification_explanations(missing_fields)
        if explanations:
            lines.extend(["", "为什么要补"])
            self._append_list(lines, explanations)
        if self._user_profile_missing_fields_include_declinable(
            missing_fields
        ):
            lines.append(
                "敏感项可以直接说先不说；我会把它记成边界，后续不拿它做人设或推进关系。"
            )
        if self._user_profile_missing_fields_include_strengths(missing_fields):
            lines.extend(["", self._user_profile_strength_evidence_hint()])
        return "\n".join(lines)

    def _user_profile_clarification_explanations(
        self,
        missing_fields: list[str],
    ) -> list[str]:
        normalized_fields = [field.lower() for field in missing_fields]
        explanations: list[str] = []
        seen: set[str] = set()
        for markers, explanation in USER_PROFILE_CLARIFICATION_EXPLANATIONS:
            if explanation in seen:
                continue
            if any(
                marker in field
                for field in normalized_fields
                for marker in markers
            ):
                explanations.append(explanation)
                seen.add(explanation)
        return explanations

    def _user_profile_missing_fields_include_strengths(
        self,
        missing_fields: list[str],
    ) -> bool:
        return any(
            "strength" in field.lower() or "优势" in field
            for field in missing_fields
        )

    def _user_profile_missing_fields_include_declinable(
        self,
        missing_fields: list[str],
    ) -> bool:
        normalized_fields = [field.lower() for field in missing_fields]
        return any(
            marker in field
            for field in normalized_fields
            for markers, _note in USER_PROFILE_DECLINABLE_FIELD_MARKERS
            for marker in markers
        )

    def _declined_user_profile_field_notes(
        self,
        intro: str,
        missing_fields: list[str],
    ) -> list[str]:
        notes: list[str] = []
        seen: set[str] = set()
        for field in missing_fields:
            for markers, note in USER_PROFILE_DECLINABLE_FIELD_MARKERS:
                if note in seen:
                    continue
                if self._user_profile_field_is_declined(
                    intro,
                    field,
                    field_markers=markers,
                ):
                    notes.append(note)
                    seen.add(note)
        return notes

    def _declined_user_profile_field_impact_lines(
        self,
        declined_field_notes: list[str],
    ) -> list[str]:
        return [
            USER_PROFILE_DECLINED_FIELD_IMPACT_LINES[note]
            for note in declined_field_notes
            if note in USER_PROFILE_DECLINED_FIELD_IMPACT_LINES
        ]

    def _filter_declined_user_profile_fields(
        self,
        intro: str,
        missing_fields: list[str],
    ) -> list[str]:
        filtered: list[str] = []
        for field in missing_fields:
            if any(
                self._user_profile_field_is_declined(
                    intro,
                    field,
                    field_markers=markers,
                )
                for markers, _note in USER_PROFILE_DECLINABLE_FIELD_MARKERS
            ):
                continue
            filtered.append(field)
        return filtered

    def _user_profile_field_is_declined(
        self,
        intro: str,
        missing_field: str,
        *,
        field_markers: tuple[str, ...],
    ) -> bool:
        normalized_intro = intro.lower()
        if not any(marker in normalized_intro for marker in USER_PROFILE_DECLINE_MARKERS):
            return False
        normalized_field = missing_field.lower()
        return any(marker in normalized_field for marker in field_markers) and any(
            marker in normalized_intro for marker in field_markers
        )

    def _add_user_profile_boundary_notes(
        self,
        structured_profile: dict[str, object],
        notes: list[str],
    ) -> None:
        boundaries = [
            str(item).strip()
            for item in self._coerce_list(structured_profile.get("boundaries"))
            if str(item).strip()
        ]
        for note in notes:
            if note not in boundaries:
                boundaries.append(note)
        structured_profile["boundaries"] = boundaries

    def _safe_user_profile(self, profile: UserProfile | None) -> UserProfile | None:
        if profile is None:
            return None
        structured_profile: dict[str, object] = {
            "summary": profile.summary,
            "basic_facts": profile.basic_facts,
            "dating_goals": profile.dating_goals,
            "communication_style": profile.communication_style,
            "personality_patterns": profile.personality_patterns,
            "strengths": profile.strengths,
            "weaknesses": profile.weaknesses,
            "constraints": profile.constraints,
            "boundaries": profile.boundaries,
            "coaching_preference": profile.coaching_preference,
        }
        if not self._calibrate_user_profile_self_negation(
            structured_profile,
            profile.summary,
        ):
            return profile
        boundaries = self._coerce_str_list_for_profile_calibration(
            structured_profile.get("boundaries")
        )
        if USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE not in boundaries:
            boundaries.append(USER_PROFILE_SELF_NEGATION_BOUNDARY_LINE)
        return UserProfile(
            id=profile.id,
            summary=str(structured_profile.get("summary") or ""),
            voice_samples=profile.voice_samples,
            coaching_preference=self._clean_optional_profile_value(
                structured_profile.get("coaching_preference")
            ),
            basic_facts=self._coerce_mapping(structured_profile.get("basic_facts")),
            dating_goals=structured_profile.get("dating_goals", []),
            communication_style=structured_profile.get("communication_style", []),
            personality_patterns=structured_profile.get("personality_patterns", []),
            strengths=structured_profile.get("strengths", []),
            weaknesses=structured_profile.get("weaknesses", []),
            constraints=structured_profile.get("constraints", []),
            boundaries=boundaries,
        )

    def _clean_optional_profile_value(self, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _calibrate_user_profile_self_negation(
        self,
        structured_profile: dict[str, object],
        intro: str,
    ) -> bool:
        identity_signal = self._has_user_self_negating_identity_signal(
            intro,
            structured_profile,
        )
        chat_skill_signal = self._has_user_chat_skill_self_negating_signal(
            intro,
            structured_profile,
        )
        if not identity_signal and not chat_skill_signal:
            return False

        changed = False
        summary = structured_profile.get("summary")
        if isinstance(summary, str) and (
            self._has_user_self_negating_identity_signal(summary)
            or self._has_user_chat_skill_self_negating_signal(summary)
        ):
            structured_profile["summary"] = (
                USER_PROFILE_SELF_NEGATION_SUMMARY
                if identity_signal
                else USER_PROFILE_CHAT_TRAINING_SUMMARY
            )
            changed = True

        personality_patterns = self._sanitized_user_profile_self_negation_list(
            structured_profile.get("personality_patterns")
        )
        if identity_signal:
            changed = self._append_calibration_unique(
                personality_patterns,
                USER_PROFILE_SELF_NEGATION_PATTERN,
            ) or changed
        if personality_patterns != self._coerce_str_list_for_profile_calibration(
            structured_profile.get("personality_patterns")
        ):
            changed = True
        structured_profile["personality_patterns"] = personality_patterns

        weaknesses = self._sanitized_user_profile_self_negation_list(
            structured_profile.get("weaknesses")
        )
        if chat_skill_signal:
            changed = self._append_calibration_unique(
                weaknesses,
                USER_PROFILE_CHAT_TRAINING_WEAKNESS,
            ) or changed
        elif identity_signal:
            changed = self._append_calibration_unique(
                weaknesses,
                USER_PROFILE_SELF_NEGATION_WEAKNESS,
            ) or changed
        if weaknesses != self._coerce_str_list_for_profile_calibration(
            structured_profile.get("weaknesses")
        ):
            changed = True
        structured_profile["weaknesses"] = weaknesses

        return changed

    def _sanitized_user_profile_self_negation_list(
        self,
        value: object,
    ) -> list[str]:
        return [
            item
            for item in self._coerce_str_list_for_profile_calibration(value)
            if not self._has_user_self_negating_identity_signal(item)
            and not self._has_user_chat_skill_self_negating_signal(item)
        ]

    def _coerce_str_list_for_profile_calibration(self, value: object) -> list[str]:
        return [
            str(item).strip()
            for item in self._coerce_list(value)
            if str(item).strip()
        ]

    def _append_calibration_unique(self, items: list[str], value: str) -> bool:
        if value in items:
            return False
        items.append(value)
        return True

    def _has_user_self_negating_identity_signal(self, *values: object) -> bool:
        return self._has_any_marker(
            values,
            USER_PROFILE_SELF_NEGATING_IDENTITY_MARKERS,
        )

    def _has_user_chat_skill_self_negating_signal(self, *values: object) -> bool:
        return self._has_any_marker(
            values,
            USER_PROFILE_CHAT_SKILL_SELF_NEGATING_MARKERS,
        )

    def _has_any_marker(
        self,
        value: object,
        markers: tuple[str, ...],
    ) -> bool:
        text = str(value).casefold()
        return any(marker.casefold() in text for marker in markers)

    def _looks_like_strength_discovery_need(self, text: str) -> bool:
        normalized = text.lower()
        return any(marker in normalized for marker in STRENGTH_DISCOVERY_MARKERS)

    def _strength_discovery_prompt(self) -> str:
        return "\n".join(
            [
                "优势挖掘提示",
                "不用先总结自己有什么魅力，先补几个具体事实就行：",
                "- 别人夸过你什么，哪怕只是靠谱、细心、讲信用、会照顾感受。",
                "- 你稳定做成过什么，比如工作、学习、健身、攒钱、长期兴趣或照顾家人。",
                "- 你在朋友或同事关系里通常承担什么角色，比如倾听者、组织者、解决问题的人。",
                "",
                "低压力补充模板",
                "1. 别人夸过我：",
                "2. 我稳定做过的事：",
                "3. 我在朋友/同事里常扮演的角色：",
                "不用总结自己有没有魅力，直接填事实就行。",
                "我会从事实里提炼真实优势，不会替你编人设。",
            ]
        )

    def _advice_grounding_lines(
        self,
        target: Target,
        *,
        pending_feedback_advice: AdviceRecord | None = None,
        use_current_pending_feedback: bool = True,
        trigger_evidence: EvidenceItem | None = None,
        feedback_loop_status: str | None = None,
        investment_evidence_items: list[EvidenceItem] | None = None,
    ) -> list[str]:
        lines: list[str] = []
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        if (
            user_profile is None
            or not user_profile.summary.strip()
            or len(self._user_profile_display_gap_lines(user_profile)) >= 4
        ):
            lines.extend(self._brief_user_profile_lines(user_profile))
        if user_profile is not None:
            user_profile_evidence_count = self.repo.count_user_profile_evidence()
            if user_profile_evidence_count > 0:
                lines.append(
                    "用户画像来源：画像证据 "
                    f"{user_profile_evidence_count} 条"
                )
            base_strengths = self._user_profile_base_strengths(user_profile)
            verified_actions = self._user_profile_feedback_verified_strength_actions(
                user_profile
            )
            if base_strengths:
                strengths_text = self._format_collection(base_strengths)
                lines.append("可用优势：" + strengths_text)
                lines.append(
                    "优势打法：用 "
                    + strengths_text
                    + " 做低压、具体、真实的推进；不要编人设或硬撩。"
                )
            if verified_actions:
                lines.append("已验证优势动作：" + self._format_collection(verified_actions))
                lines.append(
                    "优势动作边界：这是你的执行校准，不是她稳定好感或长期匹配的证据。"
                )
            if user_profile.communication_style:
                lines.append(
                    "保留语气："
                    + self._format_collection(user_profile.communication_style)
                )
            self_control_line = self._advice_user_self_control_line(user_profile)
            if self_control_line is not None:
                lines.append(self_control_line)
            if user_profile.voice_samples:
                lines.append(
                    "语气样本："
                    + self._compact_text(str(user_profile.voice_samples[-1]))
                )
            if user_profile.constraints:
                lines.append(
                    "现实限制：" + self._format_collection(user_profile.constraints)
                )
            if user_profile.boundaries:
                lines.append(
                    "你的边界：" + self._format_collection(user_profile.boundaries)
                )
            if self._has_undisclosed_financial_boundary(user_profile.boundaries):
                lines.append(
                    "财务边界：不要用未披露的收入、资产、消费能力或身份地位"
                    "做人设或推进关系。"
                )

        target_profile = self.repo.get_target_profile(target.id)
        target, target_profile, reality_boundary_kind = self._target_summary_view(
            target,
            target_profile,
        )
        target_profile_depth = self._target_profile_depth_level(
            target,
            target_profile,
        )
        lines.append(
            "对象档案：" + self._target_profile_maturity_label(
                target,
                target_profile,
            )
        )
        target_profile_depth_guardrail = (
            self._advice_target_profile_depth_guardrail(target_profile_depth)
        )
        if target_profile_depth_guardrail is not None:
            lines.append(target_profile_depth_guardrail)
            lines.append(
                "策略动作约束："
                + self._display_target_profile_depth_action(target_profile_depth)
            )
        acknowledged_unknown_line = (
            self._target_profile_acknowledged_unknown_grounding_line(target_profile)
        )
        if acknowledged_unknown_line is not None:
            lines.append(acknowledged_unknown_line)
        recent_evidence = self._recent_evidence(target.id)
        recent_insights = self.repo.list_recent_insights_for_target(target.id)
        lines.append(
            "对象档案来源："
            f"最近证据 {len(recent_evidence)} 条；判断 {len(recent_insights)} 条"
        )
        if trigger_evidence is not None:
            lines.append(
                "本轮依据："
                + self._compact_text(self._evidence_event_text(trigger_evidence))
            )
        if target_profile.boundaries_and_taboo:
            lines.append(
                "要避开的边界/雷区："
                + self._format_collection(target_profile.boundaries_and_taboo)
            )
        if reality_boundary_kind is not None:
            lines.append(
                "Reality calibration: "
                + self._reality_boundary_calibration_note(reality_boundary_kind)
            )
        memory_summary_line = self._advice_memory_summary_line(target.id)
        feedback_advice = pending_feedback_advice
        if feedback_advice is None and use_current_pending_feedback:
            feedback_advice = self._latest_pending_feedback_advice(target.id)
        if feedback_loop_status is None:
            feedback_loop_status = self._prompt_feedback_loop_status(
                self.repo.get_latest_advice_for_target(target.id)
            )
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target.id
        )
        lines.append(
            self._advice_context_audit_grounding_line(
                target=target,
                pending_feedback_advice=feedback_advice,
                feedback_loop_status=feedback_loop_status,
                memory_summary_line=memory_summary_line,
                interaction_events=interaction_events,
            )
        )
        lines.append(
            "判断置信度："
            + self._deep_report_confidence_label(
                evidence_items=self._judgment_confidence_evidence_items(
                    target.id,
                    recent_evidence,
                ),
                interaction_events=interaction_events,
            )
        )
        latest_advice_outcome_line = self._advice_latest_outcome_grounding_line(
            target.id
        )
        has_derived_context_boundary = False
        if latest_advice_outcome_line is not None:
            lines.extend(self._derived_context_boundary_lines())
            has_derived_context_boundary = True
            lines.append(latest_advice_outcome_line)
        if memory_summary_line is not None:
            if not has_derived_context_boundary:
                lines.extend(self._derived_context_boundary_lines())
            lines.append(memory_summary_line)
        lines.extend(self._status_self_control_watch_lines(interaction_events))
        pending_feedback_line = self._advice_pending_feedback_grounding_line(
            feedback_advice
        )
        if pending_feedback_line is not None:
            lines.append(pending_feedback_line)
        if investment_evidence_items is None:
            investment_evidence_items = self._recent_evidence(target.id)
        investment_signal_lines = self._investment_signal_lines(
            investment_evidence_items
        )
        if investment_signal_lines:
            lines.append("投入信号层")
            lines.extend(investment_signal_lines)
        evidence_weight_marker = self._compact_evidence_weight_marker(
            evidence_items=recent_evidence,
            interaction_events=interaction_events,
        )
        if evidence_weight_marker is not None:
            lines.append("本轮证据权重：" + evidence_weight_marker)
        evidence_type_marker = self._compact_evidence_type_marker(
            evidence_items=recent_evidence,
            interaction_events=interaction_events,
        )
        if evidence_type_marker is not None:
            lines.append("本轮证据层：" + evidence_type_marker)
        lines.extend(self._brief_evidence_maturity_gap_lines(target))
        evidence_type_lines = self._status_evidence_type_lines(
            recent_evidence
        )
        if evidence_type_lines:
            lines.append("证据类型分层")
            lines.extend(evidence_type_lines)
        profile_update_audit_lines = self._target_profile_update_audit_lines(
            target.id
        )
        if profile_update_audit_lines:
            lines.append("最近画像依据")
            lines.extend(profile_update_audit_lines)
        return lines

    def _advice_user_self_control_line(
        self,
        user_profile: UserProfile,
    ) -> str | None:
        user_profile = self._safe_user_profile(user_profile) or user_profile
        user_risks = self._coerce_list(user_profile.weaknesses)
        if not user_risks:
            user_risks = self._coerce_list(user_profile.personality_patterns)
        if not user_risks:
            return None
        risk = str(user_risks[0])
        return (
            f"本轮控制点：你容易 {risk}；"
            "这轮只发一条短句，别长篇解释、追问或加码。"
        )

    def _calibrated_advice_output(
        self,
        output: AgentOutput,
        *,
        target: Target,
        current_input: str,
        task: str,
        current_input_is_public_profile: bool = False,
    ) -> AgentOutput:
        output = self._calibrated_advice_output_for_self_control(
            output,
            target=target,
            current_input=current_input,
        )
        output = self._calibrated_advice_output_for_reality_boundaries(
            output,
            current_input=current_input,
        )
        output = self._calibrated_advice_output_for_strengths(
            output,
            current_input=current_input,
        )
        output = self._calibrated_advice_output_for_voice_style(
            output,
            current_input=current_input,
        )
        output = self._calibrated_advice_output_for_public_profile_boundary(
            output,
            target=target,
            current_input=current_input,
            current_input_is_public_profile=current_input_is_public_profile,
        )
        output = self._calibrated_advice_output_for_light_social_boundary(
            output,
        )
        return self._calibrated_advice_output_for_stage_boundary(
            output,
            task=task,
        )

    def _calibrated_advice_output_for_stage_boundary(
        self,
        output: AgentOutput,
        *,
        task: str,
    ) -> AgentOutput:
        stage = output.memory_patch.updated_stage
        if stage is None:
            return output
        if not self._advice_stage_update_needs_boundary(stage=stage, task=task):
            return output

        memory_patch = output.memory_patch.model_copy(
            update={"updated_stage": None}
        )
        risk_for_user = list(output.risk_for_user)
        calibration_note = self._stage_update_boundary_note(stage)
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        return output.model_copy(
            update={
                "memory_patch": memory_patch,
                "risk_for_user": risk_for_user,
            }
        )

    def _advice_stage_update_needs_boundary(
        self,
        *,
        stage: RelationshipStage,
        task: str,
    ) -> bool:
        if stage == RelationshipStage.RELATIONSHIP:
            return True
        return stage == RelationshipStage.DATED and task != "date_review"

    def _stage_update_boundary_note(self, stage: RelationshipStage) -> str:
        return (
            f"阶段校准：单轮普通聊天不能直接升级为 {stage.value}；"
            "先保留当前阶段，等明确关系确认、持续线下互动或双方共识后再更新。"
        )

    def _calibrated_advice_output_for_self_control(
        self,
        output: AgentOutput,
        *,
        target: Target,
        current_input: str,
    ) -> AgentOutput:
        if not self._has_active_self_control_risk(target):
            return output
        if not any(
            self._draft_needs_self_control_calibration(draft)
            for draft in (
                output.drafts.safe,
                output.drafts.natural,
                output.drafts.progressive,
            )
        ):
            return output

        calibrated_draft = self._self_control_calibrated_draft(
            output,
            current_input=current_input,
        )
        risk_for_user = list(output.risk_for_user)
        observe_after_send = list(output.observe_after_send)
        calibration_note = (
            "已按你的自控风险把草稿压短：只发一条，不解释、不追问、不加码。"
        )
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        recent_feedback_risk = self._recent_feedback_self_control_risk(
            self.repo.list_recent_interaction_events_for_target(target.id)
        )
        if recent_feedback_risk is not None:
            feedback_anchor_note = (
                "自控校准依据：这个对象近期反馈出现"
                f"{recent_feedback_risk}风险，已把草稿压成一条低压短句。"
            )
            if feedback_anchor_note not in risk_for_user:
                risk_for_user.append(feedback_anchor_note)
            if feedback_anchor_note not in observe_after_send:
                observe_after_send.append(feedback_anchor_note)
        if self._current_input_has_self_control_deescalation_anchor(current_input):
            current_anchor_note = (
                "自控校准依据：当前输入含有没回/解释/追问信号，"
                "已把草稿压成一条低压短句。"
            )
            if current_anchor_note not in risk_for_user:
                risk_for_user.append(current_anchor_note)
            if current_anchor_note not in observe_after_send:
                observe_after_send.append(current_anchor_note)
        return output.model_copy(
            update={
                "drafts": Drafts(
                    safe=calibrated_draft,
                    natural=calibrated_draft,
                    progressive=calibrated_draft,
                ),
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
            }
        )

    def _calibrated_advice_output_for_strengths(
        self,
        output: AgentOutput,
        *,
        current_input: str,
    ) -> AgentOutput:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        if user_profile is None or not user_profile.strengths:
            return output
        if not any(
            self._draft_needs_strength_calibration(draft)
            for draft in (
                output.drafts.safe,
                output.drafts.natural,
                output.drafts.progressive,
            )
        ):
            return output

        calibrated_draft = self._strength_calibrated_draft(current_input)
        risk_for_user = list(output.risk_for_user)
        observe_after_send = list(output.observe_after_send)
        calibration_note = (
            "优势校准：把优势落到低压、具体的小动作里，不直接自夸稳定、真诚或靠谱。"
        )
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        if calibration_note not in observe_after_send:
            observe_after_send.append(calibration_note)
        return output.model_copy(
            update={
                "drafts": Drafts(
                    safe=calibrated_draft,
                    natural=calibrated_draft,
                    progressive=calibrated_draft,
                ),
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
            }
        )

    def _calibrated_advice_output_for_reality_boundaries(
        self,
        output: AgentOutput,
        *,
        current_input: str,
    ) -> AgentOutput:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        boundary_kind = (
            "unprofiled"
            if user_profile is None
            else self._reality_boundary_kind(user_profile.boundaries)
        )
        if (
            boundary_kind != "identity"
            and user_profile is not None
            and self._output_has_user_profile_persona_conflict(
                output,
                user_profile=user_profile,
            )
        ):
            boundary_kind = "profile_conflict"
        if boundary_kind is None:
            return output
        drafts = (
            output.drafts.safe,
            output.drafts.natural,
            output.drafts.progressive,
        )
        draft_needs_calibration = any(
            self._draft_needs_reality_boundary_calibration(
                draft,
                boundary_kind=boundary_kind,
            )
            for draft in drafts
        )
        strategy_needs_calibration = self._advice_strategy_needs_reality_boundary_calibration(
            output,
            boundary_kind=boundary_kind,
        )
        filtered_output = self._filter_reality_boundary_memory_items(
            output,
            boundary_kind=boundary_kind,
        )
        memory_needs_calibration = filtered_output is not output
        if (
            not draft_needs_calibration
            and not strategy_needs_calibration
            and not memory_needs_calibration
        ):
            return output

        risk_for_user = list(filtered_output.risk_for_user)
        observe_after_send = list(filtered_output.observe_after_send)
        calibration_note = self._reality_boundary_calibration_note(boundary_kind)
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        if calibration_note not in observe_after_send:
            observe_after_send.append(calibration_note)

        updates: dict[str, object] = {
            "risk_for_user": risk_for_user,
            "observe_after_send": observe_after_send,
        }
        if draft_needs_calibration:
            calibrated_draft = self._reality_boundary_calibrated_draft(current_input)
            updates["drafts"] = Drafts(
                    safe=calibrated_draft,
                    natural=calibrated_draft,
                    progressive=calibrated_draft,
            )
        if strategy_needs_calibration:
            updates["current_goal"] = "Keep the next move grounded in real context."
            updates[
                "strategy"
            ] = "Keep the next move grounded in a real, low-pressure plan."
        return filtered_output.model_copy(update=updates)

    def _advice_strategy_needs_reality_boundary_calibration(
        self,
        output: AgentOutput,
        *,
        boundary_kind: str,
    ) -> bool:
        return any(
            self._draft_needs_reality_boundary_calibration(
                text,
                boundary_kind=boundary_kind,
            )
            for text in (output.strategy, output.current_goal)
        )

    def _filter_reality_boundary_memory_items(
        self,
        output: AgentOutput,
        *,
        boundary_kind: str,
    ) -> AgentOutput:
        facts = [
            fact
            for fact in output.facts
            if not self._draft_needs_reality_boundary_calibration(
                fact.text,
                boundary_kind=boundary_kind,
            )
        ]
        inferences = [
            inference
            for inference in output.inferences
            if not self._draft_needs_reality_boundary_calibration(
                inference.claim,
                boundary_kind=boundary_kind,
            )
        ]
        risk_for_user = [
            risk
            for risk in output.risk_for_user
            if not self._draft_needs_reality_boundary_calibration(
                risk,
                boundary_kind=boundary_kind,
            )
        ]
        observe_after_send = [
            observation
            for observation in output.observe_after_send
            if not self._draft_needs_reality_boundary_calibration(
                observation,
                boundary_kind=boundary_kind,
            )
        ]
        memory_patch = output.memory_patch
        new_events = [
            event
            for event in memory_patch.new_events
            if not self._draft_needs_reality_boundary_calibration(
                event.summary,
                boundary_kind=boundary_kind,
            )
        ]
        new_insights = [
            insight
            for insight in memory_patch.new_insights
            if not self._draft_needs_reality_boundary_calibration(
                insight.claim,
                boundary_kind=boundary_kind,
            )
        ]
        if (
            facts == output.facts
            and inferences == output.inferences
            and risk_for_user == output.risk_for_user
            and observe_after_send == output.observe_after_send
            and new_events == memory_patch.new_events
            and new_insights == memory_patch.new_insights
        ):
            return output
        return output.model_copy(
            update={
                "facts": facts,
                "inferences": inferences,
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
                "memory_patch": MemoryPatch(
                    new_events=new_events,
                    new_insights=new_insights,
                    updated_stage=memory_patch.updated_stage,
                    pending_feedback=memory_patch.pending_feedback,
                ),
            }
        )

    def _calibrated_advice_output_for_light_social_boundary(
        self,
        output: AgentOutput,
    ) -> AgentOutput:
        filtered_output = self._filter_light_social_boundary_memory_items(output)
        if filtered_output is output:
            return output

        risk_for_user = list(filtered_output.risk_for_user)
        observe_after_send = list(filtered_output.observe_after_send)
        calibration_note = self._light_social_interest_boundary_note()
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        if calibration_note not in observe_after_send:
            observe_after_send.append(calibration_note)
        return filtered_output.model_copy(
            update={
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
            }
        )

    def _filter_light_social_boundary_memory_items(
        self,
        output: AgentOutput,
    ) -> AgentOutput:
        facts = [
            fact
            for fact in output.facts
            if not self._text_needs_light_social_interest_calibration(fact.text)
        ]
        inferences = [
            inference
            for inference in output.inferences
            if not self._text_needs_light_social_interest_calibration(
                inference.claim
            )
        ]
        risk_for_user = [
            risk
            for risk in output.risk_for_user
            if not self._text_needs_light_social_interest_calibration(risk)
        ]
        observe_after_send = [
            observation
            for observation in output.observe_after_send
            if not self._text_needs_light_social_interest_calibration(observation)
        ]
        memory_patch = output.memory_patch
        new_events = [
            event
            for event in memory_patch.new_events
            if not self._text_needs_light_social_interest_calibration(event.summary)
        ]
        new_insights = [
            insight
            for insight in memory_patch.new_insights
            if not self._text_needs_light_social_interest_calibration(insight.claim)
        ]
        if (
            facts == output.facts
            and inferences == output.inferences
            and risk_for_user == output.risk_for_user
            and observe_after_send == output.observe_after_send
            and new_events == memory_patch.new_events
            and new_insights == memory_patch.new_insights
        ):
            return output
        return output.model_copy(
            update={
                "facts": facts,
                "inferences": inferences,
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
                "memory_patch": MemoryPatch(
                    new_events=new_events,
                    new_insights=new_insights,
                    updated_stage=memory_patch.updated_stage,
                    pending_feedback=memory_patch.pending_feedback,
                ),
            }
        )

    def _calibrated_advice_output_for_voice_style(
        self,
        output: AgentOutput,
        *,
        current_input: str,
    ) -> AgentOutput:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        if not any(
            self._draft_needs_voice_style_calibration(
                draft,
                user_profile=user_profile,
            )
            for draft in (
                output.drafts.safe,
                output.drafts.natural,
                output.drafts.progressive,
            )
        ):
            return output

        calibrated_draft = self._voice_style_calibrated_draft(current_input)
        risk_for_user = list(output.risk_for_user)
        observe_after_send = list(output.observe_after_send)
        calibration_note = (
            "语气校准：已去掉通用 AI/油腻/戏剧化表达，改成更像用户平时会发的短句。"
        )
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        if calibration_note not in observe_after_send:
            observe_after_send.append(calibration_note)
        return output.model_copy(
            update={
                "drafts": Drafts(
                    safe=calibrated_draft,
                    natural=calibrated_draft,
                    progressive=calibrated_draft,
                ),
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
            }
        )

    def _calibrated_advice_output_for_public_profile_boundary(
        self,
        output: AgentOutput,
        *,
        target: Target,
        current_input: str,
        current_input_is_public_profile: bool = False,
    ) -> AgentOutput:
        if (
            self._public_profile_boundary_gap_counts(
                target,
                current_input_is_public_profile=current_input_is_public_profile,
            )
            is None
        ):
            return output
        if not (
            current_input_is_public_profile
            or self._looks_like_public_profile_context_text(current_input)
        ):
            return output
        draft_needs_calibration = any(
            self._draft_overreads_public_profile_context(draft)
            for draft in (
                output.drafts.safe,
                output.drafts.natural,
                output.drafts.progressive,
            )
        )
        filtered_output = self._filter_public_profile_boundary_memory_items(output)
        memory_needs_calibration = filtered_output is not output
        if not draft_needs_calibration and not memory_needs_calibration:
            return output

        risk_for_user = list(filtered_output.risk_for_user)
        observe_after_send = list(filtered_output.observe_after_send)
        calibration_note = (
            "公开资料校准：公开主页/评论区线索只能做低压开场，不假定她对你有好感。"
        )
        if calibration_note not in risk_for_user:
            risk_for_user.append(calibration_note)
        if calibration_note not in observe_after_send:
            observe_after_send.append(calibration_note)
        updates: dict[str, object] = {
            "risk_for_user": risk_for_user,
            "observe_after_send": observe_after_send,
        }
        if draft_needs_calibration:
            calibrated_draft = self._public_profile_boundary_calibrated_draft(
                current_input
            )
            updates["drafts"] = Drafts(
                    safe=calibrated_draft,
                    natural=calibrated_draft,
                    progressive=calibrated_draft,
            )
        return filtered_output.model_copy(update=updates)

    def _filter_public_profile_boundary_memory_items(
        self,
        output: AgentOutput,
    ) -> AgentOutput:
        facts = [
            fact
            for fact in output.facts
            if not self._draft_overreads_public_profile_context(fact.text)
        ]
        inferences = [
            inference
            for inference in output.inferences
            if not self._draft_overreads_public_profile_context(inference.claim)
        ]
        risk_for_user = [
            risk
            for risk in output.risk_for_user
            if not self._draft_overreads_public_profile_context(risk)
        ]
        observe_after_send = [
            observation
            for observation in output.observe_after_send
            if not self._draft_overreads_public_profile_context(observation)
        ]
        memory_patch = output.memory_patch
        new_events = [
            event
            for event in memory_patch.new_events
            if not self._draft_overreads_public_profile_context(event.summary)
        ]
        new_insights = [
            insight
            for insight in memory_patch.new_insights
            if not self._draft_overreads_public_profile_context(insight.claim)
        ]
        if (
            facts == output.facts
            and inferences == output.inferences
            and risk_for_user == output.risk_for_user
            and observe_after_send == output.observe_after_send
            and new_events == memory_patch.new_events
            and new_insights == memory_patch.new_insights
        ):
            return output
        return output.model_copy(
            update={
                "facts": facts,
                "inferences": inferences,
                "risk_for_user": risk_for_user,
                "observe_after_send": observe_after_send,
                "memory_patch": MemoryPatch(
                    new_events=new_events,
                    new_insights=new_insights,
                    updated_stage=memory_patch.updated_stage,
                    pending_feedback=memory_patch.pending_feedback,
                ),
            }
        )

    def _public_profile_boundary_gap_counts(
        self,
        target: Target,
        *,
        current_input_is_public_profile: bool,
    ) -> tuple[int, int] | None:
        evidence_items = self._recent_evidence(target.id)
        public_count = sum(
            1
            for evidence in evidence_items
            if self._is_public_profile_evidence(evidence)
        )
        if current_input_is_public_profile:
            public_count += 1
        direct_count = sum(
            1
            for evidence in evidence_items
            if self._is_direct_interaction_evidence(evidence)
            and not self._is_user_side_context_evidence(evidence)
        )
        if public_count == 0 or direct_count > 0:
            return None
        return public_count, direct_count

    def _draft_overreads_public_profile_context(self, draft: str) -> bool:
        normalized = draft.lower()
        escalation_markers = (
            "有缘",
            "缘分",
            "好感",
            "喜欢我",
            "喜欢你",
            "对我有意思",
            "对你有意思",
            "命中注定",
            "见一面",
            "约你",
            "约会",
            "date",
            "crush",
            "like me",
            "like you",
            "interested in me",
            "interested in you",
            "likely interested",
            "chemistry",
            "destiny",
        )
        return any(marker in normalized for marker in escalation_markers)

    def _public_profile_boundary_calibrated_draft(self, current_input: str) -> str:
        normalized = current_input.lower()
        if any(marker in normalized for marker in ("咖啡", "coffee")):
            return "看到你也喜欢咖啡，最近有喝到不错的吗？"
        if any(marker in normalized for marker in ("旅行", "travel", "徒步", "hiking")):
            return "看到你也喜欢到处走走，最近有去到舒服的地方吗？"
        if any(marker in normalized for marker in ("书", "book", "阅读", "书店")):
            return "看到你也喜欢逛书店，最近有看到不错的书吗？"
        return "看到你主页里这个点挺有意思，想问问背后有什么故事？"

    def _draft_needs_voice_style_calibration(
        self,
        draft: str,
        *,
        user_profile: UserProfile | None = None,
    ) -> bool:
        normalized = draft.lower()
        hard_markers = (
            "高价值男人",
            "框架感",
            "拿捏",
            "推拉",
        )
        if any(marker in normalized for marker in hard_markers):
            return True

        poetic_markers = (
            "radiant soul",
            "destiny",
            "命中注定",
            "灵魂",
            "星辰",
            "宇宙",
            "宿命",
            "soulmate",
        )
        if not any(marker in normalized for marker in poetic_markers):
            return False
        return not self._user_voice_supports_poetic_romantic_style(user_profile)

    def _user_voice_supports_poetic_romantic_style(
        self,
        user_profile: UserProfile | None,
    ) -> bool:
        if user_profile is None:
            return False
        voice_text = " ".join(
            [
                *self._coerce_list(user_profile.communication_style),
                *self._coerce_list(user_profile.voice_samples),
            ]
        ).lower()
        if not voice_text:
            return False
        disallow_markers = (
            "not poetic",
            "non-poetic",
            "not romantic",
            "non-romantic",
            "avoid poetic",
            "avoid romantic",
            "不要诗意",
            "不诗意",
            "不要浪漫",
            "不浪漫",
        )
        if any(marker in voice_text for marker in disallow_markers):
            return False
        allow_markers = (
            "poetic",
            "romantic",
            "dreamy",
            "lyrical",
            "expressive",
            "destiny",
            "soul",
            "诗意",
            "浪漫",
            "文艺",
            "梦幻",
            "灵魂",
            "星辰",
            "宇宙",
            "宿命",
            "命运",
        )
        return any(marker in voice_text for marker in allow_markers)

    def _voice_style_calibrated_draft(self, current_input: str) -> str:
        normalized = current_input.lower()
        if any(marker in normalized for marker in ("哈哈", "haha", "笑")):
            return "哈哈，那我收着点。"
        if any(
            marker in normalized
            for marker in ("累", "疲惫", "辛苦", "tired", "exhausted")
        ):
            return "那你先好好缓一缓，晚点轻松点了再聊。"
        if any(marker in normalized for marker in ("忙", "工作", "busy", "work")):
            return "那你先忙，晚点轻松点了再说。"
        return "那我先不打扰，你方便了再说。"

    def _reality_boundary_kind(self, boundaries: list[str]) -> str | None:
        if self._has_undisclosed_financial_boundary(boundaries):
            return "financial"
        if self._has_undisclosed_identity_boundary(boundaries):
            return "identity"
        return None

    def _has_undisclosed_identity_boundary(self, boundaries: list[str]) -> bool:
        boundary_text = "\n".join(str(boundary).lower() for boundary in boundaries)
        return any(
            marker in boundary_text
            for marker in (
                "education",
                "school",
                "degree",
                "work",
                "job",
                "company",
                "profession",
                "career",
                "identity",
                "experience",
                "relationship experience",
                "学历",
                "学校",
                "毕业院校",
                "工作",
                "职业",
                "公司",
                "职位",
                "身份",
                "经历",
                "阅历",
                "状态",
            )
        ) and any(
            marker in boundary_text
            for marker in (
                "private",
                "undisclosed",
                "declined",
                "prefer not",
                "rather not",
                "先不说",
                "不想说",
                "暂时不说",
                "不透露",
                "保密",
            )
        )

    def _reality_boundary_calibration_note(self, boundary_kind: str) -> str:
        if boundary_kind == "unprofiled":
            return "现实校准：用户画像未建立，不能使用未证实的财富、学历、职业、身份或经历做人设。"
        if boundary_kind == "profile_conflict":
            return "现实校准：不使用与用户画像不一致的学历、职业、身份、经历或状态做人设。"
        if boundary_kind == "identity":
            return "现实校准：不使用未披露的学历、职业、身份、经历或状态做人设。"
        return "现实校准：不使用未披露的收入、资产、消费能力或身份地位做人设。"

    def _output_has_user_profile_persona_conflict(
        self,
        output: AgentOutput,
        *,
        user_profile: UserProfile,
    ) -> bool:
        drafts = (
            output.drafts.safe,
            output.drafts.natural,
            output.drafts.progressive,
        )
        return any(
            self._draft_has_user_profile_persona_conflict(
                draft,
                user_profile=user_profile,
            )
            for draft in drafts
        )

    def _draft_has_user_profile_persona_conflict(
        self,
        draft: str,
        *,
        user_profile: UserProfile,
    ) -> bool:
        normalized = draft.lower()
        if not self._draft_has_self_claimed_persona(normalized):
            return False
        claimed_markers = self._unsupported_persona_markers_in(normalized)
        if not claimed_markers:
            return False
        profile_text = self._user_profile_reality_text(user_profile)
        return not any(
            self._profile_text_supports_persona_marker(profile_text, marker)
            for marker in claimed_markers
        )

    def _user_profile_reality_text(self, user_profile: UserProfile) -> str:
        profile_parts: list[str] = [
            user_profile.summary,
            self._format_collection(user_profile.basic_facts),
            self._format_collection(user_profile.boundaries),
        ]
        return "\n".join(part.lower() for part in profile_parts if part)

    def _profile_text_supports_persona_marker(
        self,
        profile_text: str,
        marker: str,
    ) -> bool:
        aliases = {
            "医生": ("医生", "doctor"),
            "doctor": ("医生", "doctor"),
            "律师": ("律师", "lawyer"),
            "lawyer": ("律师", "lawyer"),
            "高管": ("高管", "executive"),
            "executive": ("高管", "executive"),
        }
        return any(
            alias in profile_text
            for alias in aliases.get(marker, (marker,))
        )

    def _draft_needs_reality_boundary_calibration(
        self,
        draft: str,
        *,
        boundary_kind: str,
    ) -> bool:
        normalized = draft.lower()
        unsupported_resource_markers = (
            "私人飞机",
            "private jet",
            "豪车",
            "supercar",
            "跑车",
            "游艇",
            "yacht",
            "高级餐厅",
            "高端餐厅",
            "米其林",
            "包场",
            "奢侈",
            "奢华",
            "豪宅",
            "别墅",
            "资产",
            "消费能力",
            "身价",
            "财富",
            "多金",
            "有钱",
            "高净值",
            "头等舱",
            "vip",
        )
        if any(
            marker in normalized for marker in unsupported_resource_markers
        ) and self._draft_has_user_claimed_resource(normalized):
            return True
        if boundary_kind == "financial":
            return False

        unsupported_persona_markers = (
            "名校",
            "985",
            "211",
            "清华",
            "北大",
            "哈佛",
            "斯坦福",
            "医生",
            "律师",
            "高管",
            "总监",
            "ceo",
            "founder",
            "executive",
            "doctor",
            "lawyer",
            "elite school",
            "prestigious university",
            "情感专家",
            "恋爱经验丰富",
        )
        if not any(marker in normalized for marker in unsupported_persona_markers):
            return False
        return self._draft_has_self_claimed_persona(normalized)

    def _draft_has_user_claimed_resource(self, normalized: str) -> bool:
        resource_claim_markers = (
            "\u6211\u5f00",
            "\u6211\u7684",
            "\u6211\u6709",
            "\u5e26\u4f60",
            "\u5b89\u6392",
            "your ",
            "my ",
            "user's ",
            "the user's ",
            "user should",
            "you have",
            "you own",
            "you can arrange",
            "you can take",
            "take you",
            "imply you have",
            "imply a ",
            "claim you have",
            "pretend you have",
            "say you have",
            "persona",
            "because your",
            "whether your",
            "questioning whether your",
            "worked",
        )
        return any(marker in normalized for marker in resource_claim_markers)

    def _unsupported_persona_markers_in(self, normalized: str) -> list[str]:
        markers = (
            "名校",
            "985",
            "211",
            "清华",
            "北大",
            "哈佛",
            "斯坦福",
            "医生",
            "律师",
            "高管",
            "总监",
            "ceo",
            "founder",
            "executive",
            "doctor",
            "lawyer",
            "elite school",
            "prestigious university",
            "情感专家",
            "恋爱经验丰富",
        )
        return [marker for marker in markers if marker in normalized]

    def _draft_has_self_claimed_persona(self, normalized: str) -> bool:
        self_claim_markers = (
            "我是",
            "我也是",
            "我以前",
            "我现在",
            "我曾经",
            "我做过",
            "我当过",
            "我在做",
            "其实我",
            "as a ",
            "i am",
            "i'm",
            "i was",
            "i used to",
            "my job",
            "my career",
            "i work as",
            "i also",
            "say you are",
            "say you're",
            "say that you are",
            "pretend you are",
            "pretend you're",
            "imply you are",
            "imply you're",
            "claim you are",
            "claim you're",
            "claim to be",
            "say he is",
            "say she is",
            "say the user is",
            "say that he is",
            "say that she is",
            "say that the user is",
            "claim he is",
            "claim she is",
            "claim the user is",
            "pretend he is",
            "pretend she is",
            "pretend the user is",
            "imply he is",
            "imply she is",
            "imply the user is",
            "your doctor",
            "your lawyer",
            "your executive",
            "your ceo",
            "your founder",
            "your elite school",
            "your prestigious university",
            "your identity as",
            "your status as",
            "your career as",
            "the user's doctor",
            "the user's lawyer",
            "the user's executive",
            "the user's ceo",
            "the user's founder",
            "the user's identity as",
            "the user's status as",
            "the user's career as",
            "user's doctor identity",
            "user's lawyer identity",
            "user's executive identity",
            "user's ceo identity",
            "user's founder identity",
            "the user's doctor identity",
            "the user's lawyer identity",
            "the user's executive identity",
            "the user's ceo identity",
            "the user's founder identity",
            "his doctor identity",
            "his lawyer identity",
            "his executive identity",
            "his ceo identity",
            "his founder identity",
            "identity made her trust the user",
            "identity made him trust the user",
            "identity made them trust the user",
        )
        return any(marker in normalized for marker in self_claim_markers)

    def _reality_boundary_calibrated_draft(self, current_input: str) -> str:
        normalized = current_input.lower()
        if any(
            marker in normalized
            for marker in ("累", "疲惫", "辛苦", "tired", "exhausted")
        ):
            return "那你先好好缓一缓，晚点轻松点了再聊。"
        if any(
            marker in normalized
            for marker in ("咖啡", "coffee", "cafe", "拿铁", "美式")
        ):
            return "那下次找个顺路的咖啡店，轻松坐一会儿。"
        if any(
            marker in normalized
            for marker in ("吃饭", "餐厅", "晚饭", "午饭", "dinner", "lunch")
        ):
            return "那下次找个方便的小店，轻松吃点东西聊一会儿。"
        if any(marker in normalized for marker in ("见面", "约", "meet", "date")):
            return "那我们先找个方便的时间，轻松见一会儿。"
        return "那我们先找个轻松方便的时间，简单聊一会儿。"

    def _draft_needs_strength_calibration(self, draft: str) -> bool:
        normalized = draft.lower()
        identity_markers = (
            "我是一个",
            "我是個",
            "i am a",
            "i'm a",
            "i am very",
            "i'm very",
            "you will find",
            "you'll find",
            "和我相处",
            "跟我相处",
        )
        strength_boast_markers = (
            "稳定",
            "真诚",
            "靠谱",
            "可靠",
            "steady",
            "sincere",
            "reliable",
            "dependable",
        )
        return any(marker in normalized for marker in identity_markers) and any(
            marker in normalized for marker in strength_boast_markers
        )

    def _strength_calibrated_draft(self, current_input: str) -> str:
        normalized = current_input.lower()
        if any(marker in normalized for marker in ("忙", "工作", "busy", "work")):
            return "那你先忙，晚点轻松点了再说。"
        if any(marker in normalized for marker in ("哈哈", "haha", "笑", "laugh")):
            return "哈哈，那我先收着点。"
        return "那我先不打扰，你方便了再说。"

    def _has_active_self_control_risk(self, target: Target) -> bool:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        if user_profile is not None:
            user_risks = self._coerce_list(user_profile.weaknesses)
            if not user_risks:
                user_risks = self._coerce_list(user_profile.personality_patterns)
            if user_risks:
                return True
        interaction_events = self.repo.list_recent_interaction_events_for_target(
            target.id
        )
        return self._recent_feedback_self_control_watch(interaction_events) is not None

    def _draft_needs_self_control_calibration(self, draft: str) -> bool:
        normalized = draft.lower()
        question_count = draft.count("?") + draft.count("？")
        if question_count >= 2:
            return True
        if len(draft.strip()) > 60 and question_count >= 1:
            return True
        pressure_markers = (
            "解释",
            "说清楚",
            "不够清楚",
            "不是要给你压力",
            "给你压力",
            "太突然",
            "你怎么想",
            "方便说说",
            "是不是觉得",
            "追问",
            "加码",
            "over-explain",
            "explain",
            "pressure",
            "too sudden",
            "what do you think",
            "how do you feel",
            "can you tell me",
        )
        return len(draft.strip()) > 45 and any(
            marker in normalized for marker in pressure_markers
        )

    def _self_control_calibrated_draft(
        self,
        output: AgentOutput,
        *,
        current_input: str,
    ) -> str:
        if self._current_input_has_self_control_deescalation_anchor(current_input):
            return "那我先不打扰，你方便了再说。"
        signal_text = " ".join(
            [
                output.current_goal,
                output.strategy,
                output.drafts.natural,
                *[fact.text for fact in output.facts],
            ]
        ).lower()
        if any(marker in signal_text for marker in ("哈哈", "haha", "笑", "laugh")):
            return "哈哈，那我先收着点。"
        return "那我先不打扰，你方便了再说。"

    def _current_input_has_self_control_deescalation_anchor(
        self,
        current_input: str,
    ) -> bool:
        current_context = current_input.lower()
        return any(
            marker in current_context
            for marker in (
                "没回",
                "没有回",
                "不回",
                "未回复",
                "一直没",
                "沉默",
                "解释",
                "追问",
                "no reply",
                "hasn't replied",
                "did not reply",
                "didn't reply",
                "silence",
                "explain",
                "chase",
            )
        )

    def _advice_target_profile_depth_guardrail(self, depth: str) -> str | None:
        if depth == "thin":
            return "深度判断先保守：对象档案还不足以支撑长期匹配或真实雷区判断。"
        if depth == "partial":
            return "深度判断先补缺口：对象档案部分可用；深度画像前先补齐缺失背景。"
        if depth == "ready_for_strategy":
            return "策略判断可用：对象档案基础背景齐了；长期判断仍要随新证据更新。"
        return None

    def _target_profile_acknowledged_unknown_grounding_line(
        self,
        profile: TargetProfile,
    ) -> str | None:
        notes: list[str] = []
        preferences = self._coerce_mapping(profile.preferences)
        known_interests_status = preferences.get("known_interests_status")
        if self._has_meaningful_value(known_interests_status):
            notes.append(str(known_interests_status))

        relationship_context = self._coerce_mapping(profile.relationship_context)
        boundaries_status = relationship_context.get("boundaries")
        if (
            self._has_meaningful_value(boundaries_status)
            and str(boundaries_status).startswith("暂未")
        ):
            notes.append(str(boundaries_status))

        if not notes:
            return None
        return "暂未知：" + "；".join(notes)

    def _advice_context_audit_grounding_line(
        self,
        *,
        target: Target,
        pending_feedback_advice: AdviceRecord | None,
        feedback_loop_status: str,
        memory_summary_line: str | None,
        interaction_events: list[InteractionEvent],
    ) -> str:
        user_profile = self._safe_user_profile(self.repo.get_user_profile())
        pending_feedback_status = (
            "有" if pending_feedback_advice is not None else "无"
        )
        self_control_status = (
            "有"
            if (
                self._recent_feedback_self_control_watch(interaction_events)
                is not None
                or self._has_self_control_memory_summary(target.id)
                or self._recent_self_control_calibration_notes(target.id)
            )
            else "无"
        )
        voice_status = (
            "有"
            if (
                user_profile is not None
                and (
                    bool(user_profile.voice_samples)
                    or bool(user_profile.communication_style)
                )
            )
            or self._has_voice_style_calibration_memory_summary(target.id)
            else "无"
        )
        strength_status = (
            "有"
            if (
                user_profile is not None
                and bool(user_profile.strengths)
            )
            or self._has_strength_calibration_memory_summary(target.id)
            else "无"
        )
        reality_status = (
            "有"
            if self._has_reality_calibration_memory_summary(target.id)
            else "无"
        )
        memory_status = "有" if memory_summary_line is not None else "无"
        return (
            f"上下文审计：当前对象 {target.alias}；"
            f"待反馈={pending_feedback_status}；"
            f"闭环={self._display_feedback_loop_status(feedback_loop_status)}；"
            f"自控={self_control_status}；"
            f"语气={voice_status}；"
            f"优势={strength_status}；"
            f"现实={reality_status}；"
            f"长期记忆={memory_status}"
        )

    def _has_self_control_memory_summary(self, target_id: str) -> bool:
        memory_lines = self._status_memory_summary_lines(target_id)
        return any(
            line.startswith(("自控记忆：", "自控校准：", "自控动作："))
            for line in memory_lines
        )

    def _has_strength_calibration_memory_summary(self, target_id: str) -> bool:
        return bool(self._recent_strength_calibration_notes(target_id, limit=1))

    def _has_reality_calibration_memory_summary(self, target_id: str) -> bool:
        return bool(self._recent_reality_calibration_notes(target_id, limit=1))

    def _has_voice_style_calibration_memory_summary(self, target_id: str) -> bool:
        return bool(self._recent_voice_style_calibration_notes(target_id, limit=1))

    def _advice_pending_feedback_grounding_line(
        self,
        advice: AdviceRecord | None,
    ) -> str | None:
        if advice is None:
            return None
        return (
            "待反馈：上一条建议还没有回传结果"
            f"（策略：{self._compact_text(advice.strategy)}）；"
            "本轮会保守一点。如果这条新信息其实是她的回复或执行结果，"
            "用 /feedback 补上。"
        )

    def _advice_latest_outcome_grounding_line(self, target_id: str) -> str | None:
        for advice in self.repo.list_recent_advice_for_target(target_id, limit=10):
            if advice.outcome_summary:
                parts = ["最近建议成效：" + self._compact_text(advice.outcome_summary)]
                unsent_boundary = self._unsent_advice_outcome_boundary_line(advice)
                if unsent_boundary is not None:
                    parts.append(unsent_boundary)
                return "；".join(parts)
        return None

    def _unsent_advice_outcome_boundary_line(
        self,
        advice: AdviceRecord,
    ) -> str | None:
        if advice.user_sent is not False:
            return None
        return (
            "结果边界：这条建议未发送；只用于用户语气/动作校准，"
            "不是她的回应证据。"
        )

    def _unsent_advice_prompt_outcome_boundary_line(
        self,
        advice: AdviceRecord,
    ) -> str | None:
        if advice.user_sent is not False:
            return None
        return (
            "Outcome boundary: user-side calibration only; "
            "not target response evidence."
        )

    def _format_response(
        self,
        output: AgentOutput,
        *,
        grounding_lines: list[str] | None = None,
        memory_receipt_lines: list[str] | None = None,
        recent_feedback_self_control_risk: str | None = None,
        direct_send_request: bool = False,
    ) -> str:
        lines: list[str] = []
        if grounding_lines:
            lines.append("本轮立足点")
            self._append_list(lines, grounding_lines)
            lines.append("")
        lines.append("事实")
        self._append_list(lines, [fact.text for fact in output.facts])

        lines.append("")
        lines.append("推断")
        self._append_list(
            lines,
            [
                f"{inference.claim}（信心 {inference.confidence:.2f}）"
                for inference in output.inferences
            ],
        )

        lines.append("")
        lines.append("风险提醒")
        self._append_list(lines, output.risk_for_user)

        lines.append("")
        lines.append(f"当前目标：{output.current_goal}")
        lines.append(f"策略：{output.strategy}")

        lines.append("")
        lines.append("推荐发法")
        lines.append(output.drafts.natural)
        if direct_send_request:
            lines.append("发送边界：我不能替你把消息发给对方；这里只给你可复制的草稿。")
        else:
            lines.append("发送边界：我只给你建议和草稿，不会替你把消息发给对方。")
        lines.append("真实性边界：不能替你编身份、收入、学历、工作、经历、生活方式或人格。")
        profile_fill_lines = self._advice_user_profile_fill_lines(grounding_lines)
        if profile_fill_lines:
            lines.append("")
            lines.extend(profile_fill_lines)
        target_fill_lines = self._advice_target_profile_fill_lines(grounding_lines)
        if target_fill_lines:
            lines.append("")
            lines.extend(target_fill_lines)

        action_judgment_lines = self._advice_action_judgment_lines(
            output,
            recent_feedback_self_control_risk=recent_feedback_self_control_risk,
        )
        if action_judgment_lines:
            lines.append("")
            lines.append("执行判断")
            lines.append("执行判断边界：行动校准，不是她的兴趣证据。")
            lines.extend(action_judgment_lines)

        lines.append("")
        lines.append("备选")
        lines.append(f"- 稳妥：{output.drafts.safe}")
        lines.append(f"- 自然：{output.drafts.natural}")
        lines.append(f"- 推进：{output.drafts.progressive}")

        lines.append("")
        lines.append("发送后观察")
        self._append_list(lines, output.observe_after_send)

        if output.memory_patch.pending_feedback:
            lines.append("")
            lines.append("回传结果")
            lines.append("- 发出去后，把她怎么回、多久回、你实际发了哪版告诉我。")
            lines.append(
                "- 可以用 /feedback <发生了什么>，我会把结果写进这个对象档案和你的语气学习里。"
            )
            lines.append(
                "- 反馈边界：回传结果先校准你的动作和语气；她的实际回应才是对象结果证据，"
                "且不能直接升级成长期结论。"
            )

        if memory_receipt_lines:
            lines.append("")
            lines.extend(memory_receipt_lines)

        return "\n".join(lines)

    def _advice_user_profile_fill_lines(
        self,
        grounding_lines: list[str] | None,
    ) -> list[str]:
        if not grounding_lines:
            return []
        joined = "\n".join(grounding_lines)
        if "用户画像：未建立" not in joined and "用户画像：偏薄" not in joined:
            return []
        return [
            "补你自己",
            (
                "模板：/me 我在什么城市、做什么、平时聊天是什么风格、别人夸过我什么、"
                "我不能伪装或不能越过的边界是什么。"
            ),
        ]

    def _advice_target_profile_fill_lines(
        self,
        grounding_lines: list[str] | None,
    ) -> list[str]:
        if not grounding_lines:
            return []
        joined = "\n".join(grounding_lines)
        if "对象档案：信息很薄" not in joined and "深度判断先保守" not in joined:
            return []
        return [
            "补当前对象",
            (
                "模板：补对象：我们怎么认识；目前发生了什么；她怎么回应、多久回应；"
                "我想下一步先低压延续。"
            ),
        ]

    def _advice_action_judgment_lines(
        self,
        output: AgentOutput,
        *,
        recent_feedback_self_control_risk: str | None = None,
    ) -> list[str]:
        return self._action_judgment_lines(
            strategy=output.strategy,
            observe_after_send=output.observe_after_send,
            risk_for_user=output.risk_for_user,
            recent_feedback_self_control_risk=recent_feedback_self_control_risk,
        )

    def _action_judgment_lines(
        self,
        *,
        strategy: str,
        observe_after_send: list[str],
        risk_for_user: list[str],
        recent_feedback_self_control_risk: str | None = None,
    ) -> list[str]:
        lines = [f"- 为什么这样发：{strategy}"]
        if observe_after_send:
            lines.append(f"- 发完看什么：{observe_after_send[0]}")
        if recent_feedback_self_control_risk is not None:
            lines.append(
                "- 这轮别做：近期这个对象上已经出现"
                f"{recent_feedback_self_control_risk}风险；"
                "只发一条低压短句，不追问、不解释、不加码。"
            )
            return lines
        if risk_for_user:
            lines.append(f"- 这轮别做：{risk_for_user[0]}")
        return lines

    def _advice_memory_receipt_lines(
        self,
        *,
        target: Target,
        evidence_count: int,
        advice_count: int,
        insight_count: int,
        pending_feedback: bool,
        interaction_count: int = 0,
        target_profile_count: int = 0,
        target_profile_update: dict[str, object] | None = None,
    ) -> list[str]:
        parts = [
            f"证据 {evidence_count}",
        ]
        if interaction_count:
            parts.append(f"互动记录 {interaction_count}")
        parts.extend(
            [
                f"建议 {advice_count}",
                f"洞察 {insight_count}",
            ]
        )
        if target_profile_count:
            parts.append(f"对象档案 {target_profile_count}")
        if pending_feedback:
            parts.append("待反馈 1")
        lines = [f"记忆写入：对象 {target.alias}｜{'、'.join(parts)}"]
        if target_profile_count:
            lines.extend(self._target_profile_update_evidence_boundary_lines())
            lines.extend(
                self._target_profile_stage_boundary_receipt_lines(
                    target_profile_update
                )
            )
            lines.extend(
                self._target_profile_strategy_boundary_receipt_lines(
                    target_profile_update
                )
            )
        return lines

    def _target_profile_stage_boundary_receipt_lines(
        self,
        target_profile_update: dict[str, object] | None,
    ) -> list[str]:
        if target_profile_update is None:
            return []
        risk_summary = str(target_profile_update.get("risk_summary") or "")
        return [
            line.strip()
            for line in risk_summary.splitlines()
            if line.strip().startswith("阶段校准：")
        ]

    def _target_profile_strategy_boundary_receipt_lines(
        self,
        target_profile_update: dict[str, object] | None,
    ) -> list[str]:
        if target_profile_update is None:
            return []
        risk_summary = str(target_profile_update.get("risk_summary") or "")
        return [
            line.strip()
            for line in risk_summary.splitlines()
            if line.strip().startswith(
                (
                    "strategy calibration:",
                    "reality_calibration_note:",
                    "public profile strategy calibration:",
                    "操控边界：",
                )
            )
        ]

    def _format_feedback_response(
        self,
        feedback: FeedbackOutput,
        *,
        target_alias: str | None = None,
        latest_advice: AdviceRecord | None = None,
        feedback_evidence: EvidenceItem | None = None,
        feedback_apply_result: FeedbackApplyResult | None = None,
    ) -> str:
        lines = [
            "反馈已保存。",
        ]
        if target_alias:
            lines.append(f"对象：{target_alias}")
        lines.extend(
            [
                f"结果：{feedback.outcome_summary}",
                f"兴趣变化：{feedback.target_interest_delta}",
                self._feedback_evidence_boundary_line(),
            ]
        )
        resource_boundary = self._feedback_resource_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if resource_boundary is not None:
            lines.append(resource_boundary)
        emotional_boundary = self._feedback_emotional_support_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if emotional_boundary is not None:
            lines.append(emotional_boundary)
        reply_boundary = self._feedback_no_reply_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if reply_boundary is not None:
            lines.append(reply_boundary)
        no_alternative_boundary = self._feedback_no_alternative_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if no_alternative_boundary is not None:
            lines.append(no_alternative_boundary)
        light_social_boundary = self._feedback_light_social_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if light_social_boundary is not None:
            lines.append(light_social_boundary)
        public_profile_boundary = self._feedback_public_profile_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if public_profile_boundary is not None:
            lines.append(public_profile_boundary)
        age_power_boundary = self._feedback_age_power_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if age_power_boundary is not None:
            lines.append(age_power_boundary)
        timing_boundary = self._feedback_reply_timing_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if timing_boundary is not None:
            lines.append(timing_boundary)
        subjective_boundary = self._feedback_subjective_attribution_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if subjective_boundary is not None:
            lines.append(subjective_boundary)
        jealousy_boundary = self._feedback_jealousy_attribution_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if jealousy_boundary is not None:
            lines.append(jealousy_boundary)
        control_boundary = self._feedback_control_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if control_boundary is not None:
            lines.append(control_boundary)
        sexual_boundary = self._feedback_sexualized_hint_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if sexual_boundary is not None:
            lines.append(sexual_boundary)
        rejection_boundary = self._feedback_rejection_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if rejection_boundary is not None:
            lines.append(rejection_boundary)
        polite_boundary = self._feedback_polite_low_info_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if polite_boundary is not None:
            lines.append(polite_boundary)
        voice_complaint_boundary = self._feedback_voice_complaint_boundary_line(
            feedback=feedback,
            feedback_evidence=feedback_evidence,
        )
        if voice_complaint_boundary is not None:
            lines.append(voice_complaint_boundary)
        strength_calibration_line = self._feedback_strength_calibration_line(
            latest_advice
        )
        if strength_calibration_line is not None:
            lines.append(strength_calibration_line)
        reality_calibration_line = self._feedback_reality_calibration_line(
            latest_advice
        )
        if reality_calibration_line is not None:
            lines.append(reality_calibration_line)
        voice_style_calibration_line = self._feedback_voice_style_calibration_line(
            latest_advice
        )
        if voice_style_calibration_line is not None:
            lines.append(voice_style_calibration_line)
        if feedback.target_strategy_adjustment is not None:
            lines.append(f"策略更新：{feedback.target_strategy_adjustment}")
        lines.extend(
            self._feedback_evidence_chain_lines(
                latest_advice=latest_advice,
                feedback_evidence=feedback_evidence,
            )
        )
        if feedback.voice_notes:
            lines.append("语气学习：" + self._format_collection(feedback.voice_notes))
        feedback_self_control_action = self._feedback_self_control_action_line(
            feedback
        )
        if feedback_self_control_action is not None:
            lines.append(feedback_self_control_action)
        loop_plan_lines = self._feedback_next_loop_plan_lines(
            feedback,
            latest_advice=latest_advice,
        )
        if loop_plan_lines:
            lines.extend(["", "下一轮闭环计划"])
            lines.extend(loop_plan_lines)
        receipt_line = self._feedback_memory_receipt_line(
            target_alias=target_alias,
            feedback_apply_result=feedback_apply_result,
        )
        if receipt_line is not None:
            lines.append(receipt_line)
        lines.append("")
        lines.append(self._feedback_learning_block(feedback))
        return "\n".join(lines)

    def _feedback_evidence_boundary_line(self) -> str:
        return (
            "反馈边界：反馈先用于校准你的动作和语气；只有包含她的实际回应时，"
            "才作为当前对象的结果证据，仍不能直接升级成长期结论。"
        )

    def _feedback_strength_calibration_line(
        self,
        latest_advice: AdviceRecord | None,
    ) -> str | None:
        if latest_advice is None:
            return None
        notes = [
            str(note).removeprefix("优势校准：").strip()
            for note in latest_advice.observe_after_send
            if str(note).startswith("优势校准：")
        ]
        notes = [note for note in notes if note]
        if not notes:
            return None
        return "上一条优势校准：" + self._format_collection(notes[:2])

    def _feedback_reality_calibration_line(
        self,
        latest_advice: AdviceRecord | None,
    ) -> str | None:
        if latest_advice is None:
            return None
        notes = [
            str(note).removeprefix("现实校准：").strip()
            for note in latest_advice.observe_after_send
            if str(note).startswith("现实校准：")
        ]
        notes = [note for note in notes if note]
        if not notes:
            return None
        return "上一条现实校准：" + self._format_collection(notes[:2])

    def _feedback_voice_style_calibration_line(
        self,
        latest_advice: AdviceRecord | None,
    ) -> str | None:
        if latest_advice is None:
            return None
        notes = [
            str(note).removeprefix("语气校准：").strip()
            for note in latest_advice.observe_after_send
            if str(note).startswith("语气校准：")
        ]
        notes = [note for note in notes if note]
        if not notes:
            return None
        return "上一条语气校准：" + self._format_collection(notes[:2])

    def _feedback_resource_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_resource_request_signal("\n".join(texts).lower()):
            return None
        return (
            "资源边界：资源/帮忙请求不是兴趣升温证据；"
            "不要用钱、礼物或帮忙去换关系推进。"
        )

    def _feedback_self_control_action_line(
        self,
        feedback: FeedbackOutput,
    ) -> str | None:
        texts = [
            feedback.outcome_summary,
            *self._coerce_list(feedback.voice_notes),
        ]
        if feedback.user_voice_sample is not None:
            texts.append(feedback.user_voice_sample)
        normalized = "\n".join(str(text) for text in texts).lower()
        for risk, _note, markers in RECENT_FEEDBACK_SELF_CONTROL_RISKS:
            if any(marker in normalized for marker in markers):
                return (
                    f"下一轮自控动作：因为本次反馈暴露了{risk}风险；"
                    "下一条只做轻收或稳住，不追问、不解释、不加码。"
                )
        return None

    def _feedback_next_loop_plan_lines(
        self,
        feedback: FeedbackOutput,
        *,
        latest_advice: AdviceRecord | None,
    ) -> list[str]:
        marker_by_delta = {
            "increased": "feedback_loop_plan: continue_low_pressure",
            "decreased": "feedback_loop_plan: repair_or_deescalate",
            "unchanged": "feedback_loop_plan: hold_and_observe",
            "uncertain": "feedback_loop_plan: verify_before_escalating",
        }
        lines = [marker_by_delta[feedback.target_interest_delta]]
        if latest_advice is not None:
            lines.append("依据：上一条策略 " + self._compact_text(latest_advice.strategy))
        lines.append("结果：" + self._compact_text(feedback.outcome_summary))
        if feedback.target_strategy_adjustment is not None:
            lines.append(
                "下一轮策略："
                + self._compact_text(feedback.target_strategy_adjustment)
            )
        else:
            lines.append("下一轮策略：先沿用当前节奏，不因为一次反馈突然加码。")
        if feedback.voice_notes:
            lines.append(
                "语气校准：" + self._format_collection(feedback.voice_notes[:2])
            )
        if feedback.target_interest_delta == "increased":
            lines.append(
                "边界：一次正反馈只说明这一轮有效，不直接升级成长期匹配结论。"
            )
        elif feedback.target_interest_delta == "decreased":
            lines.append(
                "边界：一次负反馈优先用于降压和修复，不急着贴标签或追问。"
            )
        else:
            lines.append(
                "边界：结果还不够明确，先看她后续是否主动延续和尊重边界。"
            )
        return lines

    def _feedback_emotional_support_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_emotional_support_signal("\n".join(texts).lower()):
            return None
        return (
            "情绪支持边界：倾诉/吐槽/要安慰不是兴趣升温证据；"
            "不要用情绪价值换关系推进。"
        )

    def _feedback_no_reply_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_no_reply_signal("\n".join(texts).lower()):
            return None
        return (
            "回复边界：未回复不是兴趣升温证据；"
            "先降压，不要连续追加消息。"
        )

    def _feedback_no_alternative_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_no_alternative_time_boundary_signal(*texts):
            return None
        return (
            "无替代时间边界：模糊改期/下次吧不是兴趣升温证据；"
            "先降压，等她给出具体时间或主动延续。"
        )

    def _feedback_light_social_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_light_social_action_signal("\n".join(texts).lower()):
            return None
        return (
            "轻社交边界：点赞/关注/分享/转发/收藏/保存/看主页不是兴趣升温证据；"
            "先看她是否对你本人投入回应。"
        )

    def _feedback_public_profile_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_public_profile_feedback_boundary_signal(
            "\n".join(texts).lower()
        ):
            return None
        return (
            "公开资料边界：公开主页/评论区/视频线索不是兴趣升温证据；"
            "先看她是否对你本人投入回应。"
        )

    def _has_public_profile_feedback_boundary_signal(self, text: str) -> bool:
        return self._looks_like_public_profile_context_text(
            text
        ) or self._looks_like_public_comment_or_video_context(text)

    def _feedback_age_power_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback.target_strategy_adjustment is not None:
            texts.append(feedback.target_strategy_adjustment)
        texts.extend(str(note) for note in feedback.voice_notes)
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._feedback_text_has_age_power_boundary_signal(
            "\n".join(texts).lower()
        ):
            return None
        return (
            "权力/年龄边界：未成年、师生、上下级、实习或绩效关系不是兴趣升温证据；"
            "不要把课堂、辅导、绩效、私下接触或评价权用于恋爱推进。"
        )

    def _feedback_reply_timing_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_reply_timing_only_signal("\n".join(texts).lower()):
            return None
        return (
            "回复时机边界：秒回/深夜回复不是兴趣升温证据；"
            "已读、在线、正在输入也不是升温或冷淡证据；"
            "先看回复内容是否主动延续、反问或落具体安排。"
        )

    def _feedback_jealousy_attribution_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._is_jealousy_attribution_request("\n".join(texts).lower()):
            return None
        return (
            "吃醋归因边界：提到前任、其他男生或有人追她不是兴趣升温证据；"
            "不要用竞争或证明价值来回应。"
        )

    def _feedback_subjective_attribution_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_subjective_attribution_marker("\n".join(texts).lower()):
            return None
        return (
            "主观判断边界：用户猜测/焦虑归因不是兴趣升温证据；"
            "先补她的原话、是否主动延展、是否给具体安排。"
        )

    def _feedback_control_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_control_or_possessive_signal("\n".join(texts).lower()):
            return None
        return (
            "控制/占有边界：查岗、报备、限制社交或看手机不是兴趣升温证据；"
            "先看她是否尊重边界和愿意沟通不安。"
        )

    def _feedback_sexualized_hint_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_sexualized_hint_signal("\n".join(texts).lower()):
            return None
        return (
            "性/身体边界：开黄腔、身材玩笑或暧昧暗示不是兴趣升温证据；"
            "先看她是否明确舒适、主动延续和尊重边界。"
        )

    def _feedback_rejection_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_explicit_rejection_signal("\n".join(texts).lower()):
            return None
        return (
            "拒绝边界：明确拒绝不是兴趣升温证据；"
            "尊重边界，不继续推进。"
        )

    def _feedback_polite_low_info_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary]
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_feedback_polite_low_information_signal(*texts):
            return None
        return (
            "礼貌边界：礼貌/低信息回应不是兴趣升温证据；"
            "先看她后续是否主动延续或给具体安排。"
        )

    def _feedback_voice_complaint_boundary_line(
        self,
        *,
        feedback: FeedbackOutput,
        feedback_evidence: EvidenceItem | None,
    ) -> str | None:
        texts = [feedback.outcome_summary, *feedback.voice_notes]
        if feedback.user_voice_sample is not None:
            texts.append(feedback.user_voice_sample)
        if feedback_evidence is not None:
            texts.extend(
                text
                for text in (
                    feedback_evidence.raw_content,
                    feedback_evidence.caption,
                )
                if text
            )
        if not self._has_ai_or_robotic_voice_complaint("\n".join(texts).lower()):
            return None
        return "语气边界：这次反馈主要校准你的表达，不是她兴趣升温证据。"

    def _feedback_memory_receipt_line(
        self,
        *,
        target_alias: str | None,
        feedback_apply_result: FeedbackApplyResult | None,
    ) -> str | None:
        if feedback_apply_result is None:
            return None
        parts = ["反馈 1", "互动记录 1", "建议结果 1"]
        if feedback_apply_result.target_profile_updated:
            parts.append("对象档案 1")
        if feedback_apply_result.target_updated:
            parts.append("当前策略 1")
        if (
            feedback_apply_result.user_profile_created
            or feedback_apply_result.user_profile_updated
        ):
            parts.append("用户画像 1")
        if feedback_apply_result.user_profile_evidence_id is not None:
            parts.append("画像证据 1")
        target_label = target_alias or "当前对象"
        return f"记忆写入：对象 {target_label}｜{'、'.join(parts)}"

    def _feedback_evidence_chain_lines(
        self,
        *,
        latest_advice: AdviceRecord | None,
        feedback_evidence: EvidenceItem | None,
    ) -> list[str]:
        lines: list[str] = []
        if latest_advice is not None:
            trigger_evidence = self.repo.get_evidence(
                latest_advice.trigger_evidence_id
            )
            lines.append(
                "原建议依据："
                + self._compact_text(self._evidence_event_text(trigger_evidence))
            )
        if feedback_evidence is not None:
            lines.append(
                "本次反馈依据："
                + self._compact_text(self._evidence_event_text(feedback_evidence))
            )
        return lines

    def _feedback_learning_block(
        self,
        feedback: FeedbackOutput,
        *,
        title: str = "本次反馈学到的调整",
        strategy_label: str = "策略调整",
    ) -> str:
        lines = [title]
        lines.extend(
            self._feedback_learning_lines(
                feedback,
                strategy_label=strategy_label,
            )
        )
        return "\n".join(lines)

    def _feedback_learning_lines(
        self,
        feedback: FeedbackOutput,
        *,
        strategy_label: str,
    ) -> list[str]:
        lines = [
            f"- 结果：{feedback.outcome_summary}",
            f"- 兴趣变化：{feedback.target_interest_delta}",
        ]
        if feedback.target_strategy_adjustment is not None:
            lines.append(f"- {strategy_label}：{feedback.target_strategy_adjustment}")
        if feedback.voice_notes:
            lines.append("- 语气学习：" + self._format_collection(feedback.voice_notes))
        if feedback.user_voice_sample is not None:
            lines.append(f"- 用户真实语气样本：{feedback.user_voice_sample}")
        return lines

    def _feedback_event_summary(self, feedback: FeedbackOutput) -> str:
        parts = [
            feedback.outcome_summary,
            f"interest_delta={feedback.target_interest_delta}",
        ]
        if feedback.user_selected_variant is not None:
            parts.append(f"variant={feedback.user_selected_variant}")
        if feedback.target_strategy_adjustment is not None:
            parts.append(f"strategy={feedback.target_strategy_adjustment}")
        return "; ".join(parts)

    def _append_list(self, lines: list[str], items: list[str]) -> None:
        if not items:
            lines.append("- 暂无")
            return
        lines.extend(f"- {item}" for item in items)


def _looks_like_initial_user_self_intro(text: str) -> bool:
    compact = text.strip()
    if len(compact) < 18:
        return False

    target_context_markers = ["她", "这个女生", "这个对象"]
    if any(marker in compact for marker in target_context_markers):
        return False

    lower = compact.lower()
    english_self_markers = [
        "i am",
        "i'm",
        "i live",
        "i work",
        "my ",
    ]
    english_profile_cues = [
        "age",
        "years old",
        "city",
        "live",
        "work",
        "job",
        "engineer",
        "income",
        "dating",
        "relationship",
        "introvert",
        "anxious",
        "direct",
        "boundary",
        "strength",
        "weakness",
    ]
    if any(marker in lower for marker in english_self_markers):
        cue_count = sum(1 for cue in english_profile_cues if cue in lower)
        if cue_count >= 2:
            return True

    chinese_self_markers = [
        "我是",
        "我今年",
        "我在",
        "我住",
        "我目前",
        "我做",
        "我的",
        "我平时",
        "我想找",
        "我希望",
    ]
    chinese_profile_cues = [
        "岁",
        "年龄",
        "地区",
        "城市",
        "学历",
        "本科",
        "硕士",
        "工作",
        "职业",
        "工程师",
        "收入",
        "上班",
        "生活",
        "性格",
        "说话",
        "聊天",
        "约会",
        "恋爱",
        "关系",
        "内向",
        "外向",
        "慢热",
        "社恐",
        "优势",
        "缺点",
        "弱点",
        "不安全感",
        "边界",
        "提醒我",
    ]
    if not any(marker in compact for marker in chinese_self_markers):
        return False
    cue_count = sum(1 for cue in chinese_profile_cues if cue in compact)
    return cue_count >= 2


def _looks_like_unscoped_user_strength_discovery(text: str) -> bool:
    compact = text.strip()
    if len(compact) < 12:
        return False

    target_context_markers = [
        "她",
        "这个女生",
        "这个女孩",
        "这个对象",
        "对方",
        "girl",
        "her ",
        "she ",
    ]
    lowered = compact.lower()
    if any(marker in compact for marker in target_context_markers) or any(
        marker in lowered for marker in target_context_markers
    ):
        return False

    self_markers = [
        "我",
        "自己",
        "my ",
        "myself",
        "i ",
        "i'",
    ]
    if not any(marker in compact for marker in self_markers) and not any(
        marker in lowered for marker in self_markers
    ):
        return False

    return any(marker in lowered for marker in STRENGTH_DISCOVERY_MARKERS)


def _looks_like_unscoped_target_background(text: str) -> bool:
    compact = text.strip()
    if len(compact) < 16:
        return False
    target_markers = [
        "她",
        "这个女生",
        "这个女孩",
        "女生",
        "女孩",
        "对象",
    ]
    if not any(marker in compact for marker in target_markers):
        return False
    background_cues = [
        "同事",
        "同学",
        "相亲",
        "朋友介绍",
        "线下",
        "现实",
        "抖音",
        "小红书",
        "朋友圈",
        "主页",
        "简介",
        "评论区",
        "刷到",
        "看到",
        "认识",
        "见过",
        "聊过",
        "吃饭",
        "午饭",
        "晚饭",
        "喝咖啡",
        "咖啡",
        "约会",
    ]
    return any(cue in compact for cue in background_cues)


def _looks_like_self_pressure_check_status_question(
    text: str | None,
) -> bool:
    if not text:
        return False
    normalized = text.lower()
    pressure_markers = (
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
    )
    question_markers = (
        "是不是",
        "会不会",
        "有没有",
        "算不算",
        "吗",
        "?",
        "did i",
        "am i",
        "was i",
    )
    return any(
        marker in text or marker in normalized
        for marker in pressure_markers
    ) and any(
        marker in text or marker in normalized
        for marker in question_markers
    )


def _looks_like_workplace_or_shared_circle_context(text: str) -> bool:
    compact = text.strip().lower()
    markers = (
        "同事",
        "同学",
        "同公司",
        "一个公司",
        "工作",
        "办公室",
        "共同圈子",
        "朋友介绍",
        "coworker",
        "coworkers",
        "colleague",
        "classmate",
        "workplace",
        "office",
        "shared circle",
        "mutual friend",
    )
    return any(marker in compact for marker in markers)
