from dataclasses import dataclass
from typing import Any

from date_agent.domain.stages import RelationshipStage


@dataclass(frozen=True)
class Target:
    id: str
    alias: str
    source: str | None
    relationship_stage: RelationshipStage
    current_strategy: str | None
    status: str


@dataclass(frozen=True)
class TargetProfile:
    target_id: str
    identity: dict[str, Any]
    relationship_context: dict[str, Any]
    communication_style: Any
    interest_signals: Any
    hesitation_signals: Any
    preferences: dict[str, Any]
    boundaries_and_taboo: Any
    match_assessment: dict[str, Any]
    risk_summary: str
    open_questions: Any
    summary: str


@dataclass(frozen=True)
class TargetProfileUpdate:
    id: int
    target_id: str
    task: str
    evidence_refs: list[str]
    evidence_ids: list[int]


@dataclass(frozen=True)
class EvidenceItem:
    id: int
    target_id: str | None
    source_type: str
    raw_content: str | None
    attachment_path: str | None
    caption: str | None
    extracted_facts: Any


@dataclass(frozen=True)
class InteractionEvent:
    id: int
    target_id: str
    event_type: str
    summary: str
    evidence_ids: list[int]


@dataclass(frozen=True)
class PendingAction:
    id: int
    action_type: str
    payload: dict[str, Any]
    status: str


@dataclass(frozen=True)
class MemorySummary:
    id: int
    summary_type: str
    subject_type: str
    subject_id: str
    content: str
    covered_event_ids: list[int]


@dataclass(frozen=True)
class MemorySummaryRefreshSource:
    transaction_id: int
    transaction_type: str
    operation: str
    created_at: float


@dataclass(frozen=True)
class Insight:
    id: int
    claim: str
    confidence: float


@dataclass(frozen=True)
class AdviceRecord:
    id: int
    trigger_evidence_id: int
    strategy: str
    draft_natural: str | None
    observe_after_send: list[str]
    outcome_evidence_id: int | None = None
    user_selected_variant: str | None = None
    user_sent: bool | None = None
    outcome_summary: str | None = None


@dataclass(frozen=True)
class UserProfile:
    id: str
    summary: str
    voice_samples: list[str]
    coaching_preference: str | None
    basic_facts: dict[str, Any]
    dating_goals: Any
    communication_style: Any
    personality_patterns: Any
    strengths: Any
    weaknesses: Any
    constraints: Any
    boundaries: Any


@dataclass(frozen=True)
class UserProfileSaveResult:
    profile: UserProfile
    evidence_id: int
    profile_created: bool
    previous_profile_snapshot: dict[str, object] | None


@dataclass(frozen=True)
class FeedbackApplyResult:
    advice_record_id: int
    user_profile_created: bool
    user_profile_updated: bool
    user_profile_evidence_id: int | None
    target_profile_updated: bool
    target_updated: bool


@dataclass(frozen=True)
class MemorySummarySaveResult:
    summary: MemorySummary
    created: bool
    previous_snapshot: dict[str, object] | None
