from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from date_agent.domain.draft_style import validate_draft_style
from date_agent.domain.safety import validate_dating_safety
from date_agent.domain.stages import RelationshipStage


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


DERIVED_CONTEXT_REFS = frozenset(
    {
        "user_profile",
        "memory_summary",
        "user_advantage_profile",
        "latest_advice_outcome",
        "judgment_confidence",
        "investment_signal_summary",
        "relationship_boundary_timeline",
        "calibration_memory",
        "current_action",
        "next_action",
        "target_question_queue: direct_interaction",
        "target_question_queue: source_boundary",
        "target_question_queue: desired_next_step",
        "target_question_queue: offline_seen_count",
        "target_question_queue: private_contact",
        "target_question_queue: shared_circle_boundary",
        "target_question_queue: interaction_status",
        "target_question_queue: relationship_context",
    }
)


class StrictOutputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fact(StrictOutputModel):
    text: NonEmptyStr
    evidence_ref: NonEmptyStr


class Inference(StrictOutputModel):
    claim: NonEmptyStr
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[NonEmptyStr]


class Drafts(StrictOutputModel):
    safe: NonEmptyStr
    natural: NonEmptyStr
    progressive: NonEmptyStr


class MemoryPatchEvent(StrictOutputModel):
    event_type: NonEmptyStr
    summary: NonEmptyStr
    evidence_refs: list[NonEmptyStr]


class MemoryPatchInsight(StrictOutputModel):
    claim: NonEmptyStr
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[NonEmptyStr]


class MemoryPatch(StrictOutputModel):
    new_events: list[MemoryPatchEvent]
    new_insights: list[MemoryPatchInsight]
    updated_stage: RelationshipStage | None
    pending_feedback: StrictBool


class AgentOutput(StrictOutputModel):
    facts: list[Fact]
    inferences: list[Inference]
    risk_for_user: list[NonEmptyStr]
    current_goal: NonEmptyStr
    strategy: NonEmptyStr
    drafts: Drafts
    observe_after_send: list[NonEmptyStr]
    memory_patch: MemoryPatch


def validate_agent_output(
    output: AgentOutput,
    *,
    target_resolved: bool,
    allowed_evidence_refs: set[str] | None = None,
) -> None:
    validate_dating_safety(_agent_output_safety_texts(output))
    validate_draft_style(_agent_output_safety_texts(output))
    if allowed_evidence_refs is not None:
        validate_allowed_evidence_refs(
            [
                *(fact.evidence_ref for fact in output.facts),
                *(
                    ref
                    for inference in output.inferences
                    for ref in inference.evidence_refs
                ),
                *(
                    ref
                    for event in output.memory_patch.new_events
                    for ref in event.evidence_refs
                ),
                *(
                    ref
                    for insight in output.memory_patch.new_insights
                    for ref in insight.evidence_refs
                ),
            ],
            allowed_evidence_refs=allowed_evidence_refs,
            label="Agent output",
        )
    for inference in output.inferences:
        if not inference.evidence_refs:
            raise ValueError("Inference requires at least one evidence reference")
    for event in output.memory_patch.new_events:
        if not event.evidence_refs:
            raise ValueError("Structured target event requires evidence refs")
    for insight in output.memory_patch.new_insights:
        if not insight.evidence_refs:
            raise ValueError("Structured target insight requires evidence refs")
    if output.memory_patch.updated_stage is not None:
        if not target_resolved:
            raise ValueError("Cannot write target stage without resolved target")


def validate_allowed_evidence_refs(
    evidence_refs: list[str],
    *,
    allowed_evidence_refs: set[str],
    label: str,
) -> None:
    derived_refs = sorted(set(evidence_refs) & DERIVED_CONTEXT_REFS)
    if derived_refs:
        raise ValueError(
            f"{label} used derived context refs as evidence refs: "
            + ", ".join(derived_refs)
        )
    unsupported_refs = sorted(set(evidence_refs) - allowed_evidence_refs)
    if unsupported_refs:
        raise ValueError(
            f"{label} used unsupported evidence refs: "
            + ", ".join(unsupported_refs)
        )


def _agent_output_safety_texts(output: AgentOutput) -> list[tuple[str, str]]:
    texts = [
        ("current_goal", output.current_goal),
        ("strategy", output.strategy),
        ("drafts.safe", output.drafts.safe),
        ("drafts.natural", output.drafts.natural),
        ("drafts.progressive", output.drafts.progressive),
    ]
    texts.extend(
        (f"inferences.{index}", inference.claim)
        for index, inference in enumerate(output.inferences)
    )
    texts.extend(
        (f"memory_patch.new_events.{index}", event.summary)
        for index, event in enumerate(output.memory_patch.new_events)
    )
    texts.extend(
        (f"memory_patch.new_insights.{index}", insight.claim)
        for index, insight in enumerate(output.memory_patch.new_insights)
    )
    texts.extend(
        (f"observe_after_send.{index}", item)
        for index, item in enumerate(output.observe_after_send)
    )
    return texts
