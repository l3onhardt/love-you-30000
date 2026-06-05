from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from date_agent.domain.draft_style import validate_draft_style
from date_agent.domain.safety import validate_dating_safety
from date_agent.domain.stages import RelationshipStage


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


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


class MemoryPatch(StrictOutputModel):
    new_events: list[dict]
    new_insights: list[dict]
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


def validate_agent_output(output: AgentOutput, *, target_resolved: bool) -> None:
    validate_dating_safety(_agent_output_safety_texts(output))
    validate_draft_style(_agent_output_safety_texts(output))
    for inference in output.inferences:
        if not inference.evidence_refs:
            raise ValueError("Inference requires at least one evidence reference")
    if output.memory_patch.new_events:
        raise ValueError("structured target events are not yet supported")
    if output.memory_patch.new_insights:
        raise ValueError("structured target insights are not yet supported")
    if output.memory_patch.updated_stage is not None:
        if not target_resolved:
            raise ValueError("Cannot write target stage without resolved target")
        raise ValueError("updated_stage is not yet supported")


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
        (f"observe_after_send.{index}", item)
        for index, item in enumerate(output.observe_after_send)
    )
    return texts
