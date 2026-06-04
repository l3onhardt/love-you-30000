from pydantic import BaseModel, Field


class Fact(BaseModel):
    text: str
    evidence_ref: str


class Inference(BaseModel):
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[str]


class Drafts(BaseModel):
    safe: str
    natural: str
    progressive: str


class MemoryPatch(BaseModel):
    new_events: list[dict] = Field(default_factory=list)
    new_insights: list[dict] = Field(default_factory=list)
    updated_stage: str | None = None
    pending_feedback: bool = False


class AgentOutput(BaseModel):
    facts: list[Fact]
    inferences: list[Inference]
    risk_for_user: list[str]
    current_goal: str
    strategy: str
    drafts: Drafts
    observe_after_send: list[str]
    memory_patch: MemoryPatch


def validate_agent_output(output: AgentOutput, *, target_resolved: bool) -> None:
    for inference in output.inferences:
        if not inference.evidence_refs:
            raise ValueError("Inference requires at least one evidence reference")
    if output.memory_patch.new_events and not target_resolved:
        raise ValueError("Cannot write target events without resolved target")
    if output.memory_patch.new_insights and not target_resolved:
        raise ValueError("Cannot write target insights without resolved target")
