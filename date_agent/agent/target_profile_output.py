from date_agent.agent.output import NonEmptyStr, StrictOutputModel
from date_agent.domain.stages import RelationshipStage


class TargetProfileOutput(StrictOutputModel):
    summary: NonEmptyStr
    identity: dict[str, object]
    relationship_context: dict[str, object]
    communication_style: list[NonEmptyStr]
    interest_signals: list[NonEmptyStr]
    hesitation_signals: list[NonEmptyStr]
    preferences: dict[str, object]
    boundaries_and_taboo: list[NonEmptyStr]
    match_assessment: dict[str, object]
    risk_summary: str
    open_questions: list[NonEmptyStr]
    relationship_stage: RelationshipStage | None = None
    current_strategy: str | None
    evidence_refs: list[NonEmptyStr]


def validate_target_profile_output(
    output: TargetProfileOutput,
    *,
    allowed_evidence_refs: set[str],
) -> None:
    if not output.evidence_refs:
        raise ValueError("Target profile extraction requires evidence refs")
    unsupported_refs = sorted(set(output.evidence_refs) - allowed_evidence_refs)
    if unsupported_refs:
        raise ValueError(
            "Target profile extraction used unsupported evidence refs: "
            + ", ".join(unsupported_refs)
        )
