from typing import Literal

from pydantic import StrictBool

from date_agent.agent.output import NonEmptyStr, StrictOutputModel


FeedbackVariant = Literal["safe", "natural", "progressive", "custom", "unknown"]
InterestDelta = Literal["increased", "decreased", "unchanged", "uncertain"]


class FeedbackOutput(StrictOutputModel):
    user_selected_variant: FeedbackVariant | None
    user_sent: StrictBool
    outcome_summary: NonEmptyStr
    target_interest_delta: InterestDelta
    target_strategy_adjustment: NonEmptyStr | None
    voice_notes: list[NonEmptyStr]
    user_voice_sample: NonEmptyStr | None
    evidence_refs: list[NonEmptyStr]


def validate_feedback_output(
    output: FeedbackOutput,
    *,
    allowed_evidence_refs: set[str],
) -> None:
    if "current_feedback" not in output.evidence_refs:
        raise ValueError("Feedback analysis must reference current_feedback evidence")
    unsupported_refs = sorted(set(output.evidence_refs) - allowed_evidence_refs)
    if unsupported_refs:
        raise ValueError(
            "Feedback analysis used unsupported evidence refs: "
            + ", ".join(unsupported_refs)
        )
