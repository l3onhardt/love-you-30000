import pytest
from pydantic import ValidationError

from date_agent.agent.feedback_output import FeedbackOutput, validate_feedback_output


def valid_feedback_payload(**overrides):
    payload = {
        "user_selected_variant": "natural",
        "user_sent": True,
        "outcome_summary": "She replied with a laugh and kept the thread open.",
        "target_interest_delta": "increased",
        "target_strategy_adjustment": "Keep the next reply light and do not rush.",
        "voice_notes": ["The natural draft felt close to the user's voice."],
        "user_voice_sample": "That line felt like me.",
        "evidence_refs": ["current_feedback", "last_advice"],
    }
    payload.update(overrides)
    return payload


def test_feedback_output_accepts_grounded_feedback():
    output = FeedbackOutput.model_validate(valid_feedback_payload())

    validate_feedback_output(
        output,
        allowed_evidence_refs={"current_feedback", "last_advice"},
    )

    assert output.user_selected_variant == "natural"
    assert output.user_sent is True


def test_feedback_output_rejects_extra_fields():
    payload = valid_feedback_payload(unexpected="nope")

    with pytest.raises(ValidationError):
        FeedbackOutput.model_validate(payload)


def test_feedback_output_requires_current_feedback_ref():
    output = FeedbackOutput.model_validate(
        valid_feedback_payload(evidence_refs=["last_advice"])
    )

    with pytest.raises(ValueError, match="current_feedback"):
        validate_feedback_output(
            output,
            allowed_evidence_refs={"current_feedback", "last_advice"},
        )


def test_feedback_output_rejects_unknown_evidence_refs():
    output = FeedbackOutput.model_validate(
        valid_feedback_payload(evidence_refs=["current_feedback", "other_target"])
    )

    with pytest.raises(ValueError, match="other_target"):
        validate_feedback_output(
            output,
            allowed_evidence_refs={"current_feedback", "last_advice"},
        )


def test_feedback_output_rejects_derived_context_ref_even_if_allowed():
    output = FeedbackOutput.model_validate(
        valid_feedback_payload(
            evidence_refs=["current_feedback", "latest_advice_outcome"]
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_feedback_output(
            output,
            allowed_evidence_refs={
                "current_feedback",
                "last_advice",
                "latest_advice_outcome",
            },
        )


@pytest.mark.parametrize("derived_ref", ["user_profile", "user_advantage_profile"])
def test_feedback_output_rejects_user_context_refs_even_if_allowed(derived_ref):
    output = FeedbackOutput.model_validate(
        valid_feedback_payload(evidence_refs=["current_feedback", derived_ref])
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_feedback_output(
            output,
            allowed_evidence_refs={"current_feedback", "last_advice", derived_ref},
        )


@pytest.mark.parametrize("derived_ref", ["current_action", "next_action"])
def test_feedback_output_rejects_action_marker_refs_even_if_allowed(derived_ref):
    output = FeedbackOutput.model_validate(
        valid_feedback_payload(evidence_refs=["current_feedback", derived_ref])
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_feedback_output(
            output,
            allowed_evidence_refs={"current_feedback", "last_advice", derived_ref},
        )


def test_feedback_output_rejects_unknown_variant():
    with pytest.raises(ValidationError):
        FeedbackOutput.model_validate(
            valid_feedback_payload(user_selected_variant="aggressive")
        )
