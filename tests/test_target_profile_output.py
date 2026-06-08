import pytest
from pydantic import ValidationError

from date_agent.agent.target_profile_output import (
    TargetProfileOutput,
    validate_target_profile_output,
)


def valid_target_profile_payload(**overrides):
    payload = {
        "summary": "She is a social-media contact who replies warmly but slowly.",
        "identity": {"source": "Douyin", "known_name": "target-a"},
        "relationship_context": {"how_met": "social media"},
        "communication_style": ["warm", "short replies"],
        "interest_signals": ["replied with humor"],
        "hesitation_signals": ["slow response"],
        "preferences": {"topics": ["travel", "food"]},
        "boundaries_and_taboo": ["avoid pressure"],
        "match_assessment": {
            "fit": "uncertain",
            "reason": "too little evidence",
        },
        "risk_summary": "Evidence is thin; keep the next step low pressure.",
        "open_questions": ["What kind of offline pace is comfortable for her?"],
        "relationship_stage": "warming",
        "current_strategy": "Keep rapport light and do not over-invest yet.",
        "evidence_refs": ["current_input", "timeline_event_1"],
    }
    payload.update(overrides)
    return payload


def test_target_profile_output_accepts_grounded_profile():
    output = TargetProfileOutput.model_validate(valid_target_profile_payload())

    validate_target_profile_output(
        output,
        allowed_evidence_refs={"current_input", "timeline_event_1"},
    )

    assert output.identity["source"] == "Douyin"
    assert output.relationship_stage == "warming"
    assert output.current_strategy.startswith("Keep rapport")


def test_target_profile_output_rejects_extra_fields():
    payload = valid_target_profile_payload(unexpected="nope")

    with pytest.raises(ValidationError):
        TargetProfileOutput.model_validate(payload)


def test_target_profile_output_rejects_unknown_evidence_refs():
    output = TargetProfileOutput.model_validate(
        valid_target_profile_payload(evidence_refs=["other_target_event"])
    )

    with pytest.raises(ValueError, match="evidence|other_target_event"):
        validate_target_profile_output(
            output,
            allowed_evidence_refs={"current_input", "timeline_event_1"},
        )


def test_target_profile_output_rejects_derived_context_ref_even_if_allowed():
    output = TargetProfileOutput.model_validate(
        valid_target_profile_payload(evidence_refs=["relationship_boundary_timeline"])
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_target_profile_output(
            output,
            allowed_evidence_refs={
                "current_input",
                "relationship_boundary_timeline",
            },
        )


@pytest.mark.parametrize("derived_ref", ["user_profile", "user_advantage_profile"])
def test_target_profile_output_rejects_user_context_refs_even_if_allowed(
    derived_ref,
):
    output = TargetProfileOutput.model_validate(
        valid_target_profile_payload(evidence_refs=[derived_ref])
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_target_profile_output(
            output,
            allowed_evidence_refs={"current_input", derived_ref},
        )


@pytest.mark.parametrize("derived_ref", ["current_action", "next_action"])
def test_target_profile_output_rejects_action_marker_refs_even_if_allowed(
    derived_ref,
):
    output = TargetProfileOutput.model_validate(
        valid_target_profile_payload(evidence_refs=[derived_ref])
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_target_profile_output(
            output,
            allowed_evidence_refs={"current_input", derived_ref},
        )


def test_target_profile_output_requires_non_empty_summary():
    with pytest.raises(ValidationError):
        TargetProfileOutput.model_validate(valid_target_profile_payload(summary=" "))


def test_target_profile_output_rejects_unknown_relationship_stage():
    with pytest.raises(ValidationError):
        TargetProfileOutput.model_validate(
            valid_target_profile_payload(relationship_stage="almost_dating")
        )
