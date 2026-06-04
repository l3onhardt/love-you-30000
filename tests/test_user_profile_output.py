import pytest
from pydantic import ValidationError

from date_agent.agent.user_profile_output import (
    UserProfileOutput,
    validate_user_profile_output,
)


def valid_user_profile_payload(**overrides):
    payload = {
        "summary": "A 29-year-old Shenzhen engineer who communicates cautiously.",
        "basic_facts": {"age": "29", "city": "Shenzhen", "work": "engineer"},
        "dating_goals": ["serious relationship"],
        "communication_style": ["cautious", "warm when comfortable"],
        "personality_patterns": ["tends to over-explain when anxious"],
        "strengths": ["steady", "observant"],
        "weaknesses": ["hesitates before showing interest"],
        "constraints": ["busy weekdays"],
        "boundaries": ["does not want to fake wealth or status"],
        "coaching_preference": "direct but warm",
        "missing_fields": ["income range"],
        "evidence_refs": ["self_intro"],
    }
    payload.update(overrides)
    return payload


def test_user_profile_output_accepts_grounded_profile():
    output = UserProfileOutput.model_validate(valid_user_profile_payload())

    validate_user_profile_output(output)

    assert output.basic_facts["city"] == "Shenzhen"
    assert output.evidence_refs == ["self_intro"]


def test_user_profile_output_rejects_extra_fields():
    payload = valid_user_profile_payload(unexpected="nope")

    with pytest.raises(ValidationError):
        UserProfileOutput.model_validate(payload)


def test_user_profile_output_requires_self_intro_evidence():
    output = UserProfileOutput.model_validate(
        valid_user_profile_payload(evidence_refs=["memory"])
    )

    with pytest.raises(ValueError, match="self_intro|evidence"):
        validate_user_profile_output(output)


def test_user_profile_output_rejects_empty_summary():
    with pytest.raises(ValidationError):
        UserProfileOutput.model_validate(valid_user_profile_payload(summary="   "))
