import pytest
from pydantic import ValidationError

from date_agent.agent.output import AgentOutput, validate_agent_output
from date_agent.llm.fake import FakeLlmClient


def valid_output_payload(**overrides):
    payload = {
        "facts": [{"text": "She said next week is easier.", "evidence_ref": "current_input"}],
        "inferences": [
            {
                "claim": "She left the scheduling window open.",
                "confidence": 0.66,
                "evidence_refs": ["current_input"],
            }
        ],
        "risk_for_user": ["Do not over-push for a specific day."],
        "current_goal": "Keep the conversation light.",
        "strategy": "Low-pressure reply.",
        "drafts": {
            "safe": "No rush, handle your week first.",
            "natural": "All good, get through this week first.",
            "progressive": "Then I will ask again when next week feels lighter.",
        },
        "observe_after_send": ["Watch whether she keeps next week open."],
        "memory_patch": {
            "new_events": [],
            "new_insights": [],
            "updated_stage": None,
            "pending_feedback": True,
        },
    }
    payload.update(overrides)
    return payload


def test_valid_output_passes():
    output = AgentOutput.model_validate(valid_output_payload())

    validate_agent_output(output, target_resolved=True)


def test_inference_requires_evidence():
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[{"claim": "She likes you.", "confidence": 0.9, "evidence_refs": []}]
        )
    )

    with pytest.raises(ValueError, match="evidence"):
        validate_agent_output(output, target_resolved=True)


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_must_be_between_zero_and_one(confidence):
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(
                inferences=[
                    {
                        "claim": "She left the scheduling window open.",
                        "confidence": confidence,
                        "evidence_refs": ["current_input"],
                    }
                ]
            )
        )


def test_unresolved_target_rejects_new_events():
    output = AgentOutput.model_validate(
        valid_output_payload(memory_patch={"new_events": [{"kind": "reply"}]})
    )

    with pytest.raises(ValueError, match="target events"):
        validate_agent_output(output, target_resolved=False)


def test_unresolved_target_rejects_new_insights():
    output = AgentOutput.model_validate(
        valid_output_payload(memory_patch={"new_insights": [{"text": "She prefers weekdays."}]})
    )

    with pytest.raises(ValueError, match="target insights"):
        validate_agent_output(output, target_resolved=False)


def test_fake_llm_client_records_prompts_and_returns_configured_output():
    output = AgentOutput.model_validate(valid_output_payload())
    client = FakeLlmClient(output)

    first = client.complete("first prompt")
    second = client.complete("second prompt")

    assert first is output
    assert second is output
    assert client.prompts == ["first prompt", "second prompt"]
