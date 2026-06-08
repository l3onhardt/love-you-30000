import pytest
from pydantic import ValidationError

from date_agent.agent.attachment_vision_output import (
    AttachmentVisionOutput,
    validate_attachment_vision_output,
)


def valid_attachment_vision_payload(**overrides):
    payload = {
        "source_kind": "chat_screenshot",
        "summary": "A chat screenshot where she replies warmly with humor.",
        "visible_text": ["She: haha, you are kind of funny."],
        "extracted_facts": ["She replied with humor."],
        "observations": ["The visible tone is light and playful."],
        "uncertainties": ["The screenshot does not show full context."],
        "evidence_refs": ["attachment_image"],
    }
    payload.update(overrides)
    return payload


def test_attachment_vision_output_accepts_grounded_image_extraction():
    output = AttachmentVisionOutput.model_validate(valid_attachment_vision_payload())

    validate_attachment_vision_output(
        output,
        allowed_evidence_refs={"attachment_image"},
    )

    assert output.source_kind == "chat_screenshot"
    assert output.visible_text == ["She: haha, you are kind of funny."]


def test_attachment_vision_output_rejects_extra_fields():
    payload = valid_attachment_vision_payload(unexpected="nope")

    with pytest.raises(ValidationError):
        AttachmentVisionOutput.model_validate(payload)


def test_attachment_vision_output_requires_attachment_image_ref():
    output = AttachmentVisionOutput.model_validate(
        valid_attachment_vision_payload(evidence_refs=[])
    )

    with pytest.raises(ValueError, match="attachment_image"):
        validate_attachment_vision_output(
            output,
            allowed_evidence_refs={"attachment_image"},
        )


def test_attachment_vision_output_rejects_unknown_evidence_refs():
    output = AttachmentVisionOutput.model_validate(
        valid_attachment_vision_payload(
            evidence_refs=["attachment_image", "other_target"]
        )
    )

    with pytest.raises(ValueError, match="other_target"):
        validate_attachment_vision_output(
            output,
            allowed_evidence_refs={"attachment_image"},
        )


def test_attachment_vision_output_rejects_derived_context_ref_even_if_allowed():
    output = AttachmentVisionOutput.model_validate(
        valid_attachment_vision_payload(
            evidence_refs=["attachment_image", "investment_signal_summary"]
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_attachment_vision_output(
            output,
            allowed_evidence_refs={
                "attachment_image",
                "investment_signal_summary",
            },
        )


@pytest.mark.parametrize("derived_ref", ["user_profile", "user_advantage_profile"])
def test_attachment_vision_output_rejects_user_context_refs_even_if_allowed(
    derived_ref,
):
    output = AttachmentVisionOutput.model_validate(
        valid_attachment_vision_payload(evidence_refs=["attachment_image", derived_ref])
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_attachment_vision_output(
            output,
            allowed_evidence_refs={"attachment_image", derived_ref},
        )


def test_attachment_vision_output_rejects_unknown_source_kind():
    with pytest.raises(ValidationError):
        AttachmentVisionOutput.model_validate(
            valid_attachment_vision_payload(source_kind="dating_verdict")
        )
