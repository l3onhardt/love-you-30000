from typing import Literal

from date_agent.agent.output import NonEmptyStr, StrictOutputModel


AttachmentSourceKind = Literal[
    "chat_screenshot",
    "social_profile",
    "comment_thread",
    "document",
    "unknown",
]


class AttachmentVisionOutput(StrictOutputModel):
    source_kind: AttachmentSourceKind
    summary: NonEmptyStr
    visible_text: list[NonEmptyStr]
    extracted_facts: list[NonEmptyStr]
    observations: list[NonEmptyStr]
    uncertainties: list[NonEmptyStr]
    evidence_refs: list[NonEmptyStr]


def validate_attachment_vision_output(
    output: AttachmentVisionOutput,
    *,
    allowed_evidence_refs: set[str],
) -> None:
    if "attachment_image" not in output.evidence_refs:
        raise ValueError(
            "Attachment vision extraction must reference attachment_image evidence"
        )
    unsupported_refs = sorted(set(output.evidence_refs) - allowed_evidence_refs)
    if unsupported_refs:
        raise ValueError(
            "Attachment vision extraction used unsupported evidence refs: "
            + ", ".join(unsupported_refs)
        )
