from date_agent.agent.attachment_vision_output import (
    AttachmentVisionOutput,
    validate_attachment_vision_output,
)
from date_agent.agent.feedback_output import (
    FeedbackOutput,
    validate_feedback_output,
)
from date_agent.agent.output import AgentOutput
from date_agent.agent.target_profile_output import TargetProfileOutput
from date_agent.agent.user_profile_output import UserProfileOutput


class FakeLlmClient:
    def __init__(
        self,
        output: AgentOutput,
        *,
        user_profile_output: UserProfileOutput | None = None,
        target_profile_output: TargetProfileOutput | None = None,
        feedback_output: FeedbackOutput | None = None,
        attachment_vision_output: AttachmentVisionOutput | None = None,
    ):
        self.output = output
        self.user_profile_output = user_profile_output
        self.target_profile_output = target_profile_output
        self.feedback_output = feedback_output
        self.attachment_vision_output = attachment_vision_output
        self.prompts: list[str] = []
        self.user_profile_prompts: list[str] = []
        self.target_profile_prompts: list[str] = []
        self.feedback_prompts: list[str] = []
        self.attachment_vision_prompts: list[str] = []
        self.attachment_vision_image_paths: list[str] = []

    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        return self.output

    def complete_user_profile(self, prompt: str) -> UserProfileOutput:
        self.user_profile_prompts.append(prompt)
        if self.user_profile_output is None:
            raise RuntimeError("No fake user profile output configured")
        return self.user_profile_output

    def complete_target_profile(
        self,
        prompt: str,
        *,
        allowed_evidence_refs: set[str],
    ) -> TargetProfileOutput:
        self.target_profile_prompts.append(prompt)
        if self.target_profile_output is None:
            raise RuntimeError("No fake target profile output configured")
        return self.target_profile_output

    def complete_feedback(
        self,
        prompt: str,
        *,
        allowed_evidence_refs: set[str],
    ) -> FeedbackOutput:
        self.feedback_prompts.append(prompt)
        if self.feedback_output is None:
            raise RuntimeError("No fake feedback output configured")
        validate_feedback_output(
            self.feedback_output,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        return self.feedback_output

    def complete_attachment_vision(
        self,
        prompt: str,
        *,
        image_path: str,
        allowed_evidence_refs: set[str],
    ) -> AttachmentVisionOutput:
        self.attachment_vision_prompts.append(prompt)
        self.attachment_vision_image_paths.append(image_path)
        if self.attachment_vision_output is None:
            raise RuntimeError("No fake attachment vision output configured")
        validate_attachment_vision_output(
            self.attachment_vision_output,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        return self.attachment_vision_output
