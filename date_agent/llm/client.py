import json
from typing import Protocol

from openai import OpenAI

from date_agent.agent.feedback_output import (
    FeedbackOutput,
    validate_feedback_output,
)
from date_agent.agent.output import AgentOutput
from date_agent.agent.target_profile_output import (
    TargetProfileOutput,
    validate_target_profile_output,
)
from date_agent.agent.user_profile_output import (
    UserProfileOutput,
    validate_user_profile_output,
)
from date_agent.config import LlmConfig


class LlmClient(Protocol):
    def complete(self, prompt: str) -> AgentOutput:
        ...

    def complete_user_profile(self, prompt: str) -> UserProfileOutput:
        ...

    def complete_target_profile(
        self,
        prompt: str,
        *,
        allowed_evidence_refs: set[str],
    ) -> TargetProfileOutput:
        ...

    def complete_feedback(
        self,
        prompt: str,
        *,
        allowed_evidence_refs: set[str],
    ) -> FeedbackOutput:
        ...


def parse_agent_output_json(content: str) -> AgentOutput:
    return AgentOutput.model_validate(json.loads(content))


def parse_user_profile_output_json(content: str) -> UserProfileOutput:
    output = UserProfileOutput.model_validate(json.loads(content))
    validate_user_profile_output(output)
    return output


def parse_target_profile_output_json(
    content: str,
    *,
    allowed_evidence_refs: set[str],
) -> TargetProfileOutput:
    output = TargetProfileOutput.model_validate(json.loads(content))
    validate_target_profile_output(
        output,
        allowed_evidence_refs=allowed_evidence_refs,
    )
    return output


def parse_feedback_output_json(
    content: str,
    *,
    allowed_evidence_refs: set[str],
) -> FeedbackOutput:
    output = FeedbackOutput.model_validate(json.loads(content))
    validate_feedback_output(
        output,
        allowed_evidence_refs=allowed_evidence_refs,
    )
    return output


class OpenAiCompatibleClient:
    def __init__(self, config: LlmConfig, client: OpenAI | None = None):
        self.config = config
        if client is not None:
            self.client = client
            return
        if config.api_key is None or not config.api_key.strip():
            raise ValueError(
                f"Missing LLM API key; set {config.api_key_env} before creating "
                "OpenAiCompatibleClient."
            )
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def complete(self, prompt: str) -> AgentOutput:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "system",
                    "content": "Return only valid JSON matching the requested schema.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise ValueError("LLM returned empty message content")
        return parse_agent_output_json(content)

    def complete_user_profile(self, prompt: str) -> UserProfileOutput:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "system",
                    "content": "Return only valid JSON matching the requested user profile schema.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise ValueError("LLM returned empty message content")
        return parse_user_profile_output_json(content)

    def complete_target_profile(
        self,
        prompt: str,
        *,
        allowed_evidence_refs: set[str],
    ) -> TargetProfileOutput:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "system",
                    "content": "Return only valid JSON matching the requested target profile schema.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise ValueError("LLM returned empty message content")
        return parse_target_profile_output_json(
            content,
            allowed_evidence_refs=allowed_evidence_refs,
        )

    def complete_feedback(
        self,
        prompt: str,
        *,
        allowed_evidence_refs: set[str],
    ) -> FeedbackOutput:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "system",
                    "content": "Return only valid JSON matching the requested feedback schema.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise ValueError("LLM returned empty message content")
        return parse_feedback_output_json(
            content,
            allowed_evidence_refs=allowed_evidence_refs,
        )
