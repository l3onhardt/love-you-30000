import json
from typing import Protocol

from openai import OpenAI

from date_agent.agent.output import AgentOutput
from date_agent.config import LlmConfig


class LlmClient(Protocol):
    def complete(self, prompt: str) -> AgentOutput:
        ...


def parse_agent_output_json(content: str) -> AgentOutput:
    return AgentOutput.model_validate(json.loads(content))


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
