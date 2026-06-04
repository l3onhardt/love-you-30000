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
        self.client = client or OpenAI(api_key=config.api_key, base_url=config.base_url)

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
        content = response.choices[0].message.content or "{}"
        return parse_agent_output_json(content)
