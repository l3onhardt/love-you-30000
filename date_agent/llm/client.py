from typing import Protocol

from date_agent.agent.output import AgentOutput


class LlmClient(Protocol):
    def complete(self, prompt: str) -> AgentOutput:
        ...
