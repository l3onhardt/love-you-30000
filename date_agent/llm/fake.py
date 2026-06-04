from date_agent.agent.output import AgentOutput


class FakeLlmClient:
    def __init__(self, output: AgentOutput):
        self.output = output
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        return self.output
