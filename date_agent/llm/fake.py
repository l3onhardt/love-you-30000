from date_agent.agent.output import AgentOutput
from date_agent.agent.user_profile_output import UserProfileOutput


class FakeLlmClient:
    def __init__(
        self,
        output: AgentOutput,
        *,
        user_profile_output: UserProfileOutput | None = None,
    ):
        self.output = output
        self.user_profile_output = user_profile_output
        self.prompts: list[str] = []
        self.user_profile_prompts: list[str] = []

    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        return self.output

    def complete_user_profile(self, prompt: str) -> UserProfileOutput:
        self.user_profile_prompts.append(prompt)
        if self.user_profile_output is None:
            raise RuntimeError("No fake user profile output configured")
        return self.user_profile_output
