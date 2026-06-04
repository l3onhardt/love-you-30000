import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from date_agent.agent.output import AgentOutput
from date_agent.config import LlmConfig
from date_agent.llm.client import OpenAiCompatibleClient, parse_agent_output_json


def valid_payload():
    return {
        "facts": [],
        "inferences": [],
        "risk_for_user": [],
        "current_goal": "reply",
        "strategy": "reply",
        "drafts": {"safe": "a", "natural": "b", "progressive": "c"},
        "observe_after_send": [],
        "memory_patch": {
            "new_events": [],
            "new_insights": [],
            "updated_stage": None,
            "pending_feedback": False,
        },
    }


def test_parse_agent_output_json():
    output = parse_agent_output_json(json.dumps(valid_payload()))

    assert isinstance(output, AgentOutput)
    assert output.drafts.natural == "b"


def test_parse_agent_output_json_raises_for_invalid_json():
    with pytest.raises(ValueError):
        parse_agent_output_json("{")


def test_parse_agent_output_json_raises_for_schema_invalid_json():
    payload = valid_payload()
    del payload["memory_patch"]["pending_feedback"]

    with pytest.raises(ValidationError):
        parse_agent_output_json(json.dumps(payload))


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(valid_payload()))
                )
            ]
        )


class FakeOpenAiSdkClient:
    def __init__(self):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def test_openai_compatible_client_completes_with_chat_completion():
    sdk_client = FakeOpenAiSdkClient()
    config = LlmConfig(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )
    client = OpenAiCompatibleClient(config, client=sdk_client)

    output = client.complete("reply to this")

    assert isinstance(output, AgentOutput)
    assert output.drafts.natural == "b"
    assert sdk_client.completions.kwargs == {
        "model": "test-model",
        "messages": [
            {
                "role": "system",
                "content": "Return only valid JSON matching the requested schema.",
            },
            {"role": "user", "content": "reply to this"},
        ],
        "temperature": 0.4,
    }
