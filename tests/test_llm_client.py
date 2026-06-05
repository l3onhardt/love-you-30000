import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from date_agent.agent.attachment_vision_output import AttachmentVisionOutput
from date_agent.agent.output import AgentOutput
from date_agent.agent.feedback_output import FeedbackOutput
from date_agent.agent.target_profile_output import TargetProfileOutput
from date_agent.agent.user_profile_output import UserProfileOutput
from date_agent.config import LlmConfig
from date_agent.llm.client import (
    OpenAiCompatibleClient,
    parse_agent_output_json,
    parse_attachment_vision_output_json,
    parse_feedback_output_json,
    parse_target_profile_output_json,
    parse_user_profile_output_json,
)


DEFAULT_CONTENT = object()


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


def valid_user_profile_payload():
    return {
        "summary": "A 29-year-old Shenzhen engineer who communicates cautiously.",
        "basic_facts": {"age": "29", "city": "Shenzhen", "work": "engineer"},
        "dating_goals": ["serious relationship"],
        "communication_style": ["cautious"],
        "personality_patterns": ["over-explains when anxious"],
        "strengths": ["steady"],
        "weaknesses": ["over-explains"],
        "constraints": ["busy weekdays"],
        "boundaries": ["no fake wealth or status"],
        "coaching_preference": "direct but warm",
        "missing_fields": ["income range"],
        "evidence_refs": ["self_intro"],
    }


def valid_target_profile_payload():
    return {
        "summary": "She is a social-media contact who replies warmly but slowly.",
        "identity": {"source": "Douyin"},
        "relationship_context": {"how_met": "social media"},
        "communication_style": ["warm", "short replies"],
        "interest_signals": ["replied with humor"],
        "hesitation_signals": ["slow response"],
        "preferences": {"topics": ["travel", "food"]},
        "boundaries_and_taboo": ["avoid pressure"],
        "match_assessment": {"fit": "uncertain"},
        "risk_summary": "Evidence is thin.",
        "open_questions": ["What pace is comfortable for her?"],
        "current_strategy": "Keep rapport light.",
        "evidence_refs": ["current_input"],
    }


def valid_feedback_payload():
    return {
        "user_selected_variant": "natural",
        "user_sent": True,
        "outcome_summary": "She replied with a laugh and kept the thread open.",
        "target_interest_delta": "increased",
        "target_strategy_adjustment": "Keep the next reply light.",
        "voice_notes": ["The natural draft fit the user's voice."],
        "user_voice_sample": "That line felt like me.",
        "evidence_refs": ["current_feedback", "last_advice"],
    }


def valid_attachment_vision_payload():
    return {
        "source_kind": "chat_screenshot",
        "summary": "A chat screenshot where she replies warmly with humor.",
        "visible_text": ["She: haha, you are kind of funny."],
        "extracted_facts": ["She replied with humor."],
        "observations": ["The visible tone is light and playful."],
        "uncertainties": ["The screenshot does not show full context."],
        "evidence_refs": ["attachment_image"],
    }


def test_parse_agent_output_json():
    output = parse_agent_output_json(json.dumps(valid_payload()))

    assert isinstance(output, AgentOutput)
    assert output.drafts.natural == "b"


def test_parse_user_profile_output_json():
    output = parse_user_profile_output_json(json.dumps(valid_user_profile_payload()))

    assert isinstance(output, UserProfileOutput)
    assert output.basic_facts["city"] == "Shenzhen"


def test_parse_target_profile_output_json():
    output = parse_target_profile_output_json(
        json.dumps(valid_target_profile_payload()),
        allowed_evidence_refs={"current_input"},
    )

    assert isinstance(output, TargetProfileOutput)
    assert output.identity["source"] == "Douyin"


def test_parse_feedback_output_json():
    output = parse_feedback_output_json(
        json.dumps(valid_feedback_payload()),
        allowed_evidence_refs={"current_feedback", "last_advice"},
    )

    assert isinstance(output, FeedbackOutput)
    assert output.user_selected_variant == "natural"


def test_parse_attachment_vision_output_json():
    output = parse_attachment_vision_output_json(
        json.dumps(valid_attachment_vision_payload()),
        allowed_evidence_refs={"attachment_image"},
    )

    assert isinstance(output, AttachmentVisionOutput)
    assert output.source_kind == "chat_screenshot"


def test_parse_agent_output_json_raises_for_invalid_json():
    with pytest.raises(ValueError):
        parse_agent_output_json("{")


def test_parse_agent_output_json_raises_for_schema_invalid_json():
    payload = valid_payload()
    del payload["memory_patch"]["pending_feedback"]

    with pytest.raises(ValidationError):
        parse_agent_output_json(json.dumps(payload))


class FakeCompletions:
    def __init__(self, content=DEFAULT_CONTENT):
        self.kwargs = None
        self.content = (
            json.dumps(valid_payload()) if content is DEFAULT_CONTENT else content
        )

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content)
                )
            ]
        )


class FakeOpenAiSdkClient:
    def __init__(self, content=DEFAULT_CONTENT):
        self.completions = FakeCompletions(content)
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


def test_openai_compatible_client_completes_user_profile_extraction():
    sdk_client = FakeOpenAiSdkClient(json.dumps(valid_user_profile_payload()))
    config = LlmConfig(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )
    client = OpenAiCompatibleClient(config, client=sdk_client)

    output = client.complete_user_profile("extract this")

    assert isinstance(output, UserProfileOutput)
    assert output.summary.startswith("A 29-year-old")
    assert sdk_client.completions.kwargs["model"] == "test-model"
    assert sdk_client.completions.kwargs["messages"][1] == {
        "role": "user",
        "content": "extract this",
    }


def test_openai_compatible_client_completes_target_profile_extraction():
    sdk_client = FakeOpenAiSdkClient(json.dumps(valid_target_profile_payload()))
    config = LlmConfig(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )
    client = OpenAiCompatibleClient(config, client=sdk_client)

    output = client.complete_target_profile(
        "extract target",
        allowed_evidence_refs={"current_input"},
    )

    assert isinstance(output, TargetProfileOutput)
    assert output.current_strategy == "Keep rapport light."
    assert sdk_client.completions.kwargs["model"] == "test-model"


def test_openai_compatible_client_completes_feedback_analysis():
    sdk_client = FakeOpenAiSdkClient(json.dumps(valid_feedback_payload()))
    config = LlmConfig(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )
    client = OpenAiCompatibleClient(config, client=sdk_client)

    output = client.complete_feedback(
        "analyze feedback",
        allowed_evidence_refs={"current_feedback", "last_advice"},
    )

    assert isinstance(output, FeedbackOutput)
    assert output.target_interest_delta == "increased"
    assert sdk_client.completions.kwargs["model"] == "test-model"


def test_openai_compatible_client_completes_attachment_vision(tmp_path):
    image_path = tmp_path / "chat.jpg"
    image_path.write_bytes(b"fake image bytes")
    sdk_client = FakeOpenAiSdkClient(json.dumps(valid_attachment_vision_payload()))
    config = LlmConfig(
        model="text-model",
        vision_model="vision-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )
    client = OpenAiCompatibleClient(config, client=sdk_client)

    output = client.complete_attachment_vision(
        "extract screenshot",
        image_path=str(image_path),
        allowed_evidence_refs={"attachment_image"},
    )

    assert isinstance(output, AttachmentVisionOutput)
    assert output.summary.startswith("A chat screenshot")
    assert sdk_client.completions.kwargs["model"] == "vision-model"
    content = sdk_client.completions.kwargs["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "extract screenshot"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("content", [None, "", "   "])
def test_openai_compatible_client_rejects_empty_message_content(content):
    sdk_client = FakeOpenAiSdkClient(content)
    config = LlmConfig(model="test-model")
    client = OpenAiCompatibleClient(config, client=sdk_client)

    with pytest.raises(ValueError, match="(?i)(empty|LLM)"):
        client.complete("reply to this")


def test_openai_compatible_client_requires_api_key_without_injected_client(monkeypatch):
    def fail_if_sdk_is_constructed(**kwargs):
        raise AssertionError("OpenAI constructor should not run without an API key")

    monkeypatch.setattr("date_agent.llm.client.OpenAI", fail_if_sdk_is_constructed)
    config = LlmConfig(model="test-model", api_key=None, api_key_env="TEST_API_KEY")

    with pytest.raises(ValueError, match="TEST_API_KEY"):
        OpenAiCompatibleClient(config)


def test_openai_compatible_client_passes_api_key_and_base_url_to_sdk(monkeypatch):
    captured_kwargs = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setattr("date_agent.llm.client.OpenAI", FakeOpenAI)
    config = LlmConfig(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
    )

    client = OpenAiCompatibleClient(config)

    assert isinstance(client.client, FakeOpenAI)
    assert captured_kwargs == {
        "api_key": "test-key",
        "base_url": "https://example.test/v1",
    }
