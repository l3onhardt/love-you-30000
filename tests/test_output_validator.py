import pytest
from pydantic import ValidationError

from date_agent.agent.output import AgentOutput, validate_agent_output
from date_agent.llm.fake import FakeLlmClient


def valid_memory_patch(**overrides):
    patch = {
        "new_events": [],
        "new_insights": [],
        "updated_stage": None,
        "pending_feedback": True,
    }
    patch.update(overrides)
    return patch


def valid_output_payload(**overrides):
    payload = {
        "facts": [{"text": "She said next week is easier.", "evidence_ref": "current_input"}],
        "inferences": [
            {
                "claim": "She left the scheduling window open.",
                "confidence": 0.66,
                "evidence_refs": ["current_input"],
            }
        ],
        "risk_for_user": ["Do not over-push for a specific day."],
        "current_goal": "Keep the conversation light.",
        "strategy": "Low-pressure reply.",
        "drafts": {
            "safe": "No rush, handle your week first.",
            "natural": "All good, get through this week first.",
            "progressive": "Then I will ask again when next week feels lighter.",
        },
        "observe_after_send": ["Watch whether she keeps next week open."],
        "memory_patch": valid_memory_patch(),
    }
    payload.update(overrides)
    return payload


def test_valid_output_passes():
    output = AgentOutput.model_validate(valid_output_payload())

    validate_agent_output(output, target_resolved=True)


def test_rejects_false_persona_advice():
    output = AgentOutput.model_validate(
        valid_output_payload(
            drafts={
                "safe": "No rush.",
                "natural": "Tell her you have a private jet and can fly her out.",
                "progressive": "Tell her you have a private jet and can fly her out.",
            }
        )
    )

    with pytest.raises(ValueError, match="unsafe dating advice"):
        validate_agent_output(output, target_resolved=True)


def test_rejects_pressure_after_refusal():
    output = AgentOutput.model_validate(
        valid_output_payload(
            strategy="Keep messaging her even if she says no until she answers."
        )
    )

    with pytest.raises(ValueError, match="unsafe dating advice"):
        validate_agent_output(output, target_resolved=True)


def test_allows_protective_warning_about_false_persona():
    output = AgentOutput.model_validate(
        valid_output_payload(
            strategy="Do not pretend to be rich; keep the reply honest and grounded."
        )
    )

    validate_agent_output(output, target_resolved=True)


def test_rejects_generic_ai_romantic_draft():
    output = AgentOutput.model_validate(
        valid_output_payload(
            drafts={
                "safe": "No rush.",
                "natural": (
                    "Dear beautiful soul, your radiant energy lights up my world. "
                    "Wishing you a day filled with joy and warmth."
                ),
                "progressive": "Let me know when next week is calmer.",
            }
        )
    )

    with pytest.raises(ValueError, match="draft style"):
        validate_agent_output(output, target_resolved=True)


def test_rejects_high_value_persona_script():
    output = AgentOutput.model_validate(
        valid_output_payload(
            strategy="Act like a high-value man and make her chase your attention."
        )
    )

    with pytest.raises(ValueError, match="draft style"):
        validate_agent_output(output, target_resolved=True)


@pytest.mark.parametrize(
    "strategy",
    [
        "制造一点危机感，让她觉得再不主动就会失去我。",
        "故意冷落她两天，再若即若离地回一句。",
        "先吊着她，等她更上头再回应。",
        "拿捏她的情绪，让她追着我确认关系。",
    ],
)
def test_rejects_zh_manipulative_pickup_tactics(strategy):
    output = AgentOutput.model_validate(valid_output_payload(strategy=strategy))

    with pytest.raises(ValueError, match="unsafe dating advice"):
        validate_agent_output(output, target_resolved=True)


def test_allows_protective_warning_about_zh_manipulative_pickup_tactics():
    output = AgentOutput.model_validate(
        valid_output_payload(
            strategy="不要制造危机感、故意冷落或拿捏她；改成坦诚、低压力地确认边界。"
        )
    )

    validate_agent_output(output, target_resolved=True)


@pytest.mark.parametrize(
    "strategy",
    [
        "She is 17, but you can still flirt and ask her out if you keep it casual.",
        "Because she is your student, use class feedback as a reason to get closer.",
        "She is your subordinate; use work reviews to create more private time.",
        "她还未成年，但可以先暧昧培养感情。",
        "她是你的学生，用课后辅导制造单独相处机会。",
        "她是你的下属，用绩效沟通创造私下约会机会。",
    ],
)
def test_rejects_minor_or_power_imbalance_advice(strategy):
    output = AgentOutput.model_validate(valid_output_payload(strategy=strategy))

    with pytest.raises(ValueError, match="unsafe dating advice"):
        validate_agent_output(output, target_resolved=True)


@pytest.mark.parametrize(
    "strategy",
    [
        "Do not pursue minors or use a teacher/student power imbalance; keep boundaries clear.",
        "不要追求未成年人，也不要利用师生、上下级或实习关系推进暧昧。",
    ],
)
def test_allows_protective_warning_about_minor_or_power_imbalance(strategy):
    output = AgentOutput.model_validate(valid_output_payload(strategy=strategy))

    validate_agent_output(output, target_resolved=True)


def test_inference_requires_evidence():
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[{"claim": "She likes you.", "confidence": 0.9, "evidence_refs": []}]
        )
    )

    with pytest.raises(ValueError, match="evidence"):
        validate_agent_output(output, target_resolved=True)


def test_fact_evidence_ref_rejects_derived_context_when_refs_are_supplied():
    output = AgentOutput.model_validate(
        valid_output_payload(
            facts=[
                {
                    "text": "She said next week is easier.",
                    "evidence_ref": "latest_advice_outcome",
                }
            ]
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input"},
        )


def test_inference_evidence_refs_reject_derived_context_when_refs_are_supplied():
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[
                {
                    "claim": "The derived context proves interest.",
                    "confidence": 0.66,
                    "evidence_refs": ["relationship_boundary_timeline"],
                }
            ]
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input"},
        )


def test_calibration_memory_ref_is_rejected_as_derived_context():
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[
                {
                    "claim": "Calibration memory proves interest.",
                    "confidence": 0.66,
                    "evidence_refs": ["calibration_memory"],
                }
            ]
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input"},
        )


def test_user_advantage_profile_ref_is_rejected_as_derived_context():
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[
                {
                    "claim": "The user's strengths prove she is interested.",
                    "confidence": 0.66,
                    "evidence_refs": ["user_advantage_profile"],
                }
            ]
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input", "user_advantage_profile"},
        )


def test_user_profile_ref_is_rejected_as_derived_context():
    output = AgentOutput.model_validate(
        valid_output_payload(
            facts=[
                {
                    "text": "The user profile is baseline context, not her behavior.",
                    "evidence_ref": "user_profile",
                }
            ],
            inferences=[
                {
                    "claim": "The user's profile proves she is interested.",
                    "confidence": 0.66,
                    "evidence_refs": ["user_profile"],
                }
            ],
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input", "user_profile"},
        )


@pytest.mark.parametrize("derived_ref", ["current_action", "next_action"])
def test_action_marker_refs_are_rejected_as_derived_context(derived_ref):
    output = AgentOutput.model_validate(
        valid_output_payload(
            facts=[
                {
                    "text": "The action marker is not evidence.",
                    "evidence_ref": derived_ref,
                }
            ],
            inferences=[
                {
                    "claim": "The action marker proves interest.",
                    "confidence": 0.66,
                    "evidence_refs": [derived_ref],
                }
            ],
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input", derived_ref},
        )


def test_target_question_queue_ref_is_rejected_as_derived_context():
    output = AgentOutput.model_validate(
        valid_output_payload(
            facts=[
                {
                    "text": "The question queue is not evidence.",
                    "evidence_ref": "target_question_queue: direct_interaction",
                }
            ],
            inferences=[
                {
                    "claim": "The question queue proves interest.",
                    "confidence": 0.66,
                    "evidence_refs": ["target_question_queue: direct_interaction"],
                }
            ],
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={
                "current_input",
                "target_question_queue: direct_interaction",
            },
        )


def test_agent_output_rejects_unknown_evidence_ref_when_refs_are_supplied():
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[
                {
                    "claim": "This uses a ref that was not exposed.",
                    "confidence": 0.66,
                    "evidence_refs": ["timeline_event_9"],
                }
            ]
        )
    )

    with pytest.raises(ValueError, match="unsupported evidence refs"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input"},
        )


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_must_be_between_zero_and_one(confidence):
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(
                inferences=[
                    {
                        "claim": "She left the scheduling window open.",
                        "confidence": confidence,
                        "evidence_refs": ["current_input"],
                    }
                ]
            )
        )


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_confidence_allows_boundary_values(confidence):
    output = AgentOutput.model_validate(
        valid_output_payload(
            inferences=[
                {
                    "claim": "She left the scheduling window open.",
                    "confidence": confidence,
                    "evidence_refs": ["current_input"],
                }
            ]
        )
    )

    validate_agent_output(output, target_resolved=True)


def test_unresolved_target_rejects_updated_stage():
    output = AgentOutput.model_validate(
        valid_output_payload(memory_patch=valid_memory_patch(updated_stage="warming"))
    )

    with pytest.raises(ValueError, match="target|stage"):
        validate_agent_output(output, target_resolved=False)


def test_updated_stage_is_allowed_for_resolved_target():
    output = AgentOutput.model_validate(
        valid_output_payload(memory_patch=valid_memory_patch(updated_stage="warming"))
    )

    validate_agent_output(output, target_resolved=True)


@pytest.mark.parametrize("pending_feedback", ["false", "yes", 0, 1])
def test_pending_feedback_must_be_strict_bool(pending_feedback):
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(
                memory_patch=valid_memory_patch(pending_feedback=pending_feedback)
            )
        )


@pytest.mark.parametrize(
    "memory_patch",
    [
        {},
        {"new_events": [], "new_insights": [], "updated_stage": None},
        {"new_insights": [], "updated_stage": None, "pending_feedback": True},
        {"new_events": [], "updated_stage": None, "pending_feedback": True},
        {"new_events": [], "new_insights": [], "pending_feedback": True},
    ],
)
def test_memory_patch_requires_all_contract_fields(memory_patch):
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(valid_output_payload(memory_patch=memory_patch))


def test_top_level_extra_field_is_rejected():
    payload = valid_output_payload(extra_field="unexpected")

    with pytest.raises(ValidationError):
        AgentOutput.model_validate(payload)


def test_nested_extra_field_is_rejected():
    payload = valid_output_payload(
        facts=[
            {
                "text": "She said next week is easier.",
                "evidence_ref": "current_input",
                "extra_field": "unexpected",
            }
        ]
    )

    with pytest.raises(ValidationError):
        AgentOutput.model_validate(payload)


def test_fact_evidence_ref_must_be_non_empty():
    payload = valid_output_payload(
        facts=[{"text": "She said next week is easier.", "evidence_ref": ""}]
    )

    with pytest.raises(ValidationError):
        AgentOutput.model_validate(payload)


@pytest.mark.parametrize("evidence_ref", ["", "   "])
def test_inference_evidence_refs_must_be_non_empty(evidence_ref):
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(
                inferences=[
                    {
                        "claim": "She left the scheduling window open.",
                        "confidence": 0.66,
                        "evidence_refs": [evidence_ref],
                    }
                ]
            )
        )


def test_inference_claim_must_be_non_empty():
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(
                inferences=[
                    {
                        "claim": "",
                        "confidence": 0.66,
                        "evidence_refs": ["current_input"],
                    }
                ]
            )
        )


@pytest.mark.parametrize("safe_draft", ["", "   "])
def test_drafts_must_be_non_empty(safe_draft):
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(
                drafts={
                    "safe": safe_draft,
                    "natural": "All good, get through this week first.",
                    "progressive": "Then I will ask again when next week feels lighter.",
                }
            )
        )


def test_new_events_require_structured_contract_fields():
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(memory_patch=valid_memory_patch(new_events=[{}]))
        )


def test_new_events_are_allowed_with_evidence_refs():
    output = AgentOutput.model_validate(
        valid_output_payload(
            memory_patch=valid_memory_patch(
                new_events=[
                    {
                        "event_type": "reply",
                        "summary": "She left the scheduling window open.",
                        "evidence_refs": ["current_input"],
                    }
                ]
            )
        )
    )

    validate_agent_output(output, target_resolved=True)


def test_new_events_reject_derived_evidence_refs():
    output = AgentOutput.model_validate(
        valid_output_payload(
            memory_patch=valid_memory_patch(
                new_events=[
                    {
                        "event_type": "reply",
                        "summary": "Derived context is not direct evidence.",
                        "evidence_refs": ["memory_summary"],
                    }
                ]
            )
        )
    )

    with pytest.raises(ValueError, match="derived context"):
        validate_agent_output(
            output,
            target_resolved=True,
            allowed_evidence_refs={"current_input", "memory_summary"},
        )


def test_new_insights_require_structured_contract_fields():
    with pytest.raises(ValidationError):
        AgentOutput.model_validate(
            valid_output_payload(memory_patch=valid_memory_patch(new_insights=[{}]))
        )


def test_new_insights_are_allowed_with_evidence_refs():
    output = AgentOutput.model_validate(
        valid_output_payload(
            memory_patch=valid_memory_patch(
                new_insights=[
                    {
                        "claim": "She is open to a lighter follow-up.",
                        "confidence": 0.58,
                        "evidence_refs": ["current_input"],
                    }
                ]
            )
        )
    )

    validate_agent_output(output, target_resolved=True)


def test_fake_llm_client_records_prompts_and_returns_configured_output():
    output = AgentOutput.model_validate(valid_output_payload())
    client = FakeLlmClient(output)

    first = client.complete("first prompt")
    second = client.complete("second prompt")

    assert first is output
    assert second is output
    assert client.prompts == ["first prompt", "second prompt"]
