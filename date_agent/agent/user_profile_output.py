from date_agent.agent.output import NonEmptyStr, StrictOutputModel


class UserProfileOutput(StrictOutputModel):
    summary: NonEmptyStr
    basic_facts: dict[str, NonEmptyStr]
    dating_goals: list[NonEmptyStr]
    communication_style: list[NonEmptyStr]
    personality_patterns: list[NonEmptyStr]
    strengths: list[NonEmptyStr]
    weaknesses: list[NonEmptyStr]
    constraints: list[NonEmptyStr]
    boundaries: list[NonEmptyStr]
    coaching_preference: NonEmptyStr | None
    missing_fields: list[NonEmptyStr]
    evidence_refs: list[NonEmptyStr]


def validate_user_profile_output(output: UserProfileOutput) -> None:
    if "self_intro" not in output.evidence_refs:
        raise ValueError("User profile extraction must reference self_intro evidence")
    unsupported_refs = sorted(set(output.evidence_refs) - {"self_intro"})
    if unsupported_refs:
        raise ValueError(
            "User profile extraction used unsupported evidence refs: "
            + ", ".join(unsupported_refs)
        )
