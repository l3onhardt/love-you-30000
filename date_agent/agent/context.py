from .prompts import OUTPUT_CONTRACT, STABLE_DATING_RULES


class ContextBuilder:
    def build(
        self,
        *,
        user_summary: str,
        user_advantage_summary: str | None = None,
        target_summary: str | None,
        recent_events: list[str],
        current_input: str,
        task: str,
        memory_summary: str | None = None,
        relationship_state_summary: str | None = None,
        evidence_type_summary: str | None = None,
        context_audit_summary: str | None = None,
        latest_advice_outcome_summary: str | None = None,
        pending_feedback_summary: str | None = None,
        self_control_watch_summary: str | None = None,
        relationship_boundary_timeline: str | None = None,
        calibration_memory_summary: str | None = None,
    ) -> str:
        events = (
            "\n".join(
                f"- timeline_event_{index}: {event}"
                for index, event in enumerate(recent_events, start=1)
            )
            or "- None"
        )
        target = (
            target_summary.strip()
            if target_summary and target_summary.strip()
            else "No active target resolved."
        )
        memory = (
            memory_summary.strip()
            if memory_summary and memory_summary.strip()
            else "No rolling memory summary yet."
        )
        relationship_state = (
            relationship_state_summary.strip()
            if relationship_state_summary and relationship_state_summary.strip()
            else "No derived relationship state yet."
        )
        evidence_type = (
            evidence_type_summary.strip()
            if evidence_type_summary and evidence_type_summary.strip()
            else "No evidence type summary yet."
        )
        user_advantage = (
            user_advantage_summary.strip()
            if user_advantage_summary and user_advantage_summary.strip()
            else "No user advantage profile yet."
        )
        context_audit = (
            context_audit_summary.strip()
            if context_audit_summary and context_audit_summary.strip()
            else "No context audit summary supplied."
        )
        pending_feedback = (
            pending_feedback_summary.strip()
            if pending_feedback_summary and pending_feedback_summary.strip()
            else "No pending feedback."
        )
        latest_advice_outcome = (
            latest_advice_outcome_summary.strip()
            if latest_advice_outcome_summary
            and latest_advice_outcome_summary.strip()
            else "No latest advice outcome yet."
        )
        self_control_watch = (
            self_control_watch_summary.strip()
            if self_control_watch_summary and self_control_watch_summary.strip()
            else "No self-control watch triggered."
        )
        boundary_timeline = (
            relationship_boundary_timeline.strip()
            if relationship_boundary_timeline
            and relationship_boundary_timeline.strip()
            else "No reopened relationship boundary timeline yet."
        )
        calibration_memory = (
            calibration_memory_summary.strip()
            if calibration_memory_summary
            and calibration_memory_summary.strip()
            else "No calibration memory summary yet."
        )
        return f"""
Stable Layer:
{STABLE_DATING_RULES}

User Layer:
Use <user_profile> as user-side baseline calibration only; never cite it as target evidence or proof of her interest.
<user_profile>
{user_summary}
</user_profile>

User Advantage Layer:
<user_advantage_profile>
{user_advantage}
</user_advantage_profile>

User Advantage Rules:
- Drafts must use this user's real advantages and communication style first.
- Use <user_advantage_profile> as user-side calibration only; never cite it as target evidence or proof of her interest.
- Do not invent charm, wealth, status, confidence, or experiences.
- Compensate for listed user risks instead of amplifying them.
- Keep wording close to the user's observed voice samples when available.
- Use voice samples for rhythm, length, and plainness. Do not copy a voice sample verbatim.

Draft Style Guardrails:
- Avoid generic AI romantic flourishes, blessing-copy, or dramatic soul-language.
- Avoid high-value persona scripts, chase tactics, or pickup jargon.
- Use normal chat language the user could plausibly send on an ordinary day.

Target Layer:
<target_profile>
{target}
</target_profile>

Relationship State Layer:
<relationship_state>
{relationship_state}
</relationship_state>

Evidence Type Layer:
<evidence_type_summary>
{evidence_type}
</evidence_type_summary>

Memory Summary Layer:
Use <memory_summary> as compact prior context, not as a new evidence ref.
<memory_summary>
{memory}
</memory_summary>

Calibration Memory Layer:
Use <calibration_memory> as same-target calibration only, not as a new evidence ref or target evidence.
<calibration_memory>
{calibration_memory}
</calibration_memory>

Timeline Layer:
<timeline>
{events}
</timeline>

Current Evidence Layer:
<current_evidence ref="current_input">
{current_input}
</current_evidence>

Pending Feedback Layer:
<pending_feedback>
{pending_feedback}
</pending_feedback>

Latest Advice Outcome Layer:
Use <latest_advice_outcome> to calibrate strategy, not as a new evidence ref.
<latest_advice_outcome>
{latest_advice_outcome}
</latest_advice_outcome>

Self-Control Watch Layer:
<self_control_watch>
{self_control_watch}
</self_control_watch>

Relationship Boundary Timeline Layer:
Use <relationship_boundary_timeline> as derived calibration context, not as a new evidence ref.
<relationship_boundary_timeline>
{boundary_timeline}
</relationship_boundary_timeline>

Context Audit Layer:
<context_audit>
{context_audit}
</context_audit>

Task Layer:
{task}

Output Contract:
{OUTPUT_CONTRACT}
""".strip()
