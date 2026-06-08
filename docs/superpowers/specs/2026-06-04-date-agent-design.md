# Date Agent v0.1 Design

## Summary

Date Agent v0.1 is a single-user, locally running Telegram dating agent. It uses Telegram private chat as the only user interface, stores long-term memory in local SQLite, and borrows the useful architectural ideas from Hermes Agent without copying Hermes' full general-purpose tool system.

The goal is not to build a pickup-line bot. The goal is to build a private relationship copilot that remembers who the user is, keeps each romantic interest in an isolated profile, tracks evidence over time, gives advice grounded in facts and uncertainty, and learns from the user's feedback.

## Background

The original idea started as a skill, but a skill is too shallow for this problem. The main value of an AI dating assistant is long-term context:

- It must remember the user's real-world situation, language style, strengths, weaknesses, and repeated relationship patterns.
- It must remember each target separately, without mixing one person's timeline, risks, and strategy with another's.
- It must keep raw evidence, not only summaries, so later analysis can be corrected.
- It must update its judgments as the relationship changes.
- It must generate replies that sound like the user, not generic AI text.

Hermes Agent provides the architectural inspiration:

- Agent loop: receive message, build prompt, call model, persist state, manage context.
- Prompt assembly: stable instructions plus contextual and volatile memory layers.
- Session storage: SQLite persistence, searchable message history, and lineage.
- Context compression: long histories are summarized while raw records remain stored.
- Gateway: external chat platform adapters route messages into the agent runtime.

For Date Agent v0.1, these ideas are reduced to a focused dating system: one gateway, one user, one local database, isolated target profiles, and a disciplined memory writer.

## Product Scope

### In Scope

- Telegram private chat bot as the only interaction surface.
- Single allowed Telegram user ID.
- Local polling mode; no public server required.
- Local SQLite database.
- Local attachment storage for Telegram images and files.
- User-configured LLM API.
- Text input.
- Screenshot/image input.
- Natural-language onboarding.
- Long-term user profile.
- Target creation and target switching.
- Isolated target profiles.
- Evidence timeline per target.
- Facts and inferences stored separately.
- Inferences require evidence references and confidence.
- Relationship stage tracking.
- Advice generation with safe, natural, and progressive draft variants.
- Feedback loop after advice.
- Undo for accidental memory writes.

### Out of Scope for v0.1

- Web UI.
- Multi-user account system.
- Group chat support.
- Adding the bot to chats with romantic targets.
- Automatically sending messages to romantic targets.
- Scraping social platforms.
- Commercial billing.
- Public deployment.
- Plugin marketplace.
- Complex multi-agent runtime.
- Vector database requirement.

## Product Principles

1. The agent helps the user become clearer, calmer, and more effective, not fake.
2. The agent should amplify the user's real strengths instead of inventing a false persona.
3. The agent must treat romantic targets as people, not manipulable objects.
4. The agent should distinguish facts, interpretations, and uncertainty.
5. The agent should prefer grounded, lower-risk advice when evidence is thin.
6. The agent should ask for clarification before writing uncertain memories.
7. Long-term relationship quality matters more than short-term performance.

## Safety and Ethics Boundaries

The agent can help with:

- Natural openings.
- Understanding ambiguous replies.
- Reply drafting.
- Date preparation.
- Date review.
- Conflict repair.
- Recognizing mismatch.
- Avoiding over-explaining, over-pursuing, or anxious message cascades.

The agent must not help with:

- Fabricating wealth, identity, job, education, or life experience.
- Manipulation, coercion, negging, cold violence, or jealousy games.
- Continuing pursuit after clear refusal.
- Harassment or pressure.
- Collecting private information outside normal consent.
- Exploiting vulnerability.
- Advice for minors or unsafe power-imbalance contexts.
- Treating a psychological guess as a diagnosis.

When the user asks for an unsafe strategy, the agent should refuse that tactic and offer a grounded alternative that preserves dignity, consent, and long-term relational health.

## Architecture

```text
Telegram Private Chat
  -> Telegram Gateway
    -> Intent Router
      -> Agent Runtime
        -> Context Builder
        -> LLM Client
        -> Output Validator
        -> Memory Writer
          -> SQLite Memory Store
          -> Local Attachment Store
```

### Telegram Gateway

Responsibilities:

- Poll Telegram Bot API for updates.
- Allow only configured Telegram user IDs.
- Accept private chat messages only.
- Reject or ignore group chat messages.
- Normalize text, caption, photo, document, and command updates.
- Download photos and documents through Telegram file APIs.
- Save attachments locally.
- Send agent responses back as Telegram-friendly message chunks.

Non-responsibilities:

- It does not make dating judgments.
- It does not directly write target insights.
- It does not call the LLM except through Agent Runtime.

### Intent Router

Routes each normalized message to one task type:

- `onboarding`
- `target_create`
- `target_switch`
- `target_list`
- `user_profile_query`
- `target_profile_query`
- `evidence_ingest`
- `chat_advice`
- `date_prepare`
- `date_review`
- `conflict_repair`
- `feedback`
- `undo`
- `help`

If routing is uncertain, it creates a pending clarification instead of writing memory.

### Agent Runtime

The core dating loop:

1. Authenticate the Telegram user.
2. Normalize the message into an internal event.
3. Route intent.
4. Resolve the current target if the task is target-related.
5. Retrieve relevant context.
6. Build the layered prompt.
7. Call the model.
8. Validate the model output.
9. Persist approved memory changes.
10. Reply through Telegram.

Hard rule: if a target-related message does not have a reliable `target_id`, the agent must ask before writing target memory.

### Context Builder

Builds a prompt from layered context:

```text
Stable Layer
User Layer
Target Layer
Timeline Layer
Current Evidence Layer
Task Layer
Output Contract
```

It should never dump the entire database into a prompt. It selects only the pieces needed for the current turn.

### LLM Client

Uses a user-configured model provider. v0.1 should support OpenAI-compatible chat APIs first. Vision-capable models can be used for screenshots. If screenshot extraction is uncertain, the agent asks the user to paste the relevant text.

### Output Validator

Checks model output before memory write and before user-facing response:

- Facts are not mixed with inferences.
- Inferences include confidence and evidence references.
- Unsafe advice is blocked.
- A target update exists only when a target was resolved.
- Required output fields are present.
- Message length can be split for Telegram.

### Memory Writer

The model proposes memory patches; the Memory Writer applies only valid ones.

It can write:

- Raw evidence.
- Extracted facts.
- Interaction events.
- Insights with evidence and confidence.
- Advice records.
- Pending feedback requests.
- Rolling summaries.

It should not let the model directly overwrite profiles without validation.

## Telegram Interaction Design

Commands:

```text
/start
/new <alias>
/use <alias>
/targets
/me
/profile
/timeline
/feedback
/undo
/help
```

Natural language should also work:

- "小A回我这个了，怎么接？"
- "这是新认识的女生，帮我建档。"
- "我今天和她吃饭，感觉有点怪，帮我复盘。"
- "她两天没回了，我是不是别发了？"

### Target Resolution

Each user session has an `active_target_id`.

Rules:

- `/use 小A` sets the active target.
- `/new 小A` creates and activates a target.
- If a target-related message arrives with no active target, ask which target it belongs to.
- If the message appears to describe a new target, ask whether to create one.
- Never write target memory when the target is ambiguous.

### Image Handling

Flow:

1. Receive Telegram photo or document.
2. Download file.
3. Store locally.
4. Create an `evidence_item` with attachment path.
5. Use a vision model to extract visible text and facts when available.
6. If unclear, ask user to paste key text.

The agent must not make high-confidence advice from illegible screenshots.

## Data Model

### `telegram_users`

Stores the single allowed user and session state.

Fields:

- `telegram_user_id`
- `allowed`
- `active_target_id`
- `onboarding_state`
- `created_at`
- `updated_at`

### `telegram_updates`

Stores raw Telegram updates for deduplication, failure recovery, and audit.

Fields:

- `update_id`
- `telegram_user_id`
- `chat_id`
- `message_id`
- `message_type`
- `raw_update_json`
- `processing_status`
- `error_message`
- `received_at`
- `processed_at`

Rules:

- Each Telegram `update_id` is processed at most once.
- If downstream processing fails, the raw update remains available for retry.
- Raw updates are not used directly in prompts unless converted into evidence.

### `app_config`

Stores non-secret local configuration and schema metadata.

Fields:

- `key`
- `value_json`
- `updated_at`

Rules:

- API keys should prefer environment variables.
- Local config may store provider names, model names, data directories, and feature flags.
- Secrets should not be required in SQLite for v0.1.

### `user_profile`

Stores the long-term user profile.

Fields:

- `id`
- `basic_facts_json`
- `dating_goals_json`
- `communication_style_json`
- `personality_patterns_json`
- `strengths_json`
- `weaknesses_json`
- `constraints_json`
- `boundaries_json`
- `voice_samples_json`
- `coaching_preference`
- `summary`
- `created_at`
- `updated_at`

### `user_profile_evidence`

Stores evidence behind user profile conclusions.

Fields:

- `id`
- `source_type`
- `raw_content`
- `extracted_facts_json`
- `linked_profile_fields_json`
- `created_at`

### `targets`

Stores target identity and high-level state.

Fields:

- `id`
- `alias`
- `source`
- `relationship_stage`
- `current_strategy`
- `status`
- `created_at`
- `last_active_at`

### `target_profile`

Stores structured profile for each target.

Fields:

- `target_id`
- `identity_json`
- `relationship_context_json`
- `communication_style_json`
- `interest_signals_json`
- `hesitation_signals_json`
- `preferences_json`
- `boundaries_and_taboo_json`
- `match_assessment_json`
- `risk_summary`
- `open_questions_json`
- `summary`
- `updated_at`

### `evidence_items`

Stores raw evidence and extracted facts.

Fields:

- `id`
- `target_id`
- `source_type`
- `raw_content`
- `attachment_path`
- `caption`
- `extracted_facts_json`
- `agent_observations_json`
- `privacy_level`
- `created_at`

Supported `source_type` values:

- `chat_text`
- `screenshot`
- `social_profile`
- `comment`
- `offline_event`
- `user_note`
- `user_correction`
- `agent_advice`
- `user_feedback`

### `interaction_events`

Stores relationship timeline events.

Fields:

- `id`
- `target_id`
- `event_type`
- `event_time`
- `summary`
- `evidence_ids_json`
- `created_at`

### `insights`

Stores structured inferences.

Fields:

- `id`
- `subject_type`
- `subject_id`
- `claim`
- `confidence`
- `evidence_ids_json`
- `status`
- `created_at`
- `updated_at`

Constraints:

- `subject_type` is `user` or `target`.
- `confidence` is between `0.0` and `1.0`.
- Every insight must reference at least one evidence item or user correction.

### `advice_records`

Stores advice and outcome.

Fields:

- `id`
- `target_id`
- `trigger_evidence_id`
- `strategy`
- `draft_safe`
- `draft_natural`
- `draft_progressive`
- `observe_after_send_json`
- `user_selected_variant`
- `user_sent`
- `outcome_summary`
- `outcome_evidence_id`
- `created_at`
- `updated_at`

### `memory_transactions`

Stores grouped memory writes so `/undo` can revert the latest safe transaction.

Fields:

- `id`
- `telegram_update_id`
- `target_id`
- `transaction_type`
- `created_rows_json`
- `updated_rows_json`
- `status`
- `created_at`
- `reverted_at`

Rules:

- Any write that changes profile, evidence, event, insight, advice, pending action, or summary state is attached to a transaction.
- `/undo` reverts the latest non-reverted transaction for the allowed user, with a summary of what was removed or restored.
- Raw Telegram updates and attachment files are preserved by default even when derived memory is reverted.

### `pending_actions`

Stores unresolved confirmations.

Fields:

- `id`
- `action_type`
- `payload_json`
- `status`
- `created_at`
- `updated_at`

Examples:

- Need target selection.
- Need onboarding field.
- Need screenshot text clarification.
- Need advice feedback.
- Need profile correction confirmation.

### `memory_summaries`

Stores rolling summaries used for context compression.

Fields:

- `id`
- `summary_type`
- `subject_type`
- `subject_id`
- `content`
- `covered_event_ids_json`
- `created_at`
- `updated_at`

## Relationship Stages

Initial v0.1 stages:

- `unknown`
- `discovered`
- `opened`
- `warming`
- `flirting`
- `inviting`
- `dated`
- `cooling`
- `conflict`
- `repairing`
- `relationship`
- `closed`

Stage changes must be evidence-based. The agent should not jump stages from a single ambiguous message.

## Prompt Assembly

### Stable Layer

Contains durable instructions:

- The agent is a private dating copilot.
- It helps the user act honestly and with emotional intelligence.
- It avoids manipulation, false identity, pressure, and harassment.
- It distinguishes fact, inference, and uncertainty.
- It grounds advice in user profile and target evidence.
- It generates replies that fit the user's voice.

### User Layer

Contains:

- User profile summary.
- Real constraints.
- Communication style.
- Strengths to express.
- Common risks to avoid.
- Voice samples.
- Coaching preference.

### Target Layer

Contains:

- Current target alias and source.
- Relationship stage.
- Target profile summary.
- High-confidence insights.
- Known boundaries and risks.
- Current strategy.

### Timeline Layer

Contains:

- Recent key events.
- Relevant prior events.
- Recent advice and outcomes.
- Unresolved pending actions.

### Current Evidence Layer

Contains:

- Current Telegram text.
- Image analysis result.
- Caption.
- User question.

### Task Layer

Contains:

- Inferred task type.
- Required response format.
- Memory patch schema.

## Model Output Contract

The model should return a structured object before formatting for Telegram:

```json
{
  "facts": [
    {
      "text": "Observable fact.",
      "evidence_ref": "current_input"
    }
  ],
  "inferences": [
    {
      "claim": "Interpretation with uncertainty.",
      "confidence": 0.66,
      "evidence_refs": ["current_input"]
    }
  ],
  "risk_for_user": [
    "Likely user-side risk."
  ],
  "current_goal": "The best goal for this turn.",
  "strategy": "Recommended approach.",
  "drafts": {
    "safe": "Low-risk reply.",
    "natural": "Default reply in user's voice.",
    "progressive": "Slightly more forward reply."
  },
  "observe_after_send": [
    "What to watch after sending."
  ],
  "memory_patch": {
    "new_events": [
      {
        "event_type": "reply",
        "summary": "Target-scoped event summary.",
        "evidence_refs": ["current_input"]
      }
    ],
    "new_insights": [
      {
        "claim": "Evidence-grounded target insight.",
        "confidence": 0.55,
        "evidence_refs": ["current_input"]
      }
    ],
    "updated_stage": null,
    "pending_feedback": true
  }
}
```

`new_events` and `new_insights` may be empty arrays. When present, every item
must cite exposed target evidence refs only, such as `current_input` or
`timeline_event_N`; derived summaries, calibration memory, latest advice
outcomes, and current/next action markers are not valid evidence refs.
`updated_stage` may be `null` or one of the bounded relationship stages.

User-facing Telegram responses should be shorter and more conversational:

```text
先看事实：
...

我的判断：
...

你现在别做：
...

这一轮目标：
...

推荐发法：
...

备选：
1. 稳妥版
2. 自然版
3. 推进版

发完观察：
...
```

## Context Retrieval Rules

Always retrieve:

- Stable dating rules.
- User profile summary.
- Active target profile, if target-related.
- Current relationship stage.
- Current input.

Conditionally retrieve:

- Recent 5 to 10 key events.
- Similar previous situations.
- Last advice record if feedback is likely.
- Open pending actions.
- High-confidence insights.
- Recent stage summary.
- Risk summary.

Do not retrieve:

- Other targets' private context unless the user explicitly asks for comparison.
- Full raw history unless necessary.
- Low-confidence insights unless relevant and clearly marked.

## Memory Write Rules

1. Raw evidence is stored first.
2. Facts are stored separately from inferences.
3. Inferences become `insights`, not facts.
4. Insights require evidence references and confidence.
5. Target ambiguity blocks target writes.
6. User corrections are high-priority evidence.
7. High-impact claims must start with moderate or low confidence unless strongly supported.
8. Advice records are created whenever the agent gives a concrete draft or strategy.
9. Feedback updates both the target profile and the user's communication profile when relevant.
10. `/undo` can revert the latest memory write transaction.

## Onboarding Design

Onboarding should feel like a conversation, not a form.

Initial prompt:

```text
先不用像填表一样回答，你就当和我随便聊聊。
你可以用一段话介绍自己：年龄、城市、工作、学历、收入大概区间、平时生活节奏、你觉得自己在恋爱里最大的问题。
说得越自然越好，我会顺便学习你的表达方式。
```

The agent should collect:

- Age range.
- City or region.
- Education.
- Job.
- Income range or lifestyle constraints.
- Work rhythm.
- Dating goal.
- Past failure patterns.
- Communication style.
- Strengths.
- Insecurities.
- Boundaries.
- Preferred coaching tone.

If the user skips important context, the agent explains why it matters:

```text
你没有提到城市和生活节奏，这会影响我判断你适合线上推进还是线下见面。
比如异地、同城、工作强度不同，策略会完全不一样。你愿意补一下吗？
```

## Target Profile Design

When creating a target:

```text
/new 小A
```

The agent asks:

- How did you meet?
- Is this online or offline?
- What do you know about her?
- What has happened so far?
- What do you want next?
- Are there any sensitive context issues, such as coworker, shared social circle, or distance?

Social media targets and real-life targets are treated differently:

- Social media targets emphasize public profile evidence, low-pressure opening, and avoiding creepy assumptions.
- Real-life targets emphasize context, shared circles, boundaries, and social cost.

## Advice Behavior

Each advice turn should answer:

- What is observable?
- What is inferred?
- How confident is the inference?
- What should the user avoid doing right now?
- What is the best immediate goal?
- What strategy fits the target stage and the user's voice?
- What can the user send?
- What should the user observe afterward?
- What should be written to memory?

Draft variants:

- `safe`: conservative, useful when interest is uncertain.
- `natural`: default recommendation, closest to the user's voice.
- `progressive`: slightly more forward, used when evidence supports it.

The agent should optimize the user's real voice, not replace it with a fake persona.

## Feedback Loop

The agent should ask for feedback after concrete advice:

```text
你发了哪一版？她怎么回？你觉得这句话像不像你？
```

Feedback updates:

- Advice effectiveness.
- Target interest confidence.
- Target stage.
- User voice preferences.
- User risk patterns.

Examples:

- If the user says a draft felt unnatural, future drafts should adapt.
- If a natural reply succeeds, similar future style gains weight.
- If the target repeatedly avoids invitations, interest confidence decreases.
- If the user repeatedly over-explains, the agent should warn earlier.

## Failure Handling

### Screenshot Is Unclear

The agent should say it cannot read enough detail and ask for pasted text.

### Target Is Unclear

The agent should ask which target the evidence belongs to or whether to create a new target.

### Onboarding Is Incomplete

The agent may answer temporarily, but should explain that advice will improve after user profile completion.

### Model Output Is Unsafe

The unsafe tactic is refused or rewritten into a grounded alternative.

### Database Write Fails

The raw Telegram update should be preserved if possible, and the user should be told to retry after the failure is logged.

### Text Is Too Long

The agent summarizes first and asks whether to store the summary and raw text.

## Implementation Phases

### Phase 1: Telegram and Basic Memory

Deliver:

- Telegram polling.
- Whitelist user ID.
- Config loading.
- SQLite initialization.
- Text receive.
- Screenshot receive and local save.
- `/start`, `/new`, `/use`, `/targets`, `/help`.

Acceptance:

- Non-whitelisted users are rejected.
- Text and screenshots are stored.
- Targets can be created and switched.
- Active target is tracked correctly.

### Phase 2: User Profile and Onboarding

Deliver:

- Conversational onboarding.
- User profile extraction.
- `/me`.
- User profile correction.

Acceptance:

- Natural user introduction becomes structured profile.
- Missing key data triggers contextual follow-up.
- Advice reflects user voice and constraints.

### Phase 3: Target Profile and Evidence Timeline

Deliver:

- Target profile creation.
- Evidence ingestion.
- Fact extraction.
- Insight creation.
- Relationship stage tracking.
- `/profile`.
- `/timeline`.
- `/undo`.

Acceptance:

- Target A evidence never appears in Target B.
- Insights have evidence references and confidence.
- Ambiguous target blocks memory writes.
- Undo reverts latest memory write.

### Phase 4: Strategy Generation and Feedback Learning

Deliver:

- Context Builder.
- Structured LLM output contract.
- Telegram advice formatting.
- Advice records.
- `/feedback`.
- Memory updates from feedback.

Acceptance:

- Same message can lead to different advice under different target profiles.
- Feedback changes future draft style.
- Repeated cold evidence lowers interest confidence.
- Unsafe requests are redirected.

## v0.1 Acceptance Criteria

v0.1 succeeds when:

1. The bot runs locally through Telegram polling.
2. Only the allowed Telegram user can use it.
3. The user can complete onboarding and inspect the resulting profile.
4. The user can create at least two targets and switch between them.
5. Evidence for one target does not appear in another target's prompt.
6. Text and screenshots can be stored as evidence.
7. Facts and inferences are stored separately.
8. Every inference has confidence and evidence references.
9. The agent can produce safe, natural, and progressive draft replies.
10. The default draft reflects user voice samples.
11. Advice records can receive feedback.
12. Feedback updates future context.
13. `/undo` can revert the latest write.
14. Unsafe manipulation or false persona requests are refused or redirected.

## Open Questions

- Which OpenAI-compatible provider should be the default?
- Should API keys be stored only through environment variables, or may local config store them?
- Should v0.1 support voice messages, or defer speech-to-text to a later version?
- Should screenshot analysis use a vision model only, or include local OCR fallback later?
- How detailed should Telegram replies be by default: concise coaching or full analysis?

## References

- Hermes Architecture: https://hermes-agent.nousresearch.com/docs/developer-guide/architecture
- Hermes Prompt Assembly: https://hermes-agent.nousresearch.com/docs/developer-guide/prompt-assembly
- Hermes Session Storage: https://hermes-agent.nousresearch.com/docs/developer-guide/session-storage
- Hermes Context Compression and Caching: https://hermes-agent.nousresearch.com/docs/developer-guide/context-compression-and-caching
- Telegram Bot API: https://core.telegram.org/bots/api
