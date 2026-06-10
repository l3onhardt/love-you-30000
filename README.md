# Date Agent

Local single-user Telegram dating agent with SQLite memory.

Date Agent is a private relationship copilot, not an auto-sender or pickup-line bot.
It keeps each romantic target in a separate profile, stores evidence locally, and asks
the configured model for grounded advice in a strict JSON output format.

See `docs/superpowers/specs/2026-06-04-date-agent-design.md` for the design notes.

## 中文快速开始

这个项目当前只做 Telegram 入口：一个本地运行、单用户白名单、SQLite
持久记忆的关系辅助 agent。它不会自动替你给对方发消息，也不会鼓励伪装身份、
财富、职业或经历；它的重点是保存证据、隔离每个对象的上下文，并基于你的真实
画像给出可落地的回复、复盘和风险提醒。

1. 用 BotFather 创建 Telegram bot，拿到 bot token。
2. 安装本地包和依赖：

```powershell
python -m pip install -e .
```

3. 复制 `config.example.yaml` 为 `config.yaml`。
4. 在 `config.yaml` 里填入 `telegram.bot_token`，并把
   `allowed_user_ids` 改成你自己的 Telegram user ID。v0.1 只允许一个操作者。
5. 设置模型 API key，例如 PowerShell：

```powershell
$env:DATE_AGENT_API_KEY="你的-api-key"
```

6. 先做配置自检：

```powershell
python -m date_agent --config config.yaml --check-config
```

7. 启动：

```powershell
python -m date_agent --config config.yaml
```

8. 在 Telegram 私聊 bot，按这个顺序试：
   `/start`，直接发一段自然自我介绍或用 `/me <自我介绍>`，`/new 小A`，
   然后补充这个对象的背景。
   后续可以发截图、她的回复、约会准备、约会复盘、冲突修复，或者用
   `/brief`、`/status`、`/profile`、`/timeline` 查看状态。
   也可以运行 `python -m date_agent --print-first-run` 或
   `python -m date_agent --print-telegram-checklist` 打印可复制的首次试聊脚本和
   手动验收清单。

## What Works in v0.1

- Telegram polling app for private chats.
- Single-operator whitelist through `allowed_user_ids`; configure one Telegram
  user ID for v0.1.
- Telegram updates are recorded in SQLite before runtime processing; already
  processed or in-flight update IDs are skipped so Telegram retries do not
  duplicate evidence, advice, or attachment downloads, while failed updates can
  be retried.
- Long Telegram responses are sent in multiple message chunks instead of being
  truncated, so detailed `/status`, `/profile`, and review output keeps its
  full content.
- Local SQLite database and local evidence storage schema.
- `/new <alias>` to create and activate a target. New targets open a
  `target_profile_clarification` pending action so the first follow-up can save
  baseline context such as how you met, online/offline status, what happened so
  far, interests, boundaries, sensitive context, and the desired next step.
- Natural new-target requests such as `这是新认识的女生，帮我建档` or `我在抖音看到一个女生`
  open a lightweight alias clarification. You can also include the alias in the
  same Telegram message, such as `帮她建档，代号咖啡女生，她是我同事，今天一起喝了咖啡。`
  or `新对象叫咖啡女生，她是我同事，今天一起喝了咖啡。`; the bot creates the
  target immediately and processes that whole message as the target's first
  isolated profile context. After you reply with a nickname or alias, the bot
  creates the active target and processes the original message as that target's
  first isolated profile context. If that first context is a public profile,
  video, or comment clue, the saved profile reply includes the public material
  boundary so it is treated as opener material rather than investment evidence.
  If you send both the initial text background and a video before choosing the
  alias, the bot saves them together as the new target's initial context without
  asking you to repeat video/comment notes already present in the text. The
  read-only `/context` panel also labels pending media as image, video, or
  attachment so you can see what is waiting without leaking paths or raw payload
  text. When a target is already active, ambiguous discovery phrases like
  `刷到一个女生` stay with the active target unless you clearly ask to add a new
  object, which helps prevent accidental cross-target context drift. If a
  new-object clarification is waiting for an alias, any following attachment is
  kept with that pending new object instead of being written to the active
  target. Multiple screenshots, videos, or files sent before the alias are kept
  together and processed into the new target once the alias is provided; `/context`
  shows the pending media count without leaking file paths, and each extra
  attachment reply echoes how many pending items have been collected. Mixed
  pending media is labeled as multiple media types instead of pretending every
  item is the last attachment's type. If the initial text already describes a
  pending video or its comments, the bot does not ask for duplicate video notes
  even when that video is not the last pending attachment. Longer supplemental
  text sent while waiting for an alias is kept as pending target background
  instead of being misread as the alias, and `/context` shows the number of
  supplemental text blocks without leaking their contents. Offline/real-life
  supplements such as coworker context, how many times you have met, WeChat
  status, and desired pace are also collected before the alias instead of being
  turned into accidental long target names. If another natural discovery line
  arrives while the alias is still pending, it is appended to the pending
  background instead of replacing the earlier text or dropping pending media.
  `/cancel` or natural messages such as `算了不建了`, `取消当前操作`, or
  `Cancel current draft.` close only that pending new-object draft without
  creating a target or writing target evidence, and `/undo` can reopen it if
  the user cancels by mistake.
- Target-profile clarification follow-ups are stored as target-scoped evidence
  and update the structured target profile without creating an advice record.
  Successful extraction now echoes a compact `本次提炼到的对象线索` block, including
  relationship context, known interests or signals, hesitation signals,
  boundary/sensitive context, and the current next-step direction when present.
  If structured extraction fails or key baseline context is still missing, the
  raw context stays in the target timeline and the clarification remains open
  with concrete follow-up questions, a `还缺的对象信息` section, and a
  `下一条最该补` suggestion plus the same `对象优先问题队列`. Thin `/profile` and
  `/status` panels also include a read-only `对象优先问题队列` plus a `可直接补档` example such as `补对象：...`,
  so you can edit one Telegram reply instead of guessing which facts matter next;
  the queue itself is task guidance, not target evidence, and the panel lists
  the forbidden `target_question_queue:*` evidence refs beside it.
  The `补对象：...` prefix, plus natural aliases such as `补充她的资料：...`,
  `更新她的资料：...`, `更新对象画像：...`, `补充认识背景：...`,
  `更新关系背景：...`, `对象背景：...`, `我们怎么认识的：...`,
  `我和她的情况：...`, and `目前进展：...`, can also update the active target
  directly even when no explicit clarification is open; it still writes only to
  the currently selected target file.
  Offline/coworker/shared-circle profiles get an extra
  reality-context hint asking for how many times you have met, the setting,
  shared-circle boundaries, and her offline initiative level, plus a reminder
  that workplace or shared-circle politeness is not attraction evidence unless
  she actively extends, creates private contact, or gives a clear arrangement.
  Online public-profile contexts get a separate hint asking whether you have direct chat
  yet, where profile/comment clues came from, whether comment replies are
  actually from her, and a reminder not to treat public material as intimacy.
- Later clarification follow-ups are merged with the existing target profile,
  the pending missing-field list, and previous target timeline evidence, so the
  bot can complete the same isolated profile across multiple turns.
- When the target baseline is complete, the bot explicitly marks it ready and
  opens the next turn for opener, strategy, or reply drafting. Later advice
  prompts use the completed target profile and target timeline.
- `/use <alias>` to switch active targets and immediately echo the selected
  target's stage, profile maturity, current strategy, next missing context,
  compact evidence maturity gaps when public profile clues still lack direct
  interaction, the current `下一步动作` routing, compact user-profile grounding, pending strength-discovery
  reminders, target memory summary with a derived-context boundary reminder
  and forbidden derived `evidence_ref` list when present, pending feedback reminder, and recent self-control reminders
  learned from feedback, plus quick links back to `/brief` and `/status`.
  Natural switch phrases such as `当前对象设为咖啡女生`, `当前对象切到咖啡女生`,
  or `现在看咖啡女生的档案` route to the same read-only switch path; advice
  requests such as `现在看她回复怎么接` still stay as advice/context instead of
  being treated as a target alias.
  If a new-object alias clarification is still open,
  `/use`, `/brief`, and `/status` also show a compact pending-build reminder so
  later attachments do not surprise the user by going into the pending
  new-object draft first.
- `/targets`, `/profile`, `/brief`, `/status`, `/timeline`, `/memory`, `/storage`, `/privacy`, `/undo`, and `/help` for
  target archive management. `/help` shows the derived-context boundary and
  forbidden derived `evidence_ref` list beside the `/context` command summary.
  Natural setup/help questions such as `怎么开始`, `这个怎么用`,
  `我该怎么用你`, `怎么配置`, `给我看看指令`, `你能做什么`,
  `How do I get started?`, `How do I set this up?`, and
  `What commands are available?` route to the same read-only help panel instead
  of being stored as target evidence.
  Natural list/current-target questions such as `有哪些档案`,
  `当前有哪些对象档案`, `当前对象是谁`, `现在选中哪个对象`,
  `当前聊的是谁`, `现在是哪一个对象`, `我现在看的是谁`,
  `我现在聊的是谁`, `有哪些女生`, `我有几个档案`, `当前用哪个档案`,
  `Show my dossiers.`, or `Which target is active?` route to the same read-only target list instead of
  being stored as evidence.
  `/targets` includes compact user-profile grounding,
  shows each target's current stage, compact profile maturity, and next missing
  context so thin archives are visible before asking for advice, shows compact
  judgment-confidence labels, marks targets whose evidence is mostly public
  profile context and still lacks direct interaction, adds a compact public-profile
  strategy marker for those rows, adds compact next-action markers such as
  `动作：回她`, `动作：补直聊`, or `动作：看状态`, marks targets with profile-update evidence audits,
  rolling memory summaries with per-target fresh/stale markers, or notes that a summary is not yet built while recent interactions exist, plus a derived-context boundary reminder and
  forbidden derived `evidence_ref` list when any memory summary or completed learning marker is present, plus a pending
  `/feedback` marker when a target's latest advice has no outcome yet and a
  compact self-control marker when recent feedback surfaced a user-side risk.
  It also surfaces the same pending new-object draft reminder as `/use`,
  `/brief`, and `/status` when an alias clarification is still open.
- `/me` for user onboarding: stores a natural self-introduction, extracts a
  structured user profile, keeps the raw intro as evidence, and uses the profile
  in later advice prompts. Natural write prefixes such as `补充我的资料：...`,
  `更新我的资料：...`, `更新我的画像：...`, `我的情况：...`,
  `自我介绍：...`, and `个人背景：...` route to the same user-profile update
  path as `补用户：...`. `/me` also shows profile maturity, missing user
  context gaps, and known user baseline details such as real strengths,
  communication style, constraints, boundaries, and dating goals. `/me` reads
  are also reachable through natural self-profile questions such as
  `看我的画像`, `看看我的画像`, `看一下我的资料`,
  `你现在知道我什么`, `你还记得我什么`,
  `你还记得我是谁吗`, `你记得我的情况吗`,
  `我现在的画像是什么`, `你觉得我是怎样的人`, `我的恋爱优势是什么`,
  `我在恋爱里有什么优势`, `我哪里比较吸引人`,
  `我的聊天短板是什么`, `我在聊天里容易踩什么雷`,
  `我和女生聊天最大的问题是什么`, `我的聊天风格`, `我说话风格怎么样`,
  `我的语气画像`, `我的优势是什么`, `看看我的优势`,
  `我有什么优点`, `我的真实优势是什么`,
  `我的边界是什么`, `你记得我的职业吗`,
  `What do you know about me?`, `What is my texting style?`,
  `What are my strengths?`, `Do you remember who I am?`, or
  `Do you remember my job?`, without writing
  those questions into the active target's memory. `/me` reads include a
  `真实性边界` section that reminds the user the agent only uses saved
  facts and raw voice samples, and cannot invent identity, income, education,
  work, experiences, lifestyle, or personality. When real strengths are known,
  `/me` reads also include an `优势转行动` section that turns them into low-pressure,
  concrete, verifiable actions instead of direct self-praise. Feedback-verified
  strength actions are shown separately from baseline strengths, so the user can
  inspect them as action calibration rather than identity labels. When user-side
  risks or chat weaknesses are known, `/me` reads include `短板转护栏`, turning
  them into next-message self-control rails such as one short reply, no repeated
  chasing, and waiting for new evidence instead of proving yourself. If an older
  shortcoming or self-control risk was learned too strongly, the user can remove
  it from the user profile only with a natural correction such as
  `别把 over-explains 当我的短板，这个自控风险记错了`, without creating target
  evidence. `/me` and `/status` show that correction phrasing beside self-control
  rails so stale shortcoming labels can be cleaned up naturally. Harsh
  self-judgments such as "我很笨", "没魅力", or "不会聊天" are calibrated as
  current feelings and coaching targets before storage, not fossilized as
  permanent identity facts or unqualified weaknesses. The empty
  onboarding prompt includes a one-paragraph Chinese example so the user can
  answer naturally instead of filling a rigid form. If `/start` is used after a
  very thin profile already exists, it welcomes the user back but keeps the next
  step focused on filling the most important `/me` gaps before generic help,
  including a `补用户：...` fill template and the same strength-discovery reminder
  when real strengths are still pending. `/me` reads also include the same
  `补用户：...` template when priority user gaps remain. `/start`, `/me` write responses, `/me` reads, `/status`, and
  `/context` also show a `用户画像优先缺口` layer so the next follow-up prioritizes
  the facts that most change coaching quality: concrete strength evidence,
  natural communication style, real constraints, and no-fake-persona boundaries.
- Advice prompts include a dedicated user-advantage layer that tells the model
  to use the user's real strengths, communication style, constraints, boundaries,
  and voice samples first, while avoiding invented charm, wealth, status,
  confidence, or experiences.
- If the user declines sensitive financial details such as income, assets, or
  spending power, that choice is preserved as a user boundary and the
  user-advantage layer explicitly forbids using undisclosed money, assets,
  spending power, or status as attraction material.
- Runtime reality calibration also rewrites drafts that try to use unsupported
  resources or persona facts, such as fake wealth, private jets, elite-school
  credentials, jobs, or status claims. The check is boundary-aware: a financial
  privacy boundary blocks undisclosed wealth/status leverage without blocking a
  real work fact already stored in the user profile, and unprofiled users are
  handled conservatively. If a draft claims a persona that conflicts with the
  stored user profile, such as turning a saved engineer profile into a doctor or
  executive, the runtime calibrates it back to grounded action. It also avoids
  treating target-side facts, such as "she is a doctor", as fake user identity
  claims.
- Advice prompts also include the latest advice outcome when present, so the
  next draft can be calibrated from what the user actually sent and how she
  responded, instead of treating every turn as fresh context.
- Advice prompt context audits mark whether a same-target profile-update audit
  exists, include a deterministic judgment-confidence label, and label profile
  update anchors as original evidence anchors only, not a new `evidence_ref`, so
  the model sees the context layer without recursively treating derived audit
  text as fresh proof or treating confidence as a compatibility verdict. Recent
  resource/help requests downgrade that confidence label because they are not
  intimacy or investment evidence.
- Ordinary chat advice, screenshot advice, date preparation/review, and
  conflict-repair replies include a small grounded "本轮立足点" section when
  stored user strengths, user boundaries, or target boundaries are available,
  so the user can see what real advantages, constraints, and judgment-confidence
  level the draft is leaning on. The same section also shows compact evidence
  type/weight markers, a derived-context boundary plus the forbidden derived
  `evidence_ref` list when long-term memory or the latest advice outcome is
  shown, and, when public profile or comment clues still lack any direct
  interaction from her, a concrete next-evidence prompt instead of
  treating public clues as relationship progress. If that section includes
  compressed target memory or a recent completed advice outcome, the reply also
  labels it as calibration context rather than raw evidence. It also shows the
  latest same-target profile-update anchors when available, including
  resource/help request boundaries, so ordinary advice stays tied to auditable
  object-file changes. If the user's profile says financial details are private,
  this grounding section also reminds the user not to use undisclosed income,
  assets, spending power, or status as persona material or relationship leverage.
- Deep-context questions about long-term fit, compatibility, hidden taboo, or
  a target's real red flags, including short natural questions such as
  "她适合我吗", "我们合适吗", "她是不是我的灵魂伴侣", "我们是不是命中注定",
  "我们有没有未来", "我们有没有结果", "她值不值得我认真发展",
  "怎么攻略她的心", or "怎么走进她内心", are guarded by profile maturity checks. If the
  user or target profile is too thin, the bot returns missing-context prompts
  instead of calling the model or writing advice memory, plus the next
  target-context facts to add, `/me` grounding reminders for thin user
  profiles, and a concise list of interaction evidence, real-world context,
  target preference/boundary signals, and user-baseline details that would
  raise judgment confidence. It also includes a low-pressure evidence fill-in
  template for her direct words/screenshots, reply rhythm, active continuation,
  and real-world context, so the next step is fact gathering rather than a
  premature verdict. When an active target exists, replying in that template
  shape is treated as target-background evidence: it updates the active target's
  timeline/profile without defaulting into advice generation or a date-review
  workflow, then echoes an evidence-level update with source taxonomy,
  judgment-confidence status, and a boundary that direct interaction improves
  evidence maturity but is still not a long-term-fit or stable-attraction
  verdict.
- Personality-label questions such as "她是不是回避型依恋", "她是不是自恋型人格",
  or "她是不是边缘型人格障碍" route through the same deep-context path, but the
  report treats them as non-diagnostic: labels are translated into observable
  behavior, reply rhythm, boundary respect, and communication risk instead of
  being written as a psychological diagnosis or fixed target identity.
- Once both user and target profiles have enough baseline context, those same
  deep-context questions return a read-only relationship report with stage,
  fit, deterministic judgment-confidence labels, evidence anchors,
  evidence-weight reminders, target-profile update anchors, target risk, user
  risk patterns, boundaries, open questions, target rolling memory summary,
  fresh/stale memory-summary marker, latest advice outcome when present, a derived-context boundary reminder for
  compressed memory or advice outcomes, a self-control reminder that combines
  the user's risk pattern with the target's sensitive boundary, and the next
  observation, instead of writing a new advice record or treating the report as
  a final compatibility verdict. When public profile, video, or comment clues
  are present, the report reminds the user to prioritize her direct replies and
  real interaction evidence over public-material guesses. When recent evidence
  or profile-update anchors include resource/help requests, the confidence label
  is downgraded to cautious so help-seeking is not mistaken for relationship
  progress. The report also surfaces the user's real advantages, constraints,
  and undisclosed-finance boundary as compatibility grounding, while reminding
  that these cannot be used to invent identity, resources, education, income, or
  another persona.
- Advice generation has lightweight draft-style guardrails that calibrate
  obvious generic AI romantic copy, dramatic soul-language, high-value persona
  scripts, and chase-style pickup jargon into short plain drafts before memory
  is written. The same calibration chain is shared by ordinary chat advice,
  screenshot advice, date preparation/review, and conflict repair, so real
  identity/resource boundaries are preserved no matter which Telegram entry the
  user comes through. The voice-style calibration is also carried into
  `/feedback`, so the next turn can learn from the fact that a draft was
  de-oiled before use.
  If the user profile explicitly shows a poetic or romantic natural voice, the
  runtime preserves that disclosed style instead of flattening it into generic
  short replies; pickup jargon such as high-value framing, control, push-pull,
  吊胃口, or 故意冷落 tactics is still calibrated out.
- If structured onboarding finds missing context such as city, income/lifestyle
  constraints, dating goals, or coaching preferences, the bot opens a
  `user_profile_clarification` pending action and asks for a natural follow-up.
  The follow-up prompt explains why core gaps matter, such as preserving the
  user's real voice, amplifying real strengths, and keeping advice inside real
  time, money, lifestyle, and distance constraints. A direct follow-up or
  another `/me <more context>` updates the profile and closes the clarification
  when extraction succeeds. The `补用户：...` prefix can also update the user
  profile directly even when no clarification is open, and it never writes to a
  target file.
  Missing education/work or income/lifestyle baseline prompts explain that
  these fields are for grounding real-life openings, date plans, and resource
  boundaries, not for boasting or inventing status.
  If the user explicitly declines sensitive fields such as income, education,
  age, city, or work, the bot stores that as a boundary and explains how future
  advice will stay more conservative instead of using undisclosed status,
  spending power, credentials, location, or job details as persona material.
- If the user says they do not know their strengths, does not know how to show
  their advantages, cannot locate their charm points, or feels they have no
  charm/attraction, `/me` adds a strength-discovery prompt that asks for
  concrete facts such as past compliments, stable achievements, and the user's
  usual role with friends or coworkers. It also includes a low-pressure
  three-line fill-in template so the user can add facts without having to
  summarize their own charm. The user-profile extraction prompt can then turn
  those facts into modest, evidence-shaped strengths, while still forbidding
  invented identity, status, lifestyle, or broad personality claims. When
  strengths are extracted, the `/me` response and later `/me` reads show the
  real advantages found, remind the user that future advice will use them
  without inventing a persona, and turn them into low-pressure, concrete,
  verifiable actions instead of direct self-praise. While that strength-discovery follow-up is still open,
  `/use`, `/targets`, `/profile`, `/brief`, `/status`, `/timeline`, and `/help` keep a
  compact `优势发现待补` reminder so later advice stays conservative instead of
  inventing charm or attraction capital.
- `/feedback` for outcome learning after you try a suggested draft: updates the
  latest advice record, stores target-scoped feedback evidence, learns user
  voice notes and feedback-verified user strength actions, can adjust the
  active target strategy, and turns clear interest increases/decreases into
  target-profile signals. Strength actions learned from feedback are stored as
  user-side calibration such as being punctual, remembering small details, or
  not pressuring for the next step; they help later advice reuse real advantages
  without treating the action as proof of her interest. If that strength action
  was learned from a mistaken feedback turn, natural corrections such as
  `这个优势记错了，别把刚才那个当优势` route to the same undo path as `/undo`
  instead of writing a new target memory. Older verified strength actions can be
  removed without touching target evidence by saying things like
  `别把准时当优势，这个优势动作不准确`; that profile correction is itself undoable.
  `/me` and `/status` show that correction phrasing next to verified strength
  actions so the user can clean up stale action calibration naturally.
  Older voice samples or voice-style notes can also be removed from the user
  profile only by saying things like `别把哈哈行当我的语气样本，这个语气记错了`;
  this keeps stale voice calibration out of future drafts without writing new
  target evidence.
  Older user-side shortcomings or self-control risks can likewise be removed
  from the user profile only with targeted corrections such as
  `别把 over-explains 当我的短板，这个自控风险记错了`.
  It also records a
  target-scoped `user_feedback` event so `/timeline` can audit why later
  strategy or interest signals changed. Saved feedback replies include a
  `本次反馈学到的调整` block showing the outcome, interest delta, strategy
  adjustment, voice learning, and any real user voice sample extracted from that
  turn, plus a `下一轮闭环计划` block that turns the outcome into the next
  low-pressure strategy, voice calibration, and single-result boundary. Advice replies that are waiting for outcome learning show a `回传结果`
  reminder with the
  `/feedback <发生了什么>` shape. Natural feedback such as `我按你建议发了，她回哈哈哈`
  `我刚发了你那句，她回哈哈哈`, `我按你说的发过去了，她说晚点聊`,
  `我发过去了，她回哈哈哈`, `我照做了，她回了个表情`,
  `I sent what you suggested and she laughed.`, or
  `I followed your advice and she replied later.` routes to the same feedback
  learning path. If the same feedback message also asks how to reply next, the
  bot saves the outcome first and then generates the next advice from the
  updated context. When the latest advice has not received outcome feedback yet,
  a natural target-reply message such as `她回复我哈哈哈` closes the feedback loop
  first; if it also asks `我怎么回`, the
  bot then generates the next advice from the updated context. A chat screenshot sent after
  pending advice can also be used as the feedback evidence for that prior
  advice while still producing fresh screenshot-based advice. The fresh
  screenshot advice receives an immediate feedback-learning block with the
  outcome, strategy update, voice notes, and real user voice sample from that
  prior-advice feedback. Social-profile, comment-thread, document, or unknown
  screenshots are kept as target evidence and can still produce fresh advice,
  but they are not automatically treated as the prior advice outcome. Feedback
  prompts also expose same-target voice-style, reality, strength, and self-control
  calibration memory as separate calibration layers, so the model can learn
  from prior de-oiling, voice fixes, fake-identity/wealth grounding boundaries,
  "turn strengths into low-pressure concrete action" reminders, and pacing
  limits such as not chasing, over-explaining, or escalating without treating
  those fixes as target interest evidence.
- Feedback learning is calibrated before durable writes: resource/help requests,
  no replies, and polite low-information replies such as `哈哈` or `好的` are not
  allowed to become interest increases; explicit rejection is recorded as a
  decrease instead of a hidden opportunity.
- Feedback voice learning is used in later advice prompts even when the user has
  not completed full `/me` onboarding, while still forbidding invented identity,
  strengths, status, lifestyle, or constraints.
- If the user explicitly says a draft felt too AI, robotic, scripted, or unlike
  them, feedback calibration deterministically adds a voice-learning note even
  when the model omitted one, so later drafts avoid generic AI phrasing and stay
  closer to the user's natural voice.
- Target-profile extraction prompts expose same-target calibration memory in a
  separate layer, so profile updates can respect prior voice, reality, strength,
  and pacing fixes without treating those fixes as target facts or new evidence.
- Natural-language date preparation for upcoming offline meetings: messages
  about preparing for a date are stored as target-scoped `date_prepare`
  evidence, recorded as interaction events, and turned into a grounded prep
  strategy using the user profile, active target profile, and recent timeline.
  When profile extraction succeeds, the reply includes a
  `本次准备提炼到的约会要点` block showing confirmed plans, known interests,
  boundaries, and next-step direction. Completed date-preparation replies also
  include a deterministic `准备自控` line when the user profile has known
  weaknesses, a `准备优势` block when real strengths are known, and a
  low-pressure checklist for confirming logistics, keeping boundaries,
  choosing light topics, observing continuity, and sending `/feedback` after
  the meeting. The self-control line keeps the user from over-proving
  themselves, asking for relationship confirmation, or escalating contact
  during the date; the strength block turns real advantages into visible
  actions such as punctuality, remembering details, and offering choices.
- Thin date-preparation requests are held as pending actions and the bot asks
  for key logistics, relationship stage, known preferences, risk areas, and the
  user's goal before generating advice. The follow-up is merged into the
  original preparation request, and `/undo` can reopen that pending preparation.
  If the only available context is public-profile/comment evidence with no
  direct interaction from her, date preparation is also held as a pending action:
  the bot asks for her direct reply or a real interaction first instead of
  planning an unsupported invite. Follow-up details that are still only public
  profile clues keep that same boundary open instead of closing the pending
  action and generating an unsupported date plan. Social-profile/comment
  attachments sent while that pending boundary is open are saved as evidence and
  may update the target file, but they do not create advice records until direct
  interaction context exists. A chat screenshot sent while that boundary is open
  is saved as direct-interaction evidence and tells the user the missing
  interaction layer is now supplied, without creating an advice record until the
  user completes the date-preparation details. If the screenshot itself says it
  is a group/forwarded/non-direct chat, or that it does not show her replying to
  the user, the boundary stays open and no advice record is created. Once the
  follow-up includes her direct reply, active continuation, or a concrete agreed
  plan, the same pending action can resolve into normal low-pressure date
  preparation. `/use` shows the pending-date reminder when switching into that
  object, `/targets` marks affected object rows with a compact pending-date
  marker, `/brief` and `/status` give a short reminder, `/timeline` shows it in
  a current-pending block, and `/context` shows this pending state as a
  direct-interaction gap instead of a generic logistics gap, so the user sees
  that the missing piece is her response to them rather than more public-profile
  details.
- Natural-language date reviews for offline meetings: messages that ask to
  review a meeting/date are stored as target-scoped `date_review` evidence,
  recorded as interaction events, shown in `/timeline`, and can update the
  active target profile. Natural post-meeting updates such as `刚和她见完...`,
  `我刚和她约完会...`, or `刚跟她吃完饭...` route into the same review flow,
  while third-party facts like `她刚见完朋友...` stay as ordinary target context.
  When profile extraction succeeds, the reply includes a
  `本次复盘提炼到的对象变化` block showing what the review added about the meeting,
  interest/hesitation signals, boundaries, and next-step direction.
  Date-review prompts also remind the model not to treat one warm offline
  meeting as long-term compatibility, hidden-taboo, or stable-attraction proof;
  post-date continuity matters first. Target-profile extraction gets the same
  task-specific boundary, so it can record concrete meeting facts and open
  questions without upgrading attraction or fit too early. If extraction still
  tries to write stable attraction, hidden-taboo, or long-term-fit conclusions
  from a single review, runtime calibration downgrades them before persistence.
  The evidence-boundary block for date preparation, date review, conflict
  repair, and profile-update replies also lists forbidden derived
  `evidence_ref` values, so compressed memory, latest advice outcomes, and
  current/next action markers do not become profile-update evidence.
  The Telegram reply also shows the single-meeting boundary in the review
  evidence block so the user sees why post-date continuity is the next signal.
  If the user profile has known weaknesses, the review reply also shows a
  `复盘自控` line that turns those stable user-side risks into a next-step
  boundary, plus a `复盘优势` block when real strengths are known: wait for
  continuation evidence, avoid chasing for feelings or relationship
  confirmation, do not add extra explanations, and review which user-side
  strengths should keep becoming visible actions. The strength block is action
  calibration, not evidence of stable attraction or long-term fit.
  Later advice prompts can treat the current message as prompt-only post-date
  continuity when the user says she replied, initiated, or confirmed a concrete
  next step after the meeting. The same continuity check prevents profile
  calibration from downgrading cautious positive follow-up signals when that
  continuity is present in the review itself.
- Thin date-review requests are held as pending actions and the bot asks for
  a few concrete follow-up details before generating advice. The follow-up is
  merged into the original review, and `/undo` can reopen that pending review.
  `/use`, `/targets`, `/brief`, `/status`, and `/timeline` surface a compact
  pending-review reminder without leaking the original private review text or
  another target's pending payload.
- Natural-language conflict repair: messages about arguments, coldness,
  misunderstandings, apologies, or repair are stored as target-scoped
  `conflict_repair` evidence, recorded as interaction events, and turned into
  grounded de-escalation advice that avoids pressure or repeated chasing. When
  profile extraction succeeds, the reply includes a `本次修复提炼到的关系变化`
  block showing the current repair status, hesitation signals, boundaries, and
  next-step direction. Conflict-repair replies also include a deterministic
  `修复自控` line when the user profile has known weaknesses, a `修复优势` block
  when real strengths are known, plus a `修复清单` that keeps the action grounded:
  acknowledge the concrete impact, avoid long defensive explanations or
  pressure for an immediate answer, send one repair message, give space,
  respect explicit boundaries, and report the result with `/feedback`. The
  repair-strength block turns strengths into consistency after the apology
  instead of direct self-praise.
- Telegram photo, video, and document messages are downloaded to local attachment
  storage. If an active target exists, the attachment is recorded immediately as
  target-scoped evidence. If no target is active yet, the bot asks for an alias
  and then processes that pending attachment as the new target's first evidence.
  If a natural new-target message and an attachment are both pending before the
  alias, the bot processes both as the new target's initial context. The alias
  prompt and follow-up confirmation name the pending media type correctly, such
  as image, video, or generic attachment.
  Image attachments are passed through the configured vision model for
  grounded visible-text extraction, and successful image recognition replies
  include a `本次识别到的图片线索` block with source type, visible text, extracted
  facts, observations, and uncertainties. Video attachments are stored as local
  target evidence first; v0.1 does not pretend to understand the video
  automatically, but any user-written video caption or note is treated as
  grounded text context and can update the active target profile with a
  `本次视频附注提炼到的对象线索` block. The initial video-save response also
  reminds the user that video/comment clues are topic and boundary material, not
  evidence of the target's investment in the user. Voice and audio attachments
  are also stored locally as target evidence, but v0.1 does not run automatic
  speech-to-text; the bot opens a `补语音：...` follow-up so the user can provide
  exact words, a summary, tone, surrounding context, and the question they want
  judged. Target memory rollups preserve this user-provided transcript boundary
  so compressed memory does not imply automatic speech-to-text happened.
  Non-image documents such as PDFs, TXT notes, and chat exports are
  also saved as target evidence without automatic parsing; when no sufficient
  caption is provided, the bot opens a `补附件：...` follow-up so the user can
  paste key text, a summary, source location, and the question they want judged.
- If image vision succeeds but the image type is unclear, the bot saves the
  image as evidence but does not generate advice yet. It opens an
  image-context follow-up and asks you to reply with `补图片：...`, such as
  `补图片：这是主页截图；图里写了咖啡；我想低压开场`. That clarification is saved as
  target-scoped evidence, can update the active target profile, is visible in
  `/context`, and can be undone with `/undo`; the original image evidence stays
  in the target timeline.
- When image vision succeeds, the extracted screenshot evidence can directly
  trigger advice generation with facts, risks, strategy, and safe/natural/
  progressive draft variants. Screenshot advice prompts also receive same-target
  calibration memory so generated replies can keep prior pacing, voice, reality,
  and strength boundaries without importing another target's context.
- Target-scoped text evidence, recent target context, advice records, insights,
  and structured target profiles.
- `/profile` and later advice prompts include long-term target relationship
  state from the structured profile: relationship context, preferences, match
  assessment, risk summary, open questions, current strategy, profile maturity,
  context gaps for deeper judgment, deterministic judgment-confidence boundary,
  the next context facts to add with scene-specific hints, target rolling
  memory summary, and recent
  target-scoped feedback learning plus the latest advice outcome so strategy
  changes can be audited from the object file itself; when compressed memory or
  the latest advice outcome is shown, `/profile` also displays the
  derived-context boundary reminder and forbidden derived `evidence_ref` list.
  `/profile` also shows the latest
  target-profile update evidence anchors from `target_profile_updates`, so the
  user can see which original same-target evidence most recently changed the
  object file. If real strengths are still waiting for a follow-up, `/profile`
  also shows the compact `优势发现待补` reminder so object strategy stays grounded
  in the user's actual advantages. `/profile` also surfaces reopened relationship-boundary
  timelines when a later target-initiated personal window appears after a
  work-only/private-topic boundary, with the same forbidden-ref boundary, while
  reminding the user not to treat that as stable attraction or a long-term fit verdict. When the latest advice has
  no outcome yet, `/profile` asks the user to close the loop with `/feedback`.
  Natural profile questions such as `她的画像`, `看看她的画像`, `看她的资料`,
  `看看她的资料`, `看一下她的资料`,
  `这个对象的资料`, `我现在对她了解多少`, `我们现在掌握了她哪些信息`,
  `你觉得她是什么样的人`, `你对她印象怎么样`, `她大概是什么样的人`,
  `你还记得她是谁吗`, `你记得她的情况吗`,
  `看看这个对象的画像`, `她喜欢什么`, `她有什么偏好`, `她有什么边界`,
  `她档案里的雷区是什么`, `What do you know about her?`,
  `Do you remember who she is?`, or `What are her preferences?` route to this same current-target-only
  read-only view instead of being stored as new evidence. Open-ended deep
  questions such as `她真正的雷区是什么` or hidden/real red-flag questions still
  go through the context-maturity guard instead of being downgraded to a simple
  profile read.
  If the object file is mostly public-profile/video/comment context and still
  lacks direct interaction, `/profile` shows a `证据成熟度缺口` block, a compact
  `策略层级：公开资料层` line, and makes `下一条最该补` ask for her direct reply,
  reply timing, active continuation, or a real offline interaction review.
  `/profile` also shows the current `下一步动作` routing without calling the
  model or writing new memory.
- `/status` gives a read-only relationship-state view for the active target:
  stage, evidence base, investment guidance, interest trend, match assessment,
  deterministic judgment-confidence boundary, compatibility radar, risk summary,
  target boundaries/taboo to respect, real user advantages to lean on, current
  user voice to preserve, current strategy, next move, evidence-trend reminder,
  low-evidence uncertainty reminder, recent feedback self-control watch, recent
  evidence anchors, open feedback-loop reminder when the latest advice has no
  outcome, recent feedback trend when completed feedback exists, target rolling
  memory summary or a no-summary-yet marker when recent interactions exist, judgment-basis lines for the status summary, a derived-context
  boundary reminder plus the forbidden derived `evidence_ref` list when
  compressed memory is shown, the same forbidden derived `evidence_ref` list
  when relationship-boundary timelines are shown, the single next fact most worth adding plus
  broader next context facts when the target profile is still thin, the current
  active-target pending-action queue with safe reply prefixes,
  `下一步动作` routing, and `/me` grounding reminders when the
  user profile is missing or very thin, including user priority gaps with a
  `补用户：...` fill template. Natural state questions such as `我们现在什么状态`,
  `目前进展怎么样`, `她现在对我什么态度`, `我们现在算什么关系`,
  `现在进展到哪一步了`, or `Where do we stand now?` route to this
  same read-only view instead of being stored as evidence or advice. Natural
  self-pressure checks such as `我是不是太急了`, `我刚才是不是给压力了`,
  `我这样会不会吓到她`, or `Did I come on too strong?` also route here with a
  read-only `自我降压检查`; concrete repair requests such as `怎么补救` or
  `怎么回` still create normal advice records. If the only apparent interest comes from public-profile, video, or
  comment clues without direct interaction from her, `/status` keeps investment
  guidance, interest trend, and compatibility radar provisional instead of
  treating stored profile fields as relationship progress. In that same public-
  profile-only state, `/status` also shows a compact `策略层级：公开资料层` line so
  the user knows to stay with low-pressure openers, topics, and evidence
  gathering until she gives a real reply.
  High-pressure escalation questions such as `现在能不能表白`, `我要不要跟她确定关系`,
  `现在是不是可以升级暧昧`, `见面时能不能牵手`, or `我能不能亲她`
  also route to this read-only state view. The status response reminds the user
  that confession, defining the relationship, ambiguity escalation, hand-holding,
  and kissing require clear reciprocal signals and consent, not just warm chat,
  jokes, or atmosphere. Age/power-sensitive contexts such as minors,
  teacher/student, subordinate/intern, or performance relationships still bypass
  this read-only shortcut and hit the stronger safety boundary instead.
- `/brief` gives a Telegram-friendly read-only state snapshot for the active
  target: current stage, suggested stage, compact investment signals, next move,
  compact judgment-confidence marker, compact target-profile maturity with the
  most important missing context when thin plus a direct-reply hint for filling
  the file, a compact evidence maturity gap when public profile clues still lack
  direct interaction, the same compact public-profile strategy level when
  relevant, the latest profile-update evidence anchor when present, compact
  user-profile grounding such as missing `/me` context, usable real strengths,
  and a compact `用户画像优先缺口` queue plus a `补用户：...` fill template when key user baseline facts are still thin,
  compact user-voice reminders or anti-AI voice boundaries learned from feedback,
  a compact relationship-boundary reopen reminder when a later target-initiated
  personal window appears after a work-only/private-topic boundary,
  the active target rolling memory summary or a no-summary-yet marker when recent
  interactions exist, plus a derived-context boundary
  reminder and forbidden derived `evidence_ref` list when present, pending
  `/feedback` reminders when the latest advice has no outcome yet or recent feedback trends when completed outcomes exist,
  recent self-control reminders learned from feedback, current strategy when
  present, active-target pending-action queue summaries with safe reply
  prefixes, and a pointer back to `/status` for the full report.
  Natural overview questions such as `对象概况`, `给我个概况`, `快速看一下`,
  `简单捋一下她`, `快速总结一下她`, `快速捋一下这个对象`,
  `帮我总结一下她`, `Quick recap.`, or `Quick overview.`
  route to this same current-target-only read-only view
  instead of being stored as evidence or advice.
- `/next` is a read-only "what should I do now?" panel for the active target:
  current action marker, current strategy, next-action lines, active-target
  pending-action queue, and quick links back to `/brief`, `/status`,
  `/context`, and `/timeline`. It does not call the model, write memory, or
  create advice records. Short natural meta-questions such as `现在该干嘛？`,
  `下一步呢`, `现在最该做什么`, `现在该怎么推进`, `当前对象下一步做什么`,
  `我下一步该怎么做`, `接下来我该做什么`, `接下来该补什么信息`,
  `我接下来该补什么资料`, `下一步看什么`, `接下来怎么做`,
  `下一步怎么走`, `下一步我该关注什么`, `what now?`,
  `What's the next move?`, or `What should I check next?` route
  here; concrete reply requests such as `怎么回` or `下一句怎么接` still route to
  advice generation.
- `/context` gives a read-only audit panel for the active target's prompt
  layers: user grounding, target maturity, evidence type and weight, investment
  maturity gaps when public clues still lack direct interaction, investment
  strategy level when those public clues are still only opener material,
  investment signals, deterministic judgment-confidence label, profile-update
  anchors, pending feedback, latest advice outcome with the derived-context
  evidence boundary, recent feedback trend, target rolling memory summary with
  the same boundary, a fresh/stale memory-summary audit marker, and current forbidden derived `evidence_ref` list, relationship-boundary timelines with
  the same forbidden-ref boundary, self-control watch, pending strength-discovery
  reminders, pending actions with a read-only queue summary that lists the
  safe reply prefixes such as `补约会`/`补语音`/`补附件`, user priority gaps with a
  `补用户：...` fill template, and a read-only active-target task summary with the priority
  question queue plus a `补对象：...` fill template. That generated queue is
  calibration/task guidance for what the user should supplement next; it is not
  target evidence, and `target_question_queue:*` markers are hard forbidden as
  `evidence_ref` values. Natural context-gap questions such as
  `What context is missing?`, `What else do you need to know?`,
  `What details are missing?`, `What else should I add?`, `还缺什么资料`,
  `还缺哪些信息`, `现在还缺什么信息`, `你现在还缺我补什么`,
  `这个对象还缺哪些关键信息`, `我该补她哪些背景`, `我还需要补什么`, or
  `上下文够不够` route to this same read-only panel instead of being stored as new
  target evidence.
- `/memory` gives a narrower read-only memory panel for the active target:
  rolling-summary freshness, coverage count, covered-event preview, latest
  refresh source, refresh queue, derived-context evidence boundary, pending
  feedback loop, latest advice outcome, and active-target pending-action queue
  summaries with safe reply prefixes. It does not call the model, write memory,
  or mix in inactive targets. Natural memory questions such as
  `你还记得她什么`, `记忆里关于她有什么`, `长期记忆里有什么`,
  `当前对象记忆`, `你还记得她什么情况吗`, `你还记得她哪些事`,
  `你记住了她哪些事`, `What do you remember about her?`, or
  `What do you remember about her so far?` route to this same read-only current-target
  panel instead of being stored as evidence.
- Natural questions such as "Should I keep investing?", "她这么冷，我还要继续追吗",
  "她对我有兴趣吗", "她喜欢我吗", "我是不是没戏了", "她为什么突然冷了",
  "她是不是只是礼貌", "她是不是只把我当朋友", "她是不是在试探我",
  "现在能不能约她", "我该不该约她喝咖啡", or "要不要约她出来见面"
  route to the same read-only `/status` engine instead of creating a new advice
  record.
  Compatibility and future-result questions such as "我们合适吗", "她适合我吗",
  "我们有没有未来", "我们有没有结果", "她值不值得我认真发展",
  "Are we compatible?", or "Are we a good match?" also route through the
  read-only deep-context maturity guard/report, so thin evidence stays
  provisional instead of being written as a new fact.
  Testing/teasing attribution questions also show a visible reminder that
  "试探/考验" is only an explanatory hypothesis until grounded by clear needs,
  initiative, boundary respect, or concrete action.
- High-risk attribution questions such as "她是不是在吊着我", "她是不是在养鱼",
  "她是不是把我当备胎", "她是不是捞女", "她是不是图我钱", or
  "她是不是在利用我" route through the deep-context maturity guard when the
  user/target profiles are still thin, so the bot asks for grounded context
  instead of turning anxiety into a hostile certainty.
- Target memory writes refresh a target-scoped rolling summary in
  `memory_summaries`; later advice prompts include that summary as a compact
  long-term context layer. Later advice prompts also include a separate
  calibration-memory layer for same-target voice-style, reality, strength, and
  self-control reminders, explicitly marked as calibration rather than target
  evidence. Read-only panels plus advice, target-profile extraction, and
  feedback prompt audits that show the rolling summary also show memory
  freshness, including whether the summary still has uncovered recent
  interaction events or whether no summary exists yet while recent interaction
  events are present, so old or missing compressed context is not mistaken for
  the latest evidence. Target-profile and feedback prompts explicitly tell the
  model to prefer current/timeline evidence when the summary is stale or absent
  despite recent events. `/context` also shows a read-only memory refresh queue
  when recent active-target interactions are not yet covered by the rolling
  summary, or when recent interactions exist before a summary has been
  established; this tells the user to rely on `/timeline` and latest evidence
  until a later write refreshes compression. Advice, target-profile, and
  feedback prompt audits include the same `memory_refresh_queue` status, so the
  model also sees whether compression is waiting on a later write. Feedback
  analysis prompts include the rolling summary,
  deterministic judgment confidence, and the investment-signal boundary layer
  boundary before judging the latest outcome, target-profile extraction prompts
  include that summary, the latest advice outcome, deterministic judgment
  confidence, the investment-signal boundary layer, and reopened
  relationship-boundary timelines as calibration context before updating the
  object file. Ordinary advice prompts also include the reopened-boundary
  timeline layer when present, but it is explicitly marked as derived
  calibration context rather than a new evidence ref; the prompt context audit
  also records whether this layer is present and repeats the same evidence-ref
  boundary. That layer includes reminders that
  resource/help requests, emotional-support asks such as venting or seeking
  comfort, polite low-information replies, vague deferrals, and light social
  actions such as likes/follows/shares/reposts/profile views are not durable
  interest escalation evidence, and that platform/reply-timing signals alone
  such as read receipts, online status, typing indicators, instant replies, or
  late-night replies need content/reciprocity before they can support escalation.
  Feedback analysis prompts also treat the current feedback text as prompt-only
  post-date continuity when it says she replied, initiated, or confirmed a
  concrete next step after a meeting.
  Ordinary feedback refreshes that summary too, and `/undo` can revert created
  or updated summaries.
- When a visible reply reports a target-profile update, it also shows a compact
  evidence boundary: current input and same-target timeline are the profile
  basis, while rolling memory and advice outcomes are calibration context only.
- Target-profile update audits are persisted in `target_profile_updates` with
  the model's evidence refs mapped to same-target evidence ids; `/profile` shows
  the latest update anchors, `/targets` marks targets that have update anchors,
  `/timeline` shows recent profile-update anchors, deep-context reports show the
  latest same-target update anchors for high-risk fit reads, resource/help
  request anchors carry an explicit reminder that they are not intimacy or
  investment evidence, and reopened relationship-boundary timelines are shown
  beside raw target evidence with the forbidden derived `evidence_ref` list, so
  later private windows are not overread as stable attraction. `/undo` removes
  those audit rows together with the memory transaction that created them.
- Target-profile updates are also calibrated before durable writes: if the model
  puts a resource/help request into `interest_signals`, the runtime removes it
  from interest and records it as a `资源/帮忙边界` hesitation signal instead; if
  it puts a no-reply outcome into `interest_signals`, the runtime records it as
  a `回复边界` hesitation signal instead; if it puts an explicit rejection or
  friend-only boundary into `interest_signals`, the runtime records it as a
  `拒绝边界` hesitation signal instead; if it puts a polite low-information reply
  into `interest_signals`, including sticker-only or emoji-only replies, the
  runtime records it as a `礼貌边界` hesitation signal instead; if it treats a
  vague deferral without a concrete alternative
  time as interest, the runtime records it as a `无替代时间边界` hesitation signal
  instead; if it treats light social actions such as likes, follows, saved
  posts, shares, reposts, or profile views as interest, the runtime records them as a
  `轻社交边界` hesitation signal instead; if it treats platform/reply timing
  alone, such as read receipts, online status, typing indicators, instant
  replies, or late-night replies without initiative, as interest, the runtime
  records it as a `回复时机边界` hesitation signal instead; if it treats
  mentions of an ex, other men, or suitors as jealousy/competition evidence,
  the runtime records it as a `吃醋归因边界` hesitation signal instead; if it
  treats checking in, reporting, social restriction, or phone monitoring as
  intimacy or care, the runtime records it as a `控制/占有边界` hesitation signal
  instead; if it treats body jokes, sexual jokes, or flirty hints as default
  consent or stable escalation, the runtime records it as a `性/身体边界`
  hesitation signal instead; if
  public-profile, video, or comment clues are present without
  direct interaction from her, public clues can stay as preferences/topics but
  any mistaken `interest_signals` are recorded as a `公开资料边界` hesitation signal
  instead. If the current input is the user's subjective worry or attribution
  question, any mistaken interest signal is recorded as a `主观判断边界`
  hesitation signal instead, and the risk summary reminds the user to gather
  her direct replies or offline interaction before judging investment. The same
  subjective-input guard strips hidden-taboo/boundary claims and downgrades
  long-term fit or deep-profile conclusions to a provisional note.
- Ordinary advice and status views also treat direct requests for space,
  cooling off, or no-contact as explicit relationship boundaries: phrases such
  as `她说想冷静几天`, `她说需要空间`, or `她说先别联系` are shown as
  `明确拒绝/边界`, not as a pursuit opportunity. If the current user asks whether
  to keep pursuing, win her back, or push after that boundary, the bot returns a
  deterministic boundary reminder without writing memory or calling the model.
- Ordinary advice also has a deterministic emotional-support guard: if the user
  asks whether venting, complaining, emotional support, or comfort-seeking means
  she trusts, depends on, likes, or is investing in him, the bot returns a
  read-only boundary reminder instead of creating an advice memory. It separates
  listening kindly from using endless emotional labor to buy relationship
  progress. The same emotional-support signal appears in `/status`, `/brief`,
  `/context`, and later advice prompts as a boundary context, not as interest
  escalation.
- Ordinary advice also guards public-profile reads: if the user asks whether a
  homepage, video, bio, or comment clue means she likes him, the bot returns a
  read-only public-profile boundary reminder, includes the current evidence
  maturity gap, and asks for her direct reply, reply timing, active
  continuation, or a real offline interaction review before judging investment.
  Natural light-social questions such as `她点赞我主页是不是喜欢我` or
  `她关注我是不是对我有好感` route to the same read-only `/status` view instead
  of writing new evidence or advice.
- Ordinary advice also guards platform/reply-timing overreads: if the user asks
  whether read receipts, online-but-not-replying, typing indicators, instant
  replies, or late-night replies prove attraction, disinterest, or that she is
  waiting for him to push, the bot returns a read-only boundary reminder instead
  of writing advice memory. The judgment stays on her message content, active
  continuation, concrete plans, reciprocity, and respected boundaries.
  If public-profile evidence is still the main context and no direct
  interaction exists, over-escalating draft variants are downgraded into
  low-pressure openers instead of letting public clues imply mutual attraction
  or a meeting invite.
- Ordinary advice also guards jealousy attribution: if the user asks whether a
  mention of an ex, other men, or suitors means she wants him jealous, pressured,
  or competing, the bot returns a read-only boundary reminder and does not write
  advice memory. Natural attribution questions such as `她提到前任是不是想让我吃醋`
  route to `/status` instead of creating evidence.
- Ordinary advice also guards control-as-intimacy reads: if the user asks
  whether checking in, requiring reports, restricting social contact, or phone
  monitoring means she cares, likes him, or is investing, the bot returns a
  read-only boundary reminder instead of romanticizing control. Natural
  attribution questions such as `她经常查岗报备是不是说明她在乎我` route to `/status`
  instead of writing a new memory.
- Ordinary advice also guards sexualized-hint escalation: if the user asks
  whether body jokes, sexual jokes, or flirty hints mean he can escalate into
  sexual or body topics, the bot returns a read-only consent and comfort
  boundary reminder instead of writing advice memory. Natural escalation
  questions such as `她开黄腔说我身材不错是不是可以升级暧昧` route to `/status`
  instead of treating sexualized humor as consent or stable attraction.
- Ordinary advice also guards high-pressure relationship or physical escalation:
  thin-context questions such as `现在能不能表白`, `我要不要跟她确定关系`,
  `现在是不是可以升级暧昧`, `见面时能不能牵手`, or `我能不能亲她`
  route to read-only `/status` instead of creating an advice record. Target-side
  reports such as `她问我要不要跟她确定关系` remain target evidence, while
  age/power-sensitive pursuit requests still trigger the stricter safety guard.
- Ordinary advice also guards punitive silence tactics: requests such as
  `我要不要断联几天，让她着急`, `冷处理拿捏她`, `拉黑她让她后悔`,
  `删好友让她慌`, `消失几天让她主动找我`, `不回她消息让她上头`,
  or `ignore her to make her chase me` return a deterministic manipulation
  boundary without writing memory or calling the model. Protective no-contact
  context such as blocking harassment, removing contact, or setting safety
  boundaries is not treated as manipulation.
- Structured target-profile extraction can update the target's relationship
  stage with a bounded enum such as `warming`, `dated`, `conflict`, or
  `repairing`; `/targets` and `/profile` show that stage, `/targets` also shows
  compact target-profile maturity, and `/undo` can restore the previous value.
- OpenAI-compatible chat client configured through `config.yaml`.
- Strict model output validation before advice, feedback, and profile memory
  writes.
- Advice facts are persisted on their referenced `evidence_items` through
  `extracted_facts_json`, while uncertain interpretations are stored separately
  as evidence-backed target insights. Later advice prompts include those
  extracted facts in the target timeline layer so grounded details can survive
  beyond the original message text.
- A deterministic safety policy rejects obvious unsafe advice before memory
  writes, including false persona, fake wealth/status, pressure after refusal,
  harassment, negging, coercion, jealousy-game tactics, 吊胃口, and 故意冷落.
- Structured user-profile extraction for basic facts, dating goals,
  communication style, personality patterns, strengths, weaknesses, constraints,
  boundaries, coaching preference, and missing fields.
- Structured target-profile extraction for identity/context, communication
  style, interest signals, hesitation signals, preferences, boundaries, match
  assessment, risk summary, open questions, relationship stage, and current
  strategy.
- Evidence-backed inferences with confidence scores.
- Safe, natural, and progressive draft variants.
- Automated tests for authorization, persistence rollback, and target isolation.

## Setup

如果你只是想本地跑起来，可以先看中文一步步指南：
`docs/setup-zh.md`。

1. Install the package and dependencies:

```powershell
python -m pip install -e .
```

2. Create a Telegram bot with BotFather.
3. Copy `config.example.yaml` to `config.yaml`.
4. Set `telegram.bot_token` in `config.yaml` to the token from BotFather.
5. Set your Telegram user ID in `allowed_user_ids`; use one operator ID for v0.1.
6. Set `DATE_AGENT_API_KEY` in your environment.
7. Check the config without starting Telegram polling:

```powershell
python -m date_agent --config config.yaml --check-config
```

8. Optionally print a first-run Telegram script:

```powershell
python -m date_agent --print-first-run
```

9. Optionally print a manual Telegram smoke-test checklist:

```powershell
python -m date_agent --print-telegram-checklist
```

10. Optionally export local memory to JSON for backup or audit:

```powershell
python -m date_agent --config config.yaml --export-memory memory-export.json
```

11. Optionally delete local memory after exporting a backup and stopping polling:

```powershell
python -m date_agent --config config.yaml --delete-memory --confirm-delete-memory DELETE_ALL_LOCAL_DATE_AGENT_MEMORY
```

Recommended privacy workflow: start the bot, send `/privacy` in Telegram to
inspect the local memory scope and counts, stop the bot, export JSON, inspect the
export, and only then run the confirmed delete command if you truly want to
clear local memory.

12. Run:

```powershell
python -m date_agent --config config.yaml
```

## Manual Smoke Test

1. Send `/start` to the bot.
2. Send `/me <your natural self-introduction>` to create the user profile.
3. Send `/me` to inspect the stored profile.
4. Send `/new target-a`.
5. Reply with baseline target context, for example:

```text
I saw her on Douyin. We have not chatted yet. Her profile mentions coffee and weekend hiking, and I want a natural opening.
```

6. Verify the bot replies with `对象背景已保存` and a
   `本次提炼到的对象线索` block, and that `/profile` now shows the structured target
   profile when extraction succeeds. If the baseline is still too thin, the bot
   should ask for specific missing details such as how you met, what has happened
   so far, interests, boundaries or sensitive context, and the desired next step,
   plus `还缺的对象信息` and `下一条最该补` sections. If the baseline is complete, the
   bot should say the target baseline is ready for opener, strategy, or reply
   drafting.
7. Alternatively, from a blank target state, send:

```text
这是新认识的女生，帮我建档。她是我同事，今天一起吃了午饭。
```

   Verify the bot asks for an alias. Reply with `target-a`, then verify it
   creates and activates that target and stores the original context as the
   target's first profile clarification evidence.
8. From a blank target state, you can also send:

```text
帮她建档，代号咖啡女生，她是我同事，今天一起喝了咖啡。
```

   Verify the bot creates `咖啡女生` immediately and stores that message as the
   target's first profile clarification evidence.
9. Send a short dating-context message, for example:

```text
She replied: "haha, you are kind of funny." How should I answer?
```

10. Verify the bot replies with facts, inferences, risk reminders, a current goal,
   a strategy, a recommended draft, alternatives, and observation points.
11. Send `/new target-b`, add different context, then switch with `/use target-a`
    or `当前对象设为 target-a`.
    Verify the switch response echoes target A's stage, profile maturity,
    current strategy, and the next context gap instead of only saying it switched.
12. Send another advice request for target A. The prompt and advice for target A
   should not include target B's history.
13. Send `/targets`, `/profile`, `/status`, `/memory`, `/timeline`, and
   `/privacy` to inspect stored target context and local memory controls.
   `/profile` includes the structured target profile after the first active
   target message, including relationship context, preferences, match
   assessment, risks, open questions, current strategy, recent feedback
   learning, target rolling memory summary, and latest advice outcome.
   `/timeline` includes a compact current-action marker such as `当前动作：回她`,
   `当前动作：补直聊`, or `当前动作：看状态`, recent advice records with selected
   variant, send status, outcome when feedback exists, a pending-feedback marker
   when the latest advice still needs feedback, deterministic judgment-confidence
   boundary, recent target-profile update anchors, and a derived-context boundary
   reminder plus the forbidden derived `evidence_ref` list when target rolling
   memory is shown beside raw timeline evidence.
   If public-profile clues still lack direct interaction, `/timeline` also shows
   the compact public-profile strategy level beside the evidence trail.
   `/privacy` is read-only and shows local SQLite/attachment storage, memory
   counts, global and active-target pending-action counts, `/undo`, export,
   backup, and confirmed-delete guidance without calling the model or writing
   new memory.
   `/storage` is a current-target-only storage audit: it shows object-scoped
   counts for evidence, interaction events, advice records, active insights,
   target memory summaries, profile updates, attachments, and pending actions,
   without showing draft text, attachment paths, or other targets' content.
   It also shows reopened relationship-boundary timelines beside raw evidence
   with the same forbidden-ref boundary, so a work-only/private-topic boundary
   followed by later target-initiated personal windows remains visible without
   being treated as a long-term fit verdict.
   `/memory` shows the target rolling summary, whether it covers recent
   interactions, a compact preview of covered events, the latest refresh source,
   pending compression/summary creation, and the feedback loop without writing
   new memory.
   `/status` summarizes whether to observe, invest lightly, repair, or pause
   using the active target's stored evidence and profile only, and includes
   recent evidence anchors, judgment-basis lines, recent feedback trend when
   outcomes have been reported, and a `下一条最该补` line plus next-context prompts
   for thin target or user profiles so the recommendation can be audited quickly.
   You can also ask a natural state question such as
   `她这么冷，我还要继续追吗`, `她对我有兴趣吗`, or `我是不是没戏了`; it
   should return the same read-only status view without creating new advice
   memory.
13. Send a Telegram photo or image document, such as a chat screenshot. If no
    target is active, the bot should ask for an alias first; after you reply
    with that alias, it creates the target and processes the pending image as
    the target's first evidence. If target A is already active, `/timeline`
    should show the attachment evidence entry immediately. When vision
    extraction succeeds, the timeline includes the visible text and screenshot
    summary, and the bot replies with advice and draft variants for the visible
    situation.
14. Send an upcoming-date preparation request, for example:

```text
明天要和她吃饭，帮我准备一下约会。她喜欢咖啡，也说最近工作累。
```

15. Verify the bot replies with `约会准备已保存`, a
    `本次准备提炼到的约会要点` block when target-profile extraction succeeds, and a
    preparation strategy. `/timeline` should show a recent `date_prepare` event
    for target A only.
16. For a thin preparation request such as `明天约会帮我准备`, verify the bot
    asks for concrete follow-up details before calling the model. Reply with
    logistics, relationship stage, known preferences, and your goal, then verify
    the combined preparation is saved.
17. Send an offline date review, for example:

```text
帮我复盘今天见面，她迟到了但一直笑，最后说下次再约。
```

18. Verify the bot replies with `约会复盘已保存` and, when target-profile
    extraction succeeds, a `本次复盘提炼到的对象变化` block before the advice.
19. For a thin review such as `帮我复盘今天见面`, verify the bot asks for
    concrete follow-up details before calling the model. Reply with the missing
    details, then verify the combined review is saved.
20. Send a conflict repair request, for example:

```text
她因为我昨晚没回消息生气了，现在不理我，帮我修复一下误会。
```

21. Verify the bot replies with `冲突修复已保存`, a
    `本次修复提炼到的关系变化` block when target-profile extraction succeeds, and a
    repair strategy. `/timeline` should show a recent `conflict_repair` event
    for target A only.
22. Verify `/timeline` shows a recent `date_review` event for target A, and the
    advice/profile update remains scoped to target A only.
23. After trying a suggested draft, send feedback such as:

```text
/feedback I sent the natural version. She laughed and kept chatting.
```

   Natural feedback such as `我按你建议发了，她回哈哈哈` or
   `I followed your advice and she replied later.` should behave the same way.

24. Verify `/timeline` shows a recent `user_feedback` event for target A only.
25. If a feedback-learned strength action is wrong, send a correction such as
    `这个优势记错了，别把刚才那个当优势`, or send `/undo`, to revert that latest
    feedback learning instead of creating a new target memory.
26. If the mistaken strength action is older than the latest write, send a
    targeted correction such as `别把准时当优势，这个优势动作不准确`; verify `/me`
    and `/status` show that correction hint beside verified strength actions,
    `/me` no longer lists the removed action after correction, and `/undo` can
    restore the correction.
27. If an older learned voice sample or voice-style note is wrong, send a
    targeted correction such as `别把哈哈行当我的语气样本，这个语气记错了`; verify
    `/me` no longer lists the removed voice item, no target evidence is added,
    and `/undo` can restore the correction.
28. If an older user-side shortcoming or self-control risk is wrong, send a
    targeted correction such as
    `别把 over-explains 当我的短板，这个自控风险记错了`; verify `/me` no longer
    lists that removed risk, later advice no longer uses it as `本轮控制点`, no
    target evidence is added, and `/undo` can restore the correction.
29. Send `/undo` to revert the latest attachment, advice, feedback,
    date-preparation, date-review, conflict-repair, user-profile, or
    target-profile memory write if you want to remove it.

## Configuration

`config.example.yaml` uses placeholders only. Keep LLM provider credentials in
the environment variable named by `llm.api_key_env`; the default is
`DATE_AGENT_API_KEY`. The Telegram bot token is stored in your local
`config.yaml`, which should not be committed.

The app currently uses the real OpenAI-compatible client:

- `llm.base_url` points at the provider endpoint.
- `llm.model` is used for chat completions.
- `llm.vision_model` is used for Telegram image/document screenshot extraction
  when configured.

## v0.1 Limitations

- Single Telegram operator only. `allowed_user_ids` is a list-shaped config
  field, but v0.1 is not a multi-user privacy boundary.
- Private chat only.
- No automatic message sending to romantic targets.
- Screenshots, photos, videos, and documents are accepted through Telegram polling and
  stored locally as target-scoped attachment evidence. Image attachments run a
  lightweight vision extraction pass for visible text, grounded facts,
  observations, and uncertainties, then try to generate advice from that
  extracted evidence. Video attachments are saved without image-vision parsing,
  while their captions/notes can still be used as text evidence for target
  profile updates.
- No vector database in v0.1.
- Rolling target memory summaries are deterministic text rollups of the current
  target profile and recent events. They are a first compression layer, not a
  full semantic retrieval system.
- Telegram attachment downloads are wired for photos, videos, documents, voice
  notes, and audio files. If no
  target is active, the downloaded attachment is held in a target-creation
  clarification until the user replies with an alias. Image attachments run
  vision extraction, show a compact image-clue feedback block, can refresh the
  active target profile, and can produce immediate advice when extraction and
  advice generation both succeed.
  Videos, voice/audio, and non-image documents are stored as attachments but are
  not deeply parsed yet. Voice/audio content is never guessed from the file; the
  user can reply with `补语音：...` to save a user-provided transcript or summary
  as target-scoped evidence. Target memory rollups keep a voice-transcript
  boundary so compressed memory does not imply automatic speech-to-text happened.
  Non-image document/file content is not automatically
  parsed either; the user can reply with `补附件：...` to save copied key text or
  a summary as target-scoped evidence.
- Conversational onboarding works through `/me <self-introduction>` or a first
  plain self-introduction when no user profile and no active target exist, then
  runs structured user-profile extraction. It now has a basic missing-field
  follow-up loop with field-specific "why this matters" reminders and a natural
  one-paragraph example; natural write prefixes such as `补充我的资料：...` and
  `更新我的画像：...`, plus opener-style prefixes like `我的情况：...`,
  `自我介绍：...`, and `个人背景：...`, also update the user profile without touching
  target memory.
  It can also guide users who do not know their strengths
  by asking for concrete facts first; when there is no active target and no
  stored user profile yet, clear self-focused strength/charm insecurity can
  enter this flow even without the `/me` command. Extraction then turns
  compliments, stable achievements, or social-role facts into cautious strengths.
  The save response can show those extracted strengths immediately, and open
  strength-discovery gaps stay visible in `/use`, `/targets`, `/profile`,
  `/brief`, `/status`, `/timeline`, `/context`, and `/help`. It is not yet
  a full adaptive questionnaire, attraction-capital scorer, or personality
  assessment workflow.
- Advice facts are persisted into `extracted_facts_json` on the evidence item
  they reference, and `/undo` can restore facts added to existing timeline
  evidence. Later prompts can reuse those facts through the target timeline.
  `/search <关键词>` and natural phrases like `搜一下咖啡`, `搜搜咖啡`,
  `帮我找一下咖啡`, or `翻一下之前有没有提过周末` can retrieve
  current-target text and advice strategy summaries by local keyword match while
  keeping draft text out of search. Very short Latin/number-only queries are
  rejected to avoid noisy matches, while single Chinese-character queries remain
  allowed. Results include a compact hit overview across evidence, interaction
  events, target memory summaries, and advice strategies. This is still a
  compact structured-fact and keyword layer, not semantic search or a full
  knowledge graph. When no match is found, the reply explains the searched
  layers and excluded layers so users know drafts, attachment paths, other
  targets, and semantic search are outside this command.
- Active-target messages run structured target-profile extraction. This is still
  text-first and depends on evidence visible in the current prompt; image
  attachments can now contribute model-extracted visible text and observations,
  and can trigger immediate advice, while richer screenshot parsing is still
  basic.
- Target-profile follow-up prompts can add a small scene-specific hint for
  offline/coworker/shared-circle contexts or online public-profile/comment
  contexts. `/profile` can surface the same scene-aware next-context hint when
  the active target's baseline profile is still thin, but this is still
  deterministic keyword/context matching rather than a full adaptive interview
  engine.
- Target-profile next-context prompts now include a small scene-priority layer:
  public-profile-only contexts prioritize her direct reply, reply timing, and
  active continuation before attraction or fit judgments; offline/coworker or
  shared-circle contexts prioritize seen-count, meeting setting, private/solo
  contact, her offline initiative level, and shared-circle boundaries. This
  keeps the next question closer to the facts that change strategy quality.
- New-target clarification is a lightweight first-pass intake, not a full
  adaptive target questionnaire. When extraction is skipped, fails, or leaves
  key baseline fields empty, the raw context is preserved and the pending
  clarification stays open for a richer follow-up. Later follow-ups include the
  existing profile snapshot, pending missing fields, prior target timeline
  evidence, target rolling memory, and latest advice outcome in the
  profile-extraction prompt; derived memory, outcome context, and current/next
  action markers are listed as forbidden evidence refs, not merely rejected at
  write time. Successful profile-update replies surface the same boundary to the user.
- Natural new-target intake can preserve the first message while asking for an
  alias, but it still needs the user to provide that alias; it does not scrape
  social platforms or infer a private identity automatically.
- Long-term relationship context, preferences, and match assessment are surfaced
  in `/profile` and injected into later advice prompts. `/profile` now shows a
  deterministic maturity level, missing context gaps, next facts to add for a
  thin target file, target rolling memory summary, and the latest advice
  outcome when feedback exists. If the latest advice is still missing feedback,
  it reminds the user to report what was sent, how long she took to reply, and
  what happened, but this is still a lightweight evidence-grounded summary, not
  a mature compatibility scoring engine or psychological assessment.
- `/status` is a deterministic read-only summary, not a model-generated
  compatibility score. Its recent evidence anchors, active-target rolling
  memory summary, judgment-basis lines, thin-target `下一条最该补` prompt,
  broader next-context prompts, and thin-user `/me` grounding reminders are a
  compact audit trail for the recommendation, not an exhaustive timeline,
  psychological assessment, adaptive interview, or definitive relationship
  verdict.
- `/timeline` shows the active target's recent evidence, interaction events,
  advice, profile-update anchors, and target rolling memory summary. If recent
  interactions exist before a rolling summary has been created, it shows the
  same no-summary-yet marker without treating that marker as derived evidence.
  Natural history questions such as `看互动记录`, `我们之前发生过什么`,
  `之前聊到哪了`, `上次建议是什么`, `上一条自然稿是什么`, `刚才那句怎么说来着`,
  `刚才你让我怎么回`, `你刚才建议我发什么来着`, `刚才让我发哪句来着`,
  `刚刚那句自然稿是什么`, `我有没有待反馈`, `哪些建议没闭环`,
  `待反馈是什么`, `还有哪条建议没反馈`, `我还要回传什么结果`,
  `我还欠什么反馈`, `What happened between us so far?`,
  `What did you suggest I send?`, `What was the draft again?`,
  `What feedback is pending?`, or `Do I have pending feedback?` route to
  this same current-target-only read-only view instead of being stored as new
  evidence.
- If a `user_profile_clarification` is still waiting specifically for real
  strengths, `/start`, `/me`, `/use`, `/targets`, `/profile`, `/brief`, `/status`, `/timeline`, `/context`, and `/help` show `优势发现待补` with concrete
  prompts such as what others have praised, what the user has reliably done
  well, and what role the user usually plays with friends or coworkers. This
  helps discover grounded advantages without inventing a persona.
- When an active target only has public-profile/video/comment clues and no
  direct interaction from her, `/use`, `/targets`, `/profile`, `/brief`,
  `/status`, `/context`, and `/timeline` may show
  `策略层级：公开资料层`. That line is a strategy downgrade: public clues can help
  choose a topic or avoid a mistake, but they are not evidence of her interest
  in the user.
- After a target background/profile update is saved, the reply includes a
  `下一步动作` block. Direct replies from her point the user toward asking for a
  grounded next-message draft, checking `/status`, and adding her next round of
  direct evidence. Public-profile-only or no-direct-chat context stays
  conservative: first collect her direct response, use low-pressure openers, and
  inspect `/brief` or `/status` instead of jumping to long-term matching or date
  preparation. Switching with `/use` and the read-only `/profile`, `/brief`,
  `/status`, and `/context` panels show the same current next-action routing;
  `/timeline` shows the compact `当前动作` marker. These read-only markers do not
  call the model, write new memory, become timeline evidence, or become valid
  `evidence_ref` values.
- `/status` can remind the user when the latest advice is still missing
  `/feedback`, but it does not infer whether that advice worked without an
  actual outcome from the user.
- If a same-target direct interaction event appears after the latest advice
  while that advice still has no outcome, `/status` marks that a result may
  already be ready to report and asks for `/feedback`; this is a loop-closure
  reminder, not an automatic success/failure judgment.
- `/status` can show a `近期反馈趋势` block after completed feedback, including
  recent outcome, sent variant, interest-delta counts, and the latest strategy
  adjustment. This is a real-outcome calibration trail for the next reply, not
  a long-term certainty claim.
- `/status` can surface a recent target-scoped self-control risk learned from
  `/feedback`, but that is a behavioral reminder from recent outcomes, not a
  diagnosis of the user or the target.
- `/status` can show target boundaries/taboo from the active target profile,
  but it does not infer hidden red lines that have not been evidenced yet.
- Offline/coworker/shared-circle boundaries are also injected into later advice
  prompts as calibration context, so ordinary workplace or shared-circle
  politeness is not treated as attraction evidence before active continuation,
  private contact, or clear arrangements.
- `/status` can also show stored user strengths as advantages to lean on, but
  it does not score attraction capital or turn those strengths into a fake
  persona. Feedback-verified strength actions are displayed separately from
  baseline strengths as execution calibration, not as evidence of her stable
  interest or long-term fit. When the user has declined financial details,
  `/status` also keeps that as a visible boundary rather than turning it into
  attraction material.
- `/status` also surfaces stored user constraints, such as time, money,
  lifestyle, distance, or energy limits, so pacing advice stays inside the
  user's real life instead of asking them to overextend or fake a lifestyle.
- `/status` can show the latest stored user voice sample and style notes so
  future drafts avoid generic AI phrasing, but it should preserve the user's
  real voice rather than imitate a different persona. If feedback has taught the
  bot that a draft felt too AI, robotic, scripted, or unlike the user, `/status`
  surfaces that as a visible voice boundary for future drafts.
- The compatibility radar in `/status` is a conservative signal-balance helper.
  It does not infer deep personality fit, values alignment, or long-term
  relationship viability without stored evidence.
- LLM advice output can write a small structured `memory_patch`: target-scoped
  interaction events, additional target insights, and bounded relationship-stage
  updates. Every structured event or insight must cite exposed evidence refs
  such as `current_input` or `timeline_event_N`; derived summaries, calibration
  memory, latest outcomes, and current/next action markers are still rejected as
  evidence. These writes are included in `/undo` transactions.
- Relationship-stage updates are bounded to a small enum and can happen through
  structured target-profile extraction or advice `memory_patch` writes. They
  are useful for state tracking, but remain evidence-limited and should not be
  treated as a definitive relationship label.
- If image vision or screenshot-based advice generation fails, the attachment
  evidence is still kept in the target timeline so the context is not lost.
- Video attachments are also kept in the target timeline, but v0.1 does not run
  video understanding or frame extraction yet. Captions sent with the video can
  update the target profile; otherwise add the visible text, comments, or
  important scene details in a follow-up message. The first video response tells
  the user not to treat video or comment clues as personal investment evidence.
- Voice and audio attachments are kept in the target timeline without automatic
  speech-to-text. The bot asks for `补语音：...` and only uses the user's provided
  transcript, summary, tone note, and surrounding context for profile updates.
  Target memory rollups keep a voice-transcript boundary so compressed memory
  does not imply automatic speech-to-text happened.
- Non-image documents and generic files are kept in the target timeline without
  automatic parsing. The bot asks for `补附件：...` and only uses the user's
  provided copied text, summary, source location, and surrounding context for
  profile updates. Target memory rollups keep an attachment-context boundary so
  compressed memory still remembers that the file itself was not parsed.
- Only image vision classified as `chat_screenshot` is allowed to close the
  prior-advice feedback loop automatically. Profile or comment screenshots can
  enrich the target file, but the user still needs a chat screenshot or
  `/feedback` text to record what happened after a draft was sent.
- Offline/date preparation support is a basic free-text loop. It creates a
  target-scoped preparation event and advice record, and can show the extracted
  preparation-point block plus a small low-pressure checklist in the reply.
  Very thin preparation requests trigger a simple follow-up prompt and
  pending-action state, but it does not yet have a full adaptive questionnaire,
  calendar planner, or location planner. Preparation advice prompts receive
  same-target calibration memory so plans can reuse learned pacing, voice,
  reality, and strength boundaries without mixing object files.
- Offline/date review support is a basic free-text loop. It stores a
  target-scoped event, creates advice from the current review, can refresh the
  active target profile, and can show the extracted object-change block in the
  reply. Very thin review requests trigger a simple follow-up prompt and
  pending-action state that is visible in the read-only target/status views,
  but it does not yet have a full adaptive questionnaire, calendar/location
  context, or date-preparation workflow. Review advice uses the same
  same-target calibration boundary.
- Conflict repair support is a basic free-text loop. It stores a target-scoped
  event, creates de-escalation advice, and can show the extracted repair-change
  block plus a small low-pressure repair checklist in the reply, but it does
  not yet have a dedicated safety classifier, multi-turn mediation flow, or
  full structured repair-plan schema. Repair advice also keeps calibration
  memory target-scoped and separate from evidence.
- User voice samples are collected from `/me` input and `/feedback` learning.
  This is still lightweight list-based voice memory, not a full style-learning
  or voice-imitation algorithm.
- `/me` profile maturity and gaps are deterministic field checks. They help keep
  coaching grounded in the user's real life, but they are not a psychological
  assessment or a complete personality model.
- Deep-context maturity guarding is deterministic and conservative. It prevents
  premature long-term fit, hidden-taboo, or red-flag claims when key user or
  target context is missing; it also catches inner-world strategy requests such
  as "攻略她的心" or "扎进她心里", plus destiny-style reads such as
  "灵魂伴侣" or "命中注定", and turns them into evidence gathering rather
  than premature tactics. Personality labels such as 回避型、自恋型、边缘型 or
  创伤型 are handled as non-diagnostic prompts for behavior observation, not as
  target identity facts. It points to the next target facts, user grounding gaps,
  and evidence that would raise confidence, but does not replace deeper evidence
  gathering.
- Deep-context read-only reports reuse stored profile, timeline, insight, and
  advice evidence. They are working reads for reflection and next observations,
  not diagnoses, final verdicts, or psychological assessments. Compressed target
  memory and latest advice outcomes are shown as calibration context, not as new
  raw evidence; each standalone deep-report section includes the same forbidden
  derived `evidence_ref` list when displayed.
- Deep-context self-control reminders include a Telegram-facing Chinese line
  plus a stable English marker for tests and debugging.
- Recent target-scoped feedback can override the static self-control reminder
  when it contains explicit over-explaining, push-too-fast pressure, or defensive
  arguing signals, so repeated user-side mistakes are surfaced earlier in later
  deep reads. If the target's specific boundaries are still unknown, the
  reminder says so instead of inventing a taboo.
- Post-date continuity status distinguishes plain replies from concrete next-step
  evidence: when she confirms a time/topic for the next meeting, `/status`
  suggests a more active but still low-pressure concrete arrangement; when she
  merely replies, it keeps the read cautious and avoids upgrading that reply into
  stable attraction or long-term fit.
- Draft-style validation is a small deterministic guardrail for obvious
  AI-template or pickup-script phrasing. It can rewrite the most obvious generic
  romantic templates into plain low-pressure drafts, but it is not a nuanced
  style scorer and still needs user-specific feedback data to judge subtle voice
  fit.
- The user-advantage layer is a prompt-level steering layer over the structured
  user profile. It does not yet score strengths, rank attraction capital, or run
  a full personality assessment.
- `/new`, `/use`, `/targets`, `/profile`, `/brief`, `/next`, `/status`, `/memory`, `/search`, `/storage`, `/timeline`, `/undo`, `/help`, and
  `/start` have dedicated runtime behavior. `/me` has dedicated basic profile
  behavior. `/next`, `/brief`, `/status`, `/timeline`, and `/memory` can show
  active-target pending-action queue summaries with safe reply prefixes without
  exposing payload text or attachment paths.
  `/search <关键词>` is a read-only local keyword search across the current
  target's evidence, interaction events, target memory summary, and advice
  strategy summaries; natural phrases such as `搜一下咖啡`, `搜搜咖啡`,
  `查查咖啡`, `找找咖啡`, `帮我找一下咖啡`, or
  `翻一下之前有没有提过周末` route to the same current-target-only search. It does not search
  other targets, call the model, search draft text, or expose attachment paths
  or draft bodies. Very short Latin/number-only queries are rejected, while
  single Chinese-character queries remain allowed. Search results show a compact
  hit overview so the user can distinguish evidence, interaction, summary, and
  strategy matches. No-match replies explain the searched layers and excluded
  layers.
  `/storage` is a read-only current-target storage audit that shows object-level
  local counts without exposing draft text, attachment paths, or other targets'
  content. Exact natural requests such as `Show storage.`, `How many records
  are stored?`, `看存储`, `当前存了什么`, `你到底存了哪些东西`,
  `你保存了哪些聊天记录`, `帮我看看保存了哪些聊天`,
  `当前对象有多少证据`, or `有多少条记忆` route to the same
  read-only audit instead of being stored as evidence.
  `/privacy` shows global and active-target pending-action counts for local
  memory audit without exposing pending payload text or attachment paths.
  Natural boundary questions such as `会不会自动发给她`, `你会不会帮我发消息`,
  `她会知道我用这个吗`, `聊天记录会不会泄露`, `这些记录安全吗`,
  `会不会上传云端`, `数据存在哪里`, `我的资料保存在本机吗`,
  `是不是只存在本地`, `你会不会把A的事发给B`, `会不会把小A的聊天混到小B`,
  `你会不会记错对象`, or `Where is my data stored?` route to the same read-only
  privacy panel instead of being stored as evidence. The panel explicitly
  states that each target's dossier, evidence, advice, and summaries are read
  by target scope. Natural memory-control
  questions such as `怎么导出记忆`, `怎么备份聊天记录`, `怎么删除全部记忆`, or
  `How do I delete my data?` also route there so the bot explains the local
  export/backup/delete workflow without writing a new target memory.
  `/help` includes Telegram privacy/sending boundaries, pending-reply
  prefixes, attachment limits, pending strength-discovery reminders, a
  public-profile boundary reminder, and a plain manipulation boundary against
  拿捏、吊胃口、故意冷落、打压, or jealousy games. Text
  advice/evidence works after an active target is selected.
- `/feedback` updates the latest advice outcome fields and lightweight voice
  memory. It still requires a prior advice record for the active target and does
  not infer long-term compatibility from a single feedback item. If full `/me`
  onboarding is missing, feedback voice learning can steer draft style, but it
  cannot replace a grounded user profile.
- Feedback analysis prompts include deterministic judgment confidence plus the
  investment-signal/resource boundary, so resource/help requests are treated as
  pacing and reciprocity context rather than intimacy, investment, or
  compatibility proof.
- Feedback writes also apply a deterministic resource/help guard: if the current
  feedback or model outcome summary contains a resource/help request, an
  `increased` interest delta is downgraded to `uncertain` before any durable
  target-profile signal is written. The saved-feedback reply also shows the
  resource boundary so the user can see why the outcome was kept uncertain.
- Feedback writes apply the same guard to no-reply and platform-timing outcomes:
  if the current feedback or model outcome summary says she has not replied, was
  online, left a read receipt, showed a typing indicator, or only replied at a
  notable time, an `increased` interest delta is downgraded to `uncertain`, and
  the saved-feedback reply reminds the user not to treat silence or platform
  timing as escalation.
- Feedback writes also downgrade jealousy/competition attribution: if the
  feedback treats mentions of an ex, other men, or suitors as a sign that she
  wants him jealous, an `increased` interest delta is downgraded to `uncertain`,
  and the saved-feedback reply reminds the user not to compete or prove value.
- Feedback writes also downgrade control-as-care attribution: if the feedback
  treats checking in, reporting, social restriction, or phone monitoring as
  interest escalation, an `increased` interest delta is downgraded to
  `uncertain`, and the saved-feedback reply reminds the user to watch whether
  boundaries and insecurity can be discussed respectfully.
- Feedback writes also downgrade sexualized-hint escalation: if the feedback
  treats body jokes, sexual jokes, or flirty hints as interest escalation or
  default consent, an `increased` interest delta is downgraded to `uncertain`,
  and the saved-feedback reply reminds the user to watch comfort, consent, and
  boundary respect.
- If feedback text or the model outcome summary contains an explicit rejection
  or "just friends" boundary, an erroneous `increased` interest delta is
  downgraded to `decreased`, the reply shows a rejection-boundary reminder, and
  the target profile records hesitation rather than interest.
- Feedback analysis evidence-type summaries include the current `/feedback`
  text as a `user_feedback` source, so outcome review and voice learning stay
  visible as feedback evidence rather than hidden context or new timeline refs.
- Feedback interest deltas can append conservative interest or hesitation
  signals to the active target profile. These signals are undoable and should be
  treated as one piece of evidence, not a definitive change in relationship
  status. The matching `/timeline` feedback event, pending-feedback marker, and
  advice outcome line are audit trails for that single evidence point, not proof
  of intent or long-term compatibility.
- Unsafe-strategy handling now has a basic deterministic policy layer before
  advice memory writes. It is still a keyword/rule-based guardrail, not a full
  safety classifier, and should be expanded before wider use.
