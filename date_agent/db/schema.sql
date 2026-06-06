CREATE TABLE IF NOT EXISTS telegram_users (
  telegram_user_id INTEGER PRIMARY KEY,
  allowed INTEGER NOT NULL DEFAULT 0,
  active_target_id TEXT REFERENCES targets(id) ON DELETE SET NULL,
  onboarding_state TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS telegram_updates (
  update_id INTEGER PRIMARY KEY,
  telegram_user_id INTEGER REFERENCES telegram_users(telegram_user_id) ON DELETE SET NULL,
  chat_id INTEGER,
  message_id INTEGER,
  message_type TEXT NOT NULL,
  raw_update_json TEXT NOT NULL,
  processing_status TEXT NOT NULL,
  error_message TEXT,
  received_at REAL NOT NULL,
  processed_at REAL
);

CREATE TABLE IF NOT EXISTS app_config (
  key TEXT PRIMARY KEY,
  value_json TEXT NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_profile (
  id TEXT PRIMARY KEY,
  basic_facts_json TEXT NOT NULL DEFAULT '{}',
  dating_goals_json TEXT NOT NULL DEFAULT '{}',
  communication_style_json TEXT NOT NULL DEFAULT '{}',
  personality_patterns_json TEXT NOT NULL DEFAULT '{}',
  strengths_json TEXT NOT NULL DEFAULT '{}',
  weaknesses_json TEXT NOT NULL DEFAULT '{}',
  constraints_json TEXT NOT NULL DEFAULT '{}',
  boundaries_json TEXT NOT NULL DEFAULT '{}',
  voice_samples_json TEXT NOT NULL DEFAULT '[]',
  coaching_preference TEXT,
  summary TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_profile_evidence (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_type TEXT NOT NULL,
  raw_content TEXT,
  extracted_facts_json TEXT NOT NULL DEFAULT '[]',
  linked_profile_fields_json TEXT NOT NULL DEFAULT '[]',
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS targets (
  id TEXT PRIMARY KEY,
  alias TEXT NOT NULL UNIQUE,
  source TEXT,
  relationship_stage TEXT NOT NULL DEFAULT 'unknown',
  current_strategy TEXT,
  status TEXT NOT NULL DEFAULT 'active',
  created_at REAL NOT NULL,
  last_active_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS target_profile (
  target_id TEXT PRIMARY KEY REFERENCES targets(id) ON DELETE CASCADE,
  identity_json TEXT NOT NULL DEFAULT '{}',
  relationship_context_json TEXT NOT NULL DEFAULT '{}',
  communication_style_json TEXT NOT NULL DEFAULT '{}',
  interest_signals_json TEXT NOT NULL DEFAULT '[]',
  hesitation_signals_json TEXT NOT NULL DEFAULT '[]',
  preferences_json TEXT NOT NULL DEFAULT '{}',
  boundaries_and_taboo_json TEXT NOT NULL DEFAULT '[]',
  match_assessment_json TEXT NOT NULL DEFAULT '{}',
  risk_summary TEXT NOT NULL DEFAULT '',
  open_questions_json TEXT NOT NULL DEFAULT '[]',
  summary TEXT NOT NULL DEFAULT '',
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS target_profile_updates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_id TEXT NOT NULL REFERENCES targets(id) ON DELETE CASCADE,
  task TEXT NOT NULL,
  evidence_refs_json TEXT NOT NULL DEFAULT '[]',
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_id TEXT REFERENCES targets(id) ON DELETE CASCADE,
  source_type TEXT NOT NULL,
  raw_content TEXT,
  attachment_path TEXT,
  caption TEXT,
  extracted_facts_json TEXT NOT NULL DEFAULT '[]',
  agent_observations_json TEXT NOT NULL DEFAULT '[]',
  privacy_level TEXT NOT NULL DEFAULT 'normal',
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS interaction_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_id TEXT NOT NULL REFERENCES targets(id) ON DELETE CASCADE,
  event_type TEXT NOT NULL,
  event_time REAL NOT NULL,
  summary TEXT NOT NULL,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS insights (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject_type TEXT NOT NULL CHECK(subject_type IN ('user', 'target')),
  subject_id TEXT NOT NULL,
  claim TEXT NOT NULL,
  confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
  evidence_ids_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS advice_records (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_id TEXT REFERENCES targets(id) ON DELETE CASCADE,
  trigger_evidence_id INTEGER REFERENCES evidence_items(id),
  strategy TEXT NOT NULL,
  draft_safe TEXT,
  draft_natural TEXT,
  draft_progressive TEXT,
  observe_after_send_json TEXT NOT NULL DEFAULT '[]',
  user_selected_variant TEXT,
  user_sent INTEGER,
  outcome_summary TEXT,
  outcome_evidence_id INTEGER REFERENCES evidence_items(id),
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_transactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  telegram_update_id INTEGER REFERENCES telegram_updates(update_id),
  target_id TEXT REFERENCES targets(id),
  transaction_type TEXT NOT NULL,
  created_rows_json TEXT NOT NULL DEFAULT '[]',
  updated_rows_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'active',
  created_at REAL NOT NULL,
  reverted_at REAL
);

CREATE TABLE IF NOT EXISTS pending_actions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  action_type TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'open',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_summaries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  summary_type TEXT NOT NULL,
  subject_type TEXT NOT NULL,
  subject_id TEXT NOT NULL,
  content TEXT NOT NULL,
  covered_event_ids_json TEXT NOT NULL DEFAULT '[]',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evidence_target_created ON evidence_items(target_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_target_profile_updates_target_created ON target_profile_updates(target_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_target_time ON interaction_events(target_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_insights_subject ON insights(subject_type, subject_id, status);
CREATE INDEX IF NOT EXISTS idx_advice_target_created ON advice_records(target_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_advice_trigger_evidence ON advice_records(trigger_evidence_id);
CREATE INDEX IF NOT EXISTS idx_advice_outcome_evidence ON advice_records(outcome_evidence_id);
CREATE INDEX IF NOT EXISTS idx_memory_transactions_update ON memory_transactions(telegram_update_id);
CREATE INDEX IF NOT EXISTS idx_memory_transactions_target_created ON memory_transactions(target_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telegram_updates_user_received ON telegram_updates(telegram_user_id, received_at DESC);
