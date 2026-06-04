# Date Agent v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Date Agent v0.1: a local, single-user Telegram private-chat dating agent with SQLite long-term memory, isolated target profiles, evidence timelines, structured advice, feedback learning, and undoable memory writes.

**Architecture:** Implement a small Python service with clean boundaries: Telegram Gateway receives updates, Intent Router classifies tasks, Agent Runtime builds context and calls the LLM, Memory Writer persists validated changes into SQLite. The first version uses polling, local attachment storage, OpenAI-compatible LLM calls, and deterministic tests with mock Telegram and mock LLM clients.

**Tech Stack:** Python 3.11+, `python-telegram-bot`, SQLite (`sqlite3`), `pydantic`, `PyYAML`, `pytest`, `pytest-asyncio`, optional `openai` for OpenAI-compatible chat APIs.

---

## Source Spec

Implement from:

- `docs/superpowers/specs/2026-06-04-date-agent-design.md`

Current workspace note:

- The workspace currently is not a git repository. Commit steps in this plan should be executed only after `git init` or inside a real project repository. If no git repository exists, complete the code/test step and skip the commit step with a note.

## File Structure

Create this project layout:

```text
pyproject.toml
README.md
.gitignore
config.example.yaml
date_agent/
  __init__.py
  __main__.py
  cli.py
  app.py
  config.py
  paths.py
  logging.py
  db/
    __init__.py
    connection.py
    migrations.py
    schema.sql
    repositories.py
    transactions.py
  telegram/
    __init__.py
    gateway.py
    handlers.py
    models.py
    attachments.py
  agent/
    __init__.py
    runtime.py
    intent.py
    context.py
    prompts.py
    output.py
    memory_writer.py
  llm/
    __init__.py
    client.py
    fake.py
  domain/
    __init__.py
    models.py
    stages.py
    safety.py
tests/
  conftest.py
  test_config.py
  test_db_schema.py
  test_repositories.py
  test_transactions.py
  test_intent_router.py
  test_context_builder.py
  test_output_validator.py
  test_memory_writer.py
  test_telegram_gateway.py
  test_agent_runtime.py
```

Responsibilities:

- `date_agent/config.py`: read and validate local config.
- `date_agent/paths.py`: resolve data directory, database path, and attachment paths.
- `date_agent/db/*`: own SQLite schema, connections, repositories, and undo transactions.
- `date_agent/telegram/*`: own Telegram-specific update handling, command handlers, and file downloads.
- `date_agent/agent/*`: own intent routing, context assembly, model output validation, runtime loop, and memory write logic.
- `date_agent/llm/*`: own provider interface and fake test client.
- `date_agent/domain/*`: own shared domain models, stages, and safety constants.

## Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `date_agent/__init__.py`
- Create: `date_agent/__main__.py`
- Create: `date_agent/cli.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write failing smoke test for package import**

Create `tests/test_config.py` initially with:

```python
def test_package_imports():
    import date_agent

    assert date_agent.__version__ == "0.1.0"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m pytest tests/test_config.py::test_package_imports -v
```

Expected: FAIL because package metadata does not exist yet.

- [ ] **Step 3: Add package metadata**

Create `date_agent/__init__.py`:

```python
__version__ = "0.1.0"
```

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "date-agent"
version = "0.1.0"
description = "Local single-user Telegram dating agent with SQLite memory"
requires-python = ">=3.11"
dependencies = [
  "openai>=1.0.0",
  "pydantic>=2.0.0",
  "PyYAML>=6.0.0",
  "python-telegram-bot>=21.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0.0",
  "pytest-asyncio>=0.23.0",
]

[project.scripts]
date-agent = "date_agent.cli:main"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

Create `.gitignore`:

```gitignore
__pycache__/
*.pyc
.pytest_cache/
.venv/
*.db
*.sqlite
.date-agent/
config.yaml
```

Create `README.md`:

```markdown
# Date Agent

Local single-user Telegram dating agent with SQLite memory.

See `docs/superpowers/specs/2026-06-04-date-agent-design.md`.
```

Create `date_agent/__main__.py`:

```python
from .cli import main

if __name__ == "__main__":
    main()
```

Create `date_agent/cli.py`:

```python
def main() -> None:
    print("Date Agent v0.1")
```

- [ ] **Step 4: Run smoke test**

Run:

```powershell
python -m pytest tests/test_config.py::test_package_imports -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

Run if inside a git repo:

```powershell
git add pyproject.toml .gitignore README.md date_agent tests
git commit -m "chore: scaffold date agent package"
```

Expected: commit succeeds. If no `.git` exists, skip and note it.

## Task 2: Config and Paths

**Files:**
- Create: `config.example.yaml`
- Create: `date_agent/config.py`
- Create: `date_agent/paths.py`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

Add to `tests/test_config.py`:

```python
from pathlib import Path

import pytest

from date_agent.config import Config, load_config
from date_agent.paths import resolve_data_dir


def test_load_config_uses_env_api_key(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
telegram:
  bot_token: test-token
  allowed_user_ids: [123]
  mode: polling
llm:
  provider: openai-compatible
  base_url: https://api.example.com/v1
  api_key_env: DATE_AGENT_API_KEY
  model: test-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATE_AGENT_API_KEY", "secret")

    config = load_config(config_path)

    assert config.telegram.bot_token == "test-token"
    assert config.telegram.allowed_user_ids == [123]
    assert config.llm.api_key == "secret"


def test_load_config_requires_api_key_env(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
telegram:
  bot_token: test-token
  allowed_user_ids: [123]
llm:
  provider: openai-compatible
  api_key_env: DATE_AGENT_API_KEY
  model: test-model
storage:
  data_dir: ./data
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("DATE_AGENT_API_KEY", raising=False)

    with pytest.raises(ValueError, match="DATE_AGENT_API_KEY"):
        load_config(config_path)


def test_resolve_data_dir_expands_home(monkeypatch):
    monkeypatch.setenv("USERPROFILE", "C:/Users/example")

    resolved = resolve_data_dir("~/.date-agent")

    assert str(resolved).replace("\\\\", "/").endswith("/.date-agent")
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_config.py -v
```

Expected: FAIL because `Config`, `load_config`, and `resolve_data_dir` do not exist.

- [ ] **Step 3: Implement config models**

Create `date_agent/config.py`:

```python
from pathlib import Path
import os
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class TelegramConfig(BaseModel):
    bot_token: str
    allowed_user_ids: list[int]
    mode: Literal["polling"] = "polling"


class LlmConfig(BaseModel):
    provider: str = "openai-compatible"
    base_url: str | None = None
    api_key_env: str = "DATE_AGENT_API_KEY"
    model: str
    vision_model: str | None = None
    api_key: str | None = None


class StorageConfig(BaseModel):
    data_dir: str = "~/.date-agent"


class Config(BaseModel):
    telegram: TelegramConfig
    llm: LlmConfig
    storage: StorageConfig = Field(default_factory=StorageConfig)


def load_config(path: str | Path) -> Config:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    config = Config.model_validate(raw)
    api_key = os.environ.get(config.llm.api_key_env)
    if not api_key:
        raise ValueError(f"Missing API key environment variable: {config.llm.api_key_env}")
    config.llm.api_key = api_key
    return config
```

Create `date_agent/paths.py`:

```python
from pathlib import Path


def resolve_data_dir(value: str) -> Path:
    return Path(value).expanduser().resolve()


def database_path(data_dir: str) -> Path:
    return resolve_data_dir(data_dir) / "state.db"


def attachments_dir(data_dir: str) -> Path:
    return resolve_data_dir(data_dir) / "attachments"
```

Create `config.example.yaml`:

```yaml
telegram:
  bot_token: "put-your-telegram-bot-token-here"
  allowed_user_ids:
    - 123456789
  mode: "polling"

llm:
  provider: "openai-compatible"
  base_url: "https://api.openai.com/v1"
  api_key_env: "DATE_AGENT_API_KEY"
  model: "gpt-4.1-mini"
  vision_model: "gpt-4.1-mini"

storage:
  data_dir: "~/.date-agent"
```

- [ ] **Step 4: Run config tests**

Run:

```powershell
python -m pytest tests/test_config.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

```powershell
git add config.example.yaml date_agent/config.py date_agent/paths.py tests/test_config.py
git commit -m "feat: add config loading"
```

## Task 3: SQLite Schema and Connection

**Files:**
- Create: `date_agent/db/__init__.py`
- Create: `date_agent/db/schema.sql`
- Create: `date_agent/db/connection.py`
- Create: `date_agent/db/migrations.py`
- Create: `tests/test_db_schema.py`

- [ ] **Step 1: Write failing database schema tests**

Create `tests/test_db_schema.py`:

```python
import sqlite3

from date_agent.db.connection import connect
from date_agent.db.migrations import migrate


REQUIRED_TABLES = {
    "telegram_users",
    "telegram_updates",
    "app_config",
    "user_profile",
    "user_profile_evidence",
    "targets",
    "target_profile",
    "evidence_items",
    "interaction_events",
    "insights",
    "advice_records",
    "memory_transactions",
    "pending_actions",
    "memory_summaries",
}


def test_migrate_creates_required_tables(tmp_path):
    db_path = tmp_path / "state.db"
    conn = connect(db_path)

    migrate(conn)

    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    assert REQUIRED_TABLES.issubset({row[0] for row in rows})


def test_insight_confidence_constraint(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO insights(subject_type, subject_id, claim, confidence, evidence_ids_json, status, created_at, updated_at)
            VALUES ('target', 't1', 'bad confidence', 2.0, '[1]', 'active', 1.0, 1.0)
            """
        )
```

Also add missing `import pytest` at the top.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_db_schema.py -v
```

Expected: FAIL because database modules do not exist.

- [ ] **Step 3: Implement connection and schema**

Create `date_agent/db/connection.py`:

```python
from pathlib import Path
import sqlite3


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn
```

Create `date_agent/db/migrations.py`:

```python
from pathlib import Path
import sqlite3


SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def migrate(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
```

Create `date_agent/db/schema.sql` with:

```sql
CREATE TABLE IF NOT EXISTS telegram_users (
  telegram_user_id INTEGER PRIMARY KEY,
  allowed INTEGER NOT NULL DEFAULT 0,
  active_target_id TEXT,
  onboarding_state TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS telegram_updates (
  update_id INTEGER PRIMARY KEY,
  telegram_user_id INTEGER,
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
CREATE INDEX IF NOT EXISTS idx_events_target_time ON interaction_events(target_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_insights_subject ON insights(subject_type, subject_id, status);
```

Create empty `date_agent/db/__init__.py`.

- [ ] **Step 4: Run database tests**

Run:

```powershell
python -m pytest tests/test_db_schema.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

```powershell
git add date_agent/db tests/test_db_schema.py
git commit -m "feat: add sqlite schema"
```

## Task 4: Domain Models and Repository Layer

**Files:**
- Create: `date_agent/domain/__init__.py`
- Create: `date_agent/domain/stages.py`
- Create: `date_agent/domain/models.py`
- Create: `date_agent/db/repositories.py`
- Create: `tests/test_repositories.py`

- [ ] **Step 1: Write failing repository tests**

Create `tests/test_repositories.py`:

```python
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository


def test_create_and_switch_targets(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)

    user_id = 123
    repo.upsert_telegram_user(user_id, allowed=True)
    target = repo.create_target(alias="小A", source="telegram")
    repo.set_active_target(user_id, target.id)

    loaded = repo.get_active_target(user_id)

    assert loaded is not None
    assert loaded.alias == "小A"


def test_add_evidence_is_target_scoped(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    a = repo.create_target(alias="小A")
    b = repo.create_target(alias="小B")

    repo.add_evidence(target_id=a.id, source_type="chat_text", raw_content="A evidence")
    repo.add_evidence(target_id=b.id, source_type="chat_text", raw_content="B evidence")

    a_items = repo.list_evidence_for_target(a.id)
    b_items = repo.list_evidence_for_target(b.id)

    assert [item.raw_content for item in a_items] == ["A evidence"]
    assert [item.raw_content for item in b_items] == ["B evidence"]


def test_find_target_by_alias(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    created = repo.create_target(alias="小A")

    loaded = repo.find_target_by_alias("小A")

    assert loaded is not None
    assert loaded.id == created.id
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_repositories.py -v
```

Expected: FAIL because repository and models do not exist.

- [ ] **Step 3: Implement domain models**

Create `date_agent/domain/stages.py`:

```python
from enum import StrEnum


class RelationshipStage(StrEnum):
    UNKNOWN = "unknown"
    DISCOVERED = "discovered"
    OPENED = "opened"
    WARMING = "warming"
    FLIRTING = "flirting"
    INVITING = "inviting"
    DATED = "dated"
    COOLING = "cooling"
    CONFLICT = "conflict"
    REPAIRING = "repairing"
    RELATIONSHIP = "relationship"
    CLOSED = "closed"
```

Create `date_agent/domain/models.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    id: str
    alias: str
    source: str | None
    relationship_stage: str
    current_strategy: str | None
    status: str


@dataclass(frozen=True)
class EvidenceItem:
    id: int
    target_id: str | None
    source_type: str
    raw_content: str | None
    attachment_path: str | None
    caption: str | None
```

- [ ] **Step 4: Implement repository**

Create `date_agent/db/repositories.py`:

```python
from __future__ import annotations

import sqlite3
import time
import uuid

from date_agent.domain.models import EvidenceItem, Target


class Repository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert_telegram_user(self, telegram_user_id: int, allowed: bool) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO telegram_users(telegram_user_id, allowed, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(telegram_user_id) DO UPDATE SET
              allowed=excluded.allowed,
              updated_at=excluded.updated_at
            """,
            (telegram_user_id, int(allowed), now, now),
        )
        self.conn.commit()

    def create_target(self, alias: str, source: str | None = None) -> Target:
        now = time.time()
        target_id = str(uuid.uuid4())
        self.conn.execute(
            """
            INSERT INTO targets(id, alias, source, relationship_stage, status, created_at, last_active_at)
            VALUES (?, ?, ?, 'unknown', 'active', ?, ?)
            """,
            (target_id, alias, source, now, now),
        )
        self.conn.execute(
            "INSERT INTO target_profile(target_id, updated_at) VALUES (?, ?)",
            (target_id, now),
        )
        self.conn.commit()
        return self.get_target(target_id)

    def get_target(self, target_id: str) -> Target:
        row = self.conn.execute("SELECT * FROM targets WHERE id = ?", (target_id,)).fetchone()
        if row is None:
            raise KeyError(target_id)
        return Target(
            id=row["id"],
            alias=row["alias"],
            source=row["source"],
            relationship_stage=row["relationship_stage"],
            current_strategy=row["current_strategy"],
            status=row["status"],
        )

    def find_target_by_alias(self, alias: str) -> Target | None:
        row = self.conn.execute("SELECT * FROM targets WHERE alias = ?", (alias,)).fetchone()
        if row is None:
            return None
        return Target(
            id=row["id"],
            alias=row["alias"],
            source=row["source"],
            relationship_stage=row["relationship_stage"],
            current_strategy=row["current_strategy"],
            status=row["status"],
        )

    def set_active_target(self, telegram_user_id: int, target_id: str | None) -> None:
        now = time.time()
        self.conn.execute(
            "UPDATE telegram_users SET active_target_id = ?, updated_at = ? WHERE telegram_user_id = ?",
            (target_id, now, telegram_user_id),
        )
        self.conn.commit()

    def get_active_target(self, telegram_user_id: int) -> Target | None:
        row = self.conn.execute(
            """
            SELECT t.* FROM telegram_users u
            JOIN targets t ON t.id = u.active_target_id
            WHERE u.telegram_user_id = ?
            """,
            (telegram_user_id,),
        ).fetchone()
        if row is None:
            return None
        return Target(
            id=row["id"],
            alias=row["alias"],
            source=row["source"],
            relationship_stage=row["relationship_stage"],
            current_strategy=row["current_strategy"],
            status=row["status"],
        )

    def add_evidence(
        self,
        *,
        target_id: str | None,
        source_type: str,
        raw_content: str | None = None,
        attachment_path: str | None = None,
        caption: str | None = None,
    ) -> EvidenceItem:
        now = time.time()
        cur = self.conn.execute(
            """
            INSERT INTO evidence_items(target_id, source_type, raw_content, attachment_path, caption, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (target_id, source_type, raw_content, attachment_path, caption, now),
        )
        self.conn.commit()
        return self.get_evidence(cur.lastrowid)

    def get_evidence(self, evidence_id: int) -> EvidenceItem:
        row = self.conn.execute("SELECT * FROM evidence_items WHERE id = ?", (evidence_id,)).fetchone()
        if row is None:
            raise KeyError(evidence_id)
        return EvidenceItem(
            id=row["id"],
            target_id=row["target_id"],
            source_type=row["source_type"],
            raw_content=row["raw_content"],
            attachment_path=row["attachment_path"],
            caption=row["caption"],
        )

    def list_evidence_for_target(self, target_id: str) -> list[EvidenceItem]:
        rows = self.conn.execute(
            "SELECT * FROM evidence_items WHERE target_id = ? ORDER BY created_at, id",
            (target_id,),
        ).fetchall()
        return [
            EvidenceItem(
                id=row["id"],
                target_id=row["target_id"],
                source_type=row["source_type"],
                raw_content=row["raw_content"],
                attachment_path=row["attachment_path"],
                caption=row["caption"],
            )
            for row in rows
        ]
```

Create empty `date_agent/domain/__init__.py`.

- [ ] **Step 5: Run repository tests**

Run:

```powershell
python -m pytest tests/test_repositories.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit if git is available**

```powershell
git add date_agent/domain date_agent/db/repositories.py tests/test_repositories.py
git commit -m "feat: add repository layer"
```

## Task 5: Memory Transactions and Undo

**Files:**
- Create: `date_agent/db/transactions.py`
- Modify: `date_agent/db/repositories.py`
- Create: `tests/test_transactions.py`

- [ ] **Step 1: Write failing transaction tests**

Create `tests/test_transactions.py`:

```python
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.db.transactions import MemoryTransaction


def test_undo_reverts_created_evidence(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    target = repo.create_target("小A")

    with MemoryTransaction(conn, target_id=target.id, transaction_type="evidence_ingest") as tx:
        item = repo.add_evidence(
            target_id=target.id,
            source_type="chat_text",
            raw_content="hello",
            commit=False,
        )
        tx.record_created("evidence_items", item.id)

    tx.undo_latest()

    assert repo.list_evidence_for_target(target.id) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m pytest tests/test_transactions.py -v
```

Expected: FAIL because transaction support does not exist.

- [ ] **Step 3: Add optional commit flag to repository**

Modify `Repository.add_evidence` to accept `commit: bool = True`, and commit only when `commit` is true.

```python
    def add_evidence(..., commit: bool = True) -> EvidenceItem:
        ...
        if commit:
            self.conn.commit()
        return self.get_evidence(cur.lastrowid)
```

- [ ] **Step 4: Implement memory transaction**

Create `date_agent/db/transactions.py`:

```python
from __future__ import annotations

import json
import sqlite3
import time


class MemoryTransaction:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        target_id: str | None = None,
        transaction_type: str,
        telegram_update_id: int | None = None,
    ):
        self.conn = conn
        self.target_id = target_id
        self.transaction_type = transaction_type
        self.telegram_update_id = telegram_update_id
        self.created_rows: list[dict[str, object]] = []
        self.id: int | None = None

    def __enter__(self) -> "MemoryTransaction":
        self.conn.execute("BEGIN")
        return self

    def record_created(self, table: str, row_id: int | str) -> None:
        self.created_rows.append({"table": table, "id": row_id})

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.conn.rollback()
            return
        now = time.time()
        cur = self.conn.execute(
            """
            INSERT INTO memory_transactions(
              telegram_update_id, target_id, transaction_type, created_rows_json,
              updated_rows_json, status, created_at
            )
            VALUES (?, ?, ?, ?, '[]', 'active', ?)
            """,
            (
                self.telegram_update_id,
                self.target_id,
                self.transaction_type,
                json.dumps(self.created_rows),
                now,
            ),
        )
        self.id = cur.lastrowid
        self.conn.commit()

    def undo_latest(self) -> None:
        row = self.conn.execute(
            """
            SELECT * FROM memory_transactions
            WHERE status = 'active'
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return
        created_rows = json.loads(row["created_rows_json"])
        for item in reversed(created_rows):
            self.conn.execute(f"DELETE FROM {item['table']} WHERE id = ?", (item["id"],))
        self.conn.execute(
            "UPDATE memory_transactions SET status = 'reverted', reverted_at = ? WHERE id = ?",
            (time.time(), row["id"]),
        )
        self.conn.commit()
```

- [ ] **Step 5: Run transaction tests**

Run:

```powershell
python -m pytest tests/test_transactions.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit if git is available**

```powershell
git add date_agent/db tests/test_transactions.py
git commit -m "feat: add memory transactions"
```

## Task 6: Telegram Models, Whitelist, and Attachment Storage

**Files:**
- Create: `date_agent/telegram/__init__.py`
- Create: `date_agent/telegram/models.py`
- Create: `date_agent/telegram/attachments.py`
- Create: `date_agent/telegram/gateway.py`
- Create: `tests/test_telegram_gateway.py`

- [ ] **Step 1: Write failing gateway tests**

Create `tests/test_telegram_gateway.py`:

```python
import pytest

from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.models import NormalizedUpdate


def test_rejects_non_whitelisted_user():
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = NormalizedUpdate(
        update_id=1,
        telegram_user_id=999,
        chat_id=1,
        message_id=1,
        message_type="text",
        text="hi",
    )

    with pytest.raises(PermissionError):
        gateway.authorize(update)


def test_accepts_whitelisted_private_text():
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = NormalizedUpdate(
        update_id=1,
        telegram_user_id=123,
        chat_id=1,
        message_id=1,
        message_type="text",
        text="hi",
    )

    assert gateway.authorize(update) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_telegram_gateway.py -v
```

Expected: FAIL because Telegram modules do not exist.

- [ ] **Step 3: Implement normalized Telegram model**

Create `date_agent/telegram/models.py`:

```python
from pydantic import BaseModel


class NormalizedUpdate(BaseModel):
    update_id: int
    telegram_user_id: int
    chat_id: int
    message_id: int
    message_type: str
    text: str | None = None
    caption: str | None = None
    file_id: str | None = None
    file_unique_id: str | None = None
```

Create `date_agent/telegram/gateway.py`:

```python
from .models import NormalizedUpdate


class TelegramGateway:
    def __init__(self, allowed_user_ids: list[int]):
        self.allowed_user_ids = set(allowed_user_ids)

    def authorize(self, update: NormalizedUpdate) -> None:
        if update.telegram_user_id not in self.allowed_user_ids:
            raise PermissionError(f"Telegram user {update.telegram_user_id} is not allowed")
```

Create empty `date_agent/telegram/__init__.py`.

- [ ] **Step 4: Implement attachment storage tests**

Add to `tests/test_telegram_gateway.py`:

```python
from date_agent.telegram.attachments import attachment_path


def test_attachment_path_is_under_data_dir(tmp_path):
    path = attachment_path(tmp_path, file_unique_id="abc", extension=".jpg")

    assert path.parent == tmp_path / "attachments" / "telegram"
    assert path.name == "abc.jpg"
```

- [ ] **Step 5: Implement attachment path helper**

Create `date_agent/telegram/attachments.py`:

```python
from pathlib import Path


def attachment_path(data_dir: str | Path, *, file_unique_id: str, extension: str) -> Path:
    root = Path(data_dir) / "attachments" / "telegram"
    root.mkdir(parents=True, exist_ok=True)
    clean_extension = extension if extension.startswith(".") else f".{extension}"
    return root / f"{file_unique_id}{clean_extension}"
```

- [ ] **Step 6: Run Telegram tests**

Run:

```powershell
python -m pytest tests/test_telegram_gateway.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit if git is available**

```powershell
git add date_agent/telegram tests/test_telegram_gateway.py
git commit -m "feat: add telegram gateway primitives"
```

## Task 7: Intent Router

**Files:**
- Create: `date_agent/agent/__init__.py`
- Create: `date_agent/agent/intent.py`
- Create: `tests/test_intent_router.py`

- [ ] **Step 1: Write failing intent tests**

Create `tests/test_intent_router.py`:

```python
from date_agent.agent.intent import IntentRouter


def test_routes_new_target_command():
    router = IntentRouter()

    intent = router.route("/new 小A")

    assert intent.name == "target_create"
    assert intent.args["alias"] == "小A"


def test_routes_use_target_command():
    router = IntentRouter()

    intent = router.route("/use 小A")

    assert intent.name == "target_switch"
    assert intent.args["alias"] == "小A"


def test_routes_feedback_natural_language():
    router = IntentRouter()

    intent = router.route("我发了自然版，她回哈哈哈")

    assert intent.name == "feedback"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_intent_router.py -v
```

Expected: FAIL because intent router does not exist.

- [ ] **Step 3: Implement simple router**

Create `date_agent/agent/intent.py`:

```python
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Intent:
    name: str
    args: dict[str, str] = field(default_factory=dict)


class IntentRouter:
    def route(self, text: str | None) -> Intent:
        text = (text or "").strip()
        if text.startswith("/new"):
            return Intent("target_create", {"alias": text.removeprefix("/new").strip()})
        if text.startswith("/use"):
            return Intent("target_switch", {"alias": text.removeprefix("/use").strip()})
        if text.startswith("/targets"):
            return Intent("target_list")
        if text.startswith("/me"):
            return Intent("user_profile_query")
        if text.startswith("/profile"):
            return Intent("target_profile_query")
        if text.startswith("/feedback") or "我发了" in text or "她回" in text:
            return Intent("feedback")
        if text.startswith("/undo"):
            return Intent("undo")
        if text.startswith("/start"):
            return Intent("onboarding")
        if "复盘" in text or "见面" in text:
            return Intent("date_review")
        if "怎么接" in text or "怎么回" in text:
            return Intent("chat_advice")
        return Intent("evidence_ingest")
```

Create empty `date_agent/agent/__init__.py`.

- [ ] **Step 4: Run intent tests**

Run:

```powershell
python -m pytest tests/test_intent_router.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

```powershell
git add date_agent/agent/intent.py tests/test_intent_router.py
git commit -m "feat: add intent router"
```

## Task 8: Context Builder and Prompt Layers

**Files:**
- Create: `date_agent/agent/context.py`
- Create: `date_agent/agent/prompts.py`
- Create: `tests/test_context_builder.py`

- [ ] **Step 1: Write failing context tests**

Create `tests/test_context_builder.py`:

```python
from date_agent.agent.context import ContextBuilder


def test_context_includes_user_and_active_target_only():
    builder = ContextBuilder()

    prompt = builder.build(
        user_summary="用户慢热，表达朴素。",
        target_summary="小A回复慢但会延展话题。",
        recent_events=["她说下周轻松点。"],
        current_input="她回：哈哈你还挺会说",
        task="chat_advice",
    )

    assert "Stable Layer" in prompt
    assert "用户慢热" in prompt
    assert "小A回复慢" in prompt
    assert "她说下周轻松点" in prompt
    assert "哈哈你还挺会说" in prompt
    assert "事实" in prompt
    assert "推断" in prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m pytest tests/test_context_builder.py -v
```

Expected: FAIL because context builder does not exist.

- [ ] **Step 3: Implement prompt constants**

Create `date_agent/agent/prompts.py`:

```python
STABLE_DATING_RULES = """
You are a private dating copilot.
Help the user act honestly, calmly, and with emotional intelligence.
Do not fabricate identity, wealth, job, education, or experience.
Do not suggest manipulation, harassment, coercion, negging, or pressure.
Separate facts from inferences. Inferences require confidence and evidence.
Draft replies should fit the user's real voice.
""".strip()

OUTPUT_CONTRACT = """
Return analysis that includes: facts, inferences with confidence, user-side risk,
current goal, strategy, safe/natural/progressive drafts, observation points, and memory patch.
""".strip()
```

- [ ] **Step 4: Implement context builder**

Create `date_agent/agent/context.py`:

```python
from .prompts import OUTPUT_CONTRACT, STABLE_DATING_RULES


class ContextBuilder:
    def build(
        self,
        *,
        user_summary: str,
        target_summary: str | None,
        recent_events: list[str],
        current_input: str,
        task: str,
    ) -> str:
        events = "\n".join(f"- {event}" for event in recent_events) or "- None"
        target = target_summary or "No active target resolved."
        return f"""
Stable Layer:
{STABLE_DATING_RULES}

User Layer:
{user_summary}

Target Layer:
{target}

Timeline Layer:
{events}

Current Evidence Layer:
{current_input}

Task Layer:
{task}

Output Contract:
{OUTPUT_CONTRACT}
""".strip()
```

- [ ] **Step 5: Run context tests**

Run:

```powershell
python -m pytest tests/test_context_builder.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit if git is available**

```powershell
git add date_agent/agent/context.py date_agent/agent/prompts.py tests/test_context_builder.py
git commit -m "feat: add context builder"
```

## Task 9: LLM Output Contract and Validator

**Files:**
- Create: `date_agent/agent/output.py`
- Create: `date_agent/llm/__init__.py`
- Create: `date_agent/llm/client.py`
- Create: `date_agent/llm/fake.py`
- Create: `tests/test_output_validator.py`

- [ ] **Step 1: Write failing output validation tests**

Create `tests/test_output_validator.py`:

```python
import pytest

from date_agent.agent.output import AgentOutput, validate_agent_output


def test_valid_output_passes():
    output = AgentOutput.model_validate(
        {
            "facts": [{"text": "她说下周轻松点", "evidence_ref": "current_input"}],
            "inferences": [
                {
                    "claim": "她没有关闭邀约窗口",
                    "confidence": 0.66,
                    "evidence_refs": ["current_input"],
                }
            ],
            "risk_for_user": ["不要追问具体哪天"],
            "current_goal": "轻接并保留窗口",
            "strategy": "低压力回应",
            "drafts": {
                "safe": "那你先忙",
                "natural": "行，那你先忙完这阵",
                "progressive": "下周轻松点我再约你",
            },
            "observe_after_send": ["看她是否接下周这个点"],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": True},
        }
    )

    validate_agent_output(output, target_resolved=True)


def test_inference_requires_evidence():
    output = AgentOutput.model_validate(
        {
            "facts": [],
            "inferences": [{"claim": "她喜欢你", "confidence": 0.9, "evidence_refs": []}],
            "risk_for_user": [],
            "current_goal": "reply",
            "strategy": "reply",
            "drafts": {"safe": "a", "natural": "b", "progressive": "c"},
            "observe_after_send": [],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": False},
        }
    )

    with pytest.raises(ValueError, match="evidence"):
        validate_agent_output(output, target_resolved=True)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_output_validator.py -v
```

Expected: FAIL because output models do not exist.

- [ ] **Step 3: Implement output models and validation**

Create `date_agent/agent/output.py`:

```python
from pydantic import BaseModel, Field


class Fact(BaseModel):
    text: str
    evidence_ref: str


class Inference(BaseModel):
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[str]


class Drafts(BaseModel):
    safe: str
    natural: str
    progressive: str


class MemoryPatch(BaseModel):
    new_events: list[dict] = Field(default_factory=list)
    new_insights: list[dict] = Field(default_factory=list)
    updated_stage: str | None = None
    pending_feedback: bool = False


class AgentOutput(BaseModel):
    facts: list[Fact]
    inferences: list[Inference]
    risk_for_user: list[str]
    current_goal: str
    strategy: str
    drafts: Drafts
    observe_after_send: list[str]
    memory_patch: MemoryPatch


def validate_agent_output(output: AgentOutput, *, target_resolved: bool) -> None:
    for inference in output.inferences:
        if not inference.evidence_refs:
            raise ValueError("Inference requires at least one evidence reference")
    if output.memory_patch.new_events and not target_resolved:
        raise ValueError("Cannot write target events without resolved target")
    if output.memory_patch.new_insights and not target_resolved:
        raise ValueError("Cannot write target insights without resolved target")
```

Create `date_agent/llm/client.py`:

```python
from typing import Protocol

from date_agent.agent.output import AgentOutput


class LlmClient(Protocol):
    def complete(self, prompt: str) -> AgentOutput:
        ...
```

Create `date_agent/llm/fake.py`:

```python
from date_agent.agent.output import AgentOutput


class FakeLlmClient:
    def __init__(self, output: AgentOutput):
        self.output = output
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> AgentOutput:
        self.prompts.append(prompt)
        return self.output
```

Create empty `date_agent/llm/__init__.py`.

- [ ] **Step 4: Run output tests**

Run:

```powershell
python -m pytest tests/test_output_validator.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

```powershell
git add date_agent/agent/output.py date_agent/llm tests/test_output_validator.py
git commit -m "feat: add llm output contract"
```

## Task 10: Memory Writer

**Files:**
- Create: `date_agent/agent/memory_writer.py`
- Modify: `date_agent/db/repositories.py`
- Create: `tests/test_memory_writer.py`

- [ ] **Step 1: Write failing memory writer tests**

Create `tests/test_memory_writer.py`:

```python
from date_agent.agent.memory_writer import MemoryWriter
from date_agent.agent.output import AgentOutput
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository


def test_memory_writer_persists_advice_and_insight(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    target = repo.create_target("小A")
    evidence = repo.add_evidence(target_id=target.id, source_type="chat_text", raw_content="她说下周轻松点")
    output = AgentOutput.model_validate(
        {
            "facts": [{"text": "她说下周轻松点", "evidence_ref": str(evidence.id)}],
            "inferences": [{"claim": "她没有关闭邀约窗口", "confidence": 0.66, "evidence_refs": [str(evidence.id)]}],
            "risk_for_user": ["不要追问"],
            "current_goal": "轻接",
            "strategy": "低压力回应",
            "drafts": {"safe": "那你先忙", "natural": "行，那你先忙完这阵", "progressive": "下周我再约你"},
            "observe_after_send": ["看她是否接下周"],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": True},
        }
    )

    writer = MemoryWriter(conn)
    writer.write_advice(target_id=target.id, trigger_evidence_id=evidence.id, output=output)

    advice_count = conn.execute("SELECT COUNT(*) FROM advice_records").fetchone()[0]
    insight_count = conn.execute("SELECT COUNT(*) FROM insights").fetchone()[0]
    assert advice_count == 1
    assert insight_count == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m pytest tests/test_memory_writer.py -v
```

Expected: FAIL because MemoryWriter does not exist.

- [ ] **Step 3: Implement MemoryWriter**

Create `date_agent/agent/memory_writer.py`:

```python
import json
import sqlite3
import time

from date_agent.agent.output import AgentOutput, validate_agent_output


class MemoryWriter:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def write_advice(self, *, target_id: str, trigger_evidence_id: int, output: AgentOutput) -> None:
        validate_agent_output(output, target_resolved=True)
        now = time.time()
        for inference in output.inferences:
            self.conn.execute(
                """
                INSERT INTO insights(subject_type, subject_id, claim, confidence, evidence_ids_json, status, created_at, updated_at)
                VALUES ('target', ?, ?, ?, ?, 'active', ?, ?)
                """,
                (
                    target_id,
                    inference.claim,
                    inference.confidence,
                    json.dumps(inference.evidence_refs),
                    now,
                    now,
                ),
            )
        self.conn.execute(
            """
            INSERT INTO advice_records(
              target_id, trigger_evidence_id, strategy, draft_safe, draft_natural,
              draft_progressive, observe_after_send_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                target_id,
                trigger_evidence_id,
                output.strategy,
                output.drafts.safe,
                output.drafts.natural,
                output.drafts.progressive,
                json.dumps(output.observe_after_send),
                now,
                now,
            ),
        )
        self.conn.commit()
```

- [ ] **Step 4: Run memory writer tests**

Run:

```powershell
python -m pytest tests/test_memory_writer.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

```powershell
git add date_agent/agent/memory_writer.py tests/test_memory_writer.py
git commit -m "feat: add memory writer"
```

## Task 11: Agent Runtime

**Files:**
- Create: `date_agent/agent/runtime.py`
- Create: `tests/test_agent_runtime.py`

- [ ] **Step 1: Write failing runtime tests**

Create `tests/test_agent_runtime.py`:

```python
from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.llm.fake import FakeLlmClient


def test_runtime_requires_target_for_advice(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    output = AgentOutput.model_validate(
        {
            "facts": [],
            "inferences": [],
            "risk_for_user": [],
            "current_goal": "reply",
            "strategy": "reply",
            "drafts": {"safe": "a", "natural": "b", "progressive": "c"},
            "observe_after_send": [],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": False},
        }
    )
    runtime = AgentRuntime(conn=conn, llm=FakeLlmClient(output))

    response = runtime.handle_text(telegram_user_id=123, text="她回我这个怎么接")

    assert "哪个对象" in response


def test_runtime_generates_advice_for_active_target(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target("小A")
    repo.set_active_target(123, target.id)
    output = AgentOutput.model_validate(
        {
            "facts": [{"text": "她说哈哈", "evidence_ref": "current_input"}],
            "inferences": [{"claim": "她接住了轻松情绪", "confidence": 0.6, "evidence_refs": ["current_input"]}],
            "risk_for_user": ["别过度解释"],
            "current_goal": "延展轻松感",
            "strategy": "轻松回应",
            "drafts": {"safe": "哈哈还行", "natural": "那我收着点", "progressive": "那下次现场发挥"},
            "observe_after_send": ["看她是否继续接梗"],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": True},
        }
    )
    runtime = AgentRuntime(conn=conn, llm=FakeLlmClient(output))

    response = runtime.handle_text(telegram_user_id=123, text="她回：哈哈")

    assert "推荐发法" in response
    assert "那我收着点" in response


def test_runtime_switches_target_by_alias(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    target = repo.create_target("小A")
    output = AgentOutput.model_validate(
        {
            "facts": [],
            "inferences": [],
            "risk_for_user": [],
            "current_goal": "reply",
            "strategy": "reply",
            "drafts": {"safe": "a", "natural": "b", "progressive": "c"},
            "observe_after_send": [],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": False},
        }
    )
    runtime = AgentRuntime(conn=conn, llm=FakeLlmClient(output))

    response = runtime.handle_text(telegram_user_id=123, text="/use 小A")

    assert "已切换到对象：小A" in response
    assert repo.get_active_target(123).id == target.id
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_agent_runtime.py -v
```

Expected: FAIL because runtime does not exist.

- [ ] **Step 3: Implement minimal runtime**

Create `date_agent/agent/runtime.py`:

```python
import sqlite3

from date_agent.agent.context import ContextBuilder
from date_agent.agent.intent import IntentRouter
from date_agent.agent.memory_writer import MemoryWriter
from date_agent.db.repositories import Repository
from date_agent.llm.client import LlmClient


class AgentRuntime:
    def __init__(self, *, conn: sqlite3.Connection, llm: LlmClient):
        self.conn = conn
        self.repo = Repository(conn)
        self.llm = llm
        self.router = IntentRouter()
        self.context_builder = ContextBuilder()
        self.memory_writer = MemoryWriter(conn)

    def handle_text(self, *, telegram_user_id: int, text: str) -> str:
        intent = self.router.route(text)
        if intent.name == "target_create":
            target = self.repo.create_target(intent.args["alias"], source="telegram")
            self.repo.set_active_target(telegram_user_id, target.id)
            return f"已创建并切换到对象：{target.alias}"
        if intent.name == "target_switch":
            target = self.repo.find_target_by_alias(intent.args["alias"])
            if target is None:
                return f"没找到对象：{intent.args['alias']}。你可以先用 /new {intent.args['alias']} 建档。"
            self.repo.set_active_target(telegram_user_id, target.id)
            return f"已切换到对象：{target.alias}"
        active_target = self.repo.get_active_target(telegram_user_id)
        if intent.name in {"chat_advice", "evidence_ingest", "feedback", "date_review"} and active_target is None:
            return "这条内容是关于哪个对象？你可以先用 /new 小A 建档，或 /use 小A 切换。"

        evidence = None
        if active_target is not None:
            evidence = self.repo.add_evidence(
                target_id=active_target.id,
                source_type="chat_text",
                raw_content=text,
            )
        prompt = self.context_builder.build(
            user_summary="用户画像暂未完成。",
            target_summary=f"{active_target.alias}: {active_target.relationship_stage}" if active_target else None,
            recent_events=[],
            current_input=text,
            task=intent.name,
        )
        output = self.llm.complete(prompt)
        if active_target is not None and evidence is not None:
            self.memory_writer.write_advice(
                target_id=active_target.id,
                trigger_evidence_id=evidence.id,
                output=output,
            )
        return self._format_response(output)

    def _format_response(self, output) -> str:
        return (
            "先看事实：\n"
            + "\n".join(f"- {fact.text}" for fact in output.facts)
            + "\n\n我的判断：\n"
            + "\n".join(f"- {inf.claim}（置信度 {inf.confidence:.2f}）" for inf in output.inferences)
            + "\n\n你现在别做：\n"
            + "\n".join(f"- {risk}" for risk in output.risk_for_user)
            + f"\n\n这一轮目标：\n{output.current_goal}"
            + f"\n\n推荐发法：\n{output.drafts.natural}"
            + "\n\n备选：\n"
            + f"1. 稳妥版：{output.drafts.safe}\n"
            + f"2. 自然版：{output.drafts.natural}\n"
            + f"3. 推进版：{output.drafts.progressive}"
            + "\n\n发完观察：\n"
            + "\n".join(f"- {item}" for item in output.observe_after_send)
        )
```

- [ ] **Step 4: Run runtime tests**

Run:

```powershell
python -m pytest tests/test_agent_runtime.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit if git is available**

```powershell
git add date_agent/agent/runtime.py tests/test_agent_runtime.py
git commit -m "feat: add agent runtime"
```

## Task 12: Telegram Command Handlers and Polling App

**Files:**
- Create: `date_agent/telegram/handlers.py`
- Create: `date_agent/app.py`
- Modify: `date_agent/cli.py`
- Modify: `README.md`

- [ ] **Step 1: Add manual-run acceptance checklist to README**

Add a "Manual Smoke Test" section:

```markdown
## Manual Smoke Test

1. Create a Telegram bot with BotFather.
2. Copy `config.example.yaml` to `config.yaml`.
3. Set your Telegram user ID in `allowed_user_ids`.
4. Set `DATE_AGENT_API_KEY`.
5. Run `python -m date_agent --config config.yaml`.
6. Send `/start` to the bot.
7. Send `/new 小A`.
8. Send `她回我：哈哈，你还挺会说，怎么接？`.
9. Verify the bot replies with facts, judgment, goal, recommended draft, and observation points.
```

- [ ] **Step 2: Implement handler skeleton**

Create `date_agent/telegram/handlers.py`:

```python
from telegram import Update
from telegram.ext import ContextTypes

from date_agent.agent.runtime import AgentRuntime


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    runtime: AgentRuntime = context.application.bot_data["runtime"]
    if update.effective_user is None or update.message is None or update.message.text is None:
        return
    response = runtime.handle_text(
        telegram_user_id=update.effective_user.id,
        text=update.message.text,
    )
    await update.message.reply_text(response[:4000])
```

- [ ] **Step 3: Implement app factory**

Create `date_agent/app.py`:

```python
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from date_agent.agent.runtime import AgentRuntime
from date_agent.config import Config
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.llm.fake import FakeLlmClient
from date_agent.agent.output import AgentOutput
from date_agent.paths import database_path
from date_agent.telegram.handlers import handle_text


def build_application(config: Config) -> Application:
    conn = connect(database_path(config.storage.data_dir))
    migrate(conn)
    fake_output = AgentOutput.model_validate(
        {
            "facts": [{"text": "已收到你的信息", "evidence_ref": "current_input"}],
            "inferences": [{"claim": "需要进一步结合上下文判断", "confidence": 0.3, "evidence_refs": ["current_input"]}],
            "risk_for_user": ["不要急着连续补充解释"],
            "current_goal": "先保持轻松",
            "strategy": "低压力回应",
            "drafts": {"safe": "我先想想", "natural": "哈哈我收着点", "progressive": "那下次现场发挥"},
            "observe_after_send": ["看她是否继续延展话题"],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": True},
        }
    )
    runtime = AgentRuntime(conn=conn, llm=FakeLlmClient(fake_output))
    app = Application.builder().token(config.telegram.bot_token).build()
    app.bot_data["runtime"] = runtime
    app.add_handler(CommandHandler(["start", "new", "use", "targets", "me", "profile", "feedback", "undo", "help"], handle_text))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    return app
```

- [ ] **Step 4: Update CLI to run polling**

Modify `date_agent/cli.py`:

```python
import argparse

from date_agent.app import build_application
from date_agent.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    app = build_application(config)
    app.run_polling()
```

- [ ] **Step 5: Run full test suite**

Run:

```powershell
python -m pytest -v
```

Expected: PASS.

- [ ] **Step 6: Commit if git is available**

```powershell
git add date_agent/app.py date_agent/telegram/handlers.py date_agent/cli.py README.md
git commit -m "feat: add telegram polling app"
```

## Task 13: Replace Fake LLM with OpenAI-Compatible Client

**Files:**
- Modify: `date_agent/llm/client.py`
- Create: `tests/test_llm_client.py`
- Modify: `date_agent/app.py`

- [ ] **Step 1: Write tests for parsing JSON model output**

Create `tests/test_llm_client.py`:

```python
import json

from date_agent.agent.output import AgentOutput
from date_agent.llm.client import parse_agent_output_json


def test_parse_agent_output_json():
    payload = {
        "facts": [],
        "inferences": [],
        "risk_for_user": [],
        "current_goal": "reply",
        "strategy": "reply",
        "drafts": {"safe": "a", "natural": "b", "progressive": "c"},
        "observe_after_send": [],
        "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": False},
    }

    output = parse_agent_output_json(json.dumps(payload))

    assert isinstance(output, AgentOutput)
    assert output.drafts.natural == "b"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m pytest tests/test_llm_client.py -v
```

Expected: FAIL because parser does not exist.

- [ ] **Step 3: Implement parser and OpenAI-compatible client**

Modify `date_agent/llm/client.py`:

```python
import json
from typing import Protocol

from openai import OpenAI

from date_agent.agent.output import AgentOutput
from date_agent.config import LlmConfig


class LlmClient(Protocol):
    def complete(self, prompt: str) -> AgentOutput:
        ...


def parse_agent_output_json(content: str) -> AgentOutput:
    return AgentOutput.model_validate(json.loads(content))


class OpenAiCompatibleClient:
    def __init__(self, config: LlmConfig):
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def complete(self, prompt: str) -> AgentOutput:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": "Return only valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        content = response.choices[0].message.content or "{}"
        return parse_agent_output_json(content)
```

- [ ] **Step 4: Wire real client into app**

Modify `date_agent/app.py` to use `OpenAiCompatibleClient(config.llm)` instead of `FakeLlmClient`, while keeping fake client available only in tests.

- [ ] **Step 5: Run tests**

Run:

```powershell
python -m pytest -v
```

Expected: PASS.

- [ ] **Step 6: Commit if git is available**

```powershell
git add date_agent/llm/client.py date_agent/app.py tests/test_llm_client.py
git commit -m "feat: add openai compatible llm client"
```

## Task 14: End-to-End Memory Isolation Test

**Files:**
- Create: `tests/test_memory_isolation_e2e.py`

- [ ] **Step 1: Write E2E isolation test**

Create `tests/test_memory_isolation_e2e.py`:

```python
from date_agent.agent.output import AgentOutput
from date_agent.agent.runtime import AgentRuntime
from date_agent.db.connection import connect
from date_agent.db.migrations import migrate
from date_agent.db.repositories import Repository
from date_agent.llm.fake import FakeLlmClient


def make_output(text):
    return AgentOutput.model_validate(
        {
            "facts": [{"text": text, "evidence_ref": "current_input"}],
            "inferences": [{"claim": f"{text} insight", "confidence": 0.5, "evidence_refs": ["current_input"]}],
            "risk_for_user": [],
            "current_goal": "reply",
            "strategy": "reply",
            "drafts": {"safe": "safe", "natural": "natural", "progressive": "progressive"},
            "observe_after_send": [],
            "memory_patch": {"new_events": [], "new_insights": [], "updated_stage": None, "pending_feedback": True},
        }
    )


def test_target_context_does_not_cross_contaminate(tmp_path):
    conn = connect(tmp_path / "state.db")
    migrate(conn)
    repo = Repository(conn)
    repo.upsert_telegram_user(123, allowed=True)
    a = repo.create_target("小A")
    b = repo.create_target("小B")

    repo.set_active_target(123, a.id)
    runtime_a = AgentRuntime(conn=conn, llm=FakeLlmClient(make_output("A fact")))
    runtime_a.handle_text(telegram_user_id=123, text="A 的聊天")

    repo.set_active_target(123, b.id)
    runtime_b = AgentRuntime(conn=conn, llm=FakeLlmClient(make_output("B fact")))
    runtime_b.handle_text(telegram_user_id=123, text="B 的聊天")

    a_evidence = repo.list_evidence_for_target(a.id)
    b_evidence = repo.list_evidence_for_target(b.id)

    assert [item.raw_content for item in a_evidence] == ["A 的聊天"]
    assert [item.raw_content for item in b_evidence] == ["B 的聊天"]
```

- [ ] **Step 2: Run E2E test**

Run:

```powershell
python -m pytest tests/test_memory_isolation_e2e.py -v
```

Expected: PASS.

- [ ] **Step 3: Run full suite**

Run:

```powershell
python -m pytest -v
```

Expected: PASS.

- [ ] **Step 4: Commit if git is available**

```powershell
git add tests/test_memory_isolation_e2e.py
git commit -m "test: verify target memory isolation"
```

## Task 15: Final Verification and Documentation

**Files:**
- Modify: `README.md`
- Modify: `config.example.yaml`

- [ ] **Step 1: Review acceptance criteria from spec**

Open:

```powershell
Get-Content docs\superpowers\specs\2026-06-04-date-agent-design.md
```

Verify each v0.1 acceptance item has an implementation or a documented limitation.

- [ ] **Step 2: Run full test suite**

Run:

```powershell
python -m pytest -v
```

Expected: all tests PASS.

- [ ] **Step 3: Run CLI smoke check**

Run:

```powershell
python -m date_agent --help
```

Expected: help text shows `--config`.

- [ ] **Step 4: Confirm no secrets in config**

Run:

```powershell
Select-String -Path config.example.yaml,README.md -Pattern "api_key|bot_token|secret" -CaseSensitive
```

Expected: examples only; no real secret values.

- [ ] **Step 5: Update README with current limitations**

Add:

```markdown
## v0.1 Limitations

- Single Telegram user only.
- Private chat only.
- No automatic message sending to romantic targets.
- Screenshot understanding depends on the configured model.
- No vector database in v0.1.
```

- [ ] **Step 6: Commit if git is available**

```powershell
git add README.md config.example.yaml
git commit -m "docs: add v0.1 usage notes"
```

## Execution Notes

- Use TDD for each task: write failing test, confirm failure, implement minimal code, confirm pass.
- Keep commits small if a git repository exists.
- Do not add Web UI, multi-user auth, group chat, or social scraping in v0.1.
- Do not store real API keys in files.
- Keep object isolation as a non-negotiable invariant.
- If the implementation deviates from this plan, update the plan and spec before continuing.

## Plan Acceptance Checklist

- [ ] Project scaffolding is defined.
- [ ] SQLite schema is defined.
- [ ] Telegram private-chat gateway is defined.
- [ ] Intent routing is defined.
- [ ] Context assembly is defined.
- [ ] LLM output contract is defined.
- [ ] Memory writer and undo transaction support are defined.
- [ ] Target isolation tests are defined.
- [ ] Manual smoke testing is defined.
- [ ] Current no-git workspace limitation is acknowledged.
