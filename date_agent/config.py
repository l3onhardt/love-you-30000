from pathlib import Path
import os
from typing import Literal

import yaml
from pydantic import BaseModel, Field, StrictInt, field_validator


class TelegramConfig(BaseModel):
    bot_token: str
    allowed_user_ids: list[StrictInt]
    mode: Literal["polling"] = "polling"

    @field_validator("bot_token")
    @classmethod
    def require_bot_token(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("bot_token must not be empty")
        return value

    @field_validator("allowed_user_ids")
    @classmethod
    def require_single_operator(cls, value: list[int]) -> list[int]:
        if len(value) != 1:
            raise ValueError("allowed_user_ids must contain exactly one Telegram user ID")
        return value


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
