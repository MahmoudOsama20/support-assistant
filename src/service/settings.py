"""Service settings, read once from the environment (and ``.env``) and validated by pydantic.

Every variable is optional; the defaults reproduce the v1.0 behaviour. See ``.env.example``.
LLM variables (``LLM_*``, ``GROQ_API_KEY``) are read by ``llm.client.LLMSettings``.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from supportdb.seed import REFERENCE_DATE as DATASET_REFERENCE_DATE

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    db_path: Path = ROOT / "data" / "db" / "support.db"
    trace_path: Path = ROOT / "logs" / "traces.jsonl"
    trace_log_query: bool = False
    request_timeout_s: float = Field(default=60.0, gt=0)
    warmup_query: str = "what's the weather like in Cairo"  # refused by the route model: no LLM call
    demo_mode: bool = False
    # "Today" for the SQL prompt. The seeded database is generated relative to the dataset's
    # reference date, so that is the default; set REFERENCE_DATE for a live database.
    reference_date: date = DATASET_REFERENCE_DATE
    # Comma-separated list in the environment, e.g. CORS_ORIGINS=http://localhost:3000,https://demo.example
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [o.strip() for o in value.split(",") if o.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard(cls, value: list[str]) -> list[str]:
        if "*" in value:
            raise ValueError("CORS_ORIGINS must list explicit origins; '*' is not allowed")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
