"""Service settings, read once from the environment (and ``.env``) and validated by pydantic.

Every variable is optional; the defaults reproduce the v1.0 behaviour. See ``.env.example``.
LLM variables (``LLM_*``, ``GROQ_API_KEY``) are read by ``llm.client.LLMSettings``.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from domains import DEFAULT_DOMAIN, DOMAINS, Domain, get_domain

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # Which domain pack to serve: "shop" (Delta Cart marketplace, default) or "wallet" (the v1.0 domain).
    domain: str = DEFAULT_DOMAIN
    # Optional overrides; empty means "use the domain pack's own value".
    db_path: Path | None = None
    trace_path: Path = ROOT / "logs" / "traces.jsonl"
    trace_log_query: bool = False
    request_timeout_s: float = Field(default=60.0, gt=0)
    warmup_query: str = "what's the weather like in Cairo"  # refused by the route model: no LLM call
    demo_mode: bool = False
    # Router: v1 (route-e5small, default) or v2 (package routing, shop domain only). v2 becomes the default
    # only when it passes docs/report/phase2_ship_rule.md.
    router: Literal["v1", "v2"] = "v1"
    router_run: str = "router-v2"  # folder under results/runs with the v2 weights
    # "Today" for the SQL prompt. Each dataset has its own reference date, which is the default;
    # set REFERENCE_DATE for a live database.
    reference_date: date | None = None
    # Comma-separated list in the environment, e.g. CORS_ORIGINS=http://localhost:3000,https://demo.example
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @field_validator("domain")
    @classmethod
    def _known_domain(cls, value: str) -> str:
        if value not in DOMAINS:
            raise ValueError(f"DOMAIN must be one of {sorted(DOMAINS)}")
        return value

    @model_validator(mode="after")
    def _router_fits_domain(self) -> Settings:
        if self.router == "v2" and self.domain != "shop":
            raise ValueError("ROUTER=v2 is trained for DOMAIN=shop only")
        return self

    @property
    def domain_pack(self) -> Domain:
        return get_domain(self.domain)

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path or self.domain_pack.db_path

    @property
    def resolved_reference_date(self) -> date:
        return self.reference_date or self.domain_pack.reference_date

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
