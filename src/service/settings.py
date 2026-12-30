"""Service settings, read once from the environment (and ``.env``) and validated by pydantic.

Every variable is optional. See ``.env.example``.
LLM variables (``LLM_*``, ``GROQ_API_KEY``) are read by ``llm.client.LLMSettings``.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from domains import DEFAULT_DOMAIN, DOMAINS, Domain, get_domain
from routing.router import DEFAULT_RUN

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
    warmup_query: str = "what's the weather like in Cairo"  # refused by both routers: no LLM call
    demo_mode: bool = False
    # Router: v1 (route-e5small) or v2 (package routing, shop domain only). Empty means the domain pack's own:
    # v2 for the shop, v1 for the wallet.
    router: Literal["v1", "v2"] | None = None
    router_run: str = DEFAULT_RUN  # folder under results/runs with the v2 weights
    # "Today" for the SQL prompt. Each dataset has its own reference date, which is the default;
    # set REFERENCE_DATE for a live database.
    reference_date: date | None = None
    # Login (service.auth). Without a secret every start makes a new one, and a restart signs everybody out.
    accounts_path: Path = ROOT / "data" / "db" / "accounts.db"
    auth_secret: SecretStr | None = None
    login_minutes: int = Field(default=60, ge=1, le=1440)
    # Comma-separated list in the environment, e.g. CORS_ORIGINS=http://localhost:3000,https://demo.example
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Limits (service.limits); 0 turns one off. A caller is the signed-in account, or the address of a guest.
    rate_limit_caller: int = Field(default=20, ge=0)  # requests per minute
    rate_limit_total: int = Field(default=60, ge=0)
    max_active_requests: int = Field(default=20, ge=0)  # more at the same time get "busy" at once
    # auto: the 8-bit models on a CPU, the full ones on a GPU (rag.retriever.load_search_models)
    search_models: Literal["auto", "full", "onnx"] = "auto"
    # Where the traces go, e.g. http://localhost:6006 (Phoenix). Empty: no traces.
    otel_exporter_otlp_endpoint: str | None = None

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
    def resolved_router(self) -> str:
        return self.router or self.domain_pack.router

    @property
    def resolved_reference_date(self) -> date:
        return self.reference_date or self.domain_pack.reference_date

    @field_validator("auth_secret")
    @classmethod
    def _long_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None or not value.get_secret_value():
            return None
        if len(value.get_secret_value()) < 32:
            raise ValueError("AUTH_SECRET needs at least 32 characters: python -c \"import secrets; print(secrets.token_urlsafe(48))\"")
        return value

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
