"""Public response schema (Pydantic v2) and the AgentResult -> response mapper."""
from __future__ import annotations

import logging
import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from agent.core import AgentResult

logger = logging.getLogger("agent.schemas")

Language = Literal["ar", "en"]
Tool = Literal["rag", "sql", "rag+sql"]
Option = Literal["rag", "sql", "rag+sql", "handoff"]
RefusalReason = Literal["no_evidence", "out_of_scope", "unsafe_request", "policy", "login_required"]
ErrorCode = Literal["timeout", "llm_unavailable", "llm_error", "internal_error", "model_error", "invalid_response",
                    "unauthorized", "rate_limited", "busy", "starting"]

ERROR_MESSAGES: dict[str, str] = {
    "timeout": "The request timed out. Please try again.",
    "unauthorized": "Please sign in again.",
    "rate_limited": "Too many questions in a short time. Please wait a moment and try again.",
    "busy": "Many people are asking right now. Please try again in a moment.",
    "starting": "The assistant is starting. Please try again in a minute.",
    "llm_unavailable": "The language model is temporarily unavailable. Please try again shortly.",
    "llm_error": "The language model returned an error.",
    "internal_error": "Internal error.",
    "model_error": "A classifier failed to run.",
    "invalid_response": "The system produced an invalid response and withheld it.",
}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)
    # The same id in every message of a conversation lets the assistant use the earlier ones. Without it, it forgets.
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    flags: dict[str, bool] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    degraded: bool = False


class Citation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    doc_id: str
    chunk_id: str
    title: str = ""
    heading: str | None = None
    status: str | None = None
    snippet: str = ""
    passage: str = ""                                    # the whole passage, and the sentences of it that the answer is based on
    quotes: list[str] = Field(default_factory=list)


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)  # a validation error in the log shows no order data
    request_id: str
    language: Language
    intent: str | None = None            # Part A model output: logged only, never used for routing
    intent_confidence: float | None = None
    route: str
    route_confidence: float
    metadata: Metadata


class RagAnswer(_Base):
    type: Literal["rag_answer"] = "rag_answer"
    status: Literal["success"] = "success"
    tool: Literal["rag"] = "rag"
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class SqlAnswer(_Base):
    type: Literal["sql_answer"] = "sql_answer"
    status: Literal["success"] = "success"
    tool: Literal["sql"] = "sql"
    answer: str = Field(min_length=1)
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int = Field(ge=0)
    truncated: bool


class CombinedAnswer(_Base):
    """Router v2: order facts and policy text for one question."""
    type: Literal["combined_answer"] = "combined_answer"
    status: Literal["success"] = "success"
    tool: Literal["rag+sql"] = "rag+sql"
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int = Field(ge=0)
    truncated: bool


class Clarification(_Base):
    type: Literal["clarification"] = "clarification"
    status: Literal["clarify"] = "clarify"
    message: str = Field(min_length=1)
    tool: Tool | None = None
    options: list[Option] = Field(default_factory=list)  # router v2: the actions the question offers


class Handoff(_Base):
    """Router v2: a person has to do this."""
    type: Literal["handoff"] = "handoff"
    status: Literal["handoff"] = "handoff"
    message: str = Field(min_length=1)


class Refusal(_Base):
    type: Literal["refusal"] = "refusal"
    status: Literal["refused"] = "refused"
    reason: RefusalReason
    message: str = Field(min_length=1)
    tool: Tool | None = None
    sql: str | None = None
    row_count: int | None = None


class ErrorResponse(_Base):
    type: Literal["error"] = "error"
    status: Literal["error"] = "error"
    code: ErrorCode
    message: str
    retryable: bool


ChatResponse = Annotated[
    RagAnswer | SqlAnswer | CombinedAnswer | Clarification | Handoff | Refusal | ErrorResponse,
    Field(discriminator="type"),
]
RESPONSE_ADAPTER: TypeAdapter[ChatResponse] = TypeAdapter(ChatResponse)


def new_request_id() -> str:
    return uuid.uuid4().hex


def _lang(r: AgentResult) -> Language:
    return "ar" if r.language == "ar" else "en"


def _base(r: AgentResult, request_id: str) -> dict[str, Any]:
    return dict(
        request_id=request_id, language=_lang(r),
        intent=r.intent, intent_confidence=r.intent_confidence,
        route=r.route, route_confidence=r.route_confidence,
        metadata=Metadata(flags=r.flags, timings_ms=r.timings_ms, degraded=r.degraded),
    )


def _map(r: AgentResult, request_id: str) -> ChatResponse:
    base = _base(r, request_id)
    if r.status == "answered":
        if r.tool == "rag":
            return RagAnswer(answer=r.answer, citations=[Citation.model_validate(c) for c in r.citations], **base)
        sql = dict(sql=r.sql, columns=r.columns, rows=r.rows, row_count=r.row_count, truncated=r.truncated)
        if r.tool == "sql":
            # model_validate: AgentResult fields are loosely typed; pydantic checks them at runtime.
            return SqlAnswer.model_validate(dict(answer=r.answer, **sql, **base))
        if r.tool == "rag+sql":
            return CombinedAnswer.model_validate(dict(answer=r.answer, citations=r.citations, **sql, **base))
        raise ValueError(f"answered result without a tool: {r.tool!r}")
    if r.status == "clarify":
        return Clarification.model_validate(dict(message=r.answer, tool=r.tool, options=getattr(r, "options", []), **base))
    if r.status == "handoff":
        return Handoff.model_validate(dict(message=r.answer, **base))
    if r.status == "refused":
        return Refusal.model_validate(dict(reason=r.refusal_reason, message=r.answer, tool=r.tool,
                                           sql=r.sql, row_count=r.row_count, **base))
    if r.status == "error":
        code = r.error_code or "internal_error"
        return ErrorResponse.model_validate(dict(code=code, message=ERROR_MESSAGES.get(code, "Request failed."),
                                                 retryable=r.retryable, **base))
    raise ValueError(f"unknown status {r.status!r}")


def to_response(r: AgentResult, request_id: str) -> ChatResponse:
    """Map and validate; an invalid combination becomes an `invalid_response` error, never a bad answer."""
    try:
        return _map(r, request_id)
    except ValueError:  # pydantic.ValidationError subclasses ValueError (pydantic-core)
        logger.exception("response validation failed (request_id=%s)", request_id)
        return ErrorResponse(
            request_id=request_id, language=_lang(r), route="none", route_confidence=0.0,
            metadata=Metadata(), code="invalid_response",
            message=ERROR_MESSAGES["invalid_response"], retryable=False,
        )
