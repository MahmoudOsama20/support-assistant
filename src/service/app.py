"""Async FastAPI service around the support agent."""
from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agent.memory import SessionStore
from agent.schemas import (
    RESPONSE_ADAPTER,
    ChatRequest,
    ErrorResponse,
    new_request_id,
    to_response,
)
from rag.dialect import reply_language
from service.accounts import AccountStore
from service.auth import Auth, LoginRefused, LoginRequest, NotSignedIn
from service.settings import Settings, get_settings
from service.trace_log import TraceWriter, build_record

log = logging.getLogger("support.service")


REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

SIGN_IN_AGAIN = "Your login has ended. Please sign in again."
ERROR_HTTP_STATUS = {
    "unauthorized": 401,
    "timeout": 504,
    "llm_unavailable": 503,
    "llm_error": 502,
    "invalid_response": 502,
    "model_error": 500,
    "internal_error": 500,
}


def error_response(request_id: str, query: str, code: str, message: str, retryable: bool) -> ErrorResponse:
    """Service-level error (timeout / crash) in the same schema as agent errors."""
    return ErrorResponse.model_validate(
        {
            "request_id": request_id,
            "language": reply_language(query),
            "intent": None,
            "intent_confidence": None,
            "route": "none",
            "route_confidence": 0.0,
            "metadata": {"flags": {}, "timings_ms": {}, "degraded": True},
            "type": "error",
            "status": "error",
            "code": code,
            "message": message,
            "retryable": retryable,
        }
    )


def _build_real_agent(settings: Settings) -> Any:
    # Heavy imports stay here so importing this module never loads torch.
    from agent.build import build_agent, pick_device
    from agent.core import AgentConfig

    return build_agent(
        config=AgentConfig(domain=settings.domain),
        domain=settings.domain,
        db_path=settings.resolved_db_path,
        today=settings.resolved_reference_date,
        device=pick_device(),
        with_intent=True,
        router=settings.resolved_router,
        router_run=settings.router_run,
    )


async def _warm_up(agent: Any, query: str) -> None:
    try:
        t0 = time.perf_counter()
        await agent.handle(query)
        log.info("warm-up done in %.0f ms", (time.perf_counter() - t0) * 1000)
    except Exception:
        log.exception("warm-up failed (continuing)")


def create_app(
    *,
    agent: Any | None = None,
    trace_path: Path | str | None = None,
    request_timeout_s: float | None = None,
    settings: Settings | None = None,
    mode: str = "full",
) -> FastAPI:
    """Build the API. ``mode`` is reported by /health; "demo-stub" marks the canned-answer demo agent."""
    settings = settings or get_settings()
    timeout_s = request_timeout_s if request_timeout_s is not None else settings.request_timeout_s
    trace = TraceWriter(trace_path or settings.trace_path)
    log_query = settings.trace_log_query
    auth = Auth(AccountStore(settings.accounts_path), settings.auth_secret.get_secret_value() if settings.auth_secret else None,
                settings.login_minutes * 60)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        bundle = None
        if agent is not None:
            app.state.agent = agent
        else:
            bundle = _build_real_agent(settings)  # blocking, once, at startup
            app.state.agent = bundle.agent
            await _warm_up(app.state.agent, settings.warmup_query)
        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            if bundle is not None:
                await bundle.aclose()

    app = FastAPI(title=f"{settings.domain_pack.brand} Support Assistant", lifespan=lifespan)
    app.state.ready = False
    app.state.sessions = SessionStore()  # in this process only: it is empty after a restart

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,  # explicit list; never "*"
        allow_credentials=False,  # the API uses no cookies
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_id_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if REQUEST_ID_RE.fullmatch(incoming) else new_request_id()
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Backend-Mode"] = mode
        return response

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok" if app.state.ready else "starting", "model_ready": bool(app.state.ready), "mode": mode}

    @app.post("/login")
    async def login(body: LoginRequest) -> JSONResponse:
        try:
            token, user = await auth.login(body.name, body.password)
        except LoginRefused as exc:
            if exc.wait_s:
                return JSONResponse({"code": "too_many_tries", "message": "Too many wrong passwords. Please try again later."},
                                    status_code=429, headers={"Retry-After": str(exc.wait_s)})
            return JSONResponse({"code": "wrong_login", "message": "The name or the password is wrong."}, status_code=401)
        return JSONResponse({"token": token, "expires_in": auth.ttl_s, "user": {"name": user.name, "role": user.role}},
                            headers={"Cache-Control": "no-store"})

    @app.get("/me")
    async def me(authorization: Annotated[str | None, Header()] = None) -> JSONResponse:
        try:
            user = auth.user_of(authorization)
        except NotSignedIn:
            return JSONResponse({"code": "unauthorized", "message": SIGN_IN_AGAIN}, status_code=401)
        return JSONResponse({"user": user and {"name": user.name, "role": user.role}}, headers={"Cache-Control": "no-store"})

    @app.post("/chat")
    async def chat(body: ChatRequest, authorization: Annotated[str | None, Header()] = None) -> JSONResponse:
        rid = request_id_var.get()
        t0 = time.perf_counter()
        result = None
        user = None
        try:
            user = auth.user_of(authorization)
            who: dict[str, Any] = {"user": user} if user else {}
            if body.conversation_id:  # each user has their own conversations, also when somebody else sends the same id
                who["session"] = app.state.sessions.get(f"{user.name if user else ''}:{body.conversation_id}")
            result = await asyncio.wait_for(app.state.agent.handle(body.query, **who), timeout=timeout_s)
            response = to_response(result, rid)
        except NotSignedIn:
            response = error_response(rid, body.query, "unauthorized", SIGN_IN_AGAIN, False)
        except TimeoutError:
            log.warning("request %s hit the global timeout (%.1f s)", rid, timeout_s)
            response = error_response(rid, body.query, "timeout", "The request took too long. Please try again.", True)
        except Exception:
            log.exception("request %s crashed", rid)
            response = error_response(rid, body.query, "internal_error", "Internal error.", False)

        payload = RESPONSE_ADAPTER.dump_python(response, mode="json")
        http_status = 200 if payload["status"] != "error" else ERROR_HTTP_STATUS.get(payload.get("code"), 500)
        wall_ms = (time.perf_counter() - t0) * 1000

        try:
            await trace.write(
                build_record(
                    request_id=rid,
                    query=body.query,
                    wall_ms=wall_ms,
                    http_status=http_status,
                    payload=payload,
                    result=result,
                    log_query=log_query,
                    role=user.role if user else None,
                    user=auth.log_id(user),
                )
            )
        except Exception:
            log.exception("trace write failed for %s", rid)

        log.info(
            "request %s route=%s status=%s http=%d total=%.0f ms",
            rid, payload.get("route"), payload["status"], http_status, wall_ms,
        )
        return JSONResponse(payload, status_code=http_status)

    return app


app = create_app()
