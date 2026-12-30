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
from opentelemetry import trace as otel

from agent.memory import SessionStore
from agent.schemas import (
    ERROR_MESSAGES,
    RESPONSE_ADAPTER,
    ChatRequest,
    ErrorResponse,
    new_request_id,
    to_response,
)
from rag.dialect import reply_language
from service.accounts import AccountStore
from service.auth import Auth, LoginRefused, LoginRequest, NotSignedIn
from service.limits import Limits
from service.metrics import Metrics
from service.ops import last_drift, overview, tail
from service.settings import Settings, get_settings
from service.trace_log import TraceWriter, build_record
from service.tracing import start_tracing

log = logging.getLogger("support.service")
tracer = otel.get_tracer("support_assistant")

MAX_BODY_BYTES = 16_384  # a question has at most 2,000 characters


REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

SIGN_IN_AGAIN = "Your login has ended. Please sign in again."
ERROR_HTTP_STATUS = {
    "unauthorized": 401,
    "rate_limited": 429,
    "busy": 503,
    "starting": 503,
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


def _build_real_agent(settings: Settings, metrics: Metrics) -> Any:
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
        search_models=settings.search_models,
        resilient=True,
        observe=metrics.llm_call,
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
    on_load_failed: Callable[[], None] | None = None,
) -> FastAPI:
    """Build the API. ``mode`` is reported by /health; "demo-stub" marks the canned-answer demo agent. The models load while the server
    already answers /livez and /readyz. ``on_load_failed`` is called when they cannot be loaded."""
    settings = settings or get_settings()
    timeout_s = request_timeout_s if request_timeout_s is not None else settings.request_timeout_s
    trace = TraceWriter(trace_path or settings.trace_path)
    log_query = settings.trace_log_query
    auth = Auth(AccountStore(settings.accounts_path), settings.auth_secret.get_secret_value() if settings.auth_secret else None,
                settings.login_minutes * 60)
    metrics = Metrics()
    limits = Limits(settings.rate_limit_caller, settings.rate_limit_total, settings.max_active_requests)

    async def load(app: FastAPI) -> None:
        try:
            bundle = app.state.bundle = await asyncio.to_thread(_build_real_agent, settings, metrics)
        except Exception:
            log.exception("the models could not be loaded")
            app.state.failed = True
            if on_load_failed is not None:
                on_load_failed()
            return
        metrics.watch_breaker(lambda: bundle.resilient.breaker.state)
        app.state.versions = bundle.versions
        metrics.versions.labels(**bundle.versions).set(1)
        log.info("router %(router)s, search index %(index)s", bundle.versions)
        app.state.agent = bundle.agent
        await _warm_up(bundle.agent, settings.warmup_query)
        set_ready(app, True)

    def set_ready(app: FastAPI, ready: bool) -> None:
        app.state.ready = ready
        metrics.ready.set(ready)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        provider = start_tracing(settings.otel_exporter_otlp_endpoint)
        loading = None
        if agent is not None:
            app.state.agent = agent
            set_ready(app, True)
        else:
            loading = asyncio.create_task(load(app))
        try:
            yield
        finally:
            set_ready(app, False)
            if loading is not None:
                loading.cancel()
                await asyncio.gather(loading, return_exceptions=True)
            if app.state.bundle is not None:
                await app.state.bundle.aclose()
            if provider is not None:
                await asyncio.to_thread(provider.shutdown)

    # FastAPI's own telemetry is off: it adds a span for each health check, and the address of the visitor.
    app = FastAPI(title=f"{settings.domain_pack.brand} Support Assistant", lifespan=lifespan,
                  telemetry={"tracing": False, "operation_spans": False, "metrics": False, "logs": False, "auto_configure": False})
    app.state.ready, app.state.failed, app.state.bundle, app.state.versions = False, False, None, {}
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
            length = request.headers.get("content-length", "0")
            too_long = not length.isdigit() or int(length) > MAX_BODY_BYTES
            response = (JSONResponse({"code": "too_long", "message": "The request is too long."}, status_code=413) if too_long
                        else await call_next(request))
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Backend-Mode"] = mode
        return response

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok" if app.state.ready else "starting", "model_ready": bool(app.state.ready), "mode": mode}

    @app.get("/livez")
    async def livez() -> JSONResponse:
        """Is the process healthy? 500 only when the models could not be loaded, and then a restart is right."""
        return JSONResponse({"alive": not app.state.failed}, status_code=500 if app.state.failed else 200)

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        """Can it answer now? The LLM does not count: without it there are still answers from the documents and the order facts."""
        resilient = getattr(app.state.bundle, "resilient", None)
        return JSONResponse({"ready": bool(app.state.ready), "llm": resilient.breaker.state if resilient else None, **app.state.versions},
                            status_code=200 if app.state.ready else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics_text() -> Response:
        return Response(metrics.text(), media_type="text/plain; version=0.0.4; charset=utf-8")

    def address(request: Request) -> str:
        """The web page sends the address of its visitor in X-Forwarded-For. uvicorn puts it here when it trusts the sender."""
        return f"ip:{request.client.host}" if request.client else "ip:?"

    @app.post("/login")
    async def login(body: LoginRequest, request: Request) -> JSONResponse:
        if wait := limits.caller.take(f"login {address(request)}"):
            metrics.limited.labels("login").inc()
            return JSONResponse({"code": "too_many_tries", "message": "Too many tries. Please try again later."},
                                status_code=429, headers={"Retry-After": str(wait)})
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

    @app.get("/ops")
    async def ops(authorization: Annotated[str | None, Header()] = None) -> JSONResponse:
        """Numbers for the ops page. Support agents only: the list shows when customers write and what they need."""
        try:
            user = auth.user_of(authorization)
        except NotSignedIn:
            user = None
        if user is None or user.role != "agent":
            code, message = (401, SIGN_IN_AGAIN) if user is None else (403, "Only a support agent can see this.")
            return JSONResponse({"code": "unauthorized", "message": message}, status_code=code)
        resilient = getattr(app.state.bundle, "resilient", None)
        requests, drift = await asyncio.to_thread(lambda: (overview(tail(trace.path)), last_drift(trace.path.with_name("drift.json"))))
        now = {"ready": bool(app.state.ready), "llm": resilient.breaker.state if resilient else None, "active": limits.active,
               "mode": mode, **app.state.versions}
        return JSONResponse({"now": now, **requests, "drift": drift}, headers={"Cache-Control": "no-store"})

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request,
                   authorization: Annotated[str | None, Header()] = None) -> JSONResponse:
        with tracer.start_as_current_span("invoke_agent support-assistant", record_exception=False) as span:
            return await answer(body, request, authorization, span)

    def turned_away(user: Any | None, request: Request) -> tuple[str, int] | None:
        """The code of the error and the seconds to wait, before any model runs."""
        if limit := limits.check(f"user:{user.name}" if user else address(request)):
            metrics.limited.labels(limit[0]).inc()
            return "rate_limited", limit[1]
        if not app.state.ready:
            return "starting", 15
        if limits.full:
            metrics.limited.labels("active").inc()
            return "busy", 10
        return None

    async def run_agent(body: ChatRequest, user: Any | None) -> Any:
        who: dict[str, Any] = {"user": user} if user else {}
        if body.conversation_id:  # each user has their own conversations, also when somebody else sends the same id
            who["session"] = app.state.sessions.get(f"{user.name if user else ''}:{body.conversation_id}")
        limits.active += 1
        metrics.active.set(limits.active)
        try:
            return await asyncio.wait_for(app.state.agent.handle(body.query, **who), timeout=timeout_s)
        finally:
            limits.active -= 1
            metrics.active.set(limits.active)

    async def answer(body: ChatRequest, request: Request, authorization: str | None, span: otel.Span) -> JSONResponse:
        rid = request_id_var.get()
        t0 = time.perf_counter()
        result, user, wait = None, None, 0
        try:
            try:
                user = auth.user_of(authorization)
            except NotSignedIn:  # counts too, or guessing tokens would have no limit
                if not limits.caller.take(address(request)):
                    raise
            if stop := turned_away(user, request):
                code, wait = stop
                response: Any = error_response(rid, body.query, code, ERROR_MESSAGES[code], True)
            else:
                result = await run_agent(body, user)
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
        span.set_attributes({"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "support-assistant", "request.id": rid,
                             "assistant.status": str(payload["status"]), "assistant.route": str(payload.get("route")),
                             "assistant.language": str(payload.get("language")), "user.role": user.role if user else "guest"})
        if wait:  # one line in the traces for each of these would fill the disk; /metrics counts them
            return JSONResponse(payload, status_code=http_status, headers={"Retry-After": str(wait)})
        metrics.chat(payload, result, wall_ms / 1000)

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
                    router=app.state.versions.get("router"),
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
