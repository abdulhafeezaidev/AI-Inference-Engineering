import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from service.admission import BoundedAdmissionController, DeadlineExceededError, OverloadError
from service.lifecycle import ServiceLifecycle, ServiceState
from service.settings import ServiceSettings, validate_settings_or_raise
from service.streaming import StreamingBackend

logger = logging.getLogger("inference.service")
logging.basicConfig(level=logging.INFO, format="%(message)s")


class FakeInferenceBackend:
    """Deterministic fake backend interface for contract and lifecycle verification."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.loaded = False

    async def load(self, delay_sec: float = 0.0) -> None:
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)
        self.loaded = True

    async def unload(self) -> None:
        self.loaded = False

    async def generate(self, prompt: str, max_new_tokens: int) -> tuple[str, int]:
        await asyncio.sleep(0.005)
        generated_tokens = min(max_new_tokens, max(1, len(prompt.split()) + 3))
        text = f"[{self.model_id}] Echo({generated_tokens} tok): {prompt[:64]}"
        return text, generated_tokens


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Non-empty input prompt")
    max_new_tokens: int = Field(default=32, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = Field(default=False)
    num_chunks: int = Field(default=5, ge=1, le=100)
    chunk_delay_sec: float = Field(default=0.02, ge=0.0, le=5.0)
    fail_on_chunk: Optional[int] = Field(default=None, ge=1)


class GenerateResponse(BaseModel):
    request_id: str
    model_id: str
    output_text: str
    tokens_generated: int
    latency_ms: float


class ErrorDetail(BaseModel):
    request_id: str
    error_code: str
    message: str


def create_app(settings: Optional[ServiceSettings] = None) -> FastAPI:
    cfg = settings or validate_settings_or_raise()
    drain_timeout_sec = float(os.getenv("INFERENCE_DRAIN_TIMEOUT_SEC", "5.0"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        lifecycle = ServiceLifecycle(log_path="logs/day53-drain.jsonl")
        app.state.lifecycle = lifecycle
        app.state.is_ready = False
        app.state.in_flight = 0
        event_sink = getattr(app.state, "event_sink", None)
        backend = FakeInferenceBackend(model_id=cfg.model_id)
        streaming_backend = StreamingBackend(model_id=cfg.model_id, event_sink=event_sink)
        admission = BoundedAdmissionController(
            max_concurrent=cfg.max_concurrent_requests,
            max_queue_size=cfg.max_queue_size,
            default_deadline_sec=cfg.default_deadline_sec,
            event_sink=event_sink,
        )
        app.state.backend = backend
        app.state.streaming_backend = streaming_backend
        app.state.admission = admission

        await backend.load(delay_sec=cfg.startup_delay_sec)
        if not cfg.force_unready:
            lifecycle.mark_ready()
            app.state.is_ready = True
        logger.info(
            json.dumps(
                {
                    "event": "startup_complete",
                    "model_id": cfg.model_id,
                    "state": lifecycle.state.value,
                    "is_ready": lifecycle.is_ready(),
                }
            )
        )
        try:
            yield
        finally:
            app.state.is_ready = False
            report = await lifecycle.drain(timeout_sec=drain_timeout_sec)
            for task in list(streaming_backend.active_tasks):
                task.cancel()
            if streaming_backend.active_tasks:
                await asyncio.gather(*streaming_backend.active_tasks, return_exceptions=True)
            await backend.unload()
            logger.info(
                json.dumps(
                    {
                        "event": "shutdown_complete",
                        "drain_report": asdict(report),
                        "in_flight_remaining": lifecycle.in_flight,
                    }
                )
            )

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", "req-unknown")
        payload = ErrorDetail(
            request_id=req_id,
            error_code="VALIDATION_ERROR",
            message=f"Invalid request payload: {exc.errors()[0].get('msg', 'validation failed')}",
        )
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload.model_dump())

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        req_id = getattr(request.state, "request_id", "req-unknown")
        detail = exc.detail if isinstance(exc.detail, dict) else {"error_code": "HTTP_ERROR", "message": str(exc.detail)}
        payload = ErrorDetail(
            request_id=req_id,
            error_code=detail.get("error_code", "HTTP_ERROR"),
            message=detail.get("message", "Request failed"),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.get("/healthz")
    async def healthz():
        lifecycle: ServiceLifecycle = app.state.lifecycle
        if not lifecycle.is_live():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_STOPPED", "message": "Service has stopped"},
            )
        return {"status": "alive", "state": lifecycle.state.value, "app": cfg.app_name}

    @app.get("/readyz")
    async def readyz():
        lifecycle: ServiceLifecycle = app.state.lifecycle
        if not lifecycle.is_ready():
            code = "SERVICE_DRAINING" if lifecycle.state == ServiceState.DRAINING else "MODEL_NOT_READY"
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": code, "message": f"Service is in state '{lifecycle.state.value}'"},
            )
        return {
            "status": "ready",
            "state": lifecycle.state.value,
            "model_id": cfg.model_id,
            "in_flight": lifecycle.in_flight,
        }

    @app.post("/generate")
    async def generate(body: GenerateRequest, request: Request):
        lifecycle: ServiceLifecycle = app.state.lifecycle
        if not lifecycle.is_ready():
            code = "SERVICE_DRAINING" if lifecycle.state == ServiceState.DRAINING else "SERVICE_UNAVAILABLE"
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": code, "message": f"Service is not ready (state={lifecycle.state.value})"},
            )

        if len(body.prompt) > cfg.max_prompt_chars:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "PROMPT_TOO_LONG",
                    "message": f"Prompt length {len(body.prompt)} exceeds max_prompt_chars={cfg.max_prompt_chars}.",
                },
            )
        if body.max_new_tokens > cfg.max_new_tokens:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "MAX_TOKENS_EXCEEDED",
                    "message": f"Requested max_new_tokens={body.max_new_tokens} exceeds limit={cfg.max_new_tokens}.",
                },
            )

        deadline_header = request.headers.get("X-Request-Deadline-Sec")
        req_deadline = None
        if deadline_header is not None:
            try:
                req_deadline = float(deadline_header)
                if req_deadline <= 0:
                    raise ValueError("Deadline must be positive")
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error_code": "INVALID_DEADLINE",
                        "message": "X-Request-Deadline-Sec must be a positive number.",
                    },
                )

        if not lifecycle.try_accept_request():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_DRAINING", "message": "Service is draining and rejecting new requests"},
            )
        app.state.in_flight = lifecycle.in_flight

        if body.stream:
            finished = False

            def _finish_once() -> None:
                nonlocal finished
                if not finished:
                    finished = True
                    lifecycle.finish_request()
                    app.state.in_flight = lifecycle.in_flight

            async def _admitted_stream():
                try:
                    async with app.state.admission.admit(request.state.request_id, deadline_sec=req_deadline) as rem_sec:
                        async for chunk in app.state.streaming_backend.stream_tokens(
                            request_id=request.state.request_id,
                            prompt=body.prompt,
                            num_chunks=body.num_chunks,
                            chunk_delay_sec=min(body.chunk_delay_sec, max(0.005, rem_sec / max(1, body.num_chunks + 1))),
                            fail_on_chunk=body.fail_on_chunk,
                            request=request,
                            on_finish=_finish_once,
                        ):
                            yield chunk
                except OverloadError as exc:
                    _finish_once()
                    err = {
                        "request_id": request.state.request_id,
                        "error_code": "OVERLOAD_REJECTED",
                        "message": str(exc),
                        "done": True,
                    }
                    yield json.dumps(err) + "\n"
                except DeadlineExceededError as exc:
                    _finish_once()
                    err = {
                        "request_id": request.state.request_id,
                        "error_code": "REQUEST_DEADLINE_EXCEEDED",
                        "message": str(exc),
                        "done": True,
                    }
                    yield json.dumps(err) + "\n"
                finally:
                    _finish_once()

            return StreamingResponse(_admitted_stream(), media_type="application/x-ndjson")

        t0 = time.perf_counter()
        try:
            async with app.state.admission.admit(request.state.request_id, deadline_sec=req_deadline):
                output_text, tokens_gen = await app.state.backend.generate(body.prompt, body.max_new_tokens)
        except OverloadError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"error_code": "OVERLOAD_REJECTED", "message": str(exc)},
            )
        except DeadlineExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={"error_code": "REQUEST_DEADLINE_EXCEEDED", "message": str(exc)},
            )
        finally:
            lifecycle.finish_request()
            app.state.in_flight = lifecycle.in_flight

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return GenerateResponse(
            request_id=request.state.request_id,
            model_id=cfg.model_id,
            output_text=output_text,
            tokens_generated=tokens_gen,
            latency_ms=latency_ms,
        )

    return app


app = create_app()
