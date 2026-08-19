from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import logging
import os
import re
import secrets
import sys
import time
import uuid
from collections import deque
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from speech_to_speech.api.openai_realtime.diagnostics import DiagnosticsRecorder
from speech_to_speech.gateway_config import (
    GatewayConfigV1,
    atomic_write_json,
    load_gateway_config,
    write_gateway_config,
)

logger = logging.getLogger(__name__)
MANAGEMENT_API_VERSION = 1
PAIRING_TTL_S = 600
PAIRING_MAX_ATTEMPTS = 5
STARTUP_TIMEOUT_S = 300.0
HERMES_HEALTH_CACHE_S = 10.0
HERMES_MAX_TASK_LENGTH = 12_000
HERMES_MAX_ANSWER_LENGTH = 32_000
_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s]+"),
    re.compile(r"(?i)((?:GEMINI|HERMES|OPENAI)_API_KEY\s*[:=]\s*)[^\s]+"),
    re.compile(r"(?i)(GATEWAY_MANAGEMENT_TOKEN\s*[:=]\s*)[^\s]+"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ManagerStateV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    desired_state: Literal["running", "stopped"] = "running"
    last_good_config: dict[str, Any] | None = None
    pairing_hash: str | None = None
    pairing_expires_at: float | None = None
    pairing_attempts: int = 0
    pairing_used: bool = False


class GatewayOperationV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    action: str
    state: Literal["queued", "running", "succeeded", "failed"] = "queued"
    created_at: str = Field(default_factory=_now)
    finished_at: str | None = None
    message: str = ""
    rolled_back: bool = False


class ConfigApplyRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    config: GatewayConfigV1


class PairRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=32)
    client_name: str = Field(default="reachy-mini", max_length=80)


class HermesDelegateRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=HERMES_MAX_TASK_LENGTH)
    session_id: str = Field(pattern=r"^[0-9a-f]{32}$")


def _load_state(path: Path) -> ManagerStateV1:
    if not path.exists():
        return ManagerStateV1()
    return ManagerStateV1.model_validate_json(path.read_text(encoding="utf-8"))


def _write_state(path: Path, state: ManagerStateV1) -> None:
    atomic_write_json(path, state.model_dump(mode="json"))


def _pairing_hash(token: str, code: str) -> str:
    return hashlib.sha256(f"{token}:{code.strip().upper()}".encode()).hexdigest()


def _redact_log_line(line: str) -> str:
    redacted = line
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        else:
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted.replace("\x00", "")


def _safe_error_message(error: BaseException) -> str:
    message = _redact_log_line(str(error).strip())
    return (message or type(error).__name__)[:2000]


def _tail_log(path: Path, line_limit: int) -> dict[str, Any]:
    bounded_limit = max(1, min(line_limit, 1000))
    if not path.exists():
        return {"path": path.name, "lines": [], "truncated": False}
    max_bytes = 512 * 1024
    size = path.stat().st_size
    with path.open("rb") as log_file:
        if size > max_bytes:
            log_file.seek(-max_bytes, os.SEEK_END)
        content = log_file.read().decode("utf-8", errors="replace")
    all_lines = content.splitlines()
    return {
        "path": path.name,
        "lines": [_redact_log_line(line) for line in all_lines[-bounded_limit:]],
        "truncated": size > max_bytes or len(all_lines) > bounded_limit,
    }


class GatewaySupervisor:
    """Keep the management API alive while supervising the voice gateway child."""

    def __init__(
        self,
        config_path: Path,
        state_path: Path,
        stdout_log: Path,
        stderr_log: Path,
        management_token: str,
        startup_timeout_s: float = STARTUP_TIMEOUT_S,
        hermes_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config_path = config_path
        self.state_path = state_path
        self.stdout_log = stdout_log
        self.stderr_log = stderr_log
        self.management_token = management_token
        self.startup_timeout_s = startup_timeout_s
        self.config = load_gateway_config(config_path)
        self.persisted_state = _load_state(state_path)
        self.process: asyncio.subprocess.Process | None = None
        self.process_state: Literal["starting", "running", "stopping", "stopped", "crashed"] = "stopped"
        self.started_at: float | None = None
        self.last_exit_code: int | None = None
        self.last_error: str | None = None
        self.restart_count = 0
        self.internal_diagnostics_token = ""
        self._operations: dict[str, GatewayOperationV1] = {}
        self._operation_order: deque[str] = deque(maxlen=50)
        self._lock = asyncio.Lock()
        self._watcher: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._intentional_stop = False
        self._config_apply_pending = False
        self._hermes_transport = hermes_transport
        self._hermes_status_cache: tuple[float, dict[str, Any]] | None = None
        self._active_hermes_sessions: set[str] = set()
        self.diagnostics = DiagnosticsRecorder()

    async def start_background(self) -> None:
        self.diagnostics.record("info", "manager", "manager.started", "Gateway manager started")
        if self.persisted_state.desired_state == "running":
            self.create_operation("start", self._start_operation)

    async def shutdown(self) -> None:
        self.diagnostics.record("info", "manager", "manager.stopping", "Gateway manager is stopping")
        self._intentional_stop = True
        for task in tuple(self._background_tasks):
            task.cancel()
        await self._stop_process()

    def create_operation(self, action: str, runner: Any) -> GatewayOperationV1:
        operation = GatewayOperationV1(id=f"op_{uuid.uuid4().hex}", action=action)
        self._operations[operation.id] = operation
        if len(self._operation_order) == self._operation_order.maxlen:
            oldest = self._operation_order[0]
            self._operations.pop(oldest, None)
        self._operation_order.append(operation.id)
        task = asyncio.create_task(self._run_operation(operation, runner))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return operation

    async def _run_operation(self, operation: GatewayOperationV1, runner: Any) -> None:
        operation.state = "running"
        try:
            message = await runner(operation)
        except asyncio.CancelledError:
            operation.state = "failed"
            operation.message = "Operation cancelled because the manager is stopping."
            raise
        except Exception as exc:
            operation.state = "failed"
            operation.message = _safe_error_message(exc)
            self.last_error = operation.message
            self.diagnostics.record(
                "error",
                "manager",
                "operation.failed",
                "Gateway management operation failed",
                metadata={"action": operation.action, "error_type": type(exc).__name__},
            )
        else:
            operation.state = "succeeded"
            operation.message = message
        finally:
            operation.finished_at = _now()

    async def _start_operation(self, _operation: GatewayOperationV1) -> str:
        async with self._lock:
            self.persisted_state.desired_state = "running"
            _write_state(self.state_path, self.persisted_state)
            if self.process is not None and self.process.returncode is None and self.process_state == "running":
                return "Gateway is already running."
            await self._start_process(self.config)
            return "Gateway started."

    async def _stop_operation(self, _operation: GatewayOperationV1) -> str:
        async with self._lock:
            self.persisted_state.desired_state = "stopped"
            _write_state(self.state_path, self.persisted_state)
            await self._stop_process()
            return "Gateway stopped."

    async def _restart_operation(self, _operation: GatewayOperationV1) -> str:
        async with self._lock:
            self.persisted_state.desired_state = "running"
            _write_state(self.state_path, self.persisted_state)
            await self._stop_process()
            await self._start_process(self.config)
            return "Gateway restarted."

    def service_operation(self, action: Literal["start", "stop", "restart"]) -> GatewayOperationV1:
        runners = {
            "start": self._start_operation,
            "stop": self._stop_operation,
            "restart": self._restart_operation,
        }
        return self.create_operation(action, runners[action])

    def apply_config(self, request: ConfigApplyRequestV1) -> GatewayOperationV1:
        if self._config_apply_pending:
            raise HTTPException(status_code=409, detail="another configuration change is already running")
        if request.expected_revision != self.config.revision:
            raise HTTPException(status_code=409, detail="configuration revision changed; reload before saving")

        candidate = request.config.model_copy(update={"revision": self.config.revision + 1})
        self._config_apply_pending = True

        async def apply(operation: GatewayOperationV1) -> str:
            try:
                async with self._lock:
                    previous = self.config
                    voice_config_changed = previous.model_dump(
                        mode="json", exclude={"revision", "hermes"}
                    ) != candidate.model_dump(mode="json", exclude={"revision", "hermes"})
                    if voice_config_changed:
                        self.persisted_state.desired_state = "running"
                    write_gateway_config(self.config_path, candidate)
                    self.config = candidate
                    self._hermes_status_cache = None
                    _write_state(self.state_path, self.persisted_state)
                    if not voice_config_changed:
                        return "Configuration saved without restarting the voice gateway."
                    try:
                        await self._stop_process()
                        await self._start_process(candidate)
                    except Exception as candidate_error:
                        self.diagnostics.record(
                            "warning",
                            "configuration",
                            "configuration.rollback_started",
                            "Candidate configuration failed; restoring the last working configuration",
                        )
                        operation.rolled_back = True
                        self.config = previous
                        write_gateway_config(self.config_path, previous)
                        await self._stop_process()
                        try:
                            await self._start_process(previous)
                        except Exception as rollback_error:
                            raise RuntimeError(
                                f"Candidate failed ({candidate_error}); rollback also failed ({rollback_error})."
                            ) from rollback_error
                        raise RuntimeError(f"Candidate configuration failed and was rolled back: {candidate_error}")
                    return "Configuration saved and gateway restarted."
            finally:
                self._config_apply_pending = False

        try:
            return self.create_operation("apply_config", apply)
        except Exception:
            self._config_apply_pending = False
            raise

    async def _start_process(self, config: GatewayConfigV1) -> None:
        self._intentional_stop = False
        self.process_state = "starting"
        self.last_error = None
        self.internal_diagnostics_token = secrets.token_urlsafe(32)
        child_environment = os.environ.copy()
        gemini_key = child_environment.get("GEMINI_API_KEY", "").strip()
        if not gemini_key:
            self.process_state = "crashed"
            raise RuntimeError("GEMINI_API_KEY is missing from the manager environment.")
        child_environment["OPENAI_API_KEY"] = gemini_key
        child_environment["SPEECH_TO_SPEECH_DIAGNOSTICS_TOKEN"] = self.internal_diagnostics_token
        command = [sys.executable, "-m", "speech_to_speech.cli", *config.command_arguments()]
        logger.info("Starting managed gateway on port %s", config.realtime_port)
        self.diagnostics.record(
            "info",
            "service",
            "gateway.starting",
            "Voice gateway is starting",
            metadata={"port": config.realtime_port, "revision": config.revision},
        )
        self.process = await asyncio.create_subprocess_exec(*command, env=child_environment)
        self.started_at = time.monotonic()
        try:
            await self._wait_until_ready(self.process, config.realtime_port)
        except Exception:
            await self._terminate_process(self.process)
            self.process = None
            self.process_state = "crashed"
            raise
        self.process_state = "running"
        self.restart_count = 0
        self.persisted_state.last_good_config = config.model_dump(mode="json")
        _write_state(self.state_path, self.persisted_state)
        self.diagnostics.record(
            "info",
            "service",
            "gateway.running",
            "Voice gateway is ready",
            metadata={"port": config.realtime_port, "revision": config.revision},
        )
        process = self.process
        self._watcher = asyncio.create_task(self._watch_process(process))

    async def _wait_until_ready(self, process: asyncio.subprocess.Process, port: int) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        async with httpx.AsyncClient(timeout=1.0, follow_redirects=False) as client:
            while time.monotonic() < deadline:
                if process.returncode is not None:
                    raise RuntimeError(f"Gateway exited during startup with code {process.returncode}.")
                try:
                    response = await client.get(f"http://127.0.0.1:{port}/v1/pool")
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        raise RuntimeError(f"Gateway did not become ready within {self.startup_timeout_s:g} seconds.")

    async def _watch_process(self, process: asyncio.subprocess.Process) -> None:
        exit_code = await process.wait()
        if process is not self.process:
            return
        self.last_exit_code = exit_code
        self.process = None
        if self._intentional_stop or self.persisted_state.desired_state == "stopped":
            self.process_state = "stopped"
            return
        self.process_state = "crashed"
        self.restart_count += 1
        self.diagnostics.record(
            "error",
            "service",
            "gateway.crashed",
            "Voice gateway exited unexpectedly",
            metadata={"exit_code": exit_code, "restart_count": self.restart_count},
        )
        delay = min(10.0, float(2 ** min(self.restart_count - 1, 3)))
        await asyncio.sleep(delay)
        if self.persisted_state.desired_state == "running":
            self.create_operation("recover", self._start_operation)

    async def _stop_process(self) -> None:
        process = self.process
        if process is None or process.returncode is not None:
            self.process = None
            self.process_state = "stopped"
            return
        self._intentional_stop = True
        self.process_state = "stopping"
        self.diagnostics.record("info", "service", "gateway.stopping", "Voice gateway is stopping")
        if self._watcher is not None:
            self._watcher.cancel()
            self._watcher = None
        await self._terminate_process(process)
        self.last_exit_code = process.returncode
        self.process = None
        self.process_state = "stopped"
        self.diagnostics.record("info", "service", "gateway.stopped", "Voice gateway stopped")

    @staticmethod
    async def _terminate_process(process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()

    def issue_pairing_code(self) -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        code = "".join(secrets.choice(alphabet) for _ in range(8))
        self.persisted_state.pairing_hash = _pairing_hash(self.management_token, code)
        self.persisted_state.pairing_expires_at = time.time() + PAIRING_TTL_S
        self.persisted_state.pairing_attempts = 0
        self.persisted_state.pairing_used = False
        _write_state(self.state_path, self.persisted_state)
        self.diagnostics.record("info", "security", "pairing.created", "A one-time pairing code was created")
        return code

    def consume_pairing_code(self, code: str) -> str:
        state = self.persisted_state
        if state.pairing_used or not state.pairing_hash or not state.pairing_expires_at:
            raise HTTPException(status_code=403, detail="no active pairing code")
        if time.time() > state.pairing_expires_at:
            raise HTTPException(status_code=403, detail="pairing code expired")
        if state.pairing_attempts >= PAIRING_MAX_ATTEMPTS:
            raise HTTPException(status_code=429, detail="too many pairing attempts")
        supplied_hash = _pairing_hash(self.management_token, code)
        if not hmac.compare_digest(supplied_hash, state.pairing_hash):
            state.pairing_attempts += 1
            _write_state(self.state_path, state)
            raise HTTPException(status_code=403, detail="invalid pairing code")
        state.pairing_used = True
        _write_state(self.state_path, state)
        self.diagnostics.record("info", "security", "pairing.completed", "A Reachy client was paired")
        return self.management_token

    def operation(self, operation_id: str) -> GatewayOperationV1:
        try:
            return self._operations[operation_id]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown operation") from exc

    async def hermes_status(self) -> dict[str, Any]:
        config = self.config.hermes
        key_configured = bool(os.getenv("HERMES_API_KEY", "").strip())
        status: dict[str, Any] = {
            "enabled": config.enabled,
            "key_configured": key_configured,
            "state": "disabled",
        }
        if not config.enabled:
            return status
        if not key_configured:
            status["state"] = "missing_key"
            return status

        now = time.monotonic()
        cached = self._hermes_status_cache
        if cached is not None and now - cached[0] < HERMES_HEALTH_CACHE_S:
            return dict(cached[1])

        headers = {"Authorization": f"Bearer {os.environ['HERMES_API_KEY'].strip()}"}
        try:
            async with httpx.AsyncClient(
                timeout=2.0,
                follow_redirects=False,
                transport=self._hermes_transport,
            ) as client:
                response = await client.get(f"{config.api_base_url}/health", headers=headers)
            status["state"] = "available" if response.status_code == 200 else "unavailable"
        except httpx.HTTPError as exc:
            status["state"] = "unavailable"
            self.diagnostics.record(
                "warning",
                "hermes",
                "hermes.health_unavailable",
                "Hermes health check could not reach the API server",
                metadata={"error_type": type(exc).__name__},
            )
        self._hermes_status_cache = (now, dict(status))
        return status

    async def delegate_to_hermes(self, request: HermesDelegateRequestV1) -> dict[str, Any]:
        config = self.config.hermes
        if not config.enabled:
            raise HTTPException(
                status_code=409,
                detail={"code": "hermes_disabled", "message": "Hermes delegation is disabled."},
            )
        api_key = os.getenv("HERMES_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail={"code": "hermes_not_configured", "message": "HERMES_API_KEY is not configured."},
            )
        task = request.task.strip()
        if not task:
            raise HTTPException(status_code=422, detail="task must contain non-whitespace characters")
        if request.session_id in self._active_hermes_sessions:
            raise HTTPException(
                status_code=409,
                detail={"code": "hermes_busy", "message": "Hermes is already handling a task for this session."},
            )

        self._active_hermes_sessions.add(request.session_id)
        started_at = time.monotonic()
        try:
            try:
                async with httpx.AsyncClient(
                    timeout=config.timeout_s,
                    follow_redirects=False,
                    transport=self._hermes_transport,
                ) as client:
                    response = await client.post(
                        f"{config.api_base_url}/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "X-Hermes-Session-Id": request.session_id,
                        },
                        json={
                            "model": config.model,
                            "stream": False,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "Act as a delegated agent for a voice assistant. Complete the task using the "
                                        "tools configured on this Hermes host, then return a self-contained answer for "
                                        "the parent assistant. Do not attempt to control the Reachy robot."
                                    ),
                                },
                                {"role": "user", "content": task},
                            ],
                        },
                    )
            except httpx.TimeoutException as exc:
                self.diagnostics.record(
                    "warning",
                    "hermes",
                    "hermes.timeout",
                    "Hermes delegation timed out",
                    metadata={"duration_s": round(time.monotonic() - started_at, 2)},
                )
                raise HTTPException(
                    status_code=504,
                    detail={"code": "hermes_timeout", "message": "Hermes did not finish the task in time."},
                ) from exc
            except httpx.HTTPError as exc:
                self.diagnostics.record(
                    "warning",
                    "hermes",
                    "hermes.unreachable",
                    "Hermes delegation could not reach the API server",
                    metadata={"error_type": type(exc).__name__},
                )
                raise HTTPException(
                    status_code=502,
                    detail={"code": "hermes_unreachable", "message": "The Hermes API server is unavailable."},
                ) from exc

            if response.status_code in {401, 403}:
                self.diagnostics.record(
                    "warning",
                    "hermes",
                    "hermes.unauthorized",
                    "Hermes rejected the configured API key",
                    metadata={"status_code": response.status_code},
                )
                raise HTTPException(
                    status_code=502,
                    detail={"code": "hermes_unauthorized", "message": "Hermes rejected the configured API key."},
                )
            if response.status_code == 429:
                self.diagnostics.record(
                    "warning",
                    "hermes",
                    "hermes.busy",
                    "Hermes rejected the task because its run capacity is full",
                )
                raise HTTPException(
                    status_code=409,
                    detail={"code": "hermes_busy", "message": "Hermes is busy with another task."},
                )
            if response.status_code >= 400:
                self.diagnostics.record(
                    "warning",
                    "hermes",
                    "hermes.upstream_error",
                    "Hermes could not complete the delegated task",
                    metadata={"status_code": response.status_code},
                )
                raise HTTPException(
                    status_code=502,
                    detail={"code": "hermes_unreachable", "message": "Hermes could not complete the task."},
                )
            try:
                payload = response.json()
                answer = payload["choices"][0]["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("missing answer")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                self.diagnostics.record(
                    "warning",
                    "hermes",
                    "hermes.invalid_response",
                    "Hermes returned an invalid response",
                )
                raise HTTPException(
                    status_code=502,
                    detail={"code": "hermes_invalid_response", "message": "Hermes returned an invalid response."},
                ) from exc

            self.diagnostics.record(
                "info",
                "hermes",
                "hermes.completed",
                "Hermes delegation completed",
                metadata={"duration_s": round(time.monotonic() - started_at, 2)},
            )
            return {
                "api_version": MANAGEMENT_API_VERSION,
                "answer": answer.strip()[:HERMES_MAX_ANSWER_LENGTH],
                "session_id": request.session_id,
            }
        finally:
            self._active_hermes_sessions.discard(request.session_id)

    async def status(self) -> dict[str, Any]:
        process = self.process
        pool, usage, hermes = await asyncio.gather(
            self._gateway_json("/v1/pool"),
            self._gateway_json("/v1/usage"),
            self.hermes_status(),
        )
        return {
            "api_version": MANAGEMENT_API_VERSION,
            "state": self.process_state,
            "desired_state": self.persisted_state.desired_state,
            "pid": process.pid if process is not None and process.returncode is None else None,
            "uptime_s": (
                round(time.monotonic() - self.started_at, 1)
                if process is not None and process.returncode is None and self.started_at is not None
                else None
            ),
            "last_exit_code": self.last_exit_code,
            "last_error": self.last_error,
            "restart_count": self.restart_count,
            "config_revision": self.config.revision,
            "realtime_port": self.config.realtime_port,
            "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "hermes": hermes,
            "pool": pool,
            "usage": usage,
        }

    async def events(self, after_id: int, limit: int) -> dict[str, Any]:
        gateway = await self._gateway_json(
            "/v1/diagnostics",
            params={"after_id": after_id, "limit": limit},
            token=self.internal_diagnostics_token,
        )
        return {
            "api_version": MANAGEMENT_API_VERSION,
            "manager": self.diagnostics.snapshot(after_id=after_id, limit=limit),
            "gateway": gateway,
        }

    async def _gateway_json(
        self,
        path: str,
        *,
        params: dict[str, int] | None = None,
        token: str | None = None,
    ) -> dict[str, Any] | None:
        if self.process_state != "running":
            return None
        headers = {"Authorization": f"Bearer {token}"} if token else None
        try:
            async with httpx.AsyncClient(timeout=2.0, follow_redirects=False) as client:
                response = await client.get(
                    f"http://127.0.0.1:{self.config.realtime_port}{path}",
                    params=params,
                    headers=headers,
                )
                response.raise_for_status()
                payload = response.json()
                return payload if isinstance(payload, dict) else None
        except (httpx.HTTPError, ValueError):
            return None


def create_management_app(supervisor: GatewaySupervisor) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await supervisor.start_background()
        yield
        await supervisor.shutdown()

    app = FastAPI(lifespan=lifespan)

    def require_auth(request: Request) -> None:
        authorization = request.headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token, supervisor.management_token):
            raise HTTPException(status_code=401, detail="invalid management token")

    @app.get("/healthz")
    async def health() -> dict[str, Any]:
        state = supervisor.persisted_state
        pairing_available = bool(
            state.pairing_hash
            and state.pairing_expires_at
            and not state.pairing_used
            and state.pairing_expires_at > time.time()
        )
        return {
            "service": "reachy-mini-gateway-manager",
            "api_version": MANAGEMENT_API_VERSION,
            "pairing_available": pairing_available,
        }

    @app.post("/v1/management/pair")
    async def pair(payload: PairRequestV1) -> dict[str, Any]:
        token = supervisor.consume_pairing_code(payload.code)
        return {"api_version": MANAGEMENT_API_VERSION, "token": token}

    @app.post("/v1/management/pairing-code")
    async def pairing_code(request: Request) -> dict[str, Any]:
        require_auth(request)
        client_host = request.client.host if request.client is not None else ""
        if client_host not in {"127.0.0.1", "::1", "localhost"}:
            raise HTTPException(status_code=403, detail="pairing codes can only be issued locally")
        return {"code": supervisor.issue_pairing_code(), "expires_in_s": PAIRING_TTL_S}

    @app.get("/v1/management/status")
    async def status(request: Request) -> dict[str, Any]:
        require_auth(request)
        return await supervisor.status()

    @app.get("/v1/management/config")
    async def config(request: Request) -> dict[str, Any]:
        require_auth(request)
        return {
            "api_version": MANAGEMENT_API_VERSION,
            "config": supervisor.config.model_dump(mode="json"),
            "capabilities": supervisor.config.capabilities(),
        }

    @app.put("/v1/management/config", status_code=202)
    async def apply_config(request: Request, payload: ConfigApplyRequestV1) -> dict[str, Any]:
        require_auth(request)
        return supervisor.apply_config(payload).model_dump(mode="json")

    @app.post("/v1/management/hermes/delegate")
    async def delegate_to_hermes(request: Request, payload: HermesDelegateRequestV1) -> dict[str, Any]:
        require_auth(request)
        return await supervisor.delegate_to_hermes(payload)

    @app.post("/v1/management/service/{action}", status_code=202)
    async def service_action(request: Request, action: str) -> dict[str, Any]:
        require_auth(request)
        if action not in {"start", "stop", "restart"}:
            raise HTTPException(status_code=404, detail="unknown service action")
        return supervisor.service_operation(action).model_dump(mode="json")  # type: ignore[arg-type]

    @app.get("/v1/management/operations/{operation_id}")
    async def operation(request: Request, operation_id: str) -> dict[str, Any]:
        require_auth(request)
        return supervisor.operation(operation_id).model_dump(mode="json")

    @app.get("/v1/management/events")
    async def events(request: Request, after_id: int = 0, limit: int = 200) -> dict[str, Any]:
        require_auth(request)
        return await supervisor.events(after_id, limit)

    @app.get("/v1/management/logs")
    async def logs(request: Request, stream: str = "stdout", lines: int = 200) -> dict[str, Any]:
        require_auth(request)
        if stream not in {"stdout", "stderr"}:
            raise HTTPException(status_code=422, detail="stream must be stdout or stderr")
        path = supervisor.stdout_log if stream == "stdout" else supervisor.stderr_log
        return {"api_version": MANAGEMENT_API_VERSION, "stream": stream, **_tail_log(path, lines)}

    return app


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speech-to-speech manage",
        description="Run the Reachy Mini gateway management and supervision API.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--stdout-log", required=True, type=Path)
    parser.add_argument("--stderr-log", required=True, type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--startup-timeout-s", type=float, default=STARTUP_TIMEOUT_S)
    return parser


def run_manager(argv: Sequence[str]) -> None:
    args = _parser().parse_args(list(argv))
    management_token = os.getenv("GATEWAY_MANAGEMENT_TOKEN", "").strip()
    if not management_token:
        _parser().error("GATEWAY_MANAGEMENT_TOKEN is required")
    if not os.getenv("GEMINI_API_KEY", "").strip():
        _parser().error("GEMINI_API_KEY is required")
    supervisor = GatewaySupervisor(
        args.config,
        args.state,
        args.stdout_log,
        args.stderr_log,
        management_token,
        args.startup_timeout_s,
    )
    uvicorn.run(create_management_app(supervisor), host=args.host, port=args.port, log_level="info")
