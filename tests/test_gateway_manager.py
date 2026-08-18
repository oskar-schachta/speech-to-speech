import asyncio
import stat
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from speech_to_speech.gateway_config import GatewayConfigV1, write_gateway_config
from speech_to_speech.gateway_manager import (
    PAIRING_MAX_ATTEMPTS,
    ConfigApplyRequestV1,
    GatewaySupervisor,
    create_management_app,
)


def _supervisor(tmp_path: Path) -> GatewaySupervisor:
    config_path = tmp_path / "gateway-config.json"
    write_gateway_config(config_path, GatewayConfigV1())
    return GatewaySupervisor(
        config_path,
        tmp_path / "gateway-state.json",
        tmp_path / "gateway.out.log",
        tmp_path / "gateway.err.log",
        "management-secret",
        startup_timeout_s=0.1,
    )


def _auth() -> dict[str, str]:
    return {"Authorization": "Bearer management-secret"}


def test_management_api_requires_token_and_never_returns_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    supervisor = _supervisor(tmp_path)
    monkeypatch.setattr(supervisor, "start_background", lambda: _async_none())
    monkeypatch.setattr(supervisor, "shutdown", lambda: _async_none())

    with TestClient(create_management_app(supervisor)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/management/status").status_code == 401
        response = client.get("/v1/management/config", headers=_auth())

    assert response.status_code == 200
    assert "management-secret" not in response.text
    assert "gemini-secret" not in response.text


def test_pairing_code_is_one_time_and_expires(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    supervisor = _supervisor(tmp_path)
    monkeypatch.setattr(supervisor, "start_background", lambda: _async_none())
    monkeypatch.setattr(supervisor, "shutdown", lambda: _async_none())
    code = supervisor.issue_pairing_code()

    with TestClient(create_management_app(supervisor)) as client:
        paired = client.post("/v1/management/pair", json={"code": code, "client_name": "reachy"})
        reused = client.post("/v1/management/pair", json={"code": code, "client_name": "reachy"})

    assert paired.json()["token"] == "management-secret"
    assert reused.status_code == 403
    assert stat.S_IMODE(supervisor.state_path.stat().st_mode) == 0o600

    supervisor.persisted_state.pairing_used = False
    supervisor.persisted_state.pairing_expires_at = time.time() - 1
    with pytest.raises(Exception, match="pairing code expired"):
        supervisor.consume_pairing_code(code)


def test_pairing_rate_limit(tmp_path) -> None:
    supervisor = _supervisor(tmp_path)
    supervisor.issue_pairing_code()

    for _ in range(PAIRING_MAX_ATTEMPTS):
        with pytest.raises(Exception, match="invalid pairing code"):
            supervisor.consume_pairing_code("WRONG")
    with pytest.raises(Exception, match="too many pairing attempts"):
        supervisor.consume_pairing_code("WRONG")


def test_raw_logs_are_bounded_and_redacted(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    supervisor = _supervisor(tmp_path)
    monkeypatch.setattr(supervisor, "start_background", lambda: _async_none())
    monkeypatch.setattr(supervisor, "shutdown", lambda: _async_none())
    supervisor.stdout_log.write_text(
        "hello\nAuthorization: Bearer management-secret\nGEMINI_API_KEY=gemini-secret\nAIza1234567890123456789012345\n",
        encoding="utf-8",
    )

    with TestClient(create_management_app(supervisor)) as client:
        payload = client.get("/v1/management/logs?stream=stdout&lines=2", headers=_auth()).json()

    text = "\n".join(payload["lines"])
    assert "gemini-secret" not in text
    assert "AIza" not in text
    assert len(payload["lines"]) == 2
    assert payload["truncated"] is True


def test_config_apply_rejects_stale_revision(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    supervisor = _supervisor(tmp_path)
    monkeypatch.setattr(supervisor, "start_background", lambda: _async_none())
    monkeypatch.setattr(supervisor, "shutdown", lambda: _async_none())

    with TestClient(create_management_app(supervisor)) as client:
        response = client.put(
            "/v1/management/config",
            headers=_auth(),
            json={"expected_revision": 999, "config": GatewayConfigV1().model_dump(mode="json")},
        )

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_config_apply_rejects_concurrent_revision(tmp_path, monkeypatch) -> None:
    supervisor = _supervisor(tmp_path)
    release = asyncio.Event()

    async def slow_stop() -> None:
        await release.wait()

    async def start_process(_config: GatewayConfigV1) -> None:
        return None

    monkeypatch.setattr(supervisor, "_stop_process", slow_stop)
    monkeypatch.setattr(supervisor, "_start_process", start_process)
    first = supervisor.apply_config(
        ConfigApplyRequestV1(expected_revision=1, config=GatewayConfigV1(realtime_port=9876)),
    )
    await _short_wait()

    with pytest.raises(Exception, match="already running"):
        supervisor.apply_config(
            ConfigApplyRequestV1(expected_revision=1, config=GatewayConfigV1(realtime_port=9877)),
        )

    release.set()
    while first.state in {"queued", "running"}:
        await _short_wait()
    assert first.state == "succeeded"


@pytest.mark.asyncio
async def test_config_apply_rolls_back_when_candidate_does_not_start(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    supervisor = _supervisor(tmp_path)
    candidate = GatewayConfigV1(realtime_port=9876)
    started_ports: list[int] = []

    async def stop_process() -> None:
        return None

    async def start_process(config: GatewayConfigV1) -> None:
        started_ports.append(config.realtime_port)
        if config.realtime_port == 9876:
            raise RuntimeError("candidate failed")

    monkeypatch.setattr(supervisor, "_stop_process", stop_process)
    monkeypatch.setattr(supervisor, "_start_process", start_process)

    operation = supervisor.apply_config(
        ConfigApplyRequestV1(expected_revision=1, config=candidate),
    )
    while operation.state in {"queued", "running"}:
        await _short_wait()

    assert operation.state == "failed"
    assert operation.rolled_back is True
    assert started_ports == [9876, 8765]
    assert supervisor.config.realtime_port == 8765
    assert "rolled back" in operation.message


@pytest.mark.asyncio
async def test_operation_errors_are_redacted_before_status_exposure(tmp_path) -> None:
    supervisor = _supervisor(tmp_path)

    async def fail(_operation) -> str:
        raise RuntimeError("provider rejected AIza1234567890123456789012345")

    operation = supervisor.create_operation("test", fail)
    while operation.state in {"queued", "running"}:
        await _short_wait()

    assert operation.state == "failed"
    assert "AIza" not in operation.message
    assert "[REDACTED]" in operation.message
    assert supervisor.last_error == operation.message


async def _short_wait() -> None:
    await asyncio.sleep(0.01)


async def _async_none() -> None:
    return None
