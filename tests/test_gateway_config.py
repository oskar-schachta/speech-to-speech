import stat

import pytest
from pydantic import ValidationError

from speech_to_speech.gateway_config import GatewayConfigV1, HermesConfig, load_gateway_config, write_gateway_config


def test_default_gateway_config_reproduces_gemini_pipeline() -> None:
    config = GatewayConfigV1()
    arguments = config.command_arguments()

    assert arguments[:7] == ["serve", "--mac-optimal-settings", "--host", "0.0.0.0", "--port", "8765", "--stt"]
    assert "parakeet-tdt" in arguments
    assert arguments[arguments.index("--parakeet_tdt_language") + 1] == "pl"
    assert "--enable_live_transcription" in arguments
    assert "--no_smart_turn" in arguments
    assert arguments[arguments.index("--model_name") + 1] == "gemini-3.5-flash-lite"
    assert arguments[arguments.index("--responses_api_reasoning_effort") + 1] == "minimal"
    assert arguments[arguments.index("--gemini_tts_model_name") + 1] == "gemini-3.1-flash-tts-preview"
    assert arguments[arguments.index("--gemini_tts_voice") + 1] == "Kore"


def test_gateway_config_rejects_unknown_fields_and_management_port() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GatewayConfigV1.model_validate({"unknown": True})
    with pytest.raises(ValidationError, match="management port"):
        GatewayConfigV1(realtime_port=8766)


@pytest.mark.parametrize(
    "api_base_url",
    [
        "ftp://127.0.0.1:8642",
        "http://user:secret@127.0.0.1:8642",
        "http://127.0.0.1:8642?token=secret",
        "http://127.0.0.1:8642/p/../admin",
        "http://127.0.0.1:99999",
    ],
)
def test_hermes_config_rejects_unsafe_api_base_urls(api_base_url: str) -> None:
    with pytest.raises(ValidationError):
        HermesConfig(api_base_url=api_base_url)


def test_hermes_config_is_optional_and_does_not_change_voice_arguments() -> None:
    default = GatewayConfigV1()
    enabled = GatewayConfigV1(
        hermes=HermesConfig(
            enabled=True,
            api_base_url="https://hermes.internal/p/reachy/",
            model="reachy-agent",
            timeout_s=45,
        )
    )

    assert default.hermes.enabled is False
    assert enabled.hermes.api_base_url == "https://hermes.internal/p/reachy"
    assert enabled.command_arguments() == default.command_arguments()


def test_gateway_config_round_trip_is_atomic_and_owner_only(tmp_path) -> None:
    path = tmp_path / "gateway-config.json"
    config = GatewayConfigV1(realtime_port=9876)

    write_gateway_config(path, config)

    assert load_gateway_config(path) == config
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_gateway_config_never_turns_prompt_into_shell_arguments() -> None:
    prompt = "Read exactly: $(touch /tmp/should-not-exist); `id`"
    config = GatewayConfigV1.model_validate({"speech_synthesis": {"prompt": prompt}})
    arguments = config.command_arguments()

    assert arguments[arguments.index("--gemini_tts_prompt") + 1] == prompt


def test_gateway_capabilities_expose_supported_voice_catalog() -> None:
    capabilities = GatewayConfigV1().capabilities()

    assert len(capabilities["voices"]) == 30
    assert "Kore" in capabilities["voices"]
    assert capabilities["providers"] == {"stt": "parakeet-tdt", "llm": "gemini", "tts": "gemini"}
    assert capabilities["hermes"] == {
        "supported": True,
        "execution_mode": "interactive",
        "max_timeout_s": 300,
    }
