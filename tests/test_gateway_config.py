import stat

import pytest
from pydantic import ValidationError

from speech_to_speech.gateway_config import GatewayConfigV1, load_gateway_config, write_gateway_config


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
