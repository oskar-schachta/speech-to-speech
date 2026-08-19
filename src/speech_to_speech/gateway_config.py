from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from speech_to_speech.arguments_classes.gemini_tts_arguments import DEFAULT_GEMINI_TTS_PROMPT
from speech_to_speech.TTS.gemini_tts_handler import GEMINI_TTS_VOICES

CONFIG_VERSION: Literal[1] = 1


def _validated_identifier(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if len(normalized) > 256 or any(ord(character) < 32 for character in normalized):
        raise ValueError("model identifiers must be printable and at most 256 characters")
    return normalized


class SpeechRecognitionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str | None = None
    language: str = Field(default="pl", pattern=r"^(auto|[a-z]{2,3})$")
    live_transcription: bool = True

    _normalize_model_name = field_validator("model_name", mode="before")(_validated_identifier)


class TurnDetectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    min_silence_ms: int = Field(default=64, ge=0, le=5000)
    min_speech_ms: int = Field(default=384, ge=50, le=10000)
    speech_pad_ms: int = Field(default=500, ge=0, le=5000)
    smart_turn: bool = False


class LanguageModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = "gemini-3.5-flash-lite"
    reasoning_effort: Literal["minimal", "low", "medium", "high"] = "minimal"
    stream_batch_sentences: int = Field(default=1, ge=1, le=10)
    chat_history_turns: int = Field(default=30, ge=1, le=100)
    language_prompt: bool = True

    _normalize_model_name = field_validator("model_name", mode="before")(_validated_identifier)


class SpeechSynthesisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = "gemini-3.1-flash-tts-preview"
    default_voice: str = "Kore"
    prompt: str = Field(default=DEFAULT_GEMINI_TTS_PROMPT, min_length=1, max_length=4000)
    timeout_s: float = Field(default=20.0, gt=0.0, le=120.0)
    blocksize: int = Field(default=512, ge=64, le=8192)

    _normalize_model_name = field_validator("model_name", mode="before")(_validated_identifier)

    @field_validator("default_voice")
    @classmethod
    def validate_voice(cls, value: str) -> str:
        voices_by_lower = {voice.lower(): voice for voice in GEMINI_TTS_VOICES}
        try:
            return voices_by_lower[value.strip().lower()]
        except KeyError as exc:
            raise ValueError(f"unsupported Gemini voice: {value}") from exc


class HermesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    api_base_url: str = "http://127.0.0.1:8642"
    model: str = "hermes-agent"
    timeout_s: float = Field(default=120.0, ge=5.0, le=300.0)

    _normalize_model = field_validator("model", mode="before")(_validated_identifier)

    @field_validator("api_base_url")
    @classmethod
    def validate_api_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Hermes API base URL must use http or https")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Hermes API base URL contains unsupported components")
        try:
            parsed.port
        except ValueError as exc:
            raise ValueError("Hermes API base URL has an invalid port") from exc
        if ".." in unquote(parsed.path).split("/"):
            raise ValueError("Hermes API base URL must not contain parent path segments")
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


class GatewayConfigV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = CONFIG_VERSION
    revision: int = Field(default=1, ge=1)
    realtime_port: int = Field(default=8765, ge=1024, le=65535)
    speech_recognition: SpeechRecognitionConfig = Field(default_factory=SpeechRecognitionConfig)
    turn_detection: TurnDetectionConfig = Field(default_factory=TurnDetectionConfig)
    language_model: LanguageModelConfig = Field(default_factory=LanguageModelConfig)
    speech_synthesis: SpeechSynthesisConfig = Field(default_factory=SpeechSynthesisConfig)
    hermes: HermesConfig = Field(default_factory=HermesConfig)

    @model_validator(mode="after")
    def validate_ports(self) -> "GatewayConfigV1":
        if self.realtime_port == 8766:
            raise ValueError("realtime_port conflicts with the default management port 8766")
        return self

    def command_arguments(self) -> list[str]:
        stt = self.speech_recognition
        vad = self.turn_detection
        llm = self.language_model
        tts = self.speech_synthesis
        arguments = [
            "serve",
            "--mac-optimal-settings",
            "--host",
            "0.0.0.0",
            "--port",
            str(self.realtime_port),
            "--stt",
            "parakeet-tdt",
        ]
        if stt.model_name:
            arguments.extend(["--parakeet_tdt_model_name", stt.model_name])
        if stt.language != "auto":
            arguments.extend(["--parakeet_tdt_language", stt.language])
        arguments.append("--enable_live_transcription" if stt.live_transcription else "--no_enable_live_transcription")
        arguments.extend(
            [
                "--thresh",
                str(vad.threshold),
                "--min_silence_ms",
                str(vad.min_silence_ms),
                "--min_speech_ms",
                str(vad.min_speech_ms),
                "--speech_pad_ms",
                str(vad.speech_pad_ms),
            ]
        )
        if not vad.smart_turn:
            arguments.append("--no_smart_turn")
        arguments.extend(
            [
                "--llm_backend",
                "chat-completions",
                "--model_name",
                llm.model_name,
                "--responses_api_base_url",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
                "--responses_api_reasoning_effort",
                llm.reasoning_effort,
                "--responses_api_stream",
                "--stream_batch_sentences",
                str(llm.stream_batch_sentences),
                "--chat_size",
                str(llm.chat_history_turns),
            ]
        )
        if llm.language_prompt:
            arguments.append("--enable_lang_prompt")
        arguments.extend(
            [
                "--tts",
                "gemini",
                "--gemini_tts_model_name",
                tts.model_name,
                "--gemini_tts_voice",
                tts.default_voice,
                "--gemini_tts_prompt",
                tts.prompt,
                "--gemini_tts_timeout_s",
                str(tts.timeout_s),
                "--gemini_tts_blocksize",
                str(tts.blocksize),
            ]
        )
        return arguments

    def capabilities(self) -> dict[str, Any]:
        return {
            "providers": {"stt": "parakeet-tdt", "llm": "gemini", "tts": "gemini"},
            "voices": list(GEMINI_TTS_VOICES),
            "reasoning_efforts": ["minimal", "low", "medium", "high"],
            "management_port": 8766,
            "hermes": {
                "supported": True,
                "execution_mode": "interactive",
                "max_timeout_s": 300,
            },
        }


def load_gateway_config(path: Path) -> GatewayConfigV1:
    if not path.exists():
        return GatewayConfigV1()
    return GatewayConfigV1.model_validate_json(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            json.dump(payload, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        path.chmod(mode)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def write_gateway_config(path: Path, config: GatewayConfigV1) -> None:
    atomic_write_json(path, config.model_dump(mode="json"))
