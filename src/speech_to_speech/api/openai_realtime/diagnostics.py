from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from speech_to_speech.pipeline.events import (
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    PipelineEvent,
    ResponseFailedEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    TranscriptionCompletedEvent,
)


class DiagnosticEventV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    boot_id: str
    timestamp: str
    level: Literal["debug", "info", "warning", "error"]
    component: str
    code: str
    summary: str
    pipeline: int | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class DiagnosticsRecorder:
    """Keep a bounded, transcript-free diagnostics stream for operators."""

    def __init__(self, max_events: int = 500, max_latencies: int = 100) -> None:
        self.boot_id = uuid.uuid4().hex
        self.started_at = time.monotonic()
        self._events: deque[DiagnosticEventV1] = deque(maxlen=max_events)
        self._latencies_ms: deque[float] = deque(maxlen=max_latencies)
        self._speech_stopped_at: dict[tuple[str, int | None], float] = {}
        self._next_id = 1
        self._lock = threading.Lock()

    def record(
        self,
        level: Literal["debug", "info", "warning", "error"],
        component: str,
        code: str,
        summary: str,
        *,
        pipeline: int | None = None,
        metadata: dict[str, str | int | float | bool | None] | None = None,
    ) -> None:
        with self._lock:
            event = DiagnosticEventV1(
                id=self._next_id,
                boot_id=self.boot_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                level=level,
                component=component,
                code=code,
                summary=summary,
                pipeline=pipeline,
                metadata=metadata or {},
            )
            self._next_id += 1
            self._events.append(event)

    def record_pipeline_event(self, event: PipelineEvent, pipeline: int) -> None:
        turn_key = self._turn_key(event)
        if isinstance(event, SpeechStartedEvent):
            self.record(
                "info",
                "turn",
                "turn.speech_started",
                "User speech started",
                pipeline=pipeline,
                metadata={"reopened": event.reopened},
            )
        elif isinstance(event, SpeechStoppedEvent):
            if turn_key is not None:
                with self._lock:
                    self._speech_stopped_at[turn_key] = time.monotonic()
            self.record(
                "info",
                "turn",
                "turn.speech_stopped",
                "User speech stopped",
                pipeline=pipeline,
                metadata={"duration_s": round(event.duration_s, 3)},
            )
        elif isinstance(event, TranscriptionCompletedEvent):
            self.record(
                "info",
                "stt",
                "stt.completed",
                "Speech transcription completed",
                pipeline=pipeline,
                metadata={"language": event.language_code},
            )
        elif isinstance(event, AssistantToolCallReadyEvent):
            self.record(
                "info",
                "tool",
                "tool.requested",
                "Assistant requested a tool",
                pipeline=pipeline,
                metadata={"name": getattr(event.part, "name", None)},
            )
        elif isinstance(event, ResponseFailedEvent):
            if turn_key is not None:
                with self._lock:
                    self._speech_stopped_at.pop(turn_key, None)
            self.record(
                "error",
                "response",
                "response.failed",
                "Assistant response failed",
                pipeline=pipeline,
            )
        elif isinstance(event, AssistantResponseDoneEvent):
            self.record(
                "info",
                "llm",
                "llm.completed",
                "Language model response completed",
                pipeline=pipeline,
            )

    def record_first_audio(self, event: Any, pipeline: int) -> None:
        metadata: dict[str, str | int | float | bool | None] = {}
        turn_key = self._turn_key(event)
        if turn_key is not None:
            with self._lock:
                stopped_at = self._speech_stopped_at.pop(turn_key, None)
                if stopped_at is not None:
                    latency_ms = max(0.0, (time.monotonic() - stopped_at) * 1000)
                    self._latencies_ms.append(latency_ms)
                    metadata["end_of_speech_to_first_audio_ms"] = round(latency_ms, 1)
        self.record(
            "info",
            "tts",
            "tts.first_audio",
            "First synthesized audio became available",
            pipeline=pipeline,
            metadata=metadata,
        )

    def record_response_done(self, event: Any, pipeline: int) -> None:
        turn_key = self._turn_key(event)
        if turn_key is not None:
            with self._lock:
                self._speech_stopped_at.pop(turn_key, None)
        self.record(
            "info",
            "response",
            "response.completed",
            "Assistant response completed",
            pipeline=pipeline,
        )

    def snapshot(self, *, after_id: int = 0, limit: int = 200) -> dict[str, Any]:
        bounded_limit = max(1, min(limit, 500))
        with self._lock:
            matching = [event for event in self._events if event.id > after_id]
            events = matching[-bounded_limit:]
            latencies = list(self._latencies_ms)
            latest_id = self._events[-1].id if self._events else 0
        return {
            "version": 1,
            "boot_id": self.boot_id,
            "uptime_s": round(time.monotonic() - self.started_at, 1),
            "latest_id": latest_id,
            "events": [event.model_dump(mode="json") for event in events],
            "latency": self._latency_summary(latencies[-20:]),
        }

    @staticmethod
    def _turn_key(event: Any) -> tuple[str, int | None] | None:
        turn_id = getattr(event, "turn_id", None)
        if not turn_id:
            return None
        return str(turn_id), getattr(event, "turn_revision", None)

    @staticmethod
    def _latency_summary(latencies: list[float]) -> dict[str, float | int | None]:
        if not latencies:
            return {"samples": 0, "median_ms": None, "p95_ms": None}
        ordered = sorted(latencies)
        median_index = (len(ordered) - 1) / 2
        lower = ordered[math.floor(median_index)]
        upper = ordered[math.ceil(median_index)]
        percentile_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
        return {
            "samples": len(ordered),
            "median_ms": round((lower + upper) / 2, 1),
            "p95_ms": round(ordered[percentile_index], 1),
        }
