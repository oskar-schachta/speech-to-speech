from queue import Queue
from threading import Event

from fastapi.testclient import TestClient

from speech_to_speech.api.openai_realtime.diagnostics import DiagnosticsRecorder
from speech_to_speech.api.openai_realtime.pipeline_unit import PipelineUnit
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.events import (
    ResponseFailedEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    TranscriptionCompletedEvent,
)
from speech_to_speech.pipeline.messages import AudioOutput


def test_diagnostics_keep_transcripts_out_of_events() -> None:
    recorder = DiagnosticsRecorder()

    recorder.record_pipeline_event(SpeechStartedEvent(turn_id="turn-1"), 0)
    recorder.record_pipeline_event(
        SpeechStoppedEvent(turn_id="turn-1", duration_s=1.2),
        0,
    )
    recorder.record_pipeline_event(
        TranscriptionCompletedEvent(turn_id="turn-1", transcript="private transcript", language_code="pl"),
        0,
    )

    snapshot = recorder.snapshot()
    serialized = str(snapshot)
    assert "private transcript" not in serialized
    assert snapshot["events"][-1]["metadata"] == {"language": "pl"}


def test_diagnostics_record_first_audio_latency_without_audio_content() -> None:
    recorder = DiagnosticsRecorder()
    recorder.record_pipeline_event(SpeechStoppedEvent(turn_id="turn-1"), 0)

    recorder.record_first_audio(AudioOutput(audio=b"private audio", turn_id="turn-1"), 0)
    recorder.record_first_audio(AudioOutput(audio=b"later audio", turn_id="turn-1"), 0)

    snapshot = recorder.snapshot()
    assert snapshot["latency"]["samples"] == 1
    assert b"private audio" not in str(snapshot).encode()


def test_failed_turn_does_not_contribute_late_audio_latency() -> None:
    recorder = DiagnosticsRecorder()
    recorder.record_pipeline_event(SpeechStoppedEvent(turn_id="turn-1"), 0)
    recorder.record_pipeline_event(ResponseFailedEvent(turn_id="turn-1"), 0)

    recorder.record_first_audio(AudioOutput(audio=b"late audio", turn_id="turn-1"), 0)

    assert recorder.snapshot()["latency"]["samples"] == 0


def test_diagnostics_ring_is_bounded_and_cursor_aware() -> None:
    recorder = DiagnosticsRecorder(max_events=3)
    for index in range(5):
        recorder.record("info", "test", f"event.{index}", "Test event")

    snapshot = recorder.snapshot(after_id=3)

    assert [event["id"] for event in snapshot["events"]] == [4, 5]
    assert snapshot["latest_id"] == 5


def test_diagnostics_endpoint_requires_internal_token() -> None:
    recorder = DiagnosticsRecorder()
    should_listen = Event()
    should_listen.set()
    response_playing = Event()
    text_prompt_queue: Queue = Queue()
    unit = PipelineUnit(
        index=0,
        service=RealtimeService(text_prompt_queue=text_prompt_queue, should_listen=should_listen),
        cancel_scope=CancelScope(),
        should_listen=should_listen,
        response_playing=response_playing,
        input_queue=Queue(),
        output_queue=Queue(),
        text_output_queue=Queue(),
        text_prompt_queue=text_prompt_queue,
        handlers=[],
    )
    app = create_app(
        pool=[unit],
        stop_event=Event(),
        diagnostics=recorder,
        diagnostics_token="internal-secret",
    )

    with TestClient(app) as client:
        assert client.get("/v1/diagnostics").status_code == 401
        response = client.get(
            "/v1/diagnostics",
            headers={"Authorization": "Bearer internal-secret"},
        )

    assert response.status_code == 200
    assert response.json()["version"] == 1
