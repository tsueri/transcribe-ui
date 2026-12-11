"""Tests for the Mistral Transcription Provider through its public interface."""

import asyncio
from pathlib import Path
import sys
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transcription import (
    MistralTranscriptionProvider,
    TranscriptionRequest,
    TranscriptionResult,
)


class FakeOperation:
    """Injected Mistral operation recording calls and replaying payloads."""

    def __init__(self, *payloads: Any) -> None:
        self.payloads = list(payloads)
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> dict[str, Any]:
        self.calls.append(args)
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return payload


def transcribe(
    operation: FakeOperation,
    request: TranscriptionRequest,
    on_progress: Any = None,
) -> TranscriptionResult:
    provider = MistralTranscriptionProvider(operation=operation)
    return asyncio.run(provider.transcribe(request, on_progress))


class TestOptionMapping:
    def test_word_granularity_wins_and_options_are_passed_to_operation(self) -> None:
        operation = FakeOperation({"text": "x", "segments": []})

        transcribe(operation, TranscriptionRequest(
            normalized_wav_path="/tmp/a.wav",
            language="de",
            timestamp_granularities=("segment", "word"),
            diarize=True,
            context_bias=("New York", "Boston"),
        ))

        assert operation.calls == [
            ("/tmp/a.wav", "de", ["word"], True, ["New York", "Boston"])
        ]

    def test_segment_granularity_is_passed_to_operation(self) -> None:
        operation = FakeOperation({"text": "x"})

        transcribe(operation, TranscriptionRequest(
            "/tmp/a.wav", "en", timestamp_granularities=("segment",),
        ))

        assert operation.calls == [("/tmp/a.wav", "en", ["segment"], False, None)]

    def test_no_granularity_passes_empty_list(self) -> None:
        operation = FakeOperation({"text": "x"})

        transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en"))

        assert operation.calls == [("/tmp/a.wav", "en", [], False, None)]

    def test_emits_no_chunk_progress_events(self) -> None:
        events: list[Any] = []
        operation = FakeOperation({"text": "x"})

        transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en"), events.append)

        assert events == []


class TestResultMapping:
    def test_text_is_stripped_and_payload_language_wins(self) -> None:
        operation = FakeOperation({"text": "  Primary text  ", "language": "fr"})

        result = transcribe(operation, TranscriptionRequest("/tmp/a.wav", "de"))

        assert result == TranscriptionResult(text="Primary text", language="fr")

    def test_missing_payload_language_falls_back_to_requested_language(self) -> None:
        operation = FakeOperation({"text": " Segment text ", "language": None})

        result = transcribe(operation, TranscriptionRequest("/tmp/a.wav", "auto"))

        assert result.text == "Segment text"
        assert result.language == "auto"

    def test_subtitle_segments_are_extracted_when_segments_are_requested(self) -> None:
        operation = FakeOperation({
            "text": "x",
            "segments": [
                {"text": " A cue ", "start": "1.0", "end": "2.5", "speaker_id": "s1"}
            ],
        })

        result = transcribe(operation, TranscriptionRequest(
            "/tmp/a.wav", "en", timestamp_granularities=("segment",),
        ))

        assert result.subtitle_segments == [
            {"start": 1.0, "end": 2.5, "text": "A cue", "speaker_id": "s1"}
        ]
        assert result.word_timestamps == []

    def test_word_timestamps_are_extracted_and_derive_requested_subtitles(self) -> None:
        words = [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
        ]
        operation = FakeOperation({"text": "Hello world", "segments": [{"words": words}]})

        result = transcribe(operation, TranscriptionRequest(
            "/tmp/a.wav", "en", timestamp_granularities=("word",), want_subtitles=True,
        ))

        assert result.word_timestamps == words
        assert result.subtitle_segments == [
            {"start": 0.0, "end": 1.0, "text": "Hello world"}
        ]
        assert len(operation.calls) == 1

    def test_words_are_not_extracted_without_word_granularity(self) -> None:
        operation = FakeOperation({
            "text": "x",
            "segments": [{"words": [{"word": "a", "start": 0, "end": 1}]}],
        })

        result = transcribe(operation, TranscriptionRequest(
            "/tmp/a.wav", "en", timestamp_granularities=("segment",),
        ))

        assert result.word_timestamps == []

    def test_segments_are_ignored_when_not_requested(self) -> None:
        operation = FakeOperation({
            "text": "x",
            "segments": [{"text": "cue", "start": 0.0, "end": 1.0}],
        })

        result = transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en"))

        assert result.subtitle_segments == []


class TestSecondarySegmentFallback:
    def word_request(self, **overrides: Any) -> TranscriptionRequest:
        values: dict[str, Any] = dict(
            normalized_wav_path="/tmp/a.wav",
            language="de",
            timestamp_granularities=("word",),
            want_subtitles=True,
            diarize=True,
            context_bias=("Focused Words",),
        )
        values.update(overrides)
        return TranscriptionRequest(**values)

    def test_successful_fallback_populates_cues_and_keeps_primary_result(self) -> None:
        # Primary words without usable timing yield no derived cues.
        operation = FakeOperation(
            {"text": "Primary text", "language": "en",
             "segments": [{"words": [{"word": "primary"}]}]},
            {"text": "ignored", "language": "ignored",
             "segments": [{"text": "Fallback cue", "start": 0.0, "end": 1.0}]},
        )

        result = transcribe(operation, self.word_request())

        assert operation.calls == [
            ("/tmp/a.wav", "de", ["word"], True, ["Focused Words"]),
            ("/tmp/a.wav", "de", ["segment"], True, ["Focused Words"]),
        ]
        assert result.text == "Primary text"
        assert result.language == "en"
        assert result.word_timestamps == [{"word": "primary"}]
        assert result.subtitle_segments == [
            {"start": 0.0, "end": 1.0, "text": "Fallback cue", "speaker_id": None}
        ]

    def test_fallback_failure_is_non_fatal_and_preserves_primary_result(self) -> None:
        operation = FakeOperation(
            {"text": "Kept", "language": "es",
             "segments": [{"words": [{"word": "kept"}]}]},
            RuntimeError("segment service unavailable"),
        )

        result = transcribe(operation, self.word_request(language="es"))

        assert len(operation.calls) == 2
        assert result.text == "Kept"
        assert result.language == "es"
        assert result.word_timestamps == [{"word": "kept"}]
        assert result.subtitle_segments == []

    def test_no_fallback_when_cues_already_exist(self) -> None:
        operation = FakeOperation({
            "text": "x",
            "segments": [{"words": [{"word": "Hi", "start": 0.0, "end": 1.0}]}],
        })

        result = transcribe(operation, self.word_request())

        assert len(operation.calls) == 1
        assert result.subtitle_segments == [{"start": 0.0, "end": 1.0, "text": "Hi"}]

    def test_no_fallback_when_subtitles_not_requested(self) -> None:
        operation = FakeOperation({"text": "x", "segments": []})

        result = transcribe(operation, self.word_request(want_subtitles=False))

        assert len(operation.calls) == 1
        assert result.subtitle_segments == []

    def test_no_fallback_when_segment_granularity_already_effective(self) -> None:
        operation = FakeOperation({"text": "x", "segments": []})

        result = transcribe(operation, self.word_request(
            timestamp_granularities=("segment",),
        ))

        assert len(operation.calls) == 1
        assert result.subtitle_segments == []


class TestFailures:
    def test_primary_failure_is_raised_without_fallback(self) -> None:
        operation = FakeOperation(RuntimeError("Mistral API transcription failed: denied"))

        with pytest.raises(RuntimeError, match="Mistral API transcription failed: denied"):
            transcribe(operation, TranscriptionRequest(
                "/tmp/a.wav", "en", ("word",), want_subtitles=True,
            ))

        assert len(operation.calls) == 1

    def test_model_rejection_of_word_granularity_surfaces_the_api_message(self) -> None:
        operation = FakeOperation(RuntimeError(
            "Mistral API transcription failed: Word-level segments are not enabled for this model"
        ))

        with pytest.raises(RuntimeError, match="Word-level segments are not enabled"):
            transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en", ("word",)))

    def test_caller_owned_file_is_not_removed(self, tmp_path: Path) -> None:
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"wav")
        operation = FakeOperation(RuntimeError("boom"))

        with pytest.raises(RuntimeError):
            transcribe(operation, TranscriptionRequest(str(wav), "en"))

        assert wav.exists()

    def test_default_operation_requires_configured_api_key(self, tmp_path: Path) -> None:
        provider = MistralTranscriptionProvider(api_key="")

        with pytest.raises(RuntimeError, match="^Mistral API key not configured\\.$"):
            asyncio.run(provider.transcribe(TranscriptionRequest("/tmp/a.wav", "en")))

    def test_api_key_callable_is_resolved_on_every_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        keys: list[str] = []

        def fake_sync(*args: Any) -> dict[str, Any]:
            keys.append(args[5])
            return {"text": "ok"}

        monkeypatch.setattr("transcription._transcribe_mistral_wav_sync", fake_sync)
        current = {"key": "first"}
        provider = MistralTranscriptionProvider(api_key=lambda: current["key"])
        request = TranscriptionRequest("/tmp/a.wav", "en")

        asyncio.run(provider.transcribe(request))
        current["key"] = "second"
        asyncio.run(provider.transcribe(request))

        assert keys == ["first", "second"]


class TestWireFormat:
    """The direct-HTTP fallback sends one ``context_bias`` field per term."""

    def test_http_fallback_repeats_context_bias_and_uses_the_v3_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import transcription

        sent: dict[str, Any] = {}

        class FakeResponse:
            status_code = 200
            text = "{}"

            def json(self) -> dict[str, Any]:
                return {"text": "ok"}

        class FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> "FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, headers: dict[str, str], files: list[Any]) -> FakeResponse:
                sent["url"] = url
                sent["fields"] = [(k, v[1]) for k, v in files if k != "file"]
                return FakeResponse()

        monkeypatch.setattr(transcription, "httpx", type("H", (), {
            "Client": FakeClient,
            "TimeoutException": TimeoutError,
        }))
        monkeypatch.setattr(transcription.importlib, "import_module", _raise_import_error)
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"wav")

        transcription._transcribe_mistral_wav_sync(
            str(wav), "de", ["segment"], True, ["Alder Creek", "Quivello"], "key", "https://api.test/v1",
        )

        assert sent["url"] == "https://api.test/v1/audio/transcriptions"
        assert ("model", transcription.MISTRAL_MODEL_ID) in sent["fields"]
        assert transcription.MISTRAL_MODEL_ID.endswith("transcribe-3")
        assert ("timestamp_granularities", "segment") in sent["fields"]
        assert ("diarize", "true") in sent["fields"]
        assert [v for k, v in sent["fields"] if k == "context_bias"] == ["Alder Creek", "Quivello"]


def _raise_import_error(name: str) -> Any:
    raise ImportError(name)
