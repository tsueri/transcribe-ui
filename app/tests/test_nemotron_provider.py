"""Tests for the Nemotron Transcription Provider through its public interface."""

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import transcription
from transcription import (
    NemotronTranscriptionProvider,
    TranscriptionRequest,
    TranscriptionResult,
    build_nemotron_instruction,
)


def word(text: str, start: float, end: float, speaker: str = "spk:0") -> dict[str, Any]:
    return {"word": text, "start": start, "end": end, "speaker": speaker}


# A two-speaker German dialogue as the server returns it (shortened).
DIALOGUE_WORDS = [
    word("Guten", 0.0, 0.4), word("Tag,", 0.4, 0.7), word("Frau", 0.7, 0.9), word("Meier.", 0.9, 1.5),
    word("Sehr", 5.3, 5.6, "spk:1"), word("gut,", 5.6, 6.0, "spk:1"),
    word("dann", 6.0, 6.3, "spk:1"), word("los.", 6.3, 6.8, "spk:1"),
    word("Perfekt.", 10.3, 11.0),
]


class FakeOperation:
    """Injected server call recording its arguments and replaying a payload."""

    def __init__(self, payload: dict[str, Any] | Exception) -> None:
        self.payload = payload
        self.calls: list[tuple[str, str, str, bool]] = []

    async def __call__(
        self, wav_path: str, language: str, instruction: str, want_words: bool
    ) -> dict[str, Any]:
        self.calls.append((wav_path, language, instruction, want_words))
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def transcribe(
    operation: FakeOperation,
    request: TranscriptionRequest,
    *,
    duration: float = 30.0,
) -> TranscriptionResult:
    provider = NemotronTranscriptionProvider(operation, duration=lambda _path: duration)
    return asyncio.run(provider.transcribe(request))


class TestInstruction:
    def test_plain_transcription(self) -> None:
        text = build_nemotron_instruction("auto", False, ())

        assert text.startswith("Transcribe this audio with punctuation and capitalization.")
        assert "spk" not in text
        assert "Context terms" not in text
        assert "The speech is in" not in text

    def test_language_speakers_and_context_terms(self) -> None:
        text = build_nemotron_instruction("de", True, ("Quivello", "Alder Creek"))

        assert "The speech is in German." in text
        assert "<spk:0> <spk:1>" in text
        assert text.endswith("Context terms: Quivello, Alder Creek.")


class TestRequestMapping:
    def test_plain_request_asks_for_no_words(self) -> None:
        operation = FakeOperation({"text": "Hallo Welt.", "language": "und", "words": []})

        result = transcribe(operation, TranscriptionRequest("/tmp/a.wav", "de"))

        wav, language, instruction, want_words = operation.calls[0]
        assert (wav, language, want_words) == ("/tmp/a.wav", "de", False)
        assert "German" in instruction
        assert result == TranscriptionResult(text="Hallo Welt.", language="de")

    @pytest.mark.parametrize("overrides", [
        {"timestamp_granularities": ("word",)},
        {"want_subtitles": True},
        {"diarize": True},
    ])
    def test_timing_options_ask_for_words(self, overrides: dict[str, Any]) -> None:
        operation = FakeOperation({"text": "x", "words": []})

        transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en", **overrides))

        assert operation.calls[0][3] is True

    def test_context_terms_reach_the_instruction(self) -> None:
        operation = FakeOperation({"text": "x"})

        transcribe(operation, TranscriptionRequest(
            "/tmp/a.wav", "de", context_bias=("Quivello", "Winterthur"),
        ))

        assert "Context terms: Quivello, Winterthur." in operation.calls[0][2]

    def test_detected_language_wins_unless_undetermined(self) -> None:
        detected = transcribe(
            FakeOperation({"text": "x", "language": "fr"}), TranscriptionRequest("/tmp/a.wav", "auto"),
        )
        undetermined = transcribe(
            FakeOperation({"text": "x", "language": "und"}), TranscriptionRequest("/tmp/a.wav", "auto"),
        )

        assert detected.language == "fr"
        assert undetermined.language == "auto"


class TestResultMapping:
    def test_word_timestamps_are_returned_only_when_requested(self) -> None:
        payload = {"text": "Guten Tag", "words": [word("Guten", 0.0, 0.4), word("Tag", 0.4, 0.7)]}

        with_words = transcribe(FakeOperation(payload), TranscriptionRequest(
            "/tmp/a.wav", "de", timestamp_granularities=("word",),
        ))
        subtitles_only = transcribe(FakeOperation(payload), TranscriptionRequest(
            "/tmp/a.wav", "de", want_subtitles=True,
        ))

        assert with_words.word_timestamps == [
            {"word": "Guten", "start": 0.0, "end": 0.4},
            {"word": "Tag", "start": 0.4, "end": 0.7},
        ]
        assert with_words.subtitle_segments == []
        assert subtitles_only.word_timestamps == []
        assert subtitles_only.subtitle_segments == [{"start": 0.0, "end": 0.7, "text": "Guten Tag"}]

    def test_malformed_words_are_skipped(self) -> None:
        payload = {"text": "x", "words": [
            "oops", {"word": "", "start": 0, "end": 1}, {"word": "a", "start": "x", "end": 1},
            word("ok", 0.0, 0.5),
        ]}

        result = transcribe(FakeOperation(payload), TranscriptionRequest(
            "/tmp/a.wav", "en", timestamp_granularities=("word",),
        ))

        assert result.word_timestamps == [{"word": "ok", "start": 0.0, "end": 0.5}]

    def test_diarized_cues_split_on_speaker_change_and_use_one_based_ids(self) -> None:
        payload = {
            "text": "<spk:0> Guten Tag, Frau Meier. <spk:1> Sehr gut, dann los. <spk:0> Perfekt.",
            "words": DIALOGUE_WORDS,
        }

        result = transcribe(FakeOperation(payload), TranscriptionRequest(
            "/tmp/a.wav", "de", want_subtitles=True, diarize=True,
        ))

        assert [(s["speaker_id"], s["text"]) for s in result.subtitle_segments] == [
            ("speaker_1", "Guten Tag, Frau Meier."),
            ("speaker_2", "Sehr gut, dann los."),
            ("speaker_1", "Perfekt."),
        ]
        assert result.text == (
            "speaker_1: Guten Tag, Frau Meier.\n"
            "speaker_2: Sehr gut, dann los.\n"
            "speaker_1: Perfekt."
        )

    def test_speaker_tags_are_stripped_from_text_without_word_alignment(self) -> None:
        payload = {"text": "<spk:0> Hallo.  <spk:1> Hi.", "words": []}

        result = transcribe(FakeOperation(payload), TranscriptionRequest(
            "/tmp/a.wav", "en", diarize=True,
        ))

        assert result.text == "Hallo. Hi."
        assert result.subtitle_segments == []

    def test_long_runs_are_split_into_readable_cues(self) -> None:
        words = [word(f"w{i}", i * 0.3, i * 0.3 + 0.25) for i in range(30)]

        result = transcribe(FakeOperation({"text": "x", "words": words}), TranscriptionRequest(
            "/tmp/a.wav", "en", want_subtitles=True,
        ))

        assert len(result.subtitle_segments) >= 3
        assert all(len(s["text"].split()) <= 14 for s in result.subtitle_segments)
        starts = [s["start"] for s in result.subtitle_segments]
        assert starts == sorted(starts)

    def test_silence_gap_starts_a_new_cue(self) -> None:
        words = [word("eins", 0.0, 0.4), word("zwei", 0.4, 0.8), word("drei", 5.0, 5.4)]

        result = transcribe(FakeOperation({"text": "x", "words": words}), TranscriptionRequest(
            "/tmp/a.wav", "de", want_subtitles=True,
        ))

        assert [s["text"] for s in result.subtitle_segments] == ["eins zwei", "drei"]


class TestFailures:
    def test_recording_longer_than_the_limit_is_rejected_before_calling_the_server(self) -> None:
        operation = FakeOperation({"text": "x"})

        with pytest.raises(RuntimeError, match="at most 59 minutes"):
            transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en"), duration=3700)

        assert operation.calls == []

    def test_server_failure_is_raised(self) -> None:
        operation = FakeOperation(RuntimeError("Nemotron transcription failed (HTTP 500): boom"))

        with pytest.raises(RuntimeError, match="HTTP 500"):
            transcribe(operation, TranscriptionRequest("/tmp/a.wav", "en"))


class TestServerCall:
    """The default operation talks to the server's chat-completions route."""

    def run_provider(
        self, tmp_path: Path, handler: Any, request: TranscriptionRequest | None = None,
        api_key: str = "secret",
    ) -> TranscriptionResult:
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"RIFFfake")
        real_client = httpx.AsyncClient

        def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        provider = NemotronTranscriptionProvider(
            base_url="http://ai01.test:8080/v1",
            api_key=api_key,
            duration=lambda _path: 10.0,
        )
        original = transcription.httpx.AsyncClient
        transcription.httpx.AsyncClient = client_factory  # type: ignore[misc]
        try:
            if request is None:
                request = TranscriptionRequest(str(wav), "de", diarize=True)
            return asyncio.run(provider.transcribe(request))
        finally:
            transcription.httpx.AsyncClient = original  # type: ignore[misc]

    def test_request_body_and_response_mapping(self, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "<spk:0> Hallo."}}],
                "transcription": {"language": "de", "words": [word("Hallo.", 0.0, 0.5)]},
            })

        result = self.run_provider(tmp_path, handler)

        assert seen["url"] == "http://ai01.test:8080/v1/chat/completions"
        assert seen["auth"] == "Bearer secret"
        body = seen["body"]
        assert body["model"] == "salm"
        assert body["language"] == "de"
        assert body["timestamp_granularities"] == ["word"]
        text_part, audio_part = body["messages"][0]["content"]
        assert "<spk:0>" in text_part["text"]
        assert audio_part["input_audio"]["format"] == "wav"
        assert result.text == "speaker_1: Hallo."
        assert result.language == "de"

    def test_http_error_message_comes_from_the_server(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "missing or invalid bearer token"}})

        with pytest.raises(RuntimeError, match=r"HTTP 401\): missing or invalid bearer token"):
            self.run_provider(tmp_path, handler)

    def test_unreachable_server_is_reported(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route to host")

        with pytest.raises(RuntimeError, match="Nemotron server unreachable"):
            self.run_provider(tmp_path, handler)

    def test_no_authorization_header_without_api_key(self, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["auth"] = request.headers.get("authorization")
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        self.run_provider(tmp_path, handler, api_key="")

        assert seen["auth"] is None
