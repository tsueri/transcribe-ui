"""Tests for the public Transcription Provider seam."""

import inspect
import os
import struct
import tempfile
import wave
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transcription import (
    ChunkCompleted,
    ChunkingStarted,
    ChunkProgressEvent,
    ChunkStarted,
    NemotronTranscriptionProvider,
    MistralTranscriptionProvider,
    TranscriptionProvider,
    TranscriptionRequest,
    TranscriptionResult,
    cleanup_file,
    mistral_model_supports_word_timestamps,
    wav_duration_seconds,
    _extract_subtitle_segments,
    _extract_word_timestamps,
    _subtitle_segments_from_words,
)


def test_transcription_request_is_immutable_and_stores_validated_options() -> None:
    request = TranscriptionRequest(
        normalized_wav_path="/tmp/normalized.wav",
        language="de",
        timestamp_granularities=("word",),
        want_subtitles=True,
        diarize=False,
        context_bias=("New York", "Boston"),
    )

    assert request.normalized_wav_path == "/tmp/normalized.wav"
    assert request.language == "de"
    assert request.timestamp_granularities == ("word",)
    assert request.want_subtitles is True
    assert request.diarize is False
    assert request.context_bias == ("New York", "Boston")
    with pytest.raises(FrozenInstanceError):
        request.language = "en"


def test_transcription_result_has_one_explicit_shape() -> None:
    words = [{"word": "hello", "start": 0.0, "end": 0.5}]
    subtitles = [{"text": "hello", "start": 0.0, "end": 0.5}]

    result = TranscriptionResult(
        text="hello",
        language="en",
        word_timestamps=words,
        subtitle_segments=subtitles,
    )

    assert result.text == "hello"
    assert result.language == "en"
    assert result.word_timestamps is words
    assert result.subtitle_segments is subtitles

    with pytest.raises(FrozenInstanceError):
        result.text = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.subtitle_segments = []  # type: ignore[misc]


@pytest.mark.parametrize(
    "provider_cls",
    [NemotronTranscriptionProvider, MistralTranscriptionProvider],
    ids=("nemotron", "mistral"),
)
def test_planned_adapters_implement_the_asynchronous_provider_interface(provider_cls) -> None:
    provider = provider_cls()

    assert isinstance(provider, TranscriptionProvider)
    assert inspect.iscoroutinefunction(provider.transcribe)


def test_provider_interface_cannot_be_instantiated_without_transcribe() -> None:
    with pytest.raises(TypeError):
        TranscriptionProvider()


def test_chunk_progress_events_carry_counts_and_indices() -> None:
    events: list[ChunkProgressEvent] = [
        ChunkingStarted(total_chunks=3),
        ChunkStarted(index=1, total_chunks=3),
        ChunkCompleted(index=1, total_chunks=3),
    ]

    assert events[0] == ChunkingStarted(total_chunks=3)
    assert events[1] == ChunkStarted(index=1, total_chunks=3)
    assert events[2] == ChunkCompleted(index=1, total_chunks=3)
    assert not hasattr(events[0], "message")


# ── _extract_word_timestamps ──────────────────────────────────────────────────


class TestExtractWordTimestamps:
    def test_empty_payload(self):
        assert _extract_word_timestamps({}) == []

    def test_no_segments(self):
        assert _extract_word_timestamps({"segments": []}) == []

    def test_segments_with_words(self):
        payload = {
            "segments": [
                {
                    "words": [
                        {"word": "Hello", "start": 0.0, "end": 0.5},
                        {"word": "world", "start": 0.5, "end": 1.0},
                    ]
                }
            ]
        }
        result = _extract_word_timestamps(payload)
        assert len(result) == 2
        assert result[0]["word"] == "Hello"
        assert result[1]["word"] == "world"

    def test_segment_fallback_no_words(self):
        """Segments without 'words' key but with text/start/end are treated as word-level."""
        payload = {
            "segments": [
                {"text": "Hello", "start": 0.0, "end": 0.5},
                {"text": "world", "start": 0.5, "end": 1.0},
            ]
        }
        result = _extract_word_timestamps(payload)
        assert len(result) == 2
        assert result[0]["word"] == "Hello"
        assert result[1]["word"] == "world"

    def test_invalid_segment_skipped(self):
        payload = {"segments": ["not a dict", None, 42]}
        assert _extract_word_timestamps(payload) == []

    def test_invalid_word_in_segment_skipped(self):
        payload = {
            "segments": [
                {
                    "words": [
                        "not a dict",
                        {"word": "valid", "start": 0.0, "end": 0.5},
                    ]
                }
            ]
        }
        result = _extract_word_timestamps(payload)
        assert len(result) == 1
        assert result[0]["word"] == "valid"

    def test_end_before_start_skipped(self):
        payload = {
            "segments": [
                {"text": "bad", "start": 1.0, "end": 0.5},
            ]
        }
        assert _extract_word_timestamps(payload) == []

    def test_segments_not_a_list(self):
        assert _extract_word_timestamps({"segments": "invalid"}) == []

    def test_string_timestamps_converted(self):
        payload = {
            "segments": [
                {"text": "test", "start": "1.5", "end": "2.5"},
            ]
        }
        result = _extract_word_timestamps(payload)
        assert len(result) == 1
        assert result[0]["start"] == 1.5
        assert result[0]["end"] == 2.5


# ── _extract_subtitle_segments ────────────────────────────────────────────────


class TestExtractSubtitleSegments:
    def test_empty_payload(self):
        assert _extract_subtitle_segments({}) == []

    def test_no_segments(self):
        assert _extract_subtitle_segments({"segments": []}) == []

    def test_valid_segments(self):
        payload = {
            "segments": [
                {"text": "Hello world", "start": 0.0, "end": 2.5, "speaker_id": "A"},
                {"text": "Goodbye", "start": 2.5, "end": 5.0, "speaker_id": None},
            ]
        }
        result = _extract_subtitle_segments(payload)
        assert len(result) == 2
        assert result[0]["text"] == "Hello world"
        assert result[0]["speaker_id"] == "A"
        assert result[1]["speaker_id"] is None

    def test_end_equal_start_skipped(self):
        """Subtitle segments require end > start (strict inequality)."""
        payload = {
            "segments": [
                {"text": "zero duration", "start": 1.0, "end": 1.0},
            ]
        }
        assert _extract_subtitle_segments(payload) == []

    def test_end_before_start_skipped(self):
        payload = {
            "segments": [
                {"text": "bad", "start": 2.0, "end": 1.0},
            ]
        }
        assert _extract_subtitle_segments(payload) == []

    def test_missing_text_skipped(self):
        payload = {
            "segments": [
                {"start": 0.0, "end": 1.0},
            ]
        }
        assert _extract_subtitle_segments(payload) == []

    def test_non_list_segments(self):
        assert _extract_subtitle_segments({"segments": "bad"}) == []

    def test_text_is_stripped(self):
        payload = {
            "segments": [
                {"text": "  hello  ", "start": 0.0, "end": 1.0, "speaker_id": None},
            ]
        }
        result = _extract_subtitle_segments(payload)
        assert result[0]["text"] == "hello"


# ── _subtitle_segments_from_words ─────────────────────────────────────────────


class TestSubtitleSegmentsFromWords:
    def test_empty_words(self):
        assert _subtitle_segments_from_words([]) == []

    def test_fewer_than_chunk_size(self):
        words = [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
        ]
        result = _subtitle_segments_from_words(words)
        assert len(result) == 1
        assert result[0]["text"] == "Hello world"
        assert result[0]["start"] == 0.0
        assert result[0]["end"] == 1.0

    def test_exactly_chunk_size(self):
        words = [{"word": f"w{i}", "start": float(i), "end": float(i + 1)} for i in range(8)]
        result = _subtitle_segments_from_words(words)
        assert len(result) == 1
        assert "w0" in result[0]["text"]
        assert "w7" in result[0]["text"]

    def test_multiple_chunks(self):
        words = [{"word": f"w{i}", "start": float(i), "end": float(i + 1)} for i in range(20)]
        result = _subtitle_segments_from_words(words)
        # 20 words / 8 per chunk = 2 full chunks + 1 partial (4 words)
        assert len(result) == 3

    def test_equal_start_end_gets_minimum_duration(self):
        """When start == end, the function should add a small offset."""
        words = [{"word": "test", "start": 5.0, "end": 5.0}]
        result = _subtitle_segments_from_words(words)
        assert len(result) == 1
        assert result[0]["start"] == 5.0
        assert result[0]["end"] == 5.04  # cue_start + 0.04

    def test_invalid_timestamps_skipped_for_timing(self):
        """Words with invalid timestamps don't contribute start/end but text is included."""
        words = [
            {"word": "good", "start": 0.0, "end": 1.0},
            {"word": "bad", "start": "invalid", "end": "nope"},
        ]
        result = _subtitle_segments_from_words(words)
        assert len(result) == 1
        assert "good" in result[0]["text"]
        assert "bad" in result[0]["text"]
        assert result[0]["start"] == 0.0
        assert result[0]["end"] == 1.0


# ── mistral_model_supports_word_timestamps ────────────────────────────────────


class TestMistralWordTimestampSupport:
    """Checked against the live API: v3 models answer HTTP 400 for word granularity."""

    @pytest.mark.parametrize("model", [
        "voxtral-small-transcribe-3", "voxtral-mini-transcribe-3", "voxtral-mini-transcribe-3-0",
    ])
    def test_transcribe_3_models_do_not_support_word_timestamps(self, model: str) -> None:
        assert mistral_model_supports_word_timestamps(model) is False

    @pytest.mark.parametrize("model", ["voxtral-mini-2602", "voxtral-mini-latest", "voxtral-mini-2507"])
    def test_legacy_models_support_word_timestamps(self, model: str) -> None:
        assert mistral_model_supports_word_timestamps(model) is True
