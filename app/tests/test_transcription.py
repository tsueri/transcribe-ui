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
    LocalTranscriptionProvider,
    MistralTranscriptionProvider,
    TranscriptionProvider,
    TranscriptionRequest,
    TranscriptionResult,
    build_chunk_ranges,
    cleanup_file,
    merge_chunk_texts,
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
    [LocalTranscriptionProvider, MistralTranscriptionProvider],
    ids=("local", "mistral"),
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


# ── build_chunk_ranges ────────────────────────────────────────────────────────


class TestBuildChunkRanges:
    def test_short_audio_single_chunk(self):
        ranges = build_chunk_ranges(30.0, 480, 5)
        assert ranges == [(0.0, 30.0)]

    def test_zero_duration(self):
        ranges = build_chunk_ranges(0.0, 480, 5)
        assert ranges == [(0.0, 0.0)]

    def test_negative_duration(self):
        ranges = build_chunk_ranges(-5.0, 480, 5)
        assert ranges == [(0.0, 0.0)]

    def test_exact_chunk_size(self):
        ranges = build_chunk_ranges(480.0, 480, 5)
        assert ranges == [(0.0, 480.0)]

    def test_multiple_chunks(self):
        # 10 minutes = 600s, chunk=480s, overlap=5s
        ranges = build_chunk_ranges(600.0, 480, 5)
        assert len(ranges) == 2
        assert ranges[0] == (0.0, 480.0)
        # Second chunk starts at 480 - 5 = 475
        assert ranges[1][0] == 475.0
        assert ranges[1][1] == 600.0

    def test_three_chunks(self):
        # 1000s audio, 480s chunks, 5s overlap
        ranges = build_chunk_ranges(1000.0, 480, 5)
        assert len(ranges) == 3
        assert ranges[0] == (0.0, 480.0)
        assert ranges[1][0] == 475.0
        assert ranges[1][1] == 955.0
        assert ranges[2][0] == 950.0
        assert ranges[2][1] == 1000.0

    def test_very_small_duration(self):
        ranges = build_chunk_ranges(0.001, 480, 5)
        assert len(ranges) == 1
        assert ranges[0] == (0.0, 0.001)

    def test_overlap_zero(self):
        ranges = build_chunk_ranges(20.0, 10, 0)
        assert len(ranges) == 2
        assert ranges[0] == (0.0, 10.0)
        assert ranges[1] == (10.0, 20.0)


# ── merge_chunk_texts ─────────────────────────────────────────────────────────


class TestMergeChunkTexts:
    def test_empty_list(self):
        assert merge_chunk_texts([]) == ""

    def test_single_part(self):
        assert merge_chunk_texts(["Hello world"]) == "Hello world"

    def test_single_empty_part(self):
        assert merge_chunk_texts([""]) == ""

    def test_no_overlap(self):
        result = merge_chunk_texts(["The quick brown", "fox jumps over"])
        assert result == "The quick brown fox jumps over"

    def test_with_overlap(self):
        result = merge_chunk_texts([
            "The quick brown fox jumps",
            "brown fox jumps over the lazy dog",
        ])
        assert result == "The quick brown fox jumps over the lazy dog"

    def test_whitespace_stripping(self):
        result = merge_chunk_texts(["  Hello  ", "  world  "])
        assert result == "Hello world"

    def test_empty_middle_part(self):
        result = merge_chunk_texts(["Hello", "", "world"])
        assert result == "Hello world"

    def test_three_parts_with_overlap(self):
        # Overlap detection requires at least 3 matching words
        result = merge_chunk_texts([
            "one two three four five",
            "three four five six seven",
            "five six seven eight nine",
        ])
        assert result == "one two three four five six seven eight nine"

    def test_punctuation_in_overlap(self):
        # Overlap detection strips non-word chars, so punctuation shouldn't prevent matching
        result = merge_chunk_texts([
            "Hello, world! This is",
            "world! This is a test.",
        ])
        assert "Hello" in result
        assert "test" in result


# ── wav_duration_seconds ──────────────────────────────────────────────────────


class TestWavDurationSeconds:
    def _make_wav(self, num_frames: int, framerate: int = 16000) -> str:
        """Create a temporary WAV file with the given number of frames."""
        fd, path = tempfile.mkstemp(suffix=".wav")
        import os
        os.close(fd)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(framerate)
            # Write silence (zero samples)
            wf.writeframes(struct.pack(f"<{num_frames}h", *([0] * num_frames)))
        return path

    def test_one_second(self):
        path = self._make_wav(16000, framerate=16000)
        try:
            assert wav_duration_seconds(path) == pytest.approx(1.0)
        finally:
            os.unlink(path)

    def test_half_second(self):
        path = self._make_wav(8000, framerate=16000)
        try:
            assert wav_duration_seconds(path) == pytest.approx(0.5)
        finally:
            os.unlink(path)

    def test_zero_frames(self):
        path = self._make_wav(0, framerate=16000)
        try:
            assert wav_duration_seconds(path) == 0.0
        finally:
            os.unlink(path)

    def test_different_framerate(self):
        path = self._make_wav(44100, framerate=44100)
        try:
            assert wav_duration_seconds(path) == pytest.approx(1.0)
        finally:
            os.unlink(path)


class TestMergeChunkTextsOverlapRules:
    def test_overlap_ignores_case_and_punctuation_and_keeps_original_text(self):
        assert merge_chunk_texts([
            "We met at noon, near the Old Bridge",
            "near THE old bridge and talked.",
        ]) == "We met at noon, near the Old Bridge and talked."

    def test_two_word_overlap_is_not_merged(self):
        assert merge_chunk_texts([
            "alpha beta gamma delta",
            "gamma delta epsilon",
        ]) == "alpha beta gamma delta gamma delta epsilon"

    def test_overlap_is_considered_for_at_most_forty_words(self):
        words = [f"w{i}" for i in range(50)]
        first = " ".join(words)
        second = " ".join(words[:45] + ["tail"])
        assert merge_chunk_texts([first, second]) == f"{first} {second}"


# ── cleanup_file ──────────────────────────────────────────────────────────────


class TestCleanupFile:
    def test_none_path(self):
        # Should not raise
        cleanup_file(None)

    def test_empty_string(self):
        cleanup_file("")

    def test_nonexistent_file(self):
        cleanup_file("/tmp/nonexistent_file_abc123xyz")

    def test_existing_file_deleted(self):
        fd, path = tempfile.mkstemp()
        os.close(fd)
        assert Path(path).exists()
        cleanup_file(path)
        assert not Path(path).exists()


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
