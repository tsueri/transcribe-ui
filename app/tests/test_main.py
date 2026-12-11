"""Unit tests for pure functions in main.py."""

import struct
import tempfile
import wave
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import (
    ALLOWED_EXTENSIONS,
    build_chunk_ranges,
    cleanup_file,
    merge_chunk_texts,
    normalize_context_bias,
    parse_form_bool,
    wav_duration_seconds,
)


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


# ── normalize_context_bias ────────────────────────────────────────────────────


class TestNormalizeContextBias:
    def test_valid_single_token(self):
        result, count = normalize_context_bias("Chicago")
        assert result == "Chicago"
        assert count == 1

    def test_valid_multiple_tokens(self):
        result, count = normalize_context_bias("Chicago,Boston,NYC")
        assert result == "Chicago,Boston,NYC"
        assert count == 3

    def test_spaces_converted_to_underscores(self):
        result, count = normalize_context_bias("New York, Los Angeles")
        assert result == "New_York,Los_Angeles"
        assert count == 2

    def test_empty_tokens_filtered(self):
        result, count = normalize_context_bias("Chicago,,Boston,")
        assert result == "Chicago,Boston"
        assert count == 2

    def test_none_raises(self):
        with pytest.raises(ValueError, match="required"):
            normalize_context_bias(None)

    def test_all_empty_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            normalize_context_bias(",,,")

    def test_invalid_chars_raises(self):
        with pytest.raises(ValueError, match="letters"):
            normalize_context_bias("Chicago@#!")

    def test_unicode_chars_allowed(self):
        result, count = normalize_context_bias("München,café,Ångström,naïve,résumé")
        assert result == "München,café,Ångström,naïve,résumé"
        assert count == 5

    def test_umlauts_allowed(self):
        result, count = normalize_context_bias("äöü,ÄÖÜ,straße")
        assert result == "äöü,ÄÖÜ,straße"
        assert count == 3

    def test_max_100_tokens(self):
        tokens = ",".join(f"token{i}" for i in range(101))
        with pytest.raises(ValueError, match="at most 100"):
            normalize_context_bias(tokens)

    def test_exactly_100_tokens(self):
        tokens = ",".join(f"token{i}" for i in range(100))
        result, count = normalize_context_bias(tokens)
        assert count == 100

    def test_hyphens_and_underscores_allowed(self):
        result, count = normalize_context_bias("my-token,my_token,test123")
        assert result == "my-token,my_token,test123"
        assert count == 3


# ── parse_form_bool ───────────────────────────────────────────────────────────


class TestParseFormBool:
    def test_none_returns_default_false(self):
        assert parse_form_bool(None) is False

    def test_none_returns_default_true(self):
        assert parse_form_bool(None, default=True) is True

    def test_true_values(self):
        for val in ("1", "true", "True", "TRUE", "yes", "YES", "on", "ON"):
            assert parse_form_bool(val) is True, f"Expected True for {val!r}"

    def test_false_values(self):
        for val in ("0", "false", "False", "no", "off", "", "random"):
            assert parse_form_bool(val) is False, f"Expected False for {val!r}"

    def test_whitespace_stripped(self):
        assert parse_form_bool("  true  ") is True
        assert parse_form_bool("  false  ") is False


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
        import os
        os.close(fd)
        assert Path(path).exists()
        cleanup_file(path)
        assert not Path(path).exists()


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
            cleanup_file(path)

    def test_half_second(self):
        path = self._make_wav(8000, framerate=16000)
        try:
            assert wav_duration_seconds(path) == pytest.approx(0.5)
        finally:
            cleanup_file(path)

    def test_zero_frames(self):
        path = self._make_wav(0, framerate=16000)
        try:
            assert wav_duration_seconds(path) == 0.0
        finally:
            cleanup_file(path)

    def test_different_framerate(self):
        path = self._make_wav(44100, framerate=44100)
        try:
            assert wav_duration_seconds(path) == pytest.approx(1.0)
        finally:
            cleanup_file(path)


# ── ALLOWED_EXTENSIONS ────────────────────────────────────────────────────────


class TestAllowedExtensions:
    """Verify the allowlist contains all expected formats."""

    EXPECTED = {
        ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus",
        ".mp4", ".mkv", ".mov", ".avi", ".webm",
    }

    def test_all_expected_present(self):
        assert self.EXPECTED == ALLOWED_EXTENSIONS

    def test_rejects_unknown(self):
        for ext in (".zip", ".exe", ".pdf", ".py", ".bin", ".txt"):
            assert ext not in ALLOWED_EXTENSIONS, f"{ext} should not be allowed"

    def test_accepts_all_audio(self):
        for ext in (".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus"):
            assert ext in ALLOWED_EXTENSIONS

    def test_accepts_all_video(self):
        for ext in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
            assert ext in ALLOWED_EXTENSIONS
