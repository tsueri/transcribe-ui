"""Unit tests for pure functions in main.py."""

import tempfile
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import (
    ALLOWED_EXTENSIONS,
    cleanup_file,
    normalize_context_bias,
    parse_form_bool,
)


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
