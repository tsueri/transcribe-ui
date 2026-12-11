"""Tests for LocalTranscriptionProvider with injected extraction/transcription."""

import asyncio
from pathlib import Path
from typing import Any
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transcription import (
    ChunkCompleted,
    ChunkingStarted,
    ChunkStarted,
    LocalChunkResult,
    LocalTranscriptionProvider,
    TranscriptionRequest,
)


def run(provider: LocalTranscriptionProvider, wav: Path, language: str = "auto"):
    events: list[Any] = []
    request = TranscriptionRequest(normalized_wav_path=str(wav), language=language)
    result = asyncio.run(provider.transcribe(request, events.append))
    return result, events


def test_single_chunk_transcribes_caller_wav_directly_without_extraction(
    tmp_path: Path,
) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")
    calls: list[tuple[str, str]] = []

    def unexpected_extract(*args: Any) -> None:
        raise AssertionError("single-chunk audio must not be extracted")

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        calls.append((wav_path, language))
        return LocalChunkResult(text="  hello world  ", language="en")

    provider = LocalTranscriptionProvider(
        extract=unexpected_extract,
        transcribe_chunk=transcribe_chunk,
        duration=lambda path: 30.0,
        chunk_seconds=480,
    )

    result, events = run(provider, wav, "es")

    assert calls == [(str(wav), "es")]
    assert result.text == "hello world"
    assert result.language == "en"
    assert result.word_timestamps == []
    assert result.subtitle_segments == []
    assert events == [
        ChunkingStarted(total_chunks=1),
        ChunkStarted(index=1, total_chunks=1),
        ChunkCompleted(index=1, total_chunks=1),
    ]
    assert wav.read_bytes() == b"normalized"


def test_multiple_chunks_extract_then_transcribe_in_order_with_typed_events(
    tmp_path: Path,
) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")
    log: list[tuple[Any, ...]] = []
    chunk_paths: list[str] = []
    texts = iter([
        LocalChunkResult(text="red green blue yellow orange", language=""),
        LocalChunkResult(text="blue yellow orange purple pink", language="de"),
        LocalChunkResult(text="orange purple pink black white", language="fr"),
    ])

    def extract(input_wav: str, output_wav: str, start_s: float, end_s: float) -> None:
        log.append(("extract", input_wav, start_s, end_s))
        chunk_paths.append(output_wav)
        Path(output_wav).write_bytes(b"chunk")

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        log.append(("transcribe", wav_path, language))
        assert Path(wav_path).read_bytes() == b"chunk"
        return next(texts)

    provider = LocalTranscriptionProvider(
        extract=extract,
        transcribe_chunk=transcribe_chunk,
        duration=lambda path: 20.0,
        chunk_seconds=10,
        overlap_seconds=5,
    )
    events: list[Any] = []
    request = TranscriptionRequest(normalized_wav_path=str(wav), language="auto")

    def record(event: Any) -> None:
        log.append(("event", event))
        events.append(event)

    result = asyncio.run(provider.transcribe(request, record))

    assert log == [
        ("event", ChunkingStarted(total_chunks=3)),
        ("event", ChunkStarted(index=1, total_chunks=3)),
        ("extract", str(wav), 0.0, 10.0),
        ("transcribe", chunk_paths[0], "auto"),
        ("event", ChunkCompleted(index=1, total_chunks=3)),
        ("event", ChunkStarted(index=2, total_chunks=3)),
        ("extract", str(wav), 5.0, 15.0),
        ("transcribe", chunk_paths[1], "auto"),
        ("event", ChunkCompleted(index=2, total_chunks=3)),
        ("event", ChunkStarted(index=3, total_chunks=3)),
        ("extract", str(wav), 10.0, 20.0),
        ("transcribe", chunk_paths[2], "auto"),
        ("event", ChunkCompleted(index=3, total_chunks=3)),
    ]
    assert len(set(chunk_paths)) == 3
    assert result.text == "red green blue yellow orange purple pink black white"
    assert result.language == "de"  # first non-empty detected language
    assert all(not Path(path).exists() for path in chunk_paths)
    assert wav.read_bytes() == b"normalized"


def test_language_falls_back_to_requested_and_empty_chunks_are_dropped(
    tmp_path: Path,
) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")
    texts = iter([
        LocalChunkResult(text="   ", language=None),
        LocalChunkResult(text="only words here", language=""),
    ])

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        return next(texts)

    provider = LocalTranscriptionProvider(
        extract=lambda *args: Path(args[1]).write_bytes(b"c") and None,
        transcribe_chunk=transcribe_chunk,
        duration=lambda path: 12.0,
        chunk_seconds=10,
    )

    result, _events = run(provider, wav, "it")

    assert result.text == "only words here"
    assert result.language == "it"


def test_chunk_files_are_removed_and_wav_kept_when_a_chunk_fails(
    tmp_path: Path,
) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")
    chunk_paths: list[str] = []
    calls = 0

    def extract(input_wav: str, output_wav: str, start_s: float, end_s: float) -> None:
        chunk_paths.append(output_wav)
        Path(output_wav).write_bytes(b"chunk")

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("vLLM transcription failed: unavailable")
        return LocalChunkResult(text="first", language="en")

    provider = LocalTranscriptionProvider(
        extract=extract,
        transcribe_chunk=transcribe_chunk,
        duration=lambda path: 15.0,
        chunk_seconds=10,
    )
    events: list[Any] = []
    request = TranscriptionRequest(normalized_wav_path=str(wav), language="auto")

    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(provider.transcribe(request, events.append))

    assert events == [
        ChunkingStarted(total_chunks=2),
        ChunkStarted(index=1, total_chunks=2),
        ChunkCompleted(index=1, total_chunks=2),
        ChunkStarted(index=2, total_chunks=2),
    ]
    assert len(chunk_paths) == 2
    assert all(not Path(path).exists() for path in chunk_paths)
    assert wav.read_bytes() == b"normalized"


def test_chunk_file_is_removed_when_extraction_fails(tmp_path: Path) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")
    chunk_paths: list[str] = []

    def extract(input_wav: str, output_wav: str, start_s: float, end_s: float) -> None:
        chunk_paths.append(output_wav)
        raise RuntimeError("ffmpeg chunk split failed")

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        raise AssertionError("must not transcribe after failed extraction")

    provider = LocalTranscriptionProvider(
        extract=extract,
        transcribe_chunk=transcribe_chunk,
        duration=lambda path: 15.0,
        chunk_seconds=10,
    )
    request = TranscriptionRequest(normalized_wav_path=str(wav), language="auto")

    with pytest.raises(RuntimeError, match="ffmpeg chunk split failed"):
        asyncio.run(provider.transcribe(request))

    assert len(chunk_paths) == 1
    assert not Path(chunk_paths[0]).exists()
    assert wav.exists()


def test_transcribe_works_without_a_progress_callback(tmp_path: Path) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        return LocalChunkResult(text="ok", language="en")

    provider = LocalTranscriptionProvider(
        transcribe_chunk=transcribe_chunk, duration=lambda path: 0.0
    )
    request = TranscriptionRequest(normalized_wav_path=str(wav), language="auto")

    assert asyncio.run(provider.transcribe(request)).text == "ok"


def test_mistral_only_request_options_are_ignored(tmp_path: Path) -> None:
    wav = tmp_path / "normalized.wav"
    wav.write_bytes(b"normalized")
    calls: list[tuple[str, str]] = []

    async def transcribe_chunk(wav_path: str, language: str) -> LocalChunkResult:
        calls.append((wav_path, language))
        return LocalChunkResult(text="hello", language="en")

    provider = LocalTranscriptionProvider(
        transcribe_chunk=transcribe_chunk, duration=lambda path: 30.0, chunk_seconds=480
    )
    request = TranscriptionRequest(
        normalized_wav_path=str(wav),
        language="de",
        timestamp_granularities=("word", "segment"),
        want_subtitles=True,
        diarize=True,
        context_bias="Chicago,Boston",
    )

    result = asyncio.run(provider.transcribe(request))

    assert calls == [(str(wav), "de")]
    assert result.text == "hello"
    assert result.word_timestamps == []
    assert result.subtitle_segments == []
