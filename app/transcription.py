"""Transcription Provider public types and implementations."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TranscriptionRequest:
    """A validated transcription request for a caller-owned normalized WAV."""

    normalized_wav_path: str
    language: str
    timestamp_granularities: tuple[str, ...] = ()
    want_subtitles: bool = False
    diarize: bool = False
    context_bias: str | None = None


@dataclass
class TranscriptionResult:
    """The complete result returned by a Transcription Provider."""

    text: str
    language: str
    word_timestamps: list[dict[str, Any]] = field(default_factory=list)
    subtitle_segments: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ChunkingStarted:
    total_chunks: int


@dataclass(frozen=True)
class ChunkStarted:
    index: int
    total_chunks: int


@dataclass(frozen=True)
class ChunkCompleted:
    index: int
    total_chunks: int


ChunkProgressEvent = ChunkingStarted | ChunkStarted | ChunkCompleted
ChunkProgressCallback = Callable[[ChunkProgressEvent], None]


class TranscriptionProvider(ABC):
    """A source of transcription for a normalized, caller-owned WAV file.

    Implementations raise on failure and never mutate Transcription Jobs or
    delete caller-owned files.
    """

    @abstractmethod
    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        ...


class LocalTranscriptionProvider(TranscriptionProvider):
    """Local vLLM provider. Execution is relocated here by a later change."""

    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        raise NotImplementedError("Local execution has not been relocated yet.")


class MistralTranscriptionProvider(TranscriptionProvider):
    """Mistral API provider. Execution is relocated here by a later change."""

    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        raise NotImplementedError("Mistral execution has not been relocated yet.")


def _extract_word_timestamps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    segments = payload.get("segments") or []
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            seg_words = segment.get("words")
            if isinstance(seg_words, list) and seg_words:
                for word in seg_words:
                    if isinstance(word, dict):
                        words.append(word)
                continue

            # Fallback for APIs that return word-level timestamps directly as
            # segment-like chunks containing text/start/end.
            text = segment.get("text")
            start = segment.get("start")
            end = segment.get("end")
            if not isinstance(text, str):
                continue
            if not isinstance(start, (int, float, str)) or not isinstance(end, (int, float, str)):
                continue
            try:
                start_f = float(start)
                end_f = float(end)
            except (TypeError, ValueError):
                continue
            if end_f < start_f:
                continue
            words.append({"word": text.strip(), "start": start_f, "end": end_f})
    return words


def _extract_subtitle_segments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    segments = payload.get("segments") or []
    if not isinstance(segments, list):
        return items

    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start = segment.get("start")
        end = segment.get("end")
        text = segment.get("text")
        speaker_id = segment.get("speaker_id")
        if not isinstance(text, str):
            continue
        if not isinstance(start, (int, float, str)) or not isinstance(end, (int, float, str)):
            continue
        try:
            start_f = float(start)
            end_f = float(end)
        except (TypeError, ValueError):
            continue
        if end_f <= start_f:
            continue
        items.append({
            "start": start_f,
            "end": end_f,
            "text": text.strip(),
            "speaker_id": speaker_id,
        })
    return items


def _subtitle_segments_from_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []
    chunk_size = 8
    segments: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        starts: list[float] = []
        ends: list[float] = []
        for w in current:
            start = w.get("start")
            end = w.get("end")
            if not isinstance(start, (int, float, str)) or not isinstance(end, (int, float, str)):
                continue
            try:
                start_f = float(start)
                end_f = float(end)
            except (TypeError, ValueError):
                continue
            if end_f < start_f:
                continue
            starts.append(start_f)
            ends.append(end_f)

        text = " ".join(str(w.get("word") or w.get("text") or "").strip() for w in current).strip()
        if text and starts and ends:
            cue_start = min(starts)
            cue_end = max(ends)
            if cue_end <= cue_start:
                cue_end = cue_start + 0.04
            segments.append({"start": cue_start, "end": cue_end, "text": text})
        current = []

    for word in words:
        current.append(word)
        if len(current) >= chunk_size:
            flush()
    flush()
    return segments
