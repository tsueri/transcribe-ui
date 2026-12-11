"""Transcription Provider public types and implementations."""

import asyncio
import base64
import importlib
import logging
import os
import re
import subprocess
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MISTRAL_API_BASE_URL = os.environ.get("MISTRAL_API_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_MODEL_ID = os.environ.get("MISTRAL_MODEL_ID", "voxtral-small-transcribe-3")

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://vllm:8000/v1")
LOCAL_MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
LOCAL_CHUNK_SECONDS = int(os.environ.get("LOCAL_CHUNK_SECONDS", str(8 * 60)))
LOCAL_CHUNK_OVERLAP_SECONDS = 5
LOCAL_TRANSCRIBE_TIMEOUT_SECONDS = float(os.environ.get("LOCAL_TRANSCRIBE_TIMEOUT_SECONDS", "600"))

def mistral_model_supports_word_timestamps(model_id: str) -> bool:
    """Voxtral Transcribe 3 models reject word granularity with HTTP 400.

    Verified against the live API: ``voxtral-small-transcribe-3`` and
    ``voxtral-mini-transcribe-3`` answer "Word-level segments are not enabled for
    this model", while ``voxtral-mini-2602`` still returns one segment per word.
    """
    return "transcribe-3" not in model_id.lower()


# Self-hosted Nemotron 3.5 Transcribe served by NeMo-Speech.cpp (OpenAI-style API).
NEMOTRON_BASE_URL = (os.environ.get("NEMOTRON_BASE_URL") or "").strip().rstrip("/")
NEMOTRON_API_KEY = (os.environ.get("NEMOTRON_API_KEY") or "").strip()
NEMOTRON_MODEL_ID = os.environ.get("NEMOTRON_MODEL_ID", "salm")
NEMOTRON_TIMEOUT_SECONDS = float(os.environ.get("NEMOTRON_TIMEOUT_SECONDS", "1800"))
# The server accepts up to one hour of audio per request.
NEMOTRON_MAX_AUDIO_SECONDS = int(os.environ.get("NEMOTRON_MAX_AUDIO_SECONDS", "3540"))


@dataclass(frozen=True)
class TranscriptionRequest:
    """A validated transcription request for a caller-owned normalized WAV."""

    normalized_wav_path: str
    language: str
    timestamp_granularities: tuple[str, ...] = ()
    want_subtitles: bool = False
    diarize: bool = False
    context_bias: tuple[str, ...] = ()


@dataclass(frozen=True)
class TranscriptionResult:
    """The complete result returned by a Transcription Provider."""

    text: str
    language: str
    word_timestamps: list[dict[str, Any]] = field(default_factory=list)
    subtitle_segments: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class LocalChunkResult:
    """The transcription of one local audio chunk."""

    text: str
    language: str | None = None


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


def wav_duration_seconds(path: str) -> float:
    with wave.open(path, "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    if rate <= 0:
        return 0.0
    return frames / rate


def build_chunk_ranges(duration_s: float, chunk_s: int, overlap_s: int) -> list[tuple[float, float]]:
    if duration_s <= 0:
        return [(0.0, 0.0)]
    ranges: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_s:
        end = min(duration_s, start + chunk_s)
        ranges.append((start, end))
        if end >= duration_s:
            break
        start = max(0.0, end - overlap_s)
    return ranges


def extract_wav_chunk(input_wav: str, output_wav: str, start_s: float, end_s: float) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_wav,
        "-ss",
        f"{start_s:.3f}",
        "-to",
        f"{end_s:.3f}",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        output_wav,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("ffmpeg chunk stderr: %s", result.stderr)
        raise RuntimeError(f"ffmpeg chunk split failed: {result.stderr[-500:]}")


def merge_chunk_texts(parts: list[str]) -> str:
    if not parts:
        return ""
    merged = parts[0].strip()
    for nxt in parts[1:]:
        nxt = nxt.strip()
        if not nxt:
            continue
        if not merged:
            merged = nxt
            continue
        merged_words = merged.split()
        next_words = nxt.split()
        max_overlap = min(40, len(merged_words), len(next_words))
        overlap = 0
        for n in range(max_overlap, 2, -1):
            tail = [re.sub(r"[^\w]", "", w).lower() for w in merged_words[-n:]]
            head = [re.sub(r"[^\w]", "", w).lower() for w in next_words[:n]]
            if tail == head:
                overlap = n
                break
        if overlap > 0:
            merged = f"{merged} {' '.join(next_words[overlap:])}".strip()
        else:
            merged = f"{merged} {nxt}".strip()
    return merged


async def transcribe_local_wav(wav_path: str, language: str) -> LocalChunkResult:
    data = {
        "model": LOCAL_MODEL_ID,
        "temperature": "0.0",
    }
    if language != "auto":
        data["language"] = language

    async with httpx.AsyncClient(timeout=LOCAL_TRANSCRIBE_TIMEOUT_SECONDS) as client:
        with open(wav_path, "rb") as f:
            files = {"file": ("audio.wav", f, "audio/wav")}
            resp = await client.post(f"{VLLM_BASE_URL}/audio/transcriptions", data=data, files=files)

    if resp.status_code != 200:
        detail = resp.text
        try:
            payload = resp.json()
            detail = payload.get("error", {}).get("message") or payload.get("detail") or detail
        except Exception:
            pass
        raise RuntimeError(f"vLLM transcription failed: {detail}")

    payload = resp.json()
    return LocalChunkResult(
        text=(payload.get("text") or "").strip(),
        language=payload.get("language") or language,
    )


def cleanup_file(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


LocalExtraction = Callable[[str, str, float, float], None]
LocalChunkTranscription = Callable[[str, str], Awaitable[LocalChunkResult]]


class LocalTranscriptionProvider(TranscriptionProvider):
    """Local vLLM provider.

    Long audio is split into overlapping chunks that are transcribed in order
    and merged. ``extract`` (blocking, run in the default executor) writes one
    chunk of the normalized WAV to a provider-owned temporary file;
    ``transcribe_chunk`` (async) transcribes one WAV file. Both default to the
    production implementations. ``duration`` reads the WAV length in seconds.
    """

    def __init__(
        self,
        extract: LocalExtraction | None = None,
        transcribe_chunk: LocalChunkTranscription | None = None,
        *,
        duration: Callable[[str], float] | None = None,
        chunk_seconds: int = LOCAL_CHUNK_SECONDS,
        overlap_seconds: int = LOCAL_CHUNK_OVERLAP_SECONDS,
    ) -> None:
        self._extract = extract or extract_wav_chunk
        self._transcribe_chunk = transcribe_chunk or transcribe_local_wav
        self._duration = duration or wav_duration_seconds
        self._chunk_seconds = chunk_seconds
        self._overlap_seconds = overlap_seconds

    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        def emit(event: ChunkProgressEvent) -> None:
            if on_progress is not None:
                on_progress(event)

        chunk_ranges = build_chunk_ranges(
            self._duration(request.normalized_wav_path),
            self._chunk_seconds,
            self._overlap_seconds,
        )
        total_chunks = len(chunk_ranges)
        emit(ChunkingStarted(total_chunks=total_chunks))

        chunk_texts: list[str] = []
        detected_language: str | None = None
        for idx, (start_s, end_s) in enumerate(chunk_ranges, start=1):
            emit(ChunkStarted(index=idx, total_chunks=total_chunks))
            if total_chunks == 1:
                chunk_result = await self._transcribe_chunk(
                    request.normalized_wav_path, request.language
                )
            else:
                chunk_fd, chunk_path = tempfile.mkstemp(suffix=".wav")
                os.close(chunk_fd)
                try:
                    await asyncio.get_running_loop().run_in_executor(
                        None,
                        self._extract,
                        request.normalized_wav_path,
                        chunk_path,
                        start_s,
                        end_s,
                    )
                    chunk_result = await self._transcribe_chunk(chunk_path, request.language)
                finally:
                    cleanup_file(chunk_path)
            text = (chunk_result.text or "").strip()
            if text:
                chunk_texts.append(text)
            if not detected_language and chunk_result.language:
                detected_language = chunk_result.language
            emit(ChunkCompleted(index=idx, total_chunks=total_chunks))

        return TranscriptionResult(
            text=merge_chunk_texts(chunk_texts),
            language=detected_language or request.language,
        )


NEMOTRON_LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "hi": "Hindi",
}
NEMOTRON_SPEAKER_TAGS = " ".join(f"<spk:{n}>" for n in range(8))
_SPEAKER_TAG_RE = re.compile(r"\s*<spk:\d+>\s*")
_SENTENCE_END_RE = re.compile(r"[.!?…]['\"”’)]*$")

# (wav_path, language, instruction, want_words) -> {"text", "language", "words"}
NemotronOperation = Callable[[str, str, str, bool], Awaitable[dict[str, Any]]]


def build_nemotron_instruction(
    language: str,
    diarize: bool,
    context_terms: tuple[str, ...],
) -> str:
    """Build the text instruction that steers Nemotron 3.5 Transcribe."""
    parts = ["Transcribe this audio with punctuation and capitalization."]
    language_name = NEMOTRON_LANGUAGE_NAMES.get(language)
    if language_name:
        parts.append(f"The speech is in {language_name}.")
    parts.append("Omit fillers and accidental repetitions.")
    if diarize:
        parts.append(f"Put speaker tags {NEMOTRON_SPEAKER_TAGS} on the transcription.")
    if context_terms:
        parts.append(f"Context terms: {', '.join(context_terms)}.")
    return " ".join(parts)


def _nemotron_speaker_id(raw: Any) -> str | None:
    match = re.fullmatch(r"spk:(\d+)", str(raw or ""))
    return f"speaker_{int(match.group(1)) + 1}" if match else None


def _nemotron_words(payload_words: Any, diarize: bool) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    if not isinstance(payload_words, list):
        return words
    for item in payload_words:
        if not isinstance(item, dict):
            continue
        text = str(item.get("word") or "").strip()
        start, end = item.get("start"), item.get("end")
        if not text or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        word: dict[str, Any] = {"word": text, "start": float(start), "end": float(end)}
        if diarize:
            word["speaker_id"] = _nemotron_speaker_id(item.get("speaker"))
        words.append(word)
    return words


def _segments_from_nemotron_words(
    words: list[dict[str, Any]],
    diarize: bool,
    *,
    max_words: int = 14,
    max_seconds: float = 7.0,
    max_gap_seconds: float = 1.0,
    min_sentence_words: int = 4,
) -> list[dict[str, Any]]:
    """Group timed words into subtitle cues; a cue never spans two speakers."""
    segments: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal current
        if current:
            segment: dict[str, Any] = {
                "start": current[0]["start"],
                "end": max(current[-1]["end"], current[0]["start"] + 0.04),
                "text": " ".join(w["word"] for w in current),
            }
            if diarize:
                segment["speaker_id"] = current[0].get("speaker_id")
            segments.append(segment)
        current = []

    for word in words:
        if current:
            previous = current[-1]
            speaker_changed = diarize and word.get("speaker_id") != previous.get("speaker_id")
            sentence_done = (
                len(current) >= min_sentence_words and bool(_SENTENCE_END_RE.search(previous["word"]))
            )
            too_long = (
                len(current) >= max_words or word["end"] - current[0]["start"] > max_seconds
            )
            gap = word["start"] - previous["end"] > max_gap_seconds
            if speaker_changed or sentence_done or too_long or gap:
                flush()
        current.append(word)
    flush()
    return segments


def _speaker_turns_text(segments: list[dict[str, Any]]) -> str:
    turns: list[tuple[str, list[str]]] = []
    for segment in segments:
        speaker = segment.get("speaker_id") or "unknown"
        if turns and turns[-1][0] == speaker:
            turns[-1][1].append(segment["text"])
        else:
            turns.append((speaker, [segment["text"]]))
    return "\n".join(f"{speaker}: {' '.join(texts)}" for speaker, texts in turns)


async def _transcribe_nemotron_wav(
    wav_path: str,
    language: str,
    instruction: str,
    want_words: bool,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("ascii")

    body: dict[str, Any] = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
            ],
        }],
    }
    if language != "auto":
        body["language"] = language
    if want_words:
        body["timestamp_granularities"] = ["word"]

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base_url}/chat/completions", json=body, headers=headers)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Nemotron server unreachable: {exc!r}") from exc

    if resp.status_code != 200:
        detail = resp.text
        try:
            payload = resp.json()
            detail = (payload.get("error") or {}).get("message") or payload.get("detail") or detail
        except Exception:
            pass
        raise RuntimeError(f"Nemotron transcription failed (HTTP {resp.status_code}): {detail}")

    payload = resp.json()
    structured = payload.get("transcription") or {}
    content = ""
    try:
        content = payload["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        pass
    return {
        "text": content,
        "language": structured.get("language"),
        "words": structured.get("words") or [],
    }


class NemotronTranscriptionProvider(TranscriptionProvider):
    """Self-hosted Nemotron 3.5 Transcribe provider (NeMo-Speech.cpp server).

    One request transcribes up to an hour of audio. ``operation`` performs the
    server call for a normalized WAV and defaults to the production HTTP call
    configured by ``base_url``/``api_key`` (strings, or callables returning the
    current value). ``duration`` reads the WAV length in seconds.
    """

    def __init__(
        self,
        operation: NemotronOperation | None = None,
        *,
        base_url: str | Callable[[], str] = lambda: NEMOTRON_BASE_URL,
        api_key: str | Callable[[], str] = lambda: NEMOTRON_API_KEY,
        model: str = NEMOTRON_MODEL_ID,
        timeout: float = NEMOTRON_TIMEOUT_SECONDS,
        max_audio_seconds: int = NEMOTRON_MAX_AUDIO_SECONDS,
        duration: Callable[[str], float] | None = None,
    ) -> None:
        if operation is None:
            async def operation(
                wav_path: str, language: str, instruction: str, want_words: bool
            ) -> dict[str, Any]:
                return await _transcribe_nemotron_wav(
                    wav_path,
                    language,
                    instruction,
                    want_words,
                    base_url=base_url() if callable(base_url) else base_url,
                    api_key=api_key() if callable(api_key) else api_key,
                    model=model,
                    timeout=timeout,
                )
        self._operation = operation
        self._max_audio_seconds = max_audio_seconds
        self._duration = duration or wav_duration_seconds

    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        seconds = self._duration(request.normalized_wav_path)
        if seconds > self._max_audio_seconds:
            raise RuntimeError(
                f"Recording is {seconds / 60:.0f} minutes long; the Nemotron provider "
                f"accepts at most {self._max_audio_seconds // 60} minutes per job."
            )

        want_words = bool(
            request.timestamp_granularities or request.want_subtitles or request.diarize
        )
        payload = await self._operation(
            request.normalized_wav_path,
            request.language,
            build_nemotron_instruction(request.language, request.diarize, request.context_bias),
            want_words,
        )

        text = _SPEAKER_TAG_RE.sub(" ", payload.get("text") or "").strip()
        language = payload.get("language")
        if not language or language == "und":
            language = request.language

        words = _nemotron_words(payload.get("words"), request.diarize) if want_words else []
        segments = (
            _segments_from_nemotron_words(words, request.diarize)
            if words and (request.want_subtitles or request.diarize)
            else []
        )
        if request.diarize and segments:
            text = _speaker_turns_text(segments)
        return TranscriptionResult(
            text=text,
            language=language,
            word_timestamps=words if "word" in request.timestamp_granularities else [],
            subtitle_segments=segments,
        )


MistralOperation = Callable[[str, str, list[str], bool, list[str] | None], dict[str, Any]]


class MistralTranscriptionProvider(TranscriptionProvider):
    """Mistral API provider.

    ``operation`` performs one blocking Mistral transcription call and returns
    the raw payload. It defaults to the production SDK/direct-HTTP operation,
    which reads ``api_key`` (a string, or a callable returning the current key)
    on every call.

    Word granularity is passed through as requested; if the configured model
    does not support it, Mistral's own error message fails the job. Diarization
    requires segment timestamps (the job layer selects them).
    """

    def __init__(
        self,
        operation: MistralOperation | None = None,
        *,
        api_key: str | Callable[[], str] = "",
        base_url: str = MISTRAL_API_BASE_URL,
    ) -> None:
        if operation is None:
            def operation(
                wav_path: str,
                language: str,
                timestamp_granularities: list[str],
                diarize: bool,
                context_bias: list[str] | None,
            ) -> dict[str, Any]:
                return _transcribe_mistral_wav_sync(
                    wav_path,
                    language,
                    timestamp_granularities,
                    diarize,
                    context_bias,
                    api_key() if callable(api_key) else api_key,
                    base_url,
                )
        self._operation = operation

    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        result = await self._transcribe_once(
            request,
            request.timestamp_granularities,
            request.want_subtitles,
        )

        # If subtitles were requested but word-only granularity produced no
        # usable cues, perform a secondary segment-timestamp request for cues.
        if (
            request.want_subtitles
            and not result.subtitle_segments
            and "segment" not in request.timestamp_granularities
        ):
            try:
                segment_result = await self._transcribe_once(
                    request,
                    ("segment",),
                    True,
                )
                result = replace(result, subtitle_segments=segment_result.subtitle_segments)
            except Exception as fallback_exc:
                logger.warning("Segment timestamp fallback failed: %s", fallback_exc)
        return result

    async def _transcribe_once(
        self,
        request: TranscriptionRequest,
        timestamp_granularities: tuple[str, ...],
        want_subtitles: bool,
    ) -> TranscriptionResult:
        effective_granularities: list[str] = []
        if "word" in timestamp_granularities:
            effective_granularities = ["word"]
        elif "segment" in timestamp_granularities:
            effective_granularities = ["segment"]

        payload = await asyncio.get_running_loop().run_in_executor(
            None,
            self._operation,
            request.normalized_wav_path,
            request.language,
            effective_granularities,
            request.diarize,
            list(request.context_bias) or None,
        )
        has_word = "word" in effective_granularities
        has_segment = "segment" in effective_granularities
        words = _extract_word_timestamps(payload) if has_word else []
        subtitle_segments = _extract_subtitle_segments(payload) if has_segment else []
        if want_subtitles and not subtitle_segments and words:
            subtitle_segments = _subtitle_segments_from_words(words)
        return TranscriptionResult(
            text=(payload.get("text") or "").strip(),
            language=payload.get("language") or request.language,
            word_timestamps=words,
            subtitle_segments=subtitle_segments,
        )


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


def _transcribe_mistral_wav_sync(
    wav_path: str,
    language: str,
    timestamp_granularities: list[str],
    diarize: bool,
    context_bias: list[str] | None,
    api_key: str,
    base_url: str,
) -> dict[str, Any]:
    if not api_key:
        raise RuntimeError("Mistral API key not configured.")

    sdk_client_cls: Any = None
    # mistralai >= 3 exposes the client under ``mistralai.client``.
    for module_name in ("mistralai.client", "mistralai"):
        try:
            sdk_client_cls = getattr(importlib.import_module(module_name), "Mistral", None)
        except Exception:
            sdk_client_cls = None
        if sdk_client_cls is not None:
            break

    if sdk_client_cls is not None:
        client = sdk_client_cls(api_key=api_key)

        kwargs: dict[str, Any] = {
            "model": MISTRAL_MODEL_ID,
            "temperature": 0,
        }
        if language != "auto":
            kwargs["language"] = language
        if timestamp_granularities:
            # Match documented SDK usage.
            kwargs["timestamp_granularities"] = timestamp_granularities
        if diarize:
            kwargs["diarize"] = True
        if context_bias:
            kwargs["context_bias"] = list(context_bias)

        try:
            sdk_error_cls = getattr(
                importlib.import_module("mistralai.client.errors"), "SDKError", None
            )
        except Exception:
            sdk_error_cls = None

        _RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
        _RETRY_DELAYS = [4, 8, 16]

        last_exc: Exception | None = None
        transcription: Any = None
        for attempt in range(len(_RETRY_DELAYS) + 1):
            if attempt > 0:
                delay = _RETRY_DELAYS[attempt - 1]
                logger.warning(
                    "Mistral API transcription attempt %d failed, retrying in %ds...",
                    attempt,
                    delay,
                )
                time.sleep(delay)
            try:
                with open(wav_path, "rb") as f:
                    transcription = client.audio.transcriptions.complete(
                        file={"content": f, "file_name": "audio.wav"}, **kwargs
                    )
                last_exc = None
                break
            except httpx.TimeoutException as exc:
                # Network-level timeout before any HTTP response
                if attempt < len(_RETRY_DELAYS):
                    last_exc = exc
                    continue
                raise RuntimeError(
                    f"Mistral API transcription failed (SDK, network timeout): {exc}"
                ) from exc
            except Exception as exc:
                # Check if this is an SDKError with a retryable status code
                if (
                    sdk_error_cls is not None
                    and isinstance(exc, sdk_error_cls)
                    and getattr(exc, "status_code", None) in _RETRYABLE_STATUS_CODES
                    and attempt < len(_RETRY_DELAYS)
                ):
                    last_exc = exc
                    continue
                raise RuntimeError(
                    f"Mistral API transcription failed (SDK): {exc}"
                ) from exc

        if last_exc is not None:
            raise RuntimeError(
                f"Mistral API transcription failed (SDK, retries exhausted): {last_exc}"
            ) from last_exc

        if hasattr(transcription, "model_dump"):
            return transcription.model_dump()
        if isinstance(transcription, dict):
            return transcription
        return {
            "text": getattr(transcription, "text", "") or "",
            "language": getattr(transcription, "language", None),
            "segments": getattr(transcription, "segments", []) or [],
        }

    # Fallback: direct HTTP call if SDK import is unavailable.
    data: list[tuple[str, str]] = [
        ("model", MISTRAL_MODEL_ID),
        ("temperature", "0"),
    ]
    if language != "auto":
        data.append(("language", language))
    for granularity in timestamp_granularities:
        data.append(("timestamp_granularities", granularity))
    if diarize:
        data.append(("diarize", "true"))
    for term in context_bias or []:
        data.append(("context_bias", term))

    _RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
    _RETRY_DELAYS = [4, 8, 16]

    headers = {"Authorization": f"Bearer {api_key}"}
    last_exc: Exception | None = None
    resp: httpx.Response | None = None

    for attempt in range(len(_RETRY_DELAYS) + 1):
        if attempt > 0:
            delay = _RETRY_DELAYS[attempt - 1]
            logger.warning(
                "Mistral API transcription attempt %d failed, retrying in %ds...",
                attempt,
                delay,
            )
            time.sleep(delay)
        try:
            with httpx.Client(timeout=600.0) as client:
                with open(wav_path, "rb") as f:
                    files: list[tuple[str, Any]] = [
                        *[(k, (None, v)) for (k, v) in data],
                        ("file", ("audio.wav", f, "audio/wav")),
                    ]
                    resp = client.post(
                        f"{base_url}/audio/transcriptions",
                        headers=headers,
                        files=files,
                    )
        except httpx.TimeoutException as exc:
            if attempt < len(_RETRY_DELAYS):
                last_exc = exc
                continue
            raise RuntimeError(
                f"Mistral API transcription failed (httpx, timeout): {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Mistral API transcription failed (httpx): {exc}"
            ) from exc

        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < len(_RETRY_DELAYS):
            last_exc = RuntimeError(f"HTTP {resp.status_code}")
            continue

        break

    if resp is None:
        raise RuntimeError(
            f"Mistral API transcription failed (httpx, retries exhausted): {last_exc}"
        ) from last_exc

    if resp.status_code != 200:
        detail = resp.text
        try:
            payload = resp.json()
            detail = payload.get("message") or payload.get("detail") or detail
        except Exception:
            pass
        raise RuntimeError(f"Mistral API transcription failed: {detail}")

    return resp.json()
