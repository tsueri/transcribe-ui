"""Transcription Provider public types and implementations."""

import asyncio
import importlib
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MISTRAL_API_BASE_URL = os.environ.get("MISTRAL_API_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_MODEL_ID = "voxtral-mini-2602"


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


MistralOperation = Callable[[str, str, list[str], bool, str | None], dict[str, Any]]


class MistralTranscriptionProvider(TranscriptionProvider):
    """Mistral API provider.

    ``operation`` performs one blocking Mistral transcription call and returns
    the raw payload. It defaults to the production SDK/direct-HTTP operation.
    """

    def __init__(
        self,
        operation: MistralOperation | None = None,
        *,
        api_key: str = "",
        base_url: str = MISTRAL_API_BASE_URL,
    ) -> None:
        if operation is None:
            def operation(
                wav_path: str,
                language: str,
                timestamp_granularities: list[str],
                diarize: bool,
                context_bias: str | None,
            ) -> dict[str, Any]:
                return _transcribe_mistral_wav_sync(
                    wav_path,
                    language,
                    timestamp_granularities,
                    diarize,
                    context_bias,
                    api_key,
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
                result.subtitle_segments = segment_result.subtitle_segments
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
            request.context_bias,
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
    context_bias: str | None,
    api_key: str,
    base_url: str,
) -> dict[str, Any]:
    if not api_key:
        raise RuntimeError("Mistral API key not configured.")

    sdk_client_cls: Any = None
    try:
        sdk_module = importlib.import_module("mistralai")
        sdk_client_cls = getattr(sdk_module, "Mistral", None)
    except Exception:
        sdk_client_cls = None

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
            kwargs["context_bias"] = context_bias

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
    if context_bias:
        data.append(("context_bias", context_bias))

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
