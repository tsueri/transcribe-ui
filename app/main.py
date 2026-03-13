import asyncio
import importlib
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://vllm:8000/v1")
MISTRAL_API_BASE_URL = os.environ.get("MISTRAL_API_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_API_KEY = (os.environ.get("MISTRAL_API_KEY") or "").strip()

LOCAL_MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
MISTRAL_MODEL_ID = "voxtral-mini-2602"
ALLOWED_LANGUAGES = {"auto", "en", "es", "fr", "de", "it", "pt", "nl", "hi"}
ALLOWED_PROVIDERS = {"local", "mistral"}
LOCAL_CHUNK_SECONDS = int(os.environ.get("LOCAL_CHUNK_SECONDS", str(8 * 60)))
LOCAL_CHUNK_OVERLAP_SECONDS = 5
LOCAL_TRANSCRIBE_TIMEOUT_SECONDS = float(os.environ.get("LOCAL_TRANSCRIBE_TIMEOUT_SECONDS", "600"))

MAX_QUEUED_JOBS = int(os.environ.get("MAX_QUEUED_JOBS", "10"))
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "3600"))

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
}

LOCAL_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
EXTERNAL_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
JOBS: dict[str, dict[str, Any]] = {}
LOCAL_WORKER_TASK: asyncio.Task | None = None
EXTERNAL_WORKER_TASK: asyncio.Task | None = None
JOB_SEQ = 0


def mistral_api_enabled() -> bool:
    return bool(MISTRAL_API_KEY)


def normalize_audio(input_path: str, output_path: str) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("ffmpeg stderr: %s", result.stderr)
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-500:]}")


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


def cleanup_file(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def parse_form_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def normalize_context_bias(raw: str | None) -> tuple[str, int]:
    if raw is None:
        raise ValueError("context_bias is required when context bias is enabled.")

    tokens = [part.strip() for part in raw.split(",")]
    normalized_tokens: list[str] = []
    for token in tokens:
        token = re.sub(r"\s+", "_", token)
        if not token:
            continue
        if not re.fullmatch(r"[\w-]+", token):
            raise ValueError("context_bias tokens may only contain letters (including accented), numbers, '_' or '-'.")
        normalized_tokens.append(token)

    if not normalized_tokens:
        raise ValueError("context_bias must contain at least one token.")
    if len(normalized_tokens) > 100:
        raise ValueError("context_bias supports at most 100 tokens.")

    return ",".join(normalized_tokens), len(normalized_tokens)


async def transcribe_local_wav(wav_path: str, language: str) -> dict[str, Any]:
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
    return {
        "text": (payload.get("text") or "").strip(),
        "language": payload.get("language") or language,
        "word_timestamps": [],
    }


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


async def transcribe_mistral_wav(
    wav_path: str,
    language: str,
    timestamp_granularities: list[str],
    want_subtitles: bool,
    diarize: bool,
    context_bias: str | None,
) -> dict[str, Any]:
    if not mistral_api_enabled():
        raise RuntimeError("Mistral API key not configured.")

    effective_granularities: list[str] = []
    if "word" in timestamp_granularities:
        effective_granularities = ["word"]
    elif "segment" in timestamp_granularities:
        effective_granularities = ["segment"]

    payload = await asyncio.get_running_loop().run_in_executor(
        None,
        _transcribe_mistral_wav_sync,
        wav_path,
        language,
        effective_granularities,
        diarize,
        context_bias,
    )
    text = (payload.get("text") or "").strip()
    has_word = "word" in effective_granularities
    has_segment = "segment" in effective_granularities
    words = _extract_word_timestamps(payload) if has_word else []
    subtitle_segments = _extract_subtitle_segments(payload) if has_segment else []
    if want_subtitles and not subtitle_segments and words:
        subtitle_segments = _subtitle_segments_from_words(words)
    return {
        "text": text,
        "language": payload.get("language") or language,
        "word_timestamps": words,
        "subtitle_segments": subtitle_segments,
    }


def _transcribe_mistral_wav_sync(
    wav_path: str,
    language: str,
    timestamp_granularities: list[str],
    diarize: bool,
    context_bias: str | None,
) -> dict[str, Any]:
    sdk_client_cls: Any = None
    try:
        sdk_module = importlib.import_module("mistralai")
        sdk_client_cls = getattr(sdk_module, "Mistral", None)
    except Exception:
        sdk_client_cls = None

    if sdk_client_cls is not None:
        client = sdk_client_cls(api_key=MISTRAL_API_KEY)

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
                logging.getLogger(__name__).warning(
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

    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}"}
    last_exc: Exception | None = None
    resp: httpx.Response | None = None

    for attempt in range(len(_RETRY_DELAYS) + 1):
        if attempt > 0:
            delay = _RETRY_DELAYS[attempt - 1]
            logging.getLogger(__name__).warning(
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
                        f"{MISTRAL_API_BASE_URL}/audio/transcriptions",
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


def queue_position(job_id: str) -> int | None:
    job = JOBS.get(job_id)
    if not job or job["status"] != "queued":
        return None
    provider = job.get("provider")
    pending = [
        jid
        for jid in JOBS
        if JOBS[jid]["status"] == "queued" and JOBS[jid].get("provider") == provider
    ]
    pending.sort(key=lambda jid: JOBS[jid]["created_seq"])
    for idx, jid in enumerate(pending, start=1):
        if jid == job_id:
            return idx
    return None


def serialize_job(job_id: str) -> dict[str, Any]:
    job = JOBS[job_id]
    effective_language = job.get("detected_language") or job["language"]
    return {
        "id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "filename": job["filename"],
        "provider": job["provider"],
        "queue_name": job["provider"],
        "language": effective_language,
        "result_text": job.get("result_text"),
        "error": job.get("error"),
        "queue_position": queue_position(job_id),
        "options": {
            "word_timestamps": bool(job.get("word_timestamps")),
            "diarize": bool(job.get("diarize")),
            "want_srt": bool(job.get("want_srt")),
            "want_vtt": bool(job.get("want_vtt")),
            "context_bias_enabled": bool(job.get("context_bias_enabled")),
            "context_bias": job.get("context_bias") or "",
            "context_bias_count": int(job.get("context_bias_count") or 0),
        },
        "request_timestamp_granularities": job.get("timestamp_granularities_effective") or [],
        "requested_timestamp_granularities": job.get("timestamp_granularities_requested") or [],
        "chunk_progress": {
            "total": int(job.get("chunks_total") or 0),
            "completed": int(job.get("chunks_completed") or 0),
            "current": int(job.get("current_chunk_index") or 0),
        },
        "word_timestamps": job.get("word_timestamps_data") or [],
        "subtitle_segments": job.get("subtitle_segments") or [],
        "can_export_srt": bool(job.get("want_srt")) and bool(job.get("subtitle_segments")),
        "can_export_vtt": bool(job.get("want_vtt")) and bool(job.get("subtitle_segments")),
    }


async def process_job(job_id: str) -> None:
    job = JOBS[job_id]
    in_path = job["input_path"]
    language = job["language"]

    out_fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)

    try:
        job["status"] = "processing"
        job["progress"] = 20
        job["message"] = "Normalizing audio"
        await asyncio.get_running_loop().run_in_executor(None, normalize_audio, in_path, wav_path)

        job["progress"] = 65
        if job["provider"] == "mistral":
            job["message"] = "Transcribing with Mistral API"
            effective: list[str] = job.get("timestamp_granularities_effective") or []
            want_subtitles = bool(job.get("want_srt") or job.get("want_vtt"))
            result = await transcribe_mistral_wav(
                wav_path,
                language,
                effective,
                want_subtitles,
                bool(job.get("diarize")),
                job.get("context_bias"),
            )

            # If subtitles were requested but word-only granularity produced no
            # usable cues, perform a secondary segment-timestamp request for cues.
            if want_subtitles and not result.get("subtitle_segments") and "segment" not in effective:
                try:
                    segment_result = await transcribe_mistral_wav(
                        wav_path,
                        language,
                        ["segment"],
                        True,
                        bool(job.get("diarize")),
                        job.get("context_bias"),
                    )
                    result["subtitle_segments"] = segment_result.get("subtitle_segments") or []
                except Exception as fallback_exc:
                    logger.warning("Segment timestamp fallback failed: %s", fallback_exc)
        else:
            duration = wav_duration_seconds(wav_path)
            chunk_ranges = build_chunk_ranges(
                duration,
                LOCAL_CHUNK_SECONDS,
                LOCAL_CHUNK_OVERLAP_SECONDS,
            )
            total_chunks = len(chunk_ranges)
            job["chunks_total"] = total_chunks
            job["chunks_completed"] = 0
            job["current_chunk_index"] = 0

            chunk_texts: list[str] = []
            detected_language: str | None = None
            for idx, (start_s, end_s) in enumerate(chunk_ranges, start=1):
                job["current_chunk_index"] = idx
                job["message"] = f"Transcribing chunk {idx}/{total_chunks}"
                job["progress"] = 65 + int(30 * (idx - 1) / max(total_chunks, 1))

                if total_chunks == 1:
                    chunk_result = await transcribe_local_wav(wav_path, language)
                else:
                    chunk_fd, chunk_path = tempfile.mkstemp(suffix=".wav")
                    os.close(chunk_fd)
                    try:
                        await asyncio.get_running_loop().run_in_executor(
                            None,
                            extract_wav_chunk,
                            wav_path,
                            chunk_path,
                            start_s,
                            end_s,
                        )
                        chunk_result = await transcribe_local_wav(chunk_path, language)
                    finally:
                        cleanup_file(chunk_path)

                text = (chunk_result.get("text") or "").strip()
                if text:
                    chunk_texts.append(text)
                if not detected_language and chunk_result.get("language"):
                    detected_language = chunk_result.get("language")

                job["chunks_completed"] = idx
                job["progress"] = 65 + int(30 * idx / max(total_chunks, 1))

            result = {
                "text": merge_chunk_texts(chunk_texts),
                "language": detected_language or language,
                "word_timestamps": [],
                "subtitle_segments": [],
            }

        job["status"] = "completed"
        job["progress"] = 100
        job["message"] = "Completed"
        job["result_text"] = result["text"]
        job["detected_language"] = result["language"]
        job["word_timestamps_data"] = result.get("word_timestamps") or []
        job["subtitle_segments"] = result.get("subtitle_segments") or []
    except Exception as exc:
        job["status"] = "failed"
        job["progress"] = 100
        job["message"] = "Failed"
        job["error"] = str(exc).strip() or repr(exc)
        logger.exception("Job %s failed during processing", job_id)
    finally:
        cleanup_file(in_path)
        cleanup_file(wav_path)
        job["input_path"] = None


def queue_for_provider(provider: str) -> asyncio.Queue[str]:
    if provider == "mistral":
        return EXTERNAL_JOB_QUEUE
    return LOCAL_JOB_QUEUE


async def queue_worker(queue: asyncio.Queue[str]) -> None:
    while True:
        job_id = await queue.get()
        try:
            if job_id in JOBS:
                await process_job(job_id)
        finally:
            queue.task_done()


async def job_ttl_cleanup() -> None:
    """Periodically remove completed/failed jobs older than JOB_TTL_SECONDS."""
    while True:
        await asyncio.sleep(60)
        now = time.time()
        expired = [
            jid
            for jid, job in JOBS.items()
            if job["status"] in ("completed", "failed")
            and now - job.get("created_at", now) > JOB_TTL_SECONDS
        ]
        for jid in expired:
            job = JOBS.pop(jid, None)
            if job:
                cleanup_file(job.get("input_path"))
                logger.info("Evicted expired job %s", jid)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global LOCAL_WORKER_TASK, EXTERNAL_WORKER_TASK
    LOCAL_WORKER_TASK = asyncio.create_task(queue_worker(LOCAL_JOB_QUEUE))
    EXTERNAL_WORKER_TASK = asyncio.create_task(queue_worker(EXTERNAL_JOB_QUEUE))
    cleanup_task = asyncio.create_task(job_ttl_cleanup())
    try:
        yield
    finally:
        cleanup_task.cancel()
        for task in (LOCAL_WORKER_TASK, EXTERNAL_WORKER_TASK):
            if task:
                task.cancel()
        for task in (cleanup_task, LOCAL_WORKER_TASK, EXTERNAL_WORKER_TASK):
            if task:
                try:
                    await task
                except asyncio.CancelledError:
                    pass


app = FastAPI(title="Voxtral Transcription UI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/jobs/{job_id}")
async def job_page(job_id: str) -> FileResponse:
    return FileResponse("static/jobs.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    vllm_ok = False
    vllm_error = None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{VLLM_BASE_URL}/models")
            vllm_ok = resp.status_code == 200
    except Exception as e:
        vllm_error = str(e)
    return {
        "status": "ok",
        "vllm_reachable": vllm_ok,
        "vllm_url": VLLM_BASE_URL,
        "mistral_api_enabled": mistral_api_enabled(),
        **({"vllm_error": vllm_error} if vllm_error else {}),
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    provider: str = Form("local"),
    word_timestamps: str | None = Form(None),
    diarize: str | None = Form(None),
    context_bias_enabled: str | None = Form(None),
    context_bias: str | None = Form(None),
    want_srt: str | None = Form(None),
    want_vtt: str | None = Form(None),
) -> JSONResponse:
    language = (language or "auto").strip().lower()
    provider = (provider or "local").strip().lower()
    if language not in ALLOWED_LANGUAGES:
        raise HTTPException(status_code=400, detail="Invalid language.")
    if provider not in ALLOWED_PROVIDERS:
        raise HTTPException(status_code=400, detail="Invalid provider.")
    if provider == "mistral" and not mistral_api_enabled():
        raise HTTPException(status_code=400, detail="Mistral API is not configured.")

    # Validate file extension against allowlist.
    file_ext = Path(file.filename or "").suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ext.lstrip(".").upper() for ext in ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext or '(none)'}'. Accepted formats: {allowed}.",
        )

    # Enforce maximum number of queued jobs.
    queued_count = sum(1 for j in JOBS.values() if j["status"] == "queued")
    if queued_count >= MAX_QUEUED_JOBS:
        raise HTTPException(
            status_code=429,
            detail="Too many queued jobs. Please try again later.",
        )

    word_timestamps_enabled = provider == "mistral" and parse_form_bool(word_timestamps, default=False)
    diarize_enabled = provider == "mistral" and parse_form_bool(diarize, default=False)
    if word_timestamps_enabled and diarize_enabled:
        raise HTTPException(status_code=400, detail="word_timestamps and diarize cannot both be enabled.")
    context_bias_is_enabled = provider == "mistral" and parse_form_bool(context_bias_enabled, default=False)
    normalized_context_bias: str | None = None
    context_bias_count = 0
    if context_bias_is_enabled:
        try:
            normalized_context_bias, context_bias_count = normalize_context_bias(context_bias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    want_srt_enabled = provider == "mistral" and parse_form_bool(want_srt, default=False)
    want_vtt_enabled = provider == "mistral" and parse_form_bool(want_vtt, default=False)

    timestamp_granularities_requested: list[str] = []
    if provider == "mistral":
        if want_srt_enabled or want_vtt_enabled:
            timestamp_granularities_requested.append("segment")
        if word_timestamps_enabled:
            timestamp_granularities_requested.append("word")

    timestamp_granularities_effective: list[str] = []
    if "word" in timestamp_granularities_requested:
        timestamp_granularities_effective = ["word"]
    elif "segment" in timestamp_granularities_requested:
        timestamp_granularities_effective = ["segment"]
    elif diarize_enabled:
        timestamp_granularities_effective = ["segment"]

    suffix = Path(file.filename or "upload").suffix or ".bin"
    in_fd, in_path = tempfile.mkstemp(suffix=suffix)
    os.close(in_fd)

    try:
        with open(in_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception:
        cleanup_file(in_path)
        raise

    global JOB_SEQ
    JOB_SEQ += 1
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "status": "queued",
        "progress": 5,
        "message": "Queued",
        "created_at": time.time(),
        "filename": file.filename or "transcription",
        "provider": provider,
        "language": language,
        "detected_language": None,
        "word_timestamps": word_timestamps_enabled,
        "diarize": diarize_enabled,
        "context_bias_enabled": context_bias_is_enabled,
        "context_bias": normalized_context_bias,
        "context_bias_count": context_bias_count,
        "word_timestamps_data": [],
        "want_srt": want_srt_enabled,
        "want_vtt": want_vtt_enabled,
        "timestamp_granularities_requested": timestamp_granularities_requested,
        "timestamp_granularities_effective": timestamp_granularities_effective,
        "chunks_total": 0,
        "chunks_completed": 0,
        "current_chunk_index": 0,
        "subtitle_segments": [],
        "result_text": None,
        "error": None,
        "input_path": in_path,
        "created_seq": JOB_SEQ,
    }
    await queue_for_provider(provider).put(job_id)

    return JSONResponse(
        {
            "job_id": job_id,
            "job_url": f"/jobs/{job_id}",
            "status_url": f"/api/jobs/{job_id}",
        },
        status_code=202,
    )


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(serialize_job(job_id))
