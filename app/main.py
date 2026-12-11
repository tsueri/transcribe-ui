import asyncio
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from transcription import (
    MISTRAL_API_BASE_URL,
    MISTRAL_MODEL_ID,
    NEMOTRON_API_KEY,
    NEMOTRON_BASE_URL,
    VLLM_BASE_URL,
    ChunkCompleted,
    ChunkingStarted,
    ChunkProgressEvent,
    ChunkStarted,
    LocalTranscriptionProvider,
    MistralTranscriptionProvider,
    NemotronTranscriptionProvider,
    mistral_model_supports_word_timestamps,
    TranscriptionProvider,
    TranscriptionRequest,
    cleanup_file,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MISTRAL_API_KEY = (os.environ.get("MISTRAL_API_KEY") or "").strip()

ALLOWED_LANGUAGES = {"auto", "en", "es", "fr", "de", "it", "pt", "nl", "hi"}
ALLOWED_PROVIDERS = {"local", "nemotron", "mistral"}

MAX_QUEUED_JOBS = int(os.environ.get("MAX_QUEUED_JOBS", "10"))
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "3600"))

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
}

LOCAL_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
NEMOTRON_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
EXTERNAL_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
JOBS: dict[str, dict[str, Any]] = {}
LOCAL_WORKER_TASK: asyncio.Task | None = None
NEMOTRON_WORKER_TASK: asyncio.Task | None = None
EXTERNAL_WORKER_TASK: asyncio.Task | None = None
JOB_SEQ = 0


def mistral_api_enabled() -> bool:
    return bool(MISTRAL_API_KEY)


def nemotron_enabled() -> bool:
    return bool(NEMOTRON_BASE_URL)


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


def parse_form_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def normalize_context_bias(raw: str | None) -> tuple[str, int]:
    """Validate comma-separated context terms; returns (comma-joined terms, count).

    Terms may contain spaces (they are free-form phrases for both providers).
    """
    if raw is None:
        raise ValueError("context_bias is required when context bias is enabled.")

    terms: list[str] = []
    for part in raw.split(","):
        term = re.sub(r"\s+", " ", part).strip()
        if not term:
            continue
        if len(term) > 100:
            raise ValueError("context_bias terms may be at most 100 characters long.")
        if not re.fullmatch(r"[\w '’.&+/-]+", term):
            raise ValueError(
                "context_bias terms may only contain letters (including accented), numbers, "
                "spaces and the characters ' . & + / -"
            )
        terms.append(term)

    if not terms:
        raise ValueError("context_bias must contain at least one term.")
    if len(terms) > 100:
        raise ValueError("context_bias supports at most 100 terms.")

    return ",".join(terms), len(terms)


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


TRANSCRIPTION_PROGRESS_BASE = 65
TRANSCRIPTION_PROGRESS_SPAN = 30


def apply_chunk_event(job: dict[str, Any], event: ChunkProgressEvent) -> None:
    """Translate a provider chunk progress event into job fields."""
    if isinstance(event, ChunkingStarted):
        job["chunks_total"] = event.total_chunks
        job["chunks_completed"] = 0
        job["current_chunk_index"] = 0
    elif isinstance(event, ChunkStarted):
        job["current_chunk_index"] = event.index
        job["message"] = f"Transcribing chunk {event.index}/{event.total_chunks}"
        job["progress"] = TRANSCRIPTION_PROGRESS_BASE + int(
            TRANSCRIPTION_PROGRESS_SPAN * (event.index - 1) / max(event.total_chunks, 1)
        )
    elif isinstance(event, ChunkCompleted):
        job["chunks_completed"] = event.index
        job["progress"] = TRANSCRIPTION_PROGRESS_BASE + int(
            TRANSCRIPTION_PROGRESS_SPAN * event.index / max(event.total_chunks, 1)
        )


def build_providers() -> dict[str, TranscriptionProvider]:
    """Construct the production provider-to-adapter mapping."""
    return {
        "local": LocalTranscriptionProvider(),
        "mistral": MistralTranscriptionProvider(
            api_key=lambda: MISTRAL_API_KEY,
            base_url=MISTRAL_API_BASE_URL,
        ),
        "nemotron": NemotronTranscriptionProvider(),
    }


async def process_job(job_id: str, providers: dict[str, TranscriptionProvider]) -> None:
    job = JOBS[job_id]
    in_path = job["input_path"]

    out_fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)

    try:
        job["status"] = "processing"
        job["progress"] = 20
        job["message"] = "Normalizing audio"
        await asyncio.get_running_loop().run_in_executor(None, normalize_audio, in_path, wav_path)

        job["progress"] = TRANSCRIPTION_PROGRESS_BASE
        if job["provider"] == "mistral":
            job["message"] = "Transcribing with Mistral API"
        elif job["provider"] == "nemotron":
            job["message"] = "Transcribing with Nemotron"
        result = await providers[job["provider"]].transcribe(
            TranscriptionRequest(
                normalized_wav_path=wav_path,
                language=job["language"],
                timestamp_granularities=tuple(job.get("timestamp_granularities_effective") or ()),
                want_subtitles=bool(job.get("want_srt") or job.get("want_vtt")),
                diarize=bool(job.get("diarize")),
                context_bias=tuple(job.get("context_terms") or ()),
            ),
            lambda event: apply_chunk_event(job, event),
        )

        job["status"] = "completed"
        job["progress"] = 100
        job["message"] = "Completed"
        job["result_text"] = result.text
        job["detected_language"] = result.language
        job["word_timestamps_data"] = result.word_timestamps or []
        job["subtitle_segments"] = result.subtitle_segments or []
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
    if provider == "nemotron":
        return NEMOTRON_JOB_QUEUE
    return LOCAL_JOB_QUEUE


async def queue_worker(
    queue: asyncio.Queue[str],
    providers: dict[str, TranscriptionProvider],
) -> None:
    while True:
        job_id = await queue.get()
        try:
            if job_id in JOBS:
                await process_job(job_id, providers)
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
    global LOCAL_WORKER_TASK, NEMOTRON_WORKER_TASK, EXTERNAL_WORKER_TASK
    providers = build_providers()
    LOCAL_WORKER_TASK = asyncio.create_task(queue_worker(LOCAL_JOB_QUEUE, providers))
    NEMOTRON_WORKER_TASK = asyncio.create_task(queue_worker(NEMOTRON_JOB_QUEUE, providers))
    EXTERNAL_WORKER_TASK = asyncio.create_task(queue_worker(EXTERNAL_JOB_QUEUE, providers))
    cleanup_task = asyncio.create_task(job_ttl_cleanup())
    worker_tasks = (LOCAL_WORKER_TASK, NEMOTRON_WORKER_TASK, EXTERNAL_WORKER_TASK)
    try:
        yield
    finally:
        cleanup_task.cancel()
        for task in worker_tasks:
            task.cancel()
        for task in (cleanup_task, *worker_tasks):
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
    nemotron_ok = False
    nemotron_error = None
    if nemotron_enabled():
        try:
            headers = {"Authorization": f"Bearer {NEMOTRON_API_KEY}"} if NEMOTRON_API_KEY else {}
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{NEMOTRON_BASE_URL}/models", headers=headers)
                nemotron_ok = resp.status_code == 200
                if resp.status_code == 401:
                    nemotron_error = "API key rejected"
        except Exception as e:
            nemotron_error = str(e)
    return {
        "status": "ok",
        "vllm_reachable": vllm_ok,
        "vllm_url": VLLM_BASE_URL,
        "mistral_api_enabled": mistral_api_enabled(),
        "mistral_model": MISTRAL_MODEL_ID,
        "mistral_word_timestamps": mistral_model_supports_word_timestamps(MISTRAL_MODEL_ID),
        "nemotron_enabled": nemotron_enabled(),
        "nemotron_reachable": nemotron_ok,
        **({"nemotron_error": nemotron_error} if nemotron_error else {}),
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
    if provider == "nemotron" and not nemotron_enabled():
        raise HTTPException(status_code=400, detail="Nemotron server is not configured.")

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

    # The local vLLM provider takes no options; the other providers share them.
    configurable = provider in {"mistral", "nemotron"}
    word_timestamps_enabled = configurable and parse_form_bool(word_timestamps, default=False)
    diarize_enabled = configurable and parse_form_bool(diarize, default=False)
    if (
        provider == "mistral"
        and word_timestamps_enabled
        and not mistral_model_supports_word_timestamps(MISTRAL_MODEL_ID)
    ):
        raise HTTPException(
            status_code=400,
            detail=f"The Mistral model '{MISTRAL_MODEL_ID}' does not support word-level "
            "timestamps. Use the Nemotron provider, or set MISTRAL_MODEL_ID to "
            "voxtral-mini-2602 (deprecated) for word timestamps from Mistral.",
        )
    if provider == "mistral" and word_timestamps_enabled and diarize_enabled:
        # Mistral diarization needs segment timestamps; Nemotron supports both together.
        raise HTTPException(status_code=400, detail="word_timestamps and diarize cannot both be enabled.")
    context_bias_is_enabled = configurable and parse_form_bool(context_bias_enabled, default=False)
    normalized_context_bias: str | None = None
    context_bias_count = 0
    if context_bias_is_enabled:
        try:
            normalized_context_bias, context_bias_count = normalize_context_bias(context_bias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    want_srt_enabled = configurable and parse_form_bool(want_srt, default=False)
    want_vtt_enabled = configurable and parse_form_bool(want_vtt, default=False)

    timestamp_granularities_requested: list[str] = []
    if want_srt_enabled or want_vtt_enabled:
        timestamp_granularities_requested.append("segment")
    if word_timestamps_enabled:
        timestamp_granularities_requested.append("word")

    timestamp_granularities_effective: list[str] = []
    if "word" in timestamp_granularities_requested:
        timestamp_granularities_effective = ["word"]
    elif "segment" in timestamp_granularities_requested or diarize_enabled:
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
        "context_terms": tuple(normalized_context_bias.split(",")) if normalized_context_bias else (),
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
