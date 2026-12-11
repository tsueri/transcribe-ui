import asyncio
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from synthesis import (
    NEMOTRON_TTS_TIMEOUT_SECONDS,
    SYNTHESIS_MAX_CHARS,
    NemotronSynthesisProvider,
    SynthesisCapabilities,
    SynthesisProvider,
    SynthesisRequest,
    capabilities_from_model_inventory,
    fallback_synthesis_capabilities,
)
from transcription import (
    MISTRAL_API_BASE_URL,
    MISTRAL_MODEL_ID,
    NEMOTRON_API_KEY,
    NEMOTRON_BASE_URL,
    ChunkCompleted,
    ChunkingStarted,
    ChunkProgressEvent,
    ChunkStarted,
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
ALLOWED_PROVIDERS = {"nemotron", "mistral"}

MAX_QUEUED_JOBS = int(os.environ.get("MAX_QUEUED_JOBS", "10"))
MAX_QUEUED_SYNTHESIS_JOBS = int(os.environ.get("MAX_QUEUED_SYNTHESIS_JOBS", "10"))
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "3600"))
SYNTHESIS_PROVIDERS = {"nemotron"}

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
}

NEMOTRON_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
EXTERNAL_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
SYNTHESIS_JOB_QUEUE: asyncio.Queue[str] = asyncio.Queue()
JOBS: dict[str, dict[str, Any]] = {}
NEMOTRON_WORKER_TASK: asyncio.Task | None = None
EXTERNAL_WORKER_TASK: asyncio.Task | None = None
SYNTHESIS_WORKER_TASK: asyncio.Task | None = None
JOB_SEQ = 0
SYNTHESIS_CAPABILITIES_CACHE_SECONDS = 60.0
SYNTHESIS_CAPABILITIES_CACHE: SynthesisCapabilities | None = None
SYNTHESIS_CAPABILITIES_CACHE_TIME = 0.0
SYNTHESIS_CAPABILITIES_LOCK = asyncio.Lock()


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
    kind = job.get("kind", "transcribe")
    pending = [
        jid
        for jid in JOBS
        if JOBS[jid]["status"] == "queued"
        and JOBS[jid].get("kind", "transcribe") == kind
        and JOBS[jid].get("provider") == provider
    ]
    pending.sort(key=lambda jid: JOBS[jid]["created_seq"])
    for idx, jid in enumerate(pending, start=1):
        if jid == job_id:
            return idx
    return None


def serialize_job(job_id: str) -> dict[str, Any]:
    job = JOBS[job_id]
    kind = job.get("kind", "transcribe")
    payload = {
        "id": job_id,
        "kind": kind,
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "filename": job["filename"],
        "provider": job["provider"],
        "queue_name": "nemotron-tts" if kind == "synthesize" else job["provider"],
        "language": job.get("detected_language") or job["language"],
        "error": job.get("error"),
        "queue_position": queue_position(job_id),
        "created_at": job.get("created_at"),
    }
    if kind == "synthesize":
        payload.update({
            "text_preview": job.get("text_preview") or "",
            "text_chars": int(job.get("text_chars") or 0),
            "synthesis": {
                "voice": job.get("voice") or "",
                "audio_url": f"/api/jobs/{job_id}/audio",
                "duration_seconds": job.get("audio_duration_seconds"),
                "sample_rate": job.get("audio_sample_rate"),
                "byte_size": job.get("audio_byte_size"),
                "content_type": job.get("audio_content_type") or "audio/wav",
            },
        })
        return payload
    payload.update({
        "result_text": job.get("result_text"),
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
    })
    return payload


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
        "mistral": MistralTranscriptionProvider(
            api_key=lambda: MISTRAL_API_KEY,
            base_url=MISTRAL_API_BASE_URL,
        ),
        "nemotron": NemotronTranscriptionProvider(),
    }


def build_synthesis_providers() -> dict[str, SynthesisProvider]:
    """Construct the production synthesis provider mapping."""
    return {
        "nemotron": NemotronSynthesisProvider(
            base_url=lambda: NEMOTRON_BASE_URL,
            api_key=lambda: NEMOTRON_API_KEY,
            timeout=NEMOTRON_TTS_TIMEOUT_SECONDS,
            max_chars=SYNTHESIS_MAX_CHARS,
        ),
    }


async def discover_synthesis_capabilities() -> SynthesisCapabilities:
    if not nemotron_enabled():
        return fallback_synthesis_capabilities(SYNTHESIS_MAX_CHARS)
    return await build_synthesis_providers()["nemotron"].capabilities()


async def get_synthesis_capabilities() -> SynthesisCapabilities:
    """Return briefly cached model capabilities, including discovery failures."""
    global SYNTHESIS_CAPABILITIES_CACHE, SYNTHESIS_CAPABILITIES_CACHE_TIME
    now = time.monotonic()
    if (
        SYNTHESIS_CAPABILITIES_CACHE is not None
        and now - SYNTHESIS_CAPABILITIES_CACHE_TIME < SYNTHESIS_CAPABILITIES_CACHE_SECONDS
    ):
        return SYNTHESIS_CAPABILITIES_CACHE
    async with SYNTHESIS_CAPABILITIES_LOCK:
        now = time.monotonic()
        if (
            SYNTHESIS_CAPABILITIES_CACHE is not None
            and now - SYNTHESIS_CAPABILITIES_CACHE_TIME < SYNTHESIS_CAPABILITIES_CACHE_SECONDS
        ):
            return SYNTHESIS_CAPABILITIES_CACHE
        try:
            capabilities = await discover_synthesis_capabilities()
        except Exception:
            capabilities = fallback_synthesis_capabilities(SYNTHESIS_MAX_CHARS)
        SYNTHESIS_CAPABILITIES_CACHE = capabilities
        SYNTHESIS_CAPABILITIES_CACHE_TIME = now
        return capabilities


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


async def process_synthesis_job(
    job_id: str,
    providers: dict[str, SynthesisProvider],
) -> None:
    job = JOBS[job_id]
    output_fd, output_path = tempfile.mkstemp(suffix=".wav")
    os.close(output_fd)
    job["audio_path"] = output_path
    try:
        job["status"] = "processing"
        job["progress"] = 30
        job["message"] = "Synthesizing with Nemotron"
        result = await providers[job["provider"]].synthesize(SynthesisRequest(
            text=job["text"],
            language=job["language"],
            voice=job["voice"],
            output_wav_path=output_path,
        ))
        job["audio_duration_seconds"] = result.duration_seconds
        job["audio_sample_rate"] = result.sample_rate
        job["audio_byte_size"] = result.byte_size
        job["status"] = "completed"
        job["progress"] = 100
        job["message"] = "Completed"
    except Exception as exc:
        job["status"] = "failed"
        job["progress"] = 100
        job["message"] = "Failed"
        job["error"] = str(exc).strip() or repr(exc)
        logger.exception("Job %s failed during synthesis", job_id)
    finally:
        if job["status"] != "completed":
            cleanup_file(output_path)


def queue_for_provider(provider: str) -> asyncio.Queue[str]:
    if provider == "mistral":
        return EXTERNAL_JOB_QUEUE
    return NEMOTRON_JOB_QUEUE


async def queue_worker(
    queue: asyncio.Queue[str],
    handler: Callable[[str], Awaitable[None]],
) -> None:
    while True:
        job_id = await queue.get()
        try:
            if job_id in JOBS:
                await handler(job_id)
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
                cleanup_file(job.get("audio_path"))
                logger.info("Evicted expired job %s", jid)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global NEMOTRON_WORKER_TASK, EXTERNAL_WORKER_TASK, SYNTHESIS_WORKER_TASK
    providers = build_providers()
    synthesis_providers = build_synthesis_providers()
    transcription_handler = partial(process_job, providers=providers)
    synthesis_handler = partial(process_synthesis_job, providers=synthesis_providers)
    NEMOTRON_WORKER_TASK = asyncio.create_task(queue_worker(NEMOTRON_JOB_QUEUE, transcription_handler))
    EXTERNAL_WORKER_TASK = asyncio.create_task(queue_worker(EXTERNAL_JOB_QUEUE, transcription_handler))
    SYNTHESIS_WORKER_TASK = asyncio.create_task(queue_worker(SYNTHESIS_JOB_QUEUE, synthesis_handler))
    cleanup_task = asyncio.create_task(job_ttl_cleanup())
    worker_tasks = (NEMOTRON_WORKER_TASK, EXTERNAL_WORKER_TASK, SYNTHESIS_WORKER_TASK)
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


app = FastAPI(title="Transcribe UI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/synthesize")
async def synthesize_page() -> FileResponse:
    return FileResponse("static/synthesize.html")


@app.get("/jobs/{job_id}")
async def job_page(job_id: str) -> FileResponse:
    return FileResponse("static/jobs.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    nemotron_ok = False
    nemotron_error = None
    tts_capabilities = fallback_synthesis_capabilities(SYNTHESIS_MAX_CHARS)
    if nemotron_enabled():
        try:
            headers = {"Authorization": f"Bearer {NEMOTRON_API_KEY}"} if NEMOTRON_API_KEY else {}
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{NEMOTRON_BASE_URL}/models", headers=headers)
                nemotron_ok = resp.status_code == 200
                if resp.status_code == 200:
                    try:
                        tts_capabilities = capabilities_from_model_inventory(
                            resp.json(), SYNTHESIS_MAX_CHARS,
                        )
                    except (TypeError, ValueError):
                        pass
                if resp.status_code == 401:
                    nemotron_error = "API key rejected"
        except Exception as e:
            nemotron_error = str(e)
    return {
        "status": "ok",
        "providers_configured": sorted(ALLOWED_PROVIDERS & {p for p, ok in {
            "nemotron": nemotron_enabled(), "mistral": mistral_api_enabled()}.items() if ok}),
        "mistral_api_enabled": mistral_api_enabled(),
        "mistral_model": MISTRAL_MODEL_ID,
        "mistral_word_timestamps": mistral_model_supports_word_timestamps(MISTRAL_MODEL_ID),
        "nemotron_enabled": nemotron_enabled(),
        "nemotron_reachable": nemotron_ok,
        "nemotron_tts_available": tts_capabilities.available,
        "nemotron_tts_model": tts_capabilities.model_id,
        **({"nemotron_error": nemotron_error} if nemotron_error else {}),
    }


@app.get("/api/synthesis/capabilities")
async def synthesis_capabilities() -> JSONResponse:
    capabilities = await get_synthesis_capabilities()
    return JSONResponse({
        "available": capabilities.available,
        "discovered": capabilities.discovered,
        "provider": capabilities.provider,
        "model_id": capabilities.model_id,
        "voices": list(capabilities.voices),
        "languages": list(capabilities.languages),
        "default_language": capabilities.default_language,
        "max_chars": capabilities.max_chars,
    })


@app.post("/api/synthesis/jobs")
async def create_synthesis_job(
    text: str = Form(...),
    language: str = Form("en-US"),
    voice: str = Form(""),
    provider: str = Form(""),
) -> JSONResponse:
    if not nemotron_enabled():
        raise HTTPException(
            status_code=503,
            detail="Speech synthesis is not configured. Set NEMOTRON_BASE_URL.",
        )
    provider = (provider or "nemotron").strip().lower()
    if provider not in SYNTHESIS_PROVIDERS:
        raise HTTPException(status_code=400, detail="Invalid synthesis provider.")
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Synthesis text must not be empty.")
    if len(text) > SYNTHESIS_MAX_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Synthesis text must be at most {SYNTHESIS_MAX_CHARS} characters.",
        )
    language = language.strip()
    voice = voice.strip()
    if voice and re.fullmatch(r"[+-]?\d+", voice):
        raise HTTPException(
            status_code=400,
            detail="Synthesis voice must be a name, not a numeric index.",
        )
    capabilities = await get_synthesis_capabilities()
    if capabilities.discovered:
        if language not in capabilities.languages:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid synthesis language for model '{capabilities.model_id}'.",
            )
        if voice and voice not in capabilities.voices:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid synthesis voice for model '{capabilities.model_id}'.",
            )
    queued_count = sum(
        1 for job in JOBS.values()
        if job["status"] == "queued" and job.get("kind", "transcribe") == "synthesize"
    )
    if queued_count >= MAX_QUEUED_SYNTHESIS_JOBS:
        raise HTTPException(
            status_code=429,
            detail="Too many queued synthesis jobs. Please try again later.",
        )

    global JOB_SEQ
    JOB_SEQ += 1
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "kind": "synthesize",
        "status": "queued",
        "progress": 5,
        "message": "Queued",
        "created_at": time.time(),
        "created_seq": JOB_SEQ,
        "filename": f"speech-{job_id[:8]}.wav",
        "provider": provider,
        "language": language,
        "voice": voice,
        "text": text,
        "text_chars": len(text),
        "text_preview": text[:160] + ("…" if len(text) > 160 else ""),
        "audio_path": None,
        "audio_duration_seconds": None,
        "audio_sample_rate": None,
        "audio_byte_size": None,
        "audio_content_type": "audio/wav",
        "error": None,
    }
    await SYNTHESIS_JOB_QUEUE.put(job_id)
    return JSONResponse(
        {
            "job_id": job_id,
            "job_url": f"/jobs/{job_id}",
            "status_url": f"/api/jobs/{job_id}",
        },
        status_code=202,
    )


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    provider: str = Form(""),
    word_timestamps: str | None = Form(None),
    diarize: str | None = Form(None),
    context_bias_enabled: str | None = Form(None),
    context_bias: str | None = Form(None),
    want_srt: str | None = Form(None),
    want_vtt: str | None = Form(None),
) -> JSONResponse:
    language = (language or "auto").strip().lower()
    # No provider in the form: prefer the self-hosted server, then Mistral.
    provider = (provider or "").strip().lower()
    if not provider:
        if nemotron_enabled():
            provider = "nemotron"
        elif mistral_api_enabled():
            provider = "mistral"
        else:
            raise HTTPException(
                status_code=503,
                detail="No transcription provider is configured. Set NEMOTRON_BASE_URL or MISTRAL_API_KEY.",
            )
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
    queued_count = sum(
        1 for job in JOBS.values()
        if job["status"] == "queued" and job.get("kind", "transcribe") == "transcribe"
    )
    if queued_count >= MAX_QUEUED_JOBS:
        raise HTTPException(
            status_code=429,
            detail="Too many queued jobs. Please try again later.",
        )

    word_timestamps_enabled = parse_form_bool(word_timestamps, default=False)
    diarize_enabled = parse_form_bool(diarize, default=False)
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
    context_bias_is_enabled = parse_form_bool(context_bias_enabled, default=False)
    normalized_context_bias: str | None = None
    context_bias_count = 0
    if context_bias_is_enabled:
        try:
            normalized_context_bias, context_bias_count = normalize_context_bias(context_bias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    want_srt_enabled = parse_form_bool(want_srt, default=False)
    want_vtt_enabled = parse_form_bool(want_vtt, default=False)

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
        "kind": "transcribe",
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


@app.get("/api/jobs/{job_id}/audio")
async def get_job_audio(job_id: str, download: str = "") -> FileResponse:
    job = JOBS.get(job_id)
    audio_path = job.get("audio_path") if job else None
    if (
        not job
        or job.get("kind", "transcribe") != "synthesize"
        or job.get("status") != "completed"
        or not audio_path
        or not Path(audio_path).is_file()
    ):
        raise HTTPException(status_code=404, detail="Audio not found.")
    return FileResponse(
        audio_path,
        media_type="audio/wav",
        filename=job["filename"],
        content_disposition_type="attachment" if parse_form_bool(download) else "inline",
    )


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(serialize_job(job_id))
