# Speech Synthesis — Implementation Plan

Status: design approved (Q1–Q16), not implemented.
Scope: text → WAV through the existing self-hosted NeMo-Speech.cpp server.
Out of scope: voice cloning, emotion/style, SSML, streaming playback, MP3, the TTS NIM.

## 1. What "all capabilities" means on this stack

The live box (`ai01.sp.internal:8080`, v0.3.1) exposes one speech model, `magpietts` (MagpieTTS Multilingual 357M). Its HTTP capabilities map to the UI as follows:

| Capability | Server | UI |
|---|---|---|
| Voice | 5 names + server default | Select: Default, John, Sofia, Aria, Jason, Leo (discovered) |
| Language | advertised list | Select, default `en-US`, no auto-detect |
| Long text | internal sentence limit + long-form sliding window | Whole text in one request, 10,000-char ceiling |
| Sample rate | 8,000–22,050 Hz | Fixed 22,050 Hz |
| `speed` | rejects anything but `1.0` | Not shown |
| `response_format` | `wav` or raw `pcm` | WAV only |
| Text normalization | optional server-side TN build | Hint only ("write with punctuation") |
| Cloning / emotion / SSML / watermark | NIM only | Absent (see ADR 0001) |

Measured on the live box (2026-12-11): mono PCM16, 22,050 Hz, 44.1 KB/s (2.65 MB/min), ~12 characters per second of audio, ~3.5× realtime.

| Input | Audio | WAV size | Wall time |
|---|---|---|---|
| 1,000 chars | 59.6 s | 2.6 MB | 16.8 s |
| 5,000 chars | 305.5 s | 13.5 MB | 83.6 s |
| 10,000 chars | 604.6 s | 26.7 MB | 180 s |

Server validation observed: empty input → 400 `input is required`; **whitespace-only input → 200 with ~0.35 s of noise**; `speed != 1.0` → 400; `mp3` → 400; unsupported language → 400 `unsupported language_code`. The app must trim and reject whitespace-only text itself.

## 2. Domain language

Already in `GLOSSARY.md`: **Speech Synthesis**, **Synthesis Provider**, **Synthesis Job**, **Voice**.
Speaker stays reserved for transcription diarization (`speaker_id`); a synthesis job's speaker identity is a **Voice**.

## 3. API surface

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/synthesize` | Synthesis form page |
| `GET` | `/api/synthesis/capabilities` | Available flag, voices, languages, default language, max chars |
| `POST` | `/api/synthesis/jobs` | Create a Synthesis Job (form fields: `text`, `language`, `voice`) |
| `GET` | `/api/jobs/{id}/audio` | Serve the finished WAV inline; `?download=1` forces attachment |

Existing endpoints unchanged. `GET /api/jobs/{id}` gains `kind` and a `synthesis` object for synthesis jobs.

### Create job

```http
POST /api/synthesis/jobs
Content-Type: application/x-www-form-urlencoded

text=Hello+world.&language=en-US&voice=Aria
```

Responses: `202 {"job_id", "job_url", "status_url"}`; `400` for empty/whitespace text, over-limit text, unknown language/voice, invalid provider; `429` when the synthesis queue is full; `503` when `NEMOTRON_BASE_URL` is unset.

### Capabilities

```json
{
  "available": true,
  "discovered": true,
  "provider": "nemotron",
  "model": "magpietts",
  "voices": ["John", "Sofia", "Aria", "Jason", "Leo"],
  "languages": ["en-US", "es-ES", "de-DE", "fr-FR", "it-IT", "vi-VN", "hi-IN", "ar-AE", "ar-SA", "ar-MSA", "ko-KR", "pt-BR"],
  "default_language": "en-US",
  "max_chars": 10000
}
```

Discovery calls `GET {NEMOTRON_BASE_URL}/models`, finds the entry with `capability == "speech"`, and caches the result for 60 s. On failure it returns `available: false` plus the static fallback lists (the five voice names and the twelve codes above), with `discovered: false`.

### Audio

`FileResponse(audio_path, media_type="audio/wav", filename="speech-<8 chars>.wav", content_disposition_type="inline" | "attachment")`. Only synthesis jobs that are `completed` and still have their file are served; everything else is `404`. The path comes from the job record, never from the request.

## 4. Job model

One `JOBS` registry, `kind` discriminator, separate queue. New record fields:

```python
{
    "kind": "synthesize",
    "provider": "nemotron",
    "language": "en-US",
    "voice": "Aria",              # "" means the server default
    "text": "...",                # kept for preview / debugging, not returned in full
    "text_chars": 1234,
    "text_preview": "First 160 chars…",
    "audio_path": "/tmp/xxx.wav", # None until processing starts
    "audio_duration_seconds": 59.6,
    "audio_sample_rate": 22050,
    "audio_byte_size": 2629676,
    "audio_content_type": "audio/wav",
    "filename": "speech-1a2b3c4d.wav",
}
```

Transcription records gain `"kind": "transcribe"`; `serialize_job` defaults a missing `kind` to `"transcribe"` so existing fixtures keep working.

Serialized synthesis job:

```json
{
  "kind": "synthesize",
  "status": "completed",
  "progress": 100,
  "message": "Completed",
  "provider": "nemotron",
  "queue_name": "nemotron-tts",
  "language": "en-US",
  "created_at": 1765000000.0,
  "text_preview": "First 160 chars…",
  "text_chars": 1234,
  "synthesis": {
    "voice": "Aria",
    "audio_url": "/api/jobs/<id>/audio",
    "duration_seconds": 59.6,
    "sample_rate": 22050,
    "byte_size": 2629676,
    "content_type": "audio/wav"
  }
}
```

`queue_position()` filters on both `kind` and `provider`.

## 5. Provider module — `app/synthesis.py`

A new module, mirroring the transcription provider seam. It imports `cleanup_file` and a new `wav_metadata` helper from `transcription.py` (or moves `wav_duration_seconds` into a shared helper module — prefer the import, minimal churn).

```python
@dataclass(frozen=True)
class SynthesisRequest:
    text: str
    language: str
    voice: str
    output_wav_path: str          # caller-owned

@dataclass(frozen=True)
class SynthesisResult:
    duration_seconds: float
    sample_rate: int
    byte_size: int

@dataclass(frozen=True)
class TtsCapabilities:
    model_id: str
    voices: tuple[str, ...]
    languages: tuple[str, ...]

class SynthesisProvider(ABC):
    @abstractmethod
    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult: ...

class NemotronSynthesisProvider(SynthesisProvider):
    # injectable async `operation` for tests, base_url/api_key as str | callable,
    # timeout, max_chars. Production operation posts:
    #   {"input": text, "language": language, "response_format": "wav"}
    #   + {"voice": voice} when non-empty
    # No "model", no "sample_rate", no "speed".
```

The production call:

- `httpx.AsyncClient(timeout=...)`, `POST {base_url}/audio/speech`, JSON, bearer header only when a key is set.
- `httpx.HTTPError` → `RuntimeError("Nemotron synthesis server unreachable: ...")`.
- Non-200 → parse `error.message` (fall back to `detail`/text) → `RuntimeError("Nemotron synthesis failed (HTTP 400): ...")`.
- Reject a response that is not `audio/wav` or does not start with `RIFF`; do not write a corrupt file.
- Write bytes to `output_wav_path`, then read duration and sample rate with `wave`.
- Trim the text before sending; reject empty after trim; reject `len(text) > max_chars`.

`fetch_nemotron_tts_capabilities(base_url, api_key, timeout=5.0) -> TtsCapabilities | None` does the `/models` lookup. Static fallback constants live in this module.

## 6. Server changes — `app/main.py`

1. **Constants/env**: `MAX_QUEUED_SYNTHESIS_JOBS` (default 10), `SYNTHESIS_MAX_CHARS` (default 10000), `NEMOTRON_TTS_TIMEOUT_SECONDS` (default 900). `SYNTHESIS_PROVIDERS = {"nemotron"}`.
2. **State**: `SYNTHESIS_JOB_QUEUE`, `SYNTHESIS_WORKER_TASK`, capabilities cache `(fetched_at, caps | None)` + `asyncio.Lock`.
3. **Queue cap**: the existing `MAX_QUEUED_JOBS` check counts only `kind == "transcribe"`; the new check counts only `kind == "synthesize"`.
4. **Worker**: generalize `queue_worker(queue, handler)` where `handler` is an async `(job_id) -> None`; pass `partial(process_job, providers=...)` and `partial(process_synthesis_job, providers=...)`. Start the third worker in `lifespan`.
5. **`process_synthesis_job`**: status `processing` at 30, message `Synthesizing with Nemotron`; create the output path with `tempfile.mkstemp(suffix=".wav")`; call the provider; on success store audio metadata and set `completed`/100; on failure set `failed` and delete the partial file; never delete the finished file.
6. **TTL**: `job_ttl_cleanup` also unlinks `job["audio_path"]`.
7. **Routes**: `GET /synthesize` (FileResponse), `GET /api/synthesis/capabilities`, `POST /api/synthesis/jobs`, `GET /api/jobs/{id}/audio`.
8. **Health**: reuse the existing `/models` call; add `nemotron_tts_available` and `nemotron_tts_model` by finding the `speech` capability. Do not make a second request.
9. **Serialization**: `kind` for every job; `synthesis` object only for synthesis jobs; `created_at` for elapsed-time display.

## 7. Frontend

- **Header nav** on `/`, `/synthesize`, and the job page: `Transcribe` (`/`) · `Synthesize` (`/synthesize`). Keep the `Transcribe UI` title/H1 so `test_branding.py` stays green; add a `/synthesize` title assertion.
- **`app/static/synthesize.html`**: textarea, live char counter (`n / max`), language select, voice select, "Load text file" (client-side `FileReader` for `.txt`/`.md`), hint about punctuation/numbers and expected time, Synthesize button, error card.
- **`app/static/synthesize.js`**: fetch `/api/synthesis/capabilities`; populate selects; disable the form with a clear message when `available` is false; prefill from `?from=<job_id>` by fetching the transcription job and stripping line-leading `speaker_N:` prefixes; set `maxlength`; submit `POST /api/synthesis/jobs`; redirect to `job_url`.
- **`app/static/jobs.html`**: add a hidden `#synthesis-section` with `<audio id="audio-player" controls>`, download button, source-text preview, and meta badges (voice, language, duration, size). Keep the transcription results section untouched.
- **`app/static/jobs.js`**: branch on `job.kind`. Synthesis: hide granularity/timestamp/subtitle controls; show elapsed time while processing (`Synthesizing… 1:23`); on completion set the audio `src`, wire the download to `audio_url + "?download=1"`, render metadata. On a completed transcription job, show "Speak this transcript" → `/synthesize?from=<id>` only when `/health` reports TTS available.
- **`app/static/style.css`**: nav, textarea/counter, audio player, synthesis meta. Reuse existing tokens; leave the unused `.mic-*`/`.live-*` rules alone.
- Bump the cache-busting query strings for touched assets.

## 8. Configuration and deployment

| Variable | Default | Meaning |
|---|---|---|
| `SYNTHESIS_MAX_CHARS` | `10000` | Hard per-job text ceiling (server and UI) |
| `MAX_QUEUED_SYNTHESIS_JOBS` | `10` | Queued synthesis jobs before HTTP 429 |
| `NEMOTRON_TTS_TIMEOUT_SECONDS` | `900` | Timeout for one synthesis request |

`docker-compose.yml`: pass the three variables through. No new Python dependency; `httpx` is already present. ffmpeg is not needed for WAV output.

Server side, the NeMo-Speech.cpp process must load a TTS stack in addition to ASR, e.g. `nemo-speech serve --asr-model <decoder.gguf> --tts-model <magpie.gguf> --codec-model <nano-codec.gguf> --tokenizer-dir <dir>`. README gets this command plus a note to check `nemo-speech model list`.

## 9. Tests

New:

- `app/tests/test_synthesis.py`: request/result immutability; ABC not instantiable; request mapping (voice omitted when empty, language, `response_format: "wav"`, no `model`/`speed`/`sample_rate`); empty and whitespace-only rejection; over-limit rejection; non-WAV/non-RIFF response rejection; HTTP 400 message extraction; unreachable server; output file written; duration/sample-rate read; capabilities parsing (speech entry, missing entry, 401, malformed JSON).
- `app/tests/test_synthesis_api.py`: create-job validation (503/400/429), per-kind queue caps, 202 shape, capabilities cache and fallback, audio route (404 before completion, 404 for transcription jobs, inline vs attachment), TTL deletes the audio file, whitespace-only text rejected before enqueue.

Updated:

- `test_job_processing.py`: `kind` in records; generalized `queue_worker`; synthesis processing success/failure/cleanup.
- `test_job_api.py`: transcription cap still counts only transcription jobs.
- `test_branding.py`: `/synthesize` title and nav links.
- `test_nemotron_provider.py`: unchanged.

Use `httpx.MockTransport` and injectable operations, as the existing provider tests do. Run `pytest` from `app/`.

## 10. Phases

1. **Provider** — `app/synthesis.py` + `test_synthesis.py`; capabilities fetch and fallback.
2. **Job model + API** — `kind`, third queue/worker, create/capabilities/audio routes, TTL, health; `test_synthesis_api.py` and test updates.
3. **UI** — `/synthesize` page, nav, job-page audio player and synthesis rendering, char counter.
4. **Transcript → speech** — `?from=<job_id>` prefill and the link on completed transcription jobs.
5. **Docs + deploy** — README, docker-compose, cache-busting, end-to-end verification.

## 11. Verification against the live box

- `GET /api/synthesis/capabilities` returns the five voices and the twelve advertised languages, `max_chars: 10000`.
- Synthesize "Hello world." with each voice; the player plays and the download is a valid WAV.
- 1,000 / 5,000 / 10,000-char jobs complete; progress shows elapsed time; sizes and durations match the table above.
- Whitespace-only text is rejected with 400, not synthesized.
- `language=nl-NL` and an unknown voice are rejected before enqueue (when capabilities were discovered).
- `?download=1` produces `Content-Disposition: attachment`; the inline URL plays in `<audio>`.
- After `JOB_TTL_SECONDS`, both the job and its WAV disappear.
- A full transcription queue does not 429 synthesis submissions, and vice versa.
- `/health` reports `nemotron_tts_available: true`.

## 12. Risks and notes

- **Latency**: this box runs ~3.5× realtime, so 10k chars is ~3 minutes. The job page must show elapsed time and a "this can take a few minutes" hint; a frozen bar would look broken.
- **Disk**: 26.7 MB per 10k job; ten queued plus retained jobs can reach hundreds of MB. TTL cleanup is the only reclamation.
- **Server contention**: MagpieTTS serializes requests; the app uses one synthesis worker. Whether ASR and TTS contend on the same server is untested — measure if transcription slows while synthesis runs.
- **Version drift**: never send numeric voice IDs; always discover; the live order already differs from the HF card. The fallback list is a convenience, not a contract.
- **No watermark**: local output is unwatermarked (NIM-only feature). Record this if the deployment has compliance requirements.
- **`maxlength` vs `len()`**: the browser counts UTF-16 units, Python counts code points; the server-side check is authoritative.
- **No cancellation**: consistent with the rest of the app; a 3-minute synthesis cannot be stopped from the UI.
- **Not built**: cloning, emotion, SSML, streaming, MP3, multi-speaker dialogue, a NIM provider, job history/persistence, authentication.
