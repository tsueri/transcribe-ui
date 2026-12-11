# Transcribe UI

A self-hosted web interface for queued transcription and speech-synthesis jobs, with two transcription providers:
- Self-hosted [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) served by [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) (see below)
- External Mistral API model: `voxtral-small-transcribe-3` (Voxtral Small Transcribe 3)

## Features

- File upload transcription (audio or video)
- Queue-based job processing with shareable job URLs (`/jobs/<uuid>`)
- Automatic normalization to 16 kHz mono WAV via FFmpeg
- Language selector with `auto` detection (default)
- Conditional provider tabs (the Nemotron tab appears when `NEMOTRON_BASE_URL` is set, the Mistral tab when `MISTRAL_API_KEY` is set)
- Output formats TXT, SRT and VTT, diarization (speaker labels) and context bias
- Word-level timestamps (Nemotron; Mistral only if the configured model supports them, see Notes)
- Copy result and download as `.txt`, `.srt` and `.vtt`
- Text-to-WAV speech synthesis through self-hosted Nemotron MagpieTTS, with voice/language choices discovered from the loaded speech model
- Independent transcription and synthesis queues, inline audio playback and WAV downloads
- Docker Compose deployment

## Quick Start

At least one provider must be configured: `NEMOTRON_BASE_URL` for the self-hosted
Nemotron server, or `MISTRAL_API_KEY` for the Mistral API. Set them in `.env`
next to `docker-compose.yml`, then run:

```bash
docker compose up --build
```

Open http://localhost:8080

## Environment Variables

| Variable                  | Default                      | Description |
|---------------------------|------------------------------|-------------|
| `APP_PORT`                | `8080`                       | Host port for the web UI |
| `MISTRAL_API_KEY`         | _(none)_                     | Enables external Mistral API transcription tab |
| `MISTRAL_MODEL_ID`        | `voxtral-small-transcribe-3` | Mistral transcription model (`voxtral-mini-transcribe-3` is cheaper) |
| `NEMOTRON_BASE_URL`       | _(none)_                     | Base URL of the Nemotron server, including `/v1` (e.g. `http://ai01.sp.internal:8080/v1`). Enables the Nemotron tab |
| `NEMOTRON_API_KEY`        | _(none)_                     | Bearer key of the Nemotron server, if it requires one |
| `NEMOTRON_TIMEOUT_SECONDS`| `1800`                       | Timeout for one Nemotron transcription request |
| `NEMOTRON_TTS_TIMEOUT_SECONDS` | `900`                   | Timeout for one Nemotron speech-synthesis request |
| `SYNTHESIS_MAX_CHARS`     | `10000`                      | Maximum characters in one synthesis job |
| `MAX_QUEUED_JOBS`         | `10`                         | Maximum queued transcription jobs before new transcription submissions are rejected (HTTP 429) |
| `MAX_QUEUED_SYNTHESIS_JOBS` | `10`                       | Maximum queued synthesis jobs before new synthesis submissions are rejected (HTTP 429) |
| `JOB_TTL_SECONDS`         | `3600`                       | Time in seconds before completed/failed jobs and their artifacts are cleaned up |

Set variables in `.env` next to `docker-compose.yml`.

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Transcription web UI |
| `GET`  | `/synthesize` | Speech-synthesis web UI |
| `GET`  | `/jobs/{job_id}` | Job status and result page |
| `GET`  | `/health` | App status, configured providers, Nemotron reachability and speech-model availability |
| `POST` | `/api/jobs` | Create a transcription job (`provider=nemotron\|mistral`; omitted: Nemotron if configured, else Mistral) |
| `GET`  | `/api/synthesis/capabilities` | Discover synthesis availability, speech model, voices, languages, default language and character limit |
| `POST` | `/api/synthesis/jobs` | Create a Nemotron synthesis job from `text`, `language`, and optional voice-name `voice` form fields |
| `GET`  | `/api/jobs/{job_id}` | Get job status, progress, and kind-aware result metadata |
| `GET`  | `/api/jobs/{job_id}/audio` | Serve a completed synthesis WAV inline; add `?download=1` for an attachment |

### Example curl

```bash
# Self-hosted Nemotron: speaker labels, word timestamps, subtitles and context terms
curl -X POST http://localhost:8080/api/jobs \
  -F "file=@meeting.mp3" \
  -F "language=de" \
  -F "provider=nemotron" \
  -F "word_timestamps=true" \
  -F "diarize=true" \
  -F "context_bias_enabled=true" \
  -F "context_bias=Quivello,Alder Creek,Winterthur" \
  -F "want_srt=true" \
  -F "want_vtt=true"

# Mistral API: speaker labels and subtitles (segment timestamps)
curl -X POST http://localhost:8080/api/jobs \
  -F "file=@meeting.mp3" \
  -F "language=en" \
  -F "provider=mistral" \
  -F "diarize=true" \
  -F "context_bias_enabled=true" \
  -F "context_bias=Chicago,Joplin,American Spirit" \
  -F "want_srt=true"

# Inspect the loaded speech model's voices and languages (no bearer key needed)
curl http://localhost:8080/api/synthesis/capabilities

# Self-hosted Nemotron speech synthesis (empty voice selects the server default)
curl -X POST http://localhost:8080/api/synthesis/jobs \
  -F "text=Hello world." \
  -F "language=en-US" \
  -F "voice=Aria"

# The 202 response includes status_url; poll it until the job is completed:
curl http://localhost:8080/api/jobs/<job-id>

# Play inline at /api/jobs/<job-id>/audio, or download it:
curl -OJ "http://localhost:8080/api/jobs/<job-id>/audio?download=1"
```

## Self-hosted Nemotron 3.5 Transcribe

The Nemotron tab talks to an OpenAI-style server such as [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) (`nemo-speech serve --asr-model <decoder.gguf>`, with Vulkan, CUDA, Metal or CPU builds). Point the app at it:

```bash
NEMOTRON_BASE_URL=http://ai01.sp.internal:8080/v1
NEMOTRON_API_KEY=<the server's bearer key>
```

To enable both transcription and speech synthesis, load the ASR and MagpieTTS stacks on the same server:

```bash
nemo-speech serve \
  --asr-model <decoder.gguf> \
  --tts-model <magpie.gguf> \
  --codec-model <nano-codec.gguf> \
  --tokenizer-dir <dir>
```

Check `nemo-speech model list` for the model identifiers available on your server. The app discovers the speech-capable inventory entry and caches its voice/language choices for 60 seconds. If discovery fails, the capabilities API reports synthesis as unavailable with static fallback choices; unknown choices are validated locally only after successful discovery. Voice values are names, never numeric speaker indices. Synthesis uses WAV output and does not require FFmpeg.

The server must be reachable from the app container (for example over NetBird). The transcription model transcribes up to one hour per request, labels up to 8 speakers, accepts context terms as a prompt, and times every word. Recordings longer than 59 minutes are rejected for now.

### Synthesis operations

Synthesis jobs return HTTP 202 and enter the independent `nemotron-tts` queue. One app worker processes that queue, so additional jobs wait rather than overloading the speech server. Transcription and synthesis submissions do not consume each other's queue allowance, although the shared NeMo-Speech.cpp server can still serialize or otherwise slow the underlying ASR and TTS work.

A running job moves from `queued` to `processing` (`Synthesizing with Nemotron`) and then to `completed` or `failed`. The job page includes elapsed queue and processing time because the speech server buffers the entire response; there is no streaming or incremental audio progress. Long requests can take several minutes. The provider writes a temporary WAV directly from the server response and records its duration, sample rate and byte size. Failed or interrupted jobs remove partial output. FFmpeg is used only to normalize transcription input, not to synthesize or serve WAV audio.

Completed jobs expose the same WAV at `/api/jobs/{job_id}/audio` for inline playback and at `/api/jobs/{job_id}/audio?download=1` for an attachment named `speech-<job-id-prefix>.wav`. Unknown jobs, transcription jobs, unfinished jobs and missing audio files all return HTTP 404 from this route. Job status responses contain only a short source-text preview, never the full synthesis input.

Terminal jobs expire when their age exceeds `JOB_TTL_SECONDS`; the periodic cleanup removes their job records and synthesized WAVs. Queued and processing jobs are not expired. Because jobs and queue state are in memory, restarting the app abandons existing job URLs, so let active work finish before a restart and deploy with enough temporary-disk capacity for retained audio. A maximum-length job produced roughly 27–32 MB in live checks, and queued plus retained jobs can therefore require hundreds of megabytes. Check `/health` for `nemotron_tts_available` and `nemotron_tts_model`, and `/api/synthesis/capabilities` for the discovered voice/language inventory and effective character limit after changing models or settings; capability discovery is cached for 60 seconds.

## Notes

- The self-hosted Nemotron provider keeps recordings on your own server; use it for confidential transcriptions.
- The external Mistral model can be used for public information.
- Mistral: word-level timestamps and diarization cannot be combined (Nemotron can). The API reference lists `word` as a timestamp granularity, but the Voxtral Transcribe 3 models reject it. I verified this against the live API: `voxtral-small-transcribe-3` and `voxtral-mini-transcribe-3` answer HTTP 400 "Word-level segments are not enabled for this model", while `voxtral-mini-2602` and `voxtral-mini-latest` still return one segment per word. If the configured model cannot do word timestamps, the app rejects such a request at submission time (HTTP 400) and the UI hides the option.
- Context bias accepts comma-separated names and terms (max 100, up to 100 characters each). Allowed characters are letters (including accented), numbers, spaces and `' . & + / -`. Spaces are kept.
- Completed and failed jobs are automatically cleaned up after `JOB_TTL_SECONDS` (default 1 hour); synthesized WAVs are deleted with their jobs.
- Transcription and synthesis queues have independent caps: `MAX_QUEUED_JOBS` and `MAX_QUEUED_SYNTHESIS_JOBS` (both default 10). Requests beyond the applicable limit receive HTTP 429.
- Only audio and video files are accepted: MP3, WAV, OGG, FLAC, M4A, AAC, OPUS, MP4, MKV, MOV, AVI, WEBM.

## Security

Transcribe UI has **no built-in authentication or rate limiting**. It is designed to run in trusted local environments or private networks.

**Do not expose this application directly to the public internet.**

For internet-facing or shared deployments, place Transcribe UI behind a reverse proxy with authentication enabled. Example using Nginx with HTTP basic auth:

```nginx
server {
    listen 443 ssl;
    server_name transcribe.example.com;

    auth_basic "Transcribe UI";
    auth_basic_user_file /etc/nginx/.htpasswd;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        client_max_body_size 500M;
    }
}
```

Generate the password file with:

```bash
htpasswd -c /etc/nginx/.htpasswd youruser
```

## About

This project uses the [Mistral API](https://docs.mistral.ai/) (Voxtral Transcribe 3) and, optionally, NVIDIA's [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (OpenMDW license) for speech-to-text transcription. Transcribe UI is an **independent, community-built interface** and is not developed, maintained, endorsed, or affiliated with [Mistral AI](https://mistral.ai/) in any way. All trademarks belong to their respective owners.

## License

This project is licensed under the [MIT License](LICENSE).
