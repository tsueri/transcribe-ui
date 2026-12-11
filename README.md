# Voxtral UI

A self-hosted web interface for queued transcription jobs with three providers:
- Local vLLM model: [Voxtral Mini 3B 2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)
- Self-hosted [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) served by [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) (optional, see below)
- External Mistral API model: `voxtral-small-transcribe-3` (Voxtral Small Transcribe 3)

## Features

- File upload transcription (audio or video)
- Queue-based job processing with shareable job URLs (`/jobs/<uuid>`)
- Automatic normalization to 16 kHz mono WAV via FFmpeg
- Language selector with `auto` detection (default)
- Conditional provider tabs (the Nemotron tab appears when `NEMOTRON_BASE_URL` is set, the Mistral tab when `MISTRAL_API_KEY` is set)
- Nemotron and Mistral options: output formats, diarization (speaker labels) and context bias
- Word-level timestamps (Nemotron; Mistral only if the configured model supports them, see Notes)
- Copy result and download as `.txt` (plus `.srt`/`.vtt` for Nemotron and Mistral jobs)
- CPU and NVIDIA GPU Docker setup

## Quick Start

### CPU (default)

```bash
docker compose up --build
```

Open http://localhost:8080

### NVIDIA GPU

Requirements:

- NVIDIA driver >= 525
- NVIDIA Container Toolkit installed

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Environment Variables

| Variable                           | Default | Description |
|------------------------------------|---------|-------------|
| `APP_PORT` | `8080` | Host port for the web UI |
| `VLLM_DEVICE`                      | `cpu`   | Build target for vLLM image (`cpu` or `gpu`) |
| `HF_TOKEN`                         | _(none)_ | Optional HuggingFace token |
| `MISTRAL_API_KEY`                  | _(none)_ | Enables external Mistral API transcription tab |
| `MISTRAL_MODEL_ID`                 | `voxtral-small-transcribe-3` | Mistral transcription model (`voxtral-mini-transcribe-3` is cheaper) |
| `NEMOTRON_BASE_URL`                | _(none)_ | Base URL of the Nemotron server, including `/v1` (e.g. `http://ai01.sp.internal:8080/v1`). Enables the Nemotron tab |
| `NEMOTRON_API_KEY`                 | _(none)_ | Bearer key of the Nemotron server, if it requires one |
| `NEMOTRON_TIMEOUT_SECONDS`         | `1800`  | Timeout for one Nemotron transcription request |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`  | `200`   | Max accepted audio filesize in MB for local vLLM transcription |
| `MAX_QUEUED_JOBS`                  | `10`    | Maximum number of queued jobs before new submissions are rejected (HTTP 429) |
| `JOB_TTL_SECONDS`                  | `3600`  | Time in seconds before completed/failed jobs are cleaned up |
| `LOCAL_TRANSCRIBE_TIMEOUT_SECONDS` | `600`   | Timeout for a single local vLLM transcription request (increase for long audio or slow hardware) |
| `LOCAL_CHUNK_SECONDS`              | `480`   | Duration in seconds of each audio chunk for local transcription (default 8 minutes) |

Set variables in `.env` next to `docker-compose.yml`.

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Web UI |
| `GET`  | `/jobs/{job_id}` | Job status and result page |
| `GET`  | `/health` | App and vLLM reachability status |
| `POST` | `/api/jobs` | Create a transcription job (`provider=local\|nemotron\|mistral`) |
| `GET`  | `/api/jobs/{job_id}` | Get job status, progress, and result |

### Example curl

```bash
curl -X POST http://localhost:8080/api/jobs \
  -F "file=@recording.mp3" \
  -F "language=auto" \
  -F "provider=local"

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
```

## Self-hosted Nemotron 3.5 Transcribe

The Nemotron tab talks to an OpenAI-style server such as [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) (`nemo-speech serve --asr-model <decoder.gguf>`, Vulkan, CUDA, Metal or CPU builds). Point the app at it:

```bash
NEMOTRON_BASE_URL=http://ai01.sp.internal:8080/v1
NEMOTRON_API_KEY=<the server's bearer key>
```

The server must be reachable from the app container (for example over NetBird). The model transcribes up to one hour per request, labels up to 8 speakers, accepts context terms as a prompt, and times every word. Recordings longer than 59 minutes are rejected for now.

## Notes

- Local model can be used for confidential transcriptions.
- External model can be used for public information.
- Mistral: word-level timestamps and diarization cannot be combined (Nemotron can). The API reference lists `word` as a timestamp granularity, but Mistral's Voxtral Transcribe 3 guide says those models reject it ("Word-level segments are not enabled for this model"). The request is sent as-is; if the model refuses, the job fails with Mistral's message. In that case use the Nemotron provider, or request SRT/VTT for segment timestamps.
- Context bias accepts comma-separated names and terms (max 100, up to 100 characters each). Allowed characters are letters (including accented), numbers, spaces and `' . & + / -`. Spaces are kept.
- If local transcription fails with `Maximum file size exceeded`, increase `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` and restart containers.
- If local jobs fail on long files, increase `LOCAL_TRANSCRIBE_TIMEOUT_SECONDS` (e.g. `1800` for 30+ minute files) and restart containers.
- Completed and failed jobs are automatically cleaned up after `JOB_TTL_SECONDS` (default 1 hour).
- The job queue is capped at `MAX_QUEUED_JOBS` (default 10). Requests beyond that limit receive HTTP 429.
- Only audio and video files are accepted: MP3, WAV, OGG, FLAC, M4A, AAC, OPUS, MP4, MKV, MOV, AVI, WEBM.

## Security

Voxtral UI has **no built-in authentication or rate limiting**. It is designed to run in trusted local environments or private networks.

**Do not expose this application directly to the public internet.**

For internet-facing or shared deployments, place Voxtral UI behind a reverse proxy with authentication enabled. Example using Nginx with HTTP basic auth:

```nginx
server {
    listen 443 ssl;
    server_name voxtral.example.com;

    auth_basic "Voxtral UI";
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

## About Voxtral

This project uses the [Voxtral Mini 3B 2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) model, the [Mistral API](https://docs.mistral.ai/) and, optionally, NVIDIA's [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (OpenMDW license) for speech-to-text transcription. Voxtral UI is an **independent, community-built interface** and is not developed, maintained, endorsed, or affiliated with [Mistral AI](https://mistral.ai/) in any way. All trademarks belong to their respective owners.

## License

This project is licensed under the [MIT License](LICENSE).
