# Speech synthesis targets NeMo-Speech.cpp, not the TTS NIM

Status: accepted

The app already talks to a self-hosted NeMo-Speech.cpp server at `NEMOTRON_BASE_URL`, and that server can serve MagpieTTS Multilingual through `POST /v1/audio/speech`. We add speech synthesis against that server rather than NVIDIA's TTS NIM, accepting the smaller capability set: five fixed voices, the language codes the loaded model advertises, WAV/PCM output, no voice cloning, no SSML, no emotion control, no watermark, and a buffered HTTP response.

## Considered Options

- **TTS NIM (Riva)**: adds zero-shot voice cloning, emotion suffixes, SSML, streaming, and an always-on Perth watermark, but it is a different API (`POST /v1/audio/synthesize`, multipart), a different deployment, and a separate auth and configuration surface. It would double the integration for capabilities this UI has no use for yet.
- **Both now**: the `SynthesisProvider` seam keeps a NIM provider possible; it is deliberately not built in this change.

## Consequences

- "Nemotron TTS" in this UI means MagpieTTS Multilingual. Voice cloning and emotion are absent by design, not by oversight.
- Voice and language lists are discovered from `GET /v1/models` at runtime. The live box advertises `John, Sofia, Aria, Jason, Leo` in v2602 order and twelve language codes (`en-US, es-ES, de-DE, fr-FR, it-IT, vi-VN, hi-IN, ar-AE, ar-SA, ar-MSA, ko-KR, pt-BR`), which already differs from the v2607 Hugging Face card. Numeric speaker IDs are never sent.
- Local output is not watermarked; NIM output always is. Anyone who needs watermarking needs the NIM provider.
- A future NIM provider slots in behind `SynthesisProvider` without touching the job model or the frontend.
