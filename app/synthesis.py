"""Speech Synthesis Provider public types and implementations."""

import io
import os
import wave
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

from transcription import NEMOTRON_API_KEY, NEMOTRON_BASE_URL

NEMOTRON_TTS_TIMEOUT_SECONDS = float(os.environ.get("NEMOTRON_TTS_TIMEOUT_SECONDS", "900"))
SYNTHESIS_MAX_CHARS = int(os.environ.get("SYNTHESIS_MAX_CHARS", "10000"))
SYNTHESIS_VOICES = ("John", "Sofia", "Aria", "Jason", "Leo")
SYNTHESIS_LANGUAGES = (
    "en-US", "es-ES", "de-DE", "fr-FR", "it-IT", "vi-VN",
    "hi-IN", "ar-AE", "ar-SA", "ar-MSA", "ko-KR", "pt-BR",
)


@dataclass(frozen=True)
class SynthesisRequest:
    """Text to synthesize into a caller-owned WAV file."""

    text: str
    language: str
    voice: str
    output_wav_path: str


@dataclass(frozen=True)
class SynthesisResult:
    """Metadata for a completed WAV artifact."""

    duration_seconds: float
    sample_rate: int
    byte_size: int


class SynthesisProvider(ABC):
    """A source of speech synthesis for a caller-owned output path."""

    @abstractmethod
    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        ...


NemotronSynthesisOperation = Callable[[str, str, str], Awaitable[bytes]]


async def _synthesize_nemotron(
    text: str,
    language: str,
    voice: str,
    *,
    base_url: str,
    api_key: str,
    timeout: float,
) -> bytes:
    body = {"input": text, "language": language, "response_format": "wav"}
    if voice:
        body["voice"] = voice
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{base_url}/audio/speech", json=body, headers=headers)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Nemotron synthesis server unreachable: {exc!r}") from exc

    if response.status_code != 200:
        detail = response.text
        try:
            payload = response.json()
            detail = (payload.get("error") or {}).get("message") or payload.get("detail") or detail
        except Exception:
            pass
        raise RuntimeError(f"Nemotron synthesis failed (HTTP {response.status_code}): {detail}")

    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "audio/wav" or not response.content.startswith(b"RIFF"):
        raise RuntimeError("Nemotron synthesis returned a non-WAV response.")
    return response.content


class NemotronSynthesisProvider(SynthesisProvider):
    """Synthesize speech with the self-hosted Nemotron server."""

    def __init__(
        self,
        operation: NemotronSynthesisOperation | None = None,
        *,
        base_url: str | Callable[[], str] = lambda: NEMOTRON_BASE_URL,
        api_key: str | Callable[[], str] = lambda: NEMOTRON_API_KEY,
        timeout: float = NEMOTRON_TTS_TIMEOUT_SECONDS,
        max_chars: int = SYNTHESIS_MAX_CHARS,
    ) -> None:
        if operation is None:
            async def operation(text: str, language: str, voice: str) -> bytes:
                return await _synthesize_nemotron(
                    text,
                    language,
                    voice,
                    base_url=base_url() if callable(base_url) else base_url,
                    api_key=api_key() if callable(api_key) else api_key,
                    timeout=timeout,
                )
        self._operation = operation
        self._max_chars = max_chars

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = request.text.strip()
        if not text:
            raise ValueError("Synthesis text must not be empty.")
        if len(text) > self._max_chars:
            raise ValueError(f"Synthesis text must be at most {self._max_chars} characters.")

        audio = await self._operation(text, request.language, request.voice)
        if not audio.startswith(b"RIFF"):
            raise RuntimeError("Nemotron synthesis returned a non-WAV response.")
        try:
            with wave.open(io.BytesIO(audio), "rb") as wav:
                frames = wav.getnframes()
                sample_rate = wav.getframerate()
        except (wave.Error, EOFError) as exc:
            raise RuntimeError("Nemotron synthesis returned invalid WAV audio.") from exc

        with open(request.output_wav_path, "wb") as output:
            output.write(audio)
        duration = frames / sample_rate if sample_rate else 0.0
        return SynthesisResult(duration, sample_rate, len(audio))
