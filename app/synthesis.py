"""Speech Synthesis Provider public types and implementations."""

import io
import os
import re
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
class SynthesisCapabilities:
    """Voice and language choices advertised by the loaded speech model."""

    available: bool
    discovered: bool
    provider: str
    model_id: str | None
    voices: tuple[str, ...]
    languages: tuple[str, ...]
    default_language: str
    max_chars: int


def fallback_synthesis_capabilities(max_chars: int = SYNTHESIS_MAX_CHARS) -> SynthesisCapabilities:
    """Return safe static choices when model discovery did not succeed."""
    return SynthesisCapabilities(
        available=False,
        discovered=False,
        provider="nemotron",
        model_id=None,
        voices=SYNTHESIS_VOICES,
        languages=SYNTHESIS_LANGUAGES,
        default_language="en-US",
        max_chars=max_chars,
    )


def capabilities_from_model_inventory(
    payload: object,
    max_chars: int = SYNTHESIS_MAX_CHARS,
) -> SynthesisCapabilities:
    """Extract speech capabilities from a Nemotron model-inventory response."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Nemotron model inventory is malformed.")
    speech_models = [
        model for model in payload["data"]
        if isinstance(model, dict) and model.get("capability") == "speech"
    ]
    if not speech_models:
        return fallback_synthesis_capabilities(max_chars)
    model = speech_models[0]
    model_id = model.get("id")
    voices = model.get("voices")
    languages = model.get("languages")
    if (
        not isinstance(model_id, str)
        or not model_id.strip()
        or not isinstance(voices, list)
        or not all(isinstance(voice, str) and voice.strip() for voice in voices)
        or not isinstance(languages, list)
        or not languages
        or not all(isinstance(language, str) and language.strip() for language in languages)
    ):
        raise ValueError("Nemotron speech model capabilities are malformed.")
    return SynthesisCapabilities(
        available=True,
        discovered=True,
        provider="nemotron",
        model_id=model_id.strip(),
        voices=tuple(voice.strip() for voice in voices),
        languages=tuple(language.strip() for language in languages),
        default_language="en-US",
        max_chars=max_chars,
    )


async def request_model_inventory(base_url: str, api_key: str) -> httpx.Response:
    """Fetch the authenticated Nemotron model inventory with one request."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=5.0) as client:
        return await client.get(f"{base_url}/models", headers=headers)


def capabilities_from_inventory_response(
    response: httpx.Response,
    max_chars: int = SYNTHESIS_MAX_CHARS,
) -> SynthesisCapabilities:
    """Parse a model-inventory HTTP response; raises when it is not usable."""
    response.raise_for_status()
    return capabilities_from_model_inventory(response.json(), max_chars)


class SynthesisValidationError(ValueError):
    """The caller supplied text or a voice that cannot be synthesized."""


def normalize_synthesis_input(text: str, voice: str, max_chars: int) -> tuple[str, str]:
    """Return trimmed text and voice, or raise ``SynthesisValidationError``."""
    text = text.strip()
    voice = voice.strip()
    if not text:
        raise SynthesisValidationError("Synthesis text must not be empty.")
    if len(text) > max_chars:
        raise SynthesisValidationError(f"Synthesis text must be at most {max_chars} characters.")
    if voice and re.fullmatch(r"[+-]?\d+", voice):
        raise SynthesisValidationError("Synthesis voice must be a name, not a numeric index.")
    return text, voice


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

    async def capabilities(self) -> SynthesisCapabilities:
        """Return unavailable fallback choices unless discovery is implemented."""
        return fallback_synthesis_capabilities()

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
        self._base_url = base_url
        self._api_key = api_key
        self._max_chars = max_chars

    async def capabilities(self) -> SynthesisCapabilities:
        """Read capabilities from the server's model inventory."""
        try:
            resolved_base_url = self._base_url() if callable(self._base_url) else self._base_url
            resolved_api_key = self._api_key() if callable(self._api_key) else self._api_key
            response = await request_model_inventory(resolved_base_url, resolved_api_key)
            return capabilities_from_inventory_response(response, self._max_chars)
        except Exception:
            return fallback_synthesis_capabilities(self._max_chars)

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text, voice = normalize_synthesis_input(request.text, request.voice, self._max_chars)

        audio = await self._operation(text, request.language, voice)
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
