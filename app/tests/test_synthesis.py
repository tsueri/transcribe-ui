"""Tests for the public Synthesis Provider seam."""

import asyncio
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import synthesis
from synthesis import (
    NemotronSynthesisProvider,
    SynthesisCapabilities,
    SynthesisProvider,
    SynthesisRequest,
    SynthesisResult,
)


def test_synthesis_values_are_immutable_and_provider_is_abstract() -> None:
    request = SynthesisRequest("Hello.", "en-US", "Aria", "/tmp/speech.wav")
    result = SynthesisResult(1.5, 22050, 132344)

    with pytest.raises(dataclasses.FrozenInstanceError):
        request.text = "Changed"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.sample_rate = 16000  # type: ignore[misc]
    with pytest.raises(TypeError):
        SynthesisProvider()


def test_injected_operation_receives_trimmed_text_and_writes_real_wav(tmp_path: Path) -> None:
    calls = []

    async def operation(text: str, language: str, voice: str) -> bytes:
        calls.append((text, language, voice))
        return wav_bytes()

    output = tmp_path / "speech.wav"
    provider = NemotronSynthesisProvider(operation)

    result = asyncio.run(provider.synthesize(
        SynthesisRequest("  Hello world.  ", "en-US", "Aria", str(output))
    ))

    assert calls == [("Hello world.", "en-US", "Aria")]
    assert output.read_bytes() == wav_bytes()
    assert result == SynthesisResult(0.25, 8000, len(wav_bytes()))


@pytest.mark.parametrize("text", ["", "  \n\t "])
def test_empty_text_is_rejected_before_the_operation(text: str, tmp_path: Path) -> None:
    called = False

    async def operation(_text: str, _language: str, _voice: str) -> bytes:
        nonlocal called
        called = True
        return wav_bytes()

    provider = NemotronSynthesisProvider(operation)
    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(provider.synthesize(SynthesisRequest(text, "en-US", "", str(tmp_path / "a.wav"))))

    assert called is False


def test_numeric_voice_index_is_rejected_before_the_operation(tmp_path: Path) -> None:
    called = False

    async def operation(_text: str, _language: str, _voice: str) -> bytes:
        nonlocal called
        called = True
        return wav_bytes()

    provider = NemotronSynthesisProvider(operation)
    with pytest.raises(ValueError, match="name.*numeric index"):
        asyncio.run(provider.synthesize(
            SynthesisRequest("Hello", "en-US", "3", str(tmp_path / "speech.wav")),
        ))

    assert called is False
    assert not (tmp_path / "speech.wav").exists()


def test_over_limit_text_names_the_limit_and_does_not_write(tmp_path: Path) -> None:
    async def operation(_text: str, _language: str, _voice: str) -> bytes:
        raise AssertionError("operation must not be called")

    output = tmp_path / "speech.wav"
    provider = NemotronSynthesisProvider(operation, max_chars=10)
    with pytest.raises(ValueError, match="at most 10 characters"):
        asyncio.run(provider.synthesize(SynthesisRequest("x" * 11, "en-US", "", str(output))))

    assert not output.exists()


@pytest.mark.parametrize("audio", [b"not audio", b"RIFFnot-a-wave"])
def test_invalid_wav_is_rejected_without_writing_output(audio: bytes, tmp_path: Path) -> None:
    async def operation(_text: str, _language: str, _voice: str) -> bytes:
        return audio

    output = tmp_path / "speech.wav"
    provider = NemotronSynthesisProvider(operation)
    with pytest.raises(RuntimeError, match="WAV"):
        asyncio.run(provider.synthesize(SynthesisRequest("Hello", "en-US", "", str(output))))

    assert not output.exists()


class TestServerCall:
    def run_provider(
        self,
        tmp_path: Path,
        handler: Any,
        *,
        voice: str = "Aria",
        api_key: str = "secret",
    ) -> SynthesisResult:
        real_client = httpx.AsyncClient

        def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        provider = NemotronSynthesisProvider(
            base_url="http://ai01.test:8080/v1",
            api_key=api_key,
        )
        original = synthesis.httpx.AsyncClient
        synthesis.httpx.AsyncClient = client_factory  # type: ignore[misc]
        try:
            return asyncio.run(provider.synthesize(SynthesisRequest(
                " Hello world. ", "en-US", voice, str(tmp_path / "speech.wav"),
            )))
        finally:
            synthesis.httpx.AsyncClient = original  # type: ignore[misc]

    def test_request_body_and_wav_response(self, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, content=wav_bytes(), headers={"content-type": "audio/wav"})

        result = self.run_provider(tmp_path, handler)

        assert seen["url"] == "http://ai01.test:8080/v1/audio/speech"
        assert seen["auth"] == "Bearer secret"
        assert seen["body"] == {
            "input": "Hello world.",
            "language": "en-US",
            "response_format": "wav",
            "voice": "Aria",
        }
        assert result.sample_rate == 8000

    def test_default_voice_is_omitted_and_api_key_is_not_required(self, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["auth"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, content=wav_bytes(), headers={"content-type": "audio/wav"})

        self.run_provider(tmp_path, handler, voice="", api_key="")

        assert seen["auth"] is None
        assert seen["body"] == {
            "input": "Hello world.", "language": "en-US", "response_format": "wav",
        }

    def test_http_error_uses_server_message(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "unsupported language_code"}})

        with pytest.raises(RuntimeError, match=r"HTTP 400\): unsupported language_code"):
            self.run_provider(tmp_path, handler)

    def test_unreachable_server_has_a_clear_error(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route to host")

        with pytest.raises(RuntimeError, match="Nemotron synthesis server unreachable"):
            self.run_provider(tmp_path, handler)

    def test_non_wav_content_type_is_rejected(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=wav_bytes(), headers={"content-type": "application/json"})

        with pytest.raises(RuntimeError, match="non-WAV"):
            self.run_provider(tmp_path, handler)
        assert not (tmp_path / "speech.wav").exists()


def test_model_inventory_discovers_the_loaded_speech_model() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": [
            {"id": "nemotron-asr", "capability": "transcription"},
            {
                "id": "magpietts-multilingual",
                "capability": "speech",
                "voices": ["Sofia", "Custom Speaker"],
                "languages": ["en-US", "de-DE"],
            },
        ]})

    real_client = httpx.AsyncClient

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    provider = NemotronSynthesisProvider(
        base_url="http://ai01.test:8080/v1",
        api_key="inventory-secret",
        max_chars=4321,
    )
    original = synthesis.httpx.AsyncClient
    synthesis.httpx.AsyncClient = client_factory  # type: ignore[misc]
    try:
        capabilities = asyncio.run(provider.capabilities())
    finally:
        synthesis.httpx.AsyncClient = original  # type: ignore[misc]

    assert seen == {
        "method": "GET",
        "url": "http://ai01.test:8080/v1/models",
        "auth": "Bearer inventory-secret",
    }
    assert capabilities == SynthesisCapabilities(
        available=True,
        discovered=True,
        provider="nemotron",
        model_id="magpietts-multilingual",
        voices=("Sofia", "Custom Speaker"),
        languages=("en-US", "de-DE"),
        default_language="en-US",
        max_chars=4321,
    )


@pytest.mark.parametrize("response", [
    httpx.Response(401, json={"detail": "unauthorized"}),
    httpx.Response(200, json={"data": [{"id": "nemotron-asr", "capability": "transcription"}]}),
    httpx.Response(200, content=b"not-json"),
    httpx.Response(200, json={"data": [{"id": "magpietts", "capability": "speech"}]}),
])
def test_inventory_failure_or_no_speech_model_returns_unavailable_fallback(
    response: httpx.Response,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return response

    real_client = httpx.AsyncClient

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    provider = NemotronSynthesisProvider(base_url="http://ai01.test:8080/v1", max_chars=2222)
    original = synthesis.httpx.AsyncClient
    synthesis.httpx.AsyncClient = client_factory  # type: ignore[misc]
    try:
        capabilities = asyncio.run(provider.capabilities())
    finally:
        synthesis.httpx.AsyncClient = original  # type: ignore[misc]

    assert capabilities == synthesis.fallback_synthesis_capabilities(2222)
    assert capabilities.available is False
    assert capabilities.discovered is False


def wav_bytes() -> bytes:
    import io
    import wave

    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 2000)
    return output.getvalue()
