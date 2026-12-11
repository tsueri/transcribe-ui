"""External behavior of synthesis jobs through the public HTTP API."""

import asyncio
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main
from synthesis import (
    SYNTHESIS_LANGUAGES,
    SYNTHESIS_MAX_CHARS,
    SYNTHESIS_VOICES,
    SynthesisCapabilities,
)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(main, "JOBS", {})
    for name in ("NEMOTRON_JOB_QUEUE", "EXTERNAL_JOB_QUEUE", "SYNTHESIS_JOB_QUEUE"):
        monkeypatch.setattr(main, name, asyncio.Queue())
    monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "http://ai01.test:8080/v1")
    monkeypatch.setattr(main, "SYNTHESIS_CAPABILITIES_CACHE", None, raising=False)
    monkeypatch.setattr(main, "SYNTHESIS_CAPABILITIES_CACHE_TIME", 0.0, raising=False)
    monkeypatch.setattr(main, "SYNTHESIS_CAPABILITIES_LOCK", asyncio.Lock(), raising=False)

    class DiscoveredInventoryProvider:
        async def capabilities(self) -> SynthesisCapabilities:
            return SynthesisCapabilities(
                available=True,
                discovered=True,
                provider="nemotron",
                model_id="magpietts",
                voices=SYNTHESIS_VOICES,
                languages=SYNTHESIS_LANGUAGES,
                default_language="en-US",
                max_chars=SYNTHESIS_MAX_CHARS,
            )

    monkeypatch.setattr(
        main,
        "build_synthesis_providers",
        lambda: {"nemotron": DiscoveredInventoryProvider()},
    )
    return TestClient(main.app)


def create_synthesis(client: TestClient, **fields: str) -> Any:
    return client.post(
        "/api/synthesis/jobs",
        data={"text": "Hello world.", "language": "en-US", "voice": "", **fields},
    )


def test_capabilities_are_discovered_server_side_and_cached_briefly(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InventoryProvider:
        calls = 0

        async def capabilities(self) -> SynthesisCapabilities:
            self.calls += 1
            return SynthesisCapabilities(
                available=True,
                discovered=True,
                provider="nemotron",
                model_id="magpietts-multilingual",
                voices=("Sofia", "Custom Speaker"),
                languages=("en-US", "de-DE"),
                default_language="en-US",
                max_chars=10000,
            )

    provider = InventoryProvider()
    monkeypatch.setattr(main, "build_synthesis_providers", lambda: {"nemotron": provider})

    first = client.get("/api/synthesis/capabilities")
    second = client.get("/api/synthesis/capabilities")

    assert first.status_code == 200
    assert second.json() == first.json()
    assert first.json() == {
        "available": True,
        "discovered": True,
        "provider": "nemotron",
        "model_id": "magpietts-multilingual",
        "voices": ["Sofia", "Custom Speaker"],
        "languages": ["en-US", "de-DE"],
        "default_language": "en-US",
        "max_chars": 10000,
    }
    assert provider.calls == 1
    assert "secret" not in first.text.lower()
    assert "authorization" not in first.text.lower()
    assert "api_key" not in first.text.lower()


def test_capability_discovery_failure_returns_the_public_fallback_contract(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedInventoryProvider:
        async def capabilities(self) -> SynthesisCapabilities:
            raise RuntimeError("inventory unavailable")

    monkeypatch.setattr(
        main, "build_synthesis_providers", lambda: {"nemotron": FailedInventoryProvider()},
    )

    response = client.get("/api/synthesis/capabilities")

    assert response.status_code == 200
    assert response.json() == {
        "available": False,
        "discovered": False,
        "provider": "nemotron",
        "model_id": None,
        "voices": list(SYNTHESIS_VOICES),
        "languages": list(SYNTHESIS_LANGUAGES),
        "default_language": "en-US",
        "max_chars": SYNTHESIS_MAX_CHARS,
    }


def test_capabilities_are_refreshed_after_the_cache_expires(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InventoryProvider:
        calls = 0

        async def capabilities(self) -> SynthesisCapabilities:
            self.calls += 1
            return SynthesisCapabilities(
                available=True,
                discovered=True,
                provider="nemotron",
                model_id="magpietts",
                voices=("Sofia",),
                languages=("en-US",),
                default_language="en-US",
                max_chars=10000,
            )

    provider = InventoryProvider()
    monkeypatch.setattr(main, "build_synthesis_providers", lambda: {"nemotron": provider})
    clock = 100.0
    monkeypatch.setattr(main.time, "monotonic", lambda: clock)

    client.get("/api/synthesis/capabilities")
    clock += 30
    client.get("/api/synthesis/capabilities")
    assert provider.calls == 1

    clock += 31
    client.get("/api/synthesis/capabilities")

    assert provider.calls == 2


def test_health_reuses_one_inventory_request_for_synthesis_fields(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    mock_httpx: Any,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [
            {"id": "nemotron-asr", "capability": "transcription"},
            {
                "id": "magpietts-multilingual",
                "capability": "speech",
                "voices": ["Sofia"],
                "languages": ["en-US"],
            },
        ]})

    mock_httpx(handler)
    monkeypatch.setattr(main, "NEMOTRON_API_KEY", "health-secret")

    response = client.get("/health")

    assert response.status_code == 200
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert str(requests[0].url) == "http://ai01.test:8080/v1/models"
    assert requests[0].headers["authorization"] == "Bearer health-secret"
    assert response.json()["nemotron_reachable"] is True
    assert response.json()["nemotron_tts_available"] is True
    assert response.json()["nemotron_tts_model"] == "magpietts-multilingual"
    assert "health-secret" not in response.text


@pytest.mark.parametrize(
    ("inventory_response", "reachable", "tts_available", "error"),
    [
        (httpx.Response(401, json={"detail": "unauthorized"}), False, False, "API key rejected"),
        (httpx.Response(503, json={"detail": "busy"}), False, False, None),
        (httpx.Response(200, content=b"not-json"), True, False, None),
        (httpx.Response(200, json={"data": [{"id": "asr", "capability": "transcription"}]}), True, False, None),
    ],
)
def test_health_reports_reachability_separately_from_synthesis_availability(
    client: TestClient,
    mock_httpx: Any,
    inventory_response: httpx.Response,
    reachable: bool,
    tts_available: bool,
    error: str | None,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return inventory_response

    mock_httpx(handler)

    payload = client.get("/health").json()

    assert len(requests) == 1
    assert payload["nemotron_reachable"] is reachable
    assert payload["nemotron_tts_available"] is tts_available
    assert payload["nemotron_tts_model"] is None
    assert payload.get("nemotron_error") == error


def test_unreachable_inventory_is_reported_by_health(
    client: TestClient,
    mock_httpx: Any,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    mock_httpx(handler)

    payload = client.get("/health").json()

    assert payload["nemotron_reachable"] is False
    assert payload["nemotron_tts_available"] is False
    assert "no route to host" in payload["nemotron_error"]


def test_legacy_queued_transcription_counts_toward_the_transcription_cap(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "MAX_QUEUED_JOBS", 1)
    main.JOBS["legacy"] = {"status": "queued", "created_seq": 1, "provider": "nemotron"}

    assert create_synthesis(client).status_code == 202
    assert create_transcription(client).status_code == 429


def test_create_synthesis_job_returns_shareable_urls_and_polls_without_source_text(
    client: TestClient,
) -> None:
    source_text = ("Hello world. " * 20).strip()
    response = create_synthesis(client, text=f"  {source_text}  ", voice="Aria")

    assert response.status_code == 202
    created = response.json()
    job_id = created["job_id"]
    assert created == {
        "job_id": job_id,
        "job_url": f"/jobs/{job_id}",
        "status_url": f"/api/jobs/{job_id}",
    }
    assert main.SYNTHESIS_JOB_QUEUE.qsize() == 1
    assert main.NEMOTRON_JOB_QUEUE.qsize() == 0

    polling_response = client.get(created["status_url"])
    payload = polling_response.json()
    assert payload["kind"] == "synthesize"
    assert payload["provider"] == "nemotron"
    assert payload["queue_name"] == "nemotron-tts"
    assert payload["language"] == "en-US"
    assert payload["text_preview"] == source_text[:160] + "…"
    assert payload["text_chars"] == len(source_text)
    assert payload["created_at"] > 0
    assert payload["synthesis"] == {
        "voice": "Aria",
        "audio_url": f"/api/jobs/{job_id}/audio",
        "duration_seconds": None,
        "sample_rate": None,
        "byte_size": None,
        "content_type": "audio/wav",
    }
    assert source_text not in polling_response.text
    assert "text" not in payload
    assert "result_text" not in payload
    assert "options" not in payload


def test_queued_synthesis_jobs_report_their_synthesis_queue_position(
    client: TestClient,
) -> None:
    first = create_synthesis(client).json()
    second = create_synthesis(client).json()

    first_status = client.get(first["status_url"]).json()
    second_status = client.get(second["status_url"]).json()

    assert first_status["queue_name"] == "nemotron-tts"
    assert second_status["queue_name"] == "nemotron-tts"
    assert first_status["queue_position"] == 1
    assert second_status["queue_position"] == 2

    main.JOBS[first["job_id"]]["status"] = "processing"
    assert client.get(second["status_url"]).json()["queue_position"] == 1


def create_transcription(client: TestClient) -> Any:
    return client.post(
        "/api/jobs",
        files={"file": ("meeting.wav", b"RIFFfake", "audio/wav")},
        data={"provider": "nemotron", "language": "en"},
    )


@pytest.mark.parametrize(
    ("fields", "expected_detail"),
    [
        ({"text": " \n\t "}, "must not be empty"),
        ({"text": "x" * 10001}, "at most 10000 characters"),
        ({"language": "nl-NL"}, "Invalid synthesis language"),
        ({"voice": "Unknown"}, "Invalid synthesis voice"),
        ({"provider": "mistral"}, "Invalid synthesis provider"),
    ],
)
def test_invalid_synthesis_is_rejected_before_enqueue(
    client: TestClient, fields: dict[str, str], expected_detail: str,
) -> None:
    response = create_synthesis(client, **fields)

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]
    assert main.JOBS == {}
    assert main.SYNTHESIS_JOB_QUEUE.qsize() == 0


def test_discovered_custom_voice_and_language_are_accepted(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CustomInventoryProvider:
        async def capabilities(self) -> SynthesisCapabilities:
            return SynthesisCapabilities(
                available=True,
                discovered=True,
                provider="nemotron",
                model_id="custom-tts",
                voices=("Custom Speaker",),
                languages=("en-US", "nl-NL"),
                default_language="en-US",
                max_chars=10000,
            )

    monkeypatch.setattr(
        main, "build_synthesis_providers", lambda: {"nemotron": CustomInventoryProvider()},
    )

    response = create_synthesis(client, language="nl-NL", voice="Custom Speaker")

    assert response.status_code == 202
    job = main.JOBS[response.json()["job_id"]]
    assert job["language"] == "nl-NL"
    assert job["voice"] == "Custom Speaker"


def test_fallback_discovery_does_not_reject_unknown_choices(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedInventoryProvider:
        async def capabilities(self) -> SynthesisCapabilities:
            return main.fallback_synthesis_capabilities()

    monkeypatch.setattr(
        main, "build_synthesis_providers", lambda: {"nemotron": FailedInventoryProvider()},
    )

    response = create_synthesis(client, language="future-language", voice="Future Speaker")

    assert response.status_code == 202
    job = main.JOBS[response.json()["job_id"]]
    assert job["language"] == "future-language"
    assert job["voice"] == "Future Speaker"


def test_numeric_voice_index_is_rejected_even_without_discovery(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedInventoryProvider:
        async def capabilities(self) -> SynthesisCapabilities:
            return main.fallback_synthesis_capabilities()

    monkeypatch.setattr(
        main, "build_synthesis_providers", lambda: {"nemotron": FailedInventoryProvider()},
    )

    response = create_synthesis(client, language="future-language", voice="2")

    assert response.status_code == 400
    assert "name" in response.json()["detail"]
    assert "numeric" in response.json()["detail"]
    assert main.JOBS == {}


def test_unconfigured_synthesis_is_a_service_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "")

    response = create_synthesis(client)

    assert response.status_code == 503
    assert "NEMOTRON_BASE_URL" in response.json()["detail"]
    assert main.JOBS == {}


def test_transcription_cap_does_not_reject_synthesis(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "MAX_QUEUED_JOBS", 1)
    assert create_transcription(client).status_code == 202

    assert create_synthesis(client).status_code == 202
    assert create_transcription(client).status_code == 429


def test_synthesis_cap_does_not_reject_transcription(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "MAX_QUEUED_SYNTHESIS_JOBS", 1)
    assert create_synthesis(client).status_code == 202

    assert create_transcription(client).status_code == 202
    assert create_synthesis(client).status_code == 429


def completed_audio_job(client: TestClient, path: Path) -> str:
    response = create_synthesis(client, voice="Aria")
    job_id = response.json()["job_id"]
    main.JOBS[job_id].update({
        "status": "completed",
        "progress": 100,
        "audio_path": str(path),
        "audio_duration_seconds": 0.25,
        "audio_sample_rate": 8000,
        "audio_byte_size": path.stat().st_size if path.exists() else None,
    })
    return job_id


def test_completed_audio_serves_inline_or_as_attachment(client: TestClient, tmp_path: Path) -> None:
    audio = tmp_path / "artifact.wav"
    audio.write_bytes(b"RIFFaudio")
    job_id = completed_audio_job(client, audio)

    inline = client.get(f"/api/jobs/{job_id}/audio")
    download = client.get(f"/api/jobs/{job_id}/audio?download=1")

    assert inline.status_code == 200
    assert inline.content == b"RIFFaudio"
    assert inline.headers["content-type"].startswith("audio/wav")
    assert inline.headers["content-disposition"].startswith("inline;")
    assert f"speech-{job_id[:8]}.wav" in inline.headers["content-disposition"]
    assert download.status_code == 200
    assert download.headers["content-disposition"].startswith("attachment;")
    assert f"speech-{job_id[:8]}.wav" in download.headers["content-disposition"]


def test_audio_not_found_cases_are_indistinguishable(client: TestClient, tmp_path: Path) -> None:
    synthesis_id = create_synthesis(client).json()["job_id"]
    transcription_id = create_transcription(client).json()["job_id"]
    missing_id = completed_audio_job(client, tmp_path / "gone.wav")

    responses = [
        client.get("/api/jobs/unknown/audio"),
        client.get(f"/api/jobs/{synthesis_id}/audio"),
        client.get(f"/api/jobs/{transcription_id}/audio"),
        client.get(f"/api/jobs/{missing_id}/audio"),
    ]

    assert [response.status_code for response in responses] == [404, 404, 404, 404]
    assert [response.json() for response in responses] == [{"detail": "Audio not found."}] * 4
