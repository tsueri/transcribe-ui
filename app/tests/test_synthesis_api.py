"""External behavior of synthesis jobs through the public HTTP API."""

import asyncio
from pathlib import Path
import sys
from typing import Any

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(main, "JOBS", {})
    for name in ("NEMOTRON_JOB_QUEUE", "EXTERNAL_JOB_QUEUE", "SYNTHESIS_JOB_QUEUE"):
        monkeypatch.setattr(main, name, asyncio.Queue())
    monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "http://ai01.test:8080/v1")
    return TestClient(main.app)


def create_synthesis(client: TestClient, **fields: str) -> Any:
    return client.post(
        "/api/synthesis/jobs",
        data={"text": "Hello world.", "language": "en-US", "voice": "", **fields},
    )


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
