"""Tests for POST /api/jobs option handling per Transcription Provider."""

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
    for name in ("NEMOTRON_JOB_QUEUE", "EXTERNAL_JOB_QUEUE"):
        monkeypatch.setattr(main, name, asyncio.Queue())
    monkeypatch.setattr(main, "MISTRAL_API_KEY", "key")
    monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "http://ai01.test:8080/v1")
    # No context manager: the lifespan (and its workers) is not started.
    return TestClient(main.app)


def post_job(client: TestClient, provider: str, **fields: str) -> Any:
    return client.post(
        "/api/jobs",
        files={"file": ("meeting.wav", b"RIFFfake", "audio/wav")},
        data={"provider": provider, "language": "de", **fields},
    )


def only_job() -> dict[str, Any]:
    (job,) = main.JOBS.values()
    return job


class TestNemotronJobs:
    def test_all_options_are_accepted_together(self, client: TestClient) -> None:
        response = post_job(
            client, "nemotron",
            word_timestamps="true", diarize="true", want_srt="true", want_vtt="true",
            context_bias_enabled="true", context_bias="Quivello, Alder Creek",
        )

        assert response.status_code == 202
        job = only_job()
        assert job["provider"] == "nemotron"
        assert job["timestamp_granularities_effective"] == ["word"]
        assert job["diarize"] is True
        assert job["context_terms"] == ("Quivello", "Alder Creek")
        assert main.NEMOTRON_JOB_QUEUE.qsize() == 1
        assert main.EXTERNAL_JOB_QUEUE.qsize() == 0

    def test_created_job_records_and_serializes_transcription_kind(self, client: TestClient) -> None:
        response = post_job(client, "nemotron")

        assert response.status_code == 202
        assert only_job()["kind"] == "transcribe"
        job_id = response.json()["job_id"]
        assert client.get(f"/api/jobs/{job_id}").json()["kind"] == "transcribe"

    def test_legacy_record_without_kind_serializes_as_transcription(self, client: TestClient) -> None:
        response = post_job(client, "nemotron")
        job_id = response.json()["job_id"]
        del only_job()["kind"]

        payload = client.get(f"/api/jobs/{job_id}").json()

        assert payload["kind"] == "transcribe"
        assert "kind" not in only_job()

    def test_diarize_alone_requests_segment_timing(self, client: TestClient) -> None:
        post_job(client, "nemotron", diarize="true")

        assert only_job()["timestamp_granularities_effective"] == ["segment"]

    def test_plain_job_requests_no_timestamps(self, client: TestClient) -> None:
        post_job(client, "nemotron")

        job = only_job()
        assert job["timestamp_granularities_effective"] == []
        assert job["context_terms"] == ()

    def test_unconfigured_server_is_rejected(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "")

        response = post_job(client, "nemotron")

        assert response.status_code == 400
        assert "not configured" in response.json()["detail"]


class TestMistralJobs:
    def test_word_timestamps_are_passed_through_for_a_model_that_supports_them(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "MISTRAL_MODEL_ID", "voxtral-mini-2602")

        response = post_job(client, "mistral", word_timestamps="true", want_srt="true")

        assert response.status_code == 202
        assert only_job()["timestamp_granularities_effective"] == ["word"]

    def test_v3_model_rejects_word_timestamps_before_the_upload_is_queued(
        self, client: TestClient
    ) -> None:
        response = post_job(client, "mistral", word_timestamps="true")

        assert response.status_code == 400
        assert "does not support word-level timestamps" in response.json()["detail"]
        assert main.JOBS == {}

    def test_word_timestamps_and_diarize_cannot_be_combined(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "MISTRAL_MODEL_ID", "voxtral-mini-2602")

        response = post_job(client, "mistral", word_timestamps="true", diarize="true")

        assert response.status_code == 400
        assert "cannot both" in response.json()["detail"]
        assert main.JOBS == {}

    def test_diarize_and_subtitles_use_segment_granularity(self, client: TestClient) -> None:
        post_job(client, "mistral", diarize="true", want_srt="true")

        job = only_job()
        assert job["timestamp_granularities_effective"] == ["segment"]
        assert main.EXTERNAL_JOB_QUEUE.qsize() == 1

    def test_context_terms_keep_their_spaces(self, client: TestClient) -> None:
        post_job(client, "mistral", context_bias_enabled="true", context_bias="Alder Creek Design,Boston")

        assert only_job()["context_terms"] == ("Alder Creek Design", "Boston")

    def test_invalid_context_is_rejected(self, client: TestClient) -> None:
        response = post_job(client, "mistral", context_bias_enabled="true", context_bias="<spk:0>")

        assert response.status_code == 400


class TestProviderSelection:
    def test_omitted_provider_prefers_nemotron(self, client: TestClient) -> None:
        response = client.post(
            "/api/jobs", files={"file": ("a.wav", b"RIFFfake", "audio/wav")}, data={"language": "de"},
        )

        assert response.status_code == 202
        assert only_job()["provider"] == "nemotron"

    def test_omitted_provider_falls_back_to_mistral(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "")

        response = client.post("/api/jobs", files={"file": ("a.wav", b"RIFFfake", "audio/wav")})

        assert response.status_code == 202
        assert only_job()["provider"] == "mistral"

    def test_no_configured_provider_is_a_service_error(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "")
        monkeypatch.setattr(main, "MISTRAL_API_KEY", "")

        response = client.post("/api/jobs", files={"file": ("a.wav", b"RIFFfake", "audio/wav")})

        assert response.status_code == 503
        assert "No transcription provider" in response.json()["detail"]

    def test_local_provider_no_longer_exists(self, client: TestClient) -> None:
        response = post_job(client, "local")

        assert response.status_code == 400
        assert main.JOBS == {}


def test_health_reports_provider_configuration(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "NEMOTRON_BASE_URL", "http://127.0.0.1:1/v1")

    data = client.get("/health").json()

    assert data["nemotron_enabled"] is True
    assert data["nemotron_reachable"] is False
    assert data["mistral_api_enabled"] is True
    assert data["mistral_word_timestamps"] is False
    assert data["providers_configured"] == ["mistral", "nemotron"]
    assert "vllm_reachable" not in data
