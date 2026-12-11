"""Synthesis job processing with fake Synthesis Providers."""

import asyncio
from pathlib import Path
import sys
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main
from synthesis import (
    NemotronSynthesisProvider,
    SynthesisProvider,
    SynthesisRequest,
    SynthesisResult,
)


class FakeSynthesisProvider(SynthesisProvider):
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.requests: list[SynthesisRequest] = []
        self.states: list[tuple[str, int]] = []

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.requests.append(request)
        job = main.JOBS["synthesis-1"]
        self.states.append((job["message"], job["progress"]))
        Path(request.output_wav_path).write_bytes(b"RIFFsynthesized")
        if self.error:
            raise self.error
        return SynthesisResult(1.25, 22050, 12345)


@pytest.fixture(autouse=True)
def isolated_jobs(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(main, "JOBS", jobs)
    return jobs


def make_job(**overrides: Any) -> dict[str, Any]:
    job = {
        "kind": "synthesize",
        "status": "queued",
        "progress": 5,
        "message": "Queued",
        "provider": "nemotron",
        "language": "en-US",
        "voice": "Aria",
        "text": "Hello world.",
        "audio_path": None,
        "audio_duration_seconds": None,
        "audio_sample_rate": None,
        "audio_byte_size": None,
        "audio_content_type": "audio/wav",
        "error": None,
    }
    job.update(overrides)
    return job


def run_job(provider: SynthesisProvider) -> dict[str, Any]:
    job = make_job()
    main.JOBS["synthesis-1"] = job
    asyncio.run(main.process_synthesis_job("synthesis-1", {"nemotron": provider}))
    return job


def test_success_maps_request_metadata_and_keeps_completed_wav() -> None:
    provider = FakeSynthesisProvider()

    job = run_job(provider)

    assert provider.requests == [SynthesisRequest(
        text="Hello world.",
        language="en-US",
        voice="Aria",
        output_wav_path=job["audio_path"],
    )]
    assert provider.states == [("Synthesizing with Nemotron", 30)]
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["message"] == "Completed"
    assert job["audio_duration_seconds"] == 1.25
    assert job["audio_sample_rate"] == 22050
    assert job["audio_byte_size"] == 12345
    assert Path(job["audio_path"]).read_bytes() == b"RIFFsynthesized"
    Path(job["audio_path"]).unlink()


def test_failure_surfaces_provider_error_and_deletes_partial_wav() -> None:
    provider = FakeSynthesisProvider(RuntimeError("  Nemotron synthesis failed: denied  \n"))

    job = run_job(provider)

    assert job["status"] == "failed"
    assert job["progress"] == 100
    assert job["message"] == "Failed"
    assert job["error"] == "Nemotron synthesis failed: denied"
    assert not Path(job["audio_path"]).exists()
    assert job["audio_duration_seconds"] is None


def test_cancellation_is_not_a_failure_and_still_deletes_partial_wav() -> None:
    provider = FakeSynthesisProvider(asyncio.CancelledError())
    job = make_job()
    main.JOBS["synthesis-1"] = job

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.process_synthesis_job("synthesis-1", {"nemotron": provider}))

    assert job["status"] == "processing"
    assert job["error"] is None
    assert not Path(job["audio_path"]).exists()


def test_production_synthesis_mapping_has_the_nemotron_adapter() -> None:
    providers = main.build_synthesis_providers()

    assert set(providers) == {"nemotron"}
    assert isinstance(providers["nemotron"], NemotronSynthesisProvider)


def test_lifespan_runs_an_independent_synthesis_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeSynthesisProvider()
    job = make_job()
    main.JOBS["synthesis-1"] = job
    builds = 0

    def fake_build() -> dict[str, SynthesisProvider]:
        nonlocal builds
        builds += 1
        return {"nemotron": provider}

    monkeypatch.setattr(main, "build_synthesis_providers", fake_build)

    async def scenario() -> None:
        monkeypatch.setattr(main, "NEMOTRON_JOB_QUEUE", asyncio.Queue())
        monkeypatch.setattr(main, "EXTERNAL_JOB_QUEUE", asyncio.Queue())
        monkeypatch.setattr(main, "SYNTHESIS_JOB_QUEUE", asyncio.Queue())
        async with main.lifespan(main.app):
            main.SYNTHESIS_JOB_QUEUE.put_nowait("synthesis-1")
            await main.SYNTHESIS_JOB_QUEUE.join()
        assert main.SYNTHESIS_WORKER_TASK.cancelled()

    asyncio.run(scenario())

    assert builds == 1
    assert job["status"] == "completed"
    Path(job["audio_path"]).unlink()


def test_ttl_eviction_deletes_audio_but_does_not_expire_active_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    expired_audio = tmp_path / "expired.wav"
    active_audio = tmp_path / "active.wav"
    expired_audio.write_bytes(b"RIFFold")
    active_audio.write_bytes(b"RIFFactive")
    main.JOBS["expired"] = make_job(
        status="completed", created_at=0, audio_path=str(expired_audio),
    )
    main.JOBS["active"] = make_job(
        status="processing", created_at=0, audio_path=str(active_audio),
    )
    sleeps = 0

    async def one_sweep_then_stop(_seconds: float) -> None:
        nonlocal sleeps
        sleeps += 1
        if sleeps > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(main.asyncio, "sleep", one_sweep_then_stop)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.job_ttl_cleanup())

    assert "expired" not in main.JOBS
    assert not expired_audio.exists()
    assert main.JOBS["active"]["status"] == "processing"
    assert active_audio.exists()
