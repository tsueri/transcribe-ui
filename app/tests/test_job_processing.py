"""Job-processing tests that inject fake Transcription Providers."""

import asyncio
import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main
from transcription import (
    ChunkCompleted,
    ChunkingStarted,
    ChunkProgressCallback,
    ChunkProgressEvent,
    ChunkStarted,
    LocalTranscriptionProvider,
    MistralTranscriptionProvider,
    NemotronTranscriptionProvider,
    TranscriptionProvider,
    TranscriptionRequest,
    TranscriptionResult,
)


class RecordingJob(dict[str, Any]):
    """Record job fields whenever progress is assigned."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.progress_history: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)
        self._record_progress()

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        if key == "progress":
            self._record_progress()

    def _record_progress(self) -> None:
        self.progress_history.append({
            "progress": self.get("progress"),
            "chunks_total": self.get("chunks_total"),
            "chunks_completed": self.get("chunks_completed"),
            "current_chunk_index": self.get("current_chunk_index"),
        })


class FakeProvider(TranscriptionProvider):
    """Scripted provider that records how job processing calls it."""

    def __init__(
        self,
        result: TranscriptionResult | None = None,
        events: tuple[ChunkProgressEvent, ...] = (),
        error: BaseException | None = None,
        job: dict[str, Any] | None = None,
    ) -> None:
        self.result = result or TranscriptionResult(text="", language="auto")
        self.events = events
        self.error = error
        self.job = job
        self.requests: list[TranscriptionRequest] = []
        self.wav_bytes: list[bytes] = []
        self.states: list[tuple[Any, ...]] = []

    async def transcribe(
        self,
        request: TranscriptionRequest,
        on_progress: ChunkProgressCallback | None = None,
    ) -> TranscriptionResult:
        self.requests.append(request)
        self.wav_bytes.append(Path(request.normalized_wav_path).read_bytes())
        self.record_state()
        for event in self.events:
            assert on_progress is not None
            on_progress(event)
            self.record_state()
        if self.error is not None:
            raise self.error
        return self.result

    def record_state(self) -> None:
        if self.job is not None:
            self.states.append((
                self.job["message"],
                self.job["progress"],
                self.job["chunks_total"],
                self.job["chunks_completed"],
                self.job["current_chunk_index"],
            ))


@pytest.fixture(autouse=True)
def isolated_jobs(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(main, "JOBS", jobs)
    return jobs


@pytest.fixture
def normalized_paths(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    paths: list[str] = []

    def fake_normalize(input_path: str, output_path: str) -> None:
        assert Path(input_path).exists()
        paths.append(output_path)
        Path(output_path).write_bytes(b"normalized audio")

    monkeypatch.setattr(main, "normalize_audio", fake_normalize)
    return paths


def make_job(input_path: Path, **overrides: Any) -> RecordingJob:
    values: dict[str, Any] = {
        "input_path": str(input_path),
        "language": "auto",
        "provider": "local",
        "status": "queued",
        "progress": 5,
        "message": "Queued",
        "chunks_total": 0,
        "chunks_completed": 0,
        "current_chunk_index": 0,
        "timestamp_granularities_effective": [],
        "want_srt": False,
        "want_vtt": False,
        "diarize": False,
        "context_bias": None,
        "context_terms": (),
        "result_text": "",
        "detected_language": None,
        "word_timestamps_data": [],
        "subtitle_segments": [],
        "error": None,
    }
    values.update(overrides)
    return RecordingJob(values)


def make_input(tmp_path: Path) -> Path:
    input_path = tmp_path / "input.mp3"
    input_path.write_bytes(b"caller owned")
    return input_path


def run_job(
    job: RecordingJob,
    local: TranscriptionProvider | None = None,
    mistral: TranscriptionProvider | None = None,
) -> None:
    main.JOBS["job-1"] = job
    providers = {
        "local": local or FakeProvider(),
        "mistral": mistral or FakeProvider(),
    }
    asyncio.run(main.process_job("job-1", providers))


def progress_states(job: RecordingJob) -> list[tuple[int, int, int, int]]:
    return [
        (
            state["progress"],
            state["chunks_total"],
            state["chunks_completed"],
            state["current_chunk_index"],
        )
        for state in job.progress_history
    ]


class TestProviderSelection:
    @pytest.mark.parametrize(
        ("provider_name", "other_name"),
        [("local", "mistral"), ("mistral", "local")],
    )
    def test_job_provider_selects_the_mapped_adapter(
        self,
        normalized_paths: list[str],
        tmp_path: Path,
        provider_name: str,
        other_name: str,
    ) -> None:
        job = make_job(make_input(tmp_path), provider=provider_name)
        providers = {"local": FakeProvider(), "mistral": FakeProvider()}
        main.JOBS["job-1"] = job

        asyncio.run(main.process_job("job-1", providers))

        assert len(providers[provider_name].requests) == 1  # type: ignore[attr-defined]
        assert providers[other_name].requests == []  # type: ignore[attr-defined]
        assert job["status"] == "completed"

    def test_unmapped_provider_fails_the_job_and_cleans_files(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        input_path = make_input(tmp_path)
        job = make_job(input_path, provider="unknown")

        run_job(job)

        assert job["status"] == "failed"
        assert job["message"] == "Failed"
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()


class TestRequestMapping:
    def test_mistral_job_options_map_into_an_immutable_request(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(
            make_input(tmp_path),
            provider="mistral",
            language="de",
            timestamp_granularities_effective=["segment", "word"],
            want_srt=True,
            diarize=True,
            context_terms=("Focused Words", "Quivello"),
        )
        mistral = FakeProvider()

        run_job(job, mistral=mistral)

        assert mistral.requests == [
            TranscriptionRequest(
                normalized_wav_path=normalized_paths[0],
                language="de",
                timestamp_granularities=("segment", "word"),
                want_subtitles=True,
                diarize=True,
                context_bias=("Focused Words", "Quivello"),
            )
        ]
        request = mistral.requests[0]
        assert isinstance(request.timestamp_granularities, tuple)
        with pytest.raises(dataclasses.FrozenInstanceError):
            request.language = "en"  # type: ignore[misc]
        assert job["timestamp_granularities_effective"] == ["segment", "word"]

    def test_vtt_alone_requests_subtitles(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path), provider="mistral", want_vtt=True)
        mistral = FakeProvider()

        run_job(job, mistral=mistral)

        assert mistral.requests[0].want_subtitles is True

    def test_local_job_maps_normalized_wav_and_language_only(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path), provider="local", language="fr")
        local = FakeProvider()

        run_job(job, local=local)

        assert local.requests == [
            TranscriptionRequest(normalized_wav_path=normalized_paths[0], language="fr")
        ]
        assert local.wav_bytes == [b"normalized audio"]


class TestProgressTranslation:
    def test_mistral_reports_transcribing_message_and_no_chunk_fields(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path), provider="mistral")
        mistral = FakeProvider(job=job)

        run_job(job, mistral=mistral)

        assert mistral.states == [("Transcribing with Mistral API", 65, 0, 0, 0)]
        assert progress_states(job) == [
            (5, 0, 0, 0),
            (20, 0, 0, 0),
            (65, 0, 0, 0),
            (100, 0, 0, 0),
        ]

    def test_single_chunk_events_set_fields_messages_and_percentages(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path))
        local = FakeProvider(
            events=(
                ChunkingStarted(total_chunks=1),
                ChunkStarted(index=1, total_chunks=1),
                ChunkCompleted(index=1, total_chunks=1),
            ),
            job=job,
        )

        run_job(job, local=local)

        assert local.states == [
            ("Normalizing audio", 65, 0, 0, 0),
            ("Normalizing audio", 65, 1, 0, 0),
            ("Transcribing chunk 1/1", 65, 1, 0, 1),
            ("Transcribing chunk 1/1", 95, 1, 1, 1),
        ]
        assert progress_states(job) == [
            (5, 0, 0, 0),
            (20, 0, 0, 0),
            (65, 0, 0, 0),
            (65, 1, 0, 1),
            (95, 1, 1, 1),
            (100, 1, 1, 1),
        ]

    @pytest.mark.parametrize(
        ("total", "start_percentages", "completion_percentages"),
        [
            (2, [65, 80], [80, 95]),
            (3, [65, 75, 85], [75, 85, 95]),
            (4, [65, 72, 80, 87], [72, 80, 87, 95]),
        ],
    )
    def test_multi_chunk_percentages(
        self,
        normalized_paths: list[str],
        tmp_path: Path,
        total: int,
        start_percentages: list[int],
        completion_percentages: list[int],
    ) -> None:
        events: list[ChunkProgressEvent] = [ChunkingStarted(total_chunks=total)]
        for index in range(1, total + 1):
            events.append(ChunkStarted(index=index, total_chunks=total))
            events.append(ChunkCompleted(index=index, total_chunks=total))
        job = make_job(make_input(tmp_path))
        local = FakeProvider(events=tuple(events), job=job)

        run_job(job, local=local)

        started = [state for state in local.states if state[0].startswith("Transcribing")]
        assert [state[0] for state in started[::2]] == [
            f"Transcribing chunk {i}/{total}" for i in range(1, total + 1)
        ]
        assert [state[1] for state in started[::2]] == start_percentages
        assert [state[1] for state in started[1::2]] == completion_percentages
        assert [state[3] for state in started[1::2]] == list(range(1, total + 1))
        assert job["chunks_total"] == total
        assert job["chunks_completed"] == total
        assert job["current_chunk_index"] == total


class TestResultMapping:
    def test_result_fields_map_into_completed_job(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        words = [{"word": "hi", "start": 0.0, "end": 0.5}]
        cues = [{"start": 0.0, "end": 0.5, "text": "hi", "speaker_id": None}]
        job = make_job(make_input(tmp_path), provider="mistral")
        mistral = FakeProvider(
            result=TranscriptionResult(
                text="hi",
                language="en",
                word_timestamps=words,
                subtitle_segments=cues,
            )
        )

        run_job(job, mistral=mistral)

        assert job["status"] == "completed"
        assert job["progress"] == 100
        assert job["message"] == "Completed"
        assert job["result_text"] == "hi"
        assert job["detected_language"] == "en"
        assert job["word_timestamps_data"] == words
        assert job["subtitle_segments"] == cues
        assert job["error"] is None

    def test_local_result_maps_text_and_language_with_empty_timing(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path))
        local = FakeProvider(result=TranscriptionResult(text="hello", language="es"))

        run_job(job, local=local)

        assert job["result_text"] == "hello"
        assert job["detected_language"] == "es"
        assert job["word_timestamps_data"] == []
        assert job["subtitle_segments"] == []


class TestFailurePropagation:
    @pytest.mark.parametrize(
        ("exception", "expected_error"),
        [
            (
                RuntimeError("  Mistral API transcription failed: denied  \n"),
                "Mistral API transcription failed: denied",
            ),
            (RuntimeError("   "), "RuntimeError('   ')"),
        ],
        ids=("stripped-provider-message", "blank-message-uses-repr"),
    )
    def test_provider_error_becomes_the_existing_failure_transition(
        self,
        normalized_paths: list[str],
        tmp_path: Path,
        exception: RuntimeError,
        expected_error: str,
    ) -> None:
        job = make_job(make_input(tmp_path), provider="mistral")

        run_job(job, mistral=FakeProvider(error=exception))

        assert job["status"] == "failed"
        assert job["progress"] == 100
        assert job["message"] == "Failed"
        assert job["error"] == expected_error
        assert job["result_text"] == ""
        assert job["detected_language"] is None
        assert job["word_timestamps_data"] == []
        assert job["subtitle_segments"] == []

    def test_failure_after_chunk_events_keeps_chunk_fields(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path))
        local = FakeProvider(
            events=(
                ChunkingStarted(total_chunks=2),
                ChunkStarted(index=1, total_chunks=2),
                ChunkCompleted(index=1, total_chunks=2),
                ChunkStarted(index=2, total_chunks=2),
            ),
            error=RuntimeError("  vLLM transcription failed: unavailable  \n"),
        )

        run_job(job, local=local)

        assert job["status"] == "failed"
        assert job["error"] == "vLLM transcription failed: unavailable"
        assert job["chunks_total"] == 2
        assert job["chunks_completed"] == 1
        assert job["current_chunk_index"] == 2
        assert progress_states(job) == [
            (5, 0, 0, 0),
            (20, 0, 0, 0),
            (65, 0, 0, 0),
            (65, 2, 0, 1),
            (80, 2, 1, 1),
            (80, 2, 1, 2),
            (100, 2, 1, 2),
        ]

    def test_normalization_failure_skips_provider_and_cleans_files(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        input_path = make_input(tmp_path)
        wav_paths: list[str] = []

        def failing_normalize(input_wav: str, output_wav: str) -> None:
            wav_paths.append(output_wav)
            raise RuntimeError("ffmpeg failed")

        monkeypatch.setattr(main, "normalize_audio", failing_normalize)
        job = make_job(input_path)
        local = FakeProvider()

        run_job(job, local=local)

        assert local.requests == []
        assert job["status"] == "failed"
        assert job["error"] == "ffmpeg failed"
        assert not input_path.exists()
        assert not Path(wav_paths[0]).exists()


class TestCallerOwnedCleanup:
    def test_success_keeps_files_during_execution_then_removes_both(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        input_path = make_input(tmp_path)
        job = make_job(input_path)
        local = FakeProvider()

        run_job(job, local=local)

        assert local.wav_bytes == [b"normalized audio"]
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None

    def test_failure_removes_both_files(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        input_path = make_input(tmp_path)
        job = make_job(input_path, provider="mistral")

        run_job(job, mistral=FakeProvider(error=RuntimeError("boom")))

        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None

    def test_cancellation_is_not_a_failure_but_still_cleans_files(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        input_path = make_input(tmp_path)
        job = make_job(input_path)
        main.JOBS["job-1"] = job
        providers = {"local": FakeProvider(error=asyncio.CancelledError())}

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(main.process_job("job-1", providers))

        assert job["status"] == "processing"
        assert job["error"] is None
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None


class TestProviderMappingPath:
    def test_production_mapping_has_exactly_the_three_adapters(self) -> None:
        providers = main.build_providers()

        assert set(providers) == {"local", "nemotron", "mistral"}
        assert isinstance(providers["local"], LocalTranscriptionProvider)
        assert isinstance(providers["nemotron"], NemotronTranscriptionProvider)
        assert isinstance(providers["mistral"], MistralTranscriptionProvider)

    def test_queue_worker_passes_its_mapping_to_job_processing(
        self, normalized_paths: list[str], tmp_path: Path
    ) -> None:
        job = make_job(make_input(tmp_path), language="it")
        main.JOBS["job-1"] = job
        local = FakeProvider(result=TranscriptionResult(text="ciao", language="it"))

        async def scenario() -> None:
            queue: asyncio.Queue[str] = asyncio.Queue()
            worker = asyncio.create_task(
                main.queue_worker(queue, {"local": local, "mistral": FakeProvider()})
            )
            queue.put_nowait("missing-job")
            queue.put_nowait("job-1")
            await queue.join()
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker

        asyncio.run(scenario())

        assert [request.language for request in local.requests] == ["it"]
        assert job["result_text"] == "ciao"

    def test_lifespan_builds_the_mapping_once_and_feeds_every_worker(
        self,
        monkeypatch: pytest.MonkeyPatch,
        normalized_paths: list[str],
        tmp_path: Path,
    ) -> None:
        local = FakeProvider(result=TranscriptionResult(text="lokal", language="de"))
        mistral = FakeProvider(result=TranscriptionResult(text="extern", language="fr"))
        nemotron = FakeProvider(result=TranscriptionResult(text="selbst", language="it"))
        local_job = make_job(make_input(tmp_path), provider="local")
        external_dir = tmp_path / "external"
        external_dir.mkdir()
        external_job = make_job(make_input(external_dir), provider="mistral")
        nemotron_dir = tmp_path / "nemotron"
        nemotron_dir.mkdir()
        nemotron_job = make_job(make_input(nemotron_dir), provider="nemotron")
        main.JOBS["local-job"] = local_job
        main.JOBS["external-job"] = external_job
        main.JOBS["nemotron-job"] = nemotron_job
        builds: list[int] = []

        def fake_build() -> dict[str, TranscriptionProvider]:
            builds.append(1)
            return {"local": local, "nemotron": nemotron, "mistral": mistral}

        monkeypatch.setattr(main, "build_providers", fake_build)

        async def scenario() -> None:
            monkeypatch.setattr(main, "LOCAL_JOB_QUEUE", asyncio.Queue())
            monkeypatch.setattr(main, "NEMOTRON_JOB_QUEUE", asyncio.Queue())
            monkeypatch.setattr(main, "EXTERNAL_JOB_QUEUE", asyncio.Queue())
            async with main.lifespan(main.app):
                main.LOCAL_JOB_QUEUE.put_nowait("local-job")
                main.NEMOTRON_JOB_QUEUE.put_nowait("nemotron-job")
                main.EXTERNAL_JOB_QUEUE.put_nowait("external-job")
                await main.LOCAL_JOB_QUEUE.join()
                await main.NEMOTRON_JOB_QUEUE.join()
                await main.EXTERNAL_JOB_QUEUE.join()
            assert main.LOCAL_WORKER_TASK.cancelled()
            assert main.NEMOTRON_WORKER_TASK.cancelled()
            assert main.EXTERNAL_WORKER_TASK.cancelled()

        asyncio.run(scenario())

        assert builds == [1]
        assert local_job["result_text"] == "lokal"
        assert external_job["result_text"] == "extern"
        assert nemotron_job["result_text"] == "selbst"
