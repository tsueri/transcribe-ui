"""Characterization tests for current transcription provider execution."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main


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
            "status": self.get("status"),
            "progress": self.get("progress"),
            "message": self.get("message"),
            "chunks_total": self.get("chunks_total"),
            "chunks_completed": self.get("chunks_completed"),
            "current_chunk_index": self.get("current_chunk_index"),
        })


@pytest.fixture(autouse=True)
def isolated_jobs(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(main, "JOBS", jobs)
    return jobs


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
        "result_text": "",
        "detected_language": None,
        "word_timestamps_data": [],
        "subtitle_segments": [],
        "error": None,
    }
    values.update(overrides)
    return RecordingJob(values)


def run_job(job: RecordingJob) -> None:
    main.JOBS["job-1"] = job
    asyncio.run(main.process_job("job-1"))


def stub_normalization(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    normalized_paths: list[str] = []

    def fake_normalize(input_path: str, output_path: str) -> None:
        assert Path(input_path).exists()
        normalized_paths.append(output_path)
        Path(output_path).write_bytes(b"normalized audio")

    monkeypatch.setattr(main, "normalize_audio", fake_normalize)
    return normalized_paths


def progress_states(job: RecordingJob) -> list[tuple[Any, ...]]:
    keys = (
        "progress",
        "chunks_total",
        "chunks_completed",
        "current_chunk_index",
    )
    return [tuple(state[key] for key in keys) for state in job.progress_history]


class TestLocalProviderCharacterization:
    def test_single_chunk_uses_normalized_audio_and_preserves_progress(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        input_path = tmp_path / "input.mp3"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        monkeypatch.setattr(main, "wav_duration_seconds", lambda path: 30.0)
        monkeypatch.setattr(main, "LOCAL_CHUNK_SECONDS", 480)
        transcription_calls: list[tuple[str, str, bytes]] = []
        transcription_states: list[tuple[Any, ...]] = []

        def unexpected_extraction(*args: Any) -> None:
            raise AssertionError("single-chunk audio must not be extracted")

        async def fake_transcribe(wav_path: str, language: str) -> dict[str, Any]:
            transcription_calls.append((wav_path, language, Path(wav_path).read_bytes()))
            transcription_states.append((
                job["message"],
                job["progress"],
                job["chunks_total"],
                job["chunks_completed"],
                job["current_chunk_index"],
            ))
            return {"text": "  hello world  ", "language": "en", "word_timestamps": []}

        monkeypatch.setattr(main, "extract_wav_chunk", unexpected_extraction)
        monkeypatch.setattr(main, "transcribe_local_wav", fake_transcribe)
        job = make_job(input_path)

        run_job(job)

        assert len(normalized_paths) == 1
        assert transcription_calls == [
            (normalized_paths[0], "auto", b"normalized audio")
        ]
        assert job["status"] == "completed"
        assert job["result_text"] == "hello world"
        assert job["detected_language"] == "en"
        assert job["word_timestamps_data"] == []
        assert job["subtitle_segments"] == []
        assert transcription_states == [
            ("Transcribing chunk 1/1", 65, 1, 0, 1)
        ]
        assert progress_states(job) == [
            (5, 0, 0, 0),
            (20, 0, 0, 0),
            (65, 0, 0, 0),
            (65, 1, 0, 1),
            (95, 1, 1, 1),
            (100, 1, 1, 1),
        ]
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None

    def test_multiple_chunks_extract_in_order_merge_overlap_and_select_language(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        input_path = tmp_path / "input.wav"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        monkeypatch.setattr(main, "wav_duration_seconds", lambda path: 20.0)
        monkeypatch.setattr(main, "LOCAL_CHUNK_SECONDS", 10)
        operation_order: list[tuple[str, str]] = []
        extraction_calls: list[tuple[str, str, float, float]] = []
        chunk_paths: list[str] = []
        transcription_states: list[tuple[Any, ...]] = []
        results = iter([
            {"text": " alpha beta gamma delta epsilon ", "language": ""},
            {"text": "gamma delta epsilon zeta eta", "language": "de"},
            {"text": "epsilon zeta eta theta iota", "language": "fr"},
        ])
        job = make_job(input_path, language="auto")

        def fake_extract(
            input_wav: str,
            output_wav: str,
            start_s: float,
            end_s: float,
        ) -> None:
            operation_order.append(("extract", Path(output_wav).name))
            extraction_calls.append((input_wav, output_wav, start_s, end_s))
            chunk_paths.append(output_wav)
            Path(output_wav).write_bytes(f"chunk {len(chunk_paths)}".encode())

        async def fake_transcribe(wav_path: str, language: str) -> dict[str, Any]:
            operation_order.append(("transcribe", Path(wav_path).name))
            assert Path(wav_path).exists()
            transcription_states.append((
                job["message"],
                job["progress"],
                job["chunks_total"],
                job["chunks_completed"],
                job["current_chunk_index"],
                language,
            ))
            return next(results)

        monkeypatch.setattr(main, "extract_wav_chunk", fake_extract)
        monkeypatch.setattr(main, "transcribe_local_wav", fake_transcribe)

        run_job(job)

        assert len(normalized_paths) == 1
        assert len(chunk_paths) == 3
        assert extraction_calls == [
            (normalized_paths[0], chunk_paths[0], 0.0, 10.0),
            (normalized_paths[0], chunk_paths[1], 5.0, 15.0),
            (normalized_paths[0], chunk_paths[2], 10.0, 20.0),
        ]
        assert operation_order == [
            ("extract", Path(chunk_paths[0]).name),
            ("transcribe", Path(chunk_paths[0]).name),
            ("extract", Path(chunk_paths[1]).name),
            ("transcribe", Path(chunk_paths[1]).name),
            ("extract", Path(chunk_paths[2]).name),
            ("transcribe", Path(chunk_paths[2]).name),
        ]
        assert transcription_states == [
            ("Transcribing chunk 1/3", 65, 3, 0, 1, "auto"),
            ("Transcribing chunk 2/3", 75, 3, 1, 2, "auto"),
            ("Transcribing chunk 3/3", 85, 3, 2, 3, "auto"),
        ]
        assert progress_states(job) == [
            (5, 0, 0, 0),
            (20, 0, 0, 0),
            (65, 0, 0, 0),
            (65, 3, 0, 1),
            (75, 3, 1, 1),
            (75, 3, 1, 2),
            (85, 3, 2, 2),
            (85, 3, 2, 3),
            (95, 3, 3, 3),
            (100, 3, 3, 3),
        ]
        assert job["status"] == "completed"
        assert job["result_text"] == (
            "alpha beta gamma delta epsilon zeta eta theta iota"
        )
        assert job["detected_language"] == "de"
        assert all(not Path(path).exists() for path in chunk_paths)
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None

    def test_failed_chunk_cleans_all_files_and_preserves_failure_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        input_path = tmp_path / "input.ogg"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        monkeypatch.setattr(main, "wav_duration_seconds", lambda path: 15.0)
        monkeypatch.setattr(main, "LOCAL_CHUNK_SECONDS", 10)
        chunk_paths: list[str] = []
        transcribe_count = 0

        def fake_extract(
            input_wav: str,
            output_wav: str,
            start_s: float,
            end_s: float,
        ) -> None:
            chunk_paths.append(output_wav)
            Path(output_wav).write_bytes(b"chunk")

        async def fake_transcribe(wav_path: str, language: str) -> dict[str, Any]:
            nonlocal transcribe_count
            transcribe_count += 1
            if transcribe_count == 2:
                raise RuntimeError("  vLLM transcription failed: unavailable  \n")
            return {"text": "first chunk", "language": "en"}

        monkeypatch.setattr(main, "extract_wav_chunk", fake_extract)
        monkeypatch.setattr(main, "transcribe_local_wav", fake_transcribe)
        job = make_job(input_path)

        run_job(job)

        assert transcribe_count == 2
        assert job["status"] == "failed"
        assert job["progress"] == 100
        assert job["message"] == "Failed"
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
        assert len(chunk_paths) == 2
        assert all(not Path(path).exists() for path in chunk_paths)
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None


class TestMistralOperationCharacterization:
    def test_word_granularity_maps_options_and_derives_requested_subtitles(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "audio.wav"
        wav_path.write_bytes(b"wav")
        monkeypatch.setattr(main, "mistral_api_enabled", lambda: True)
        operation_calls: list[tuple[Any, ...]] = []
        words = [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
        ]

        def fake_operation(*args: Any) -> dict[str, Any]:
            operation_calls.append(args)
            return {
                "text": "  Primary text  ",
                "language": "fr",
                "segments": [{"words": words}],
            }

        monkeypatch.setattr(main, "_transcribe_mistral_wav_sync", fake_operation)

        result = asyncio.run(main.transcribe_mistral_wav(
            str(wav_path),
            "de",
            ["segment", "word"],
            True,
            True,
            "New_York,Boston",
        ))

        assert operation_calls == [
            (str(wav_path), "de", ["word"], True, "New_York,Boston")
        ]
        assert result == {
            "text": "Primary text",
            "language": "fr",
            "word_timestamps": words,
            "subtitle_segments": [
                {"start": 0.0, "end": 1.0, "text": "Hello world"}
            ],
        }

    def test_segment_granularity_maps_result_and_requested_language_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "audio.wav"
        wav_path.write_bytes(b"wav")
        monkeypatch.setattr(main, "mistral_api_enabled", lambda: True)
        operation_calls: list[tuple[Any, ...]] = []

        def fake_operation(*args: Any) -> dict[str, Any]:
            operation_calls.append(args)
            return {
                "text": " Segment text ",
                "language": None,
                "segments": [
                    {
                        "text": " A cue ",
                        "start": "1.0",
                        "end": "2.5",
                        "speaker_id": "speaker-1",
                    }
                ],
            }

        monkeypatch.setattr(main, "_transcribe_mistral_wav_sync", fake_operation)

        result = asyncio.run(main.transcribe_mistral_wav(
            str(wav_path),
            "auto",
            ["segment"],
            False,
            False,
            None,
        ))

        assert operation_calls == [
            (str(wav_path), "auto", ["segment"], False, None)
        ]
        assert result == {
            "text": "Segment text",
            "language": "auto",
            "word_timestamps": [],
            "subtitle_segments": [
                {
                    "start": 1.0,
                    "end": 2.5,
                    "text": "A cue",
                    "speaker_id": "speaker-1",
                }
            ],
        }


class TestMistralJobCharacterization:
    def test_successful_segment_fallback_preserves_primary_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        input_path = tmp_path / "input.m4a"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        primary_words = [{"word": "primary", "start": 0.0, "end": 0.5}]
        fallback_cues = [{"start": 0.0, "end": 1.0, "text": "Fallback cue"}]
        operation_calls: list[tuple[Any, ...]] = []
        operation_states: list[tuple[Any, ...]] = []
        job = make_job(
            input_path,
            provider="mistral",
            language="de",
            timestamp_granularities_effective=["word"],
            want_srt=True,
            diarize=True,
            context_bias="Focused_Words",
        )

        async def fake_transcribe(*args: Any) -> dict[str, Any]:
            operation_calls.append(args)
            operation_states.append((job["status"], job["progress"], job["message"]))
            if len(operation_calls) == 1:
                return {
                    "text": "Primary text",
                    "language": "en",
                    "word_timestamps": primary_words,
                    "subtitle_segments": [],
                }
            return {
                "text": "ignored fallback text",
                "language": "ignored fallback language",
                "word_timestamps": [{"word": "ignored"}],
                "subtitle_segments": fallback_cues,
            }

        monkeypatch.setattr(main, "transcribe_mistral_wav", fake_transcribe)

        run_job(job)

        assert len(normalized_paths) == 1
        assert operation_calls == [
            (
                normalized_paths[0],
                "de",
                ["word"],
                True,
                True,
                "Focused_Words",
            ),
            (
                normalized_paths[0],
                "de",
                ["segment"],
                True,
                True,
                "Focused_Words",
            ),
        ]
        assert operation_states == [
            ("processing", 65, "Transcribing with Mistral API"),
            ("processing", 65, "Transcribing with Mistral API"),
        ]
        assert job["status"] == "completed"
        assert job["progress"] == 100
        assert job["message"] == "Completed"
        assert job["result_text"] == "Primary text"
        assert job["detected_language"] == "en"
        assert job["word_timestamps_data"] == primary_words
        assert job["subtitle_segments"] == fallback_cues
        assert job["chunks_total"] == 0
        assert job["chunks_completed"] == 0
        assert job["current_chunk_index"] == 0
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None

    def test_failed_segment_fallback_is_non_fatal(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        input_path = tmp_path / "input.wav"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        primary_words = [{"word": "kept", "start": 1.0, "end": 1.5}]
        operation_count = 0
        job = make_job(
            input_path,
            provider="mistral",
            language="es",
            timestamp_granularities_effective=["word"],
            want_vtt=True,
        )

        async def fake_transcribe(*args: Any) -> dict[str, Any]:
            nonlocal operation_count
            operation_count += 1
            if operation_count == 2:
                raise RuntimeError("segment service unavailable")
            return {
                "text": "Kept primary text",
                "language": "es",
                "word_timestamps": primary_words,
                "subtitle_segments": [],
            }

        monkeypatch.setattr(main, "transcribe_mistral_wav", fake_transcribe)

        run_job(job)

        assert operation_count == 2
        assert job["status"] == "completed"
        assert job["progress"] == 100
        assert job["message"] == "Completed"
        assert job["error"] is None
        assert job["result_text"] == "Kept primary text"
        assert job["detected_language"] == "es"
        assert job["word_timestamps_data"] == primary_words
        assert job["subtitle_segments"] == []
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None

    @pytest.mark.parametrize(
        ("effective", "want_srt", "want_vtt", "primary_cues"),
        [
            ([], False, False, []),
            (
                ["word"],
                True,
                False,
                [{"start": 0.0, "end": 1.0, "text": "Existing cue"}],
            ),
            (["segment"], False, True, []),
        ],
        ids=("subtitles-not-requested", "cues-already-present", "segment-already-effective"),
    )
    def test_secondary_segment_fallback_conditions(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        effective: list[str],
        want_srt: bool,
        want_vtt: bool,
        primary_cues: list[dict[str, Any]],
    ) -> None:
        input_path = tmp_path / "input.wav"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        operation_calls: list[tuple[Any, ...]] = []
        job = make_job(
            input_path,
            provider="mistral",
            timestamp_granularities_effective=effective,
            want_srt=want_srt,
            want_vtt=want_vtt,
        )

        async def fake_transcribe(*args: Any) -> dict[str, Any]:
            operation_calls.append(args)
            return {
                "text": "Primary",
                "language": "auto",
                "word_timestamps": [],
                "subtitle_segments": primary_cues,
            }

        monkeypatch.setattr(main, "transcribe_mistral_wav", fake_transcribe)

        run_job(job)

        assert operation_calls == [
            (
                normalized_paths[0],
                "auto",
                effective,
                want_srt or want_vtt,
                False,
                None,
            )
        ]
        assert job["status"] == "completed"
        assert job["subtitle_segments"] == primary_cues
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()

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
    def test_primary_failure_sets_error_and_never_attempts_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        exception: RuntimeError,
        expected_error: str,
    ) -> None:
        input_path = tmp_path / "input.flac"
        input_path.write_bytes(b"caller owned")
        normalized_paths = stub_normalization(monkeypatch)
        operation_count = 0
        job = make_job(
            input_path,
            provider="mistral",
            timestamp_granularities_effective=["word"],
            want_srt=True,
        )

        async def fake_transcribe(*args: Any) -> dict[str, Any]:
            nonlocal operation_count
            operation_count += 1
            raise exception

        monkeypatch.setattr(main, "transcribe_mistral_wav", fake_transcribe)

        run_job(job)

        assert operation_count == 1
        assert job["status"] == "failed"
        assert job["progress"] == 100
        assert job["message"] == "Failed"
        assert job["error"] == expected_error
        assert job["result_text"] == ""
        assert job["detected_language"] is None
        assert job["word_timestamps_data"] == []
        assert job["subtitle_segments"] == []
        assert not input_path.exists()
        assert not Path(normalized_paths[0]).exists()
        assert job["input_path"] is None
