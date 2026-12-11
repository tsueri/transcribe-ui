"""Regression tests for user-facing application branding."""

from html.parser import HTMLParser
from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main


REPOSITORY_URL = "https://github.com/tsueri/transcribe-ui"


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.h1 = ""
        self.links: list[tuple[str | None, str]] = []
        self._element: str | None = None
        self._href: str | None = None
        self._link_text = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"title", "h1"}:
            self._element = tag
        elif tag == "a":
            self._element = tag
            self._href = dict(attrs).get("href")
            self._link_text = ""

    def handle_data(self, data: str) -> None:
        if self._element in {"title", "h1"}:
            setattr(self, self._element, getattr(self, self._element) + data)
        elif self._element == "a":
            self._link_text += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._element == "a":
            self.links.append((self._href, self._link_text.strip()))
        if tag == self._element:
            self._element = None


def parse_page(path: str) -> PageParser:
    response = TestClient(main.app).get(path)
    assert response.status_code == 200
    parser = PageParser()
    parser.feed(response.text)
    return parser


def test_main_page_uses_transcribe_ui_branding() -> None:
    page = parse_page("/")

    assert page.title == "Transcribe UI"
    assert page.h1 == "Transcribe UI"
    assert (REPOSITORY_URL, "transcribe-ui") in page.links


def test_jobs_page_uses_contextual_title_and_repository_branding() -> None:
    page = parse_page("/jobs/example-job")

    assert page.title == "Transcription Jobs — Transcribe UI"
    assert (REPOSITORY_URL, "transcribe-ui") in page.links


def test_synthesis_page_uses_transcribe_ui_branding() -> None:
    page = parse_page("/synthesize")

    assert "Transcribe UI" in page.title
    assert page.h1 == "Transcribe UI"
    assert (REPOSITORY_URL, "transcribe-ui") in page.links


def test_main_synthesis_and_job_pages_link_both_modes() -> None:
    for path in ("/", "/synthesize", "/jobs/example-job"):
        page = parse_page(path)
        assert ("/", "Transcribe") in page.links
        assert ("/synthesize", "Synthesize") in page.links


def test_synthesis_form_uses_model_capabilities_and_explains_unavailability() -> None:
    client = TestClient(main.app)
    response = client.get("/synthesize")

    assert response.status_code == 200
    assert '<option value="" selected>Default</option>' in response.text
    assert '<option value="en-US" selected>en-US</option>' in response.text
    assert "Auto-detect" not in response.text
    assert 'id="synthesis-availability"' in response.text
    assert "server configuration" in response.text
    assert '<button id="synthesize-btn" class="btn btn-primary" type="submit" disabled>' in response.text
    assert "/static/synthesize.js?v=4" in response.text

    script = client.get("/static/synthesize.js?v=4")
    assert script.status_code == 200
    assert "/api/synthesis/capabilities" in script.text
    assert "capabilities.voices" in script.text
    assert "capabilities.languages" in script.text
    for credential in ("Authorization", "NEMOTRON_API_KEY", "api_key"):
        assert credential not in script.text


def test_transcription_results_include_a_hidden_speak_action() -> None:
    response = TestClient(main.app).get("/jobs/example-job")

    assert response.status_code == 200
    assert '<a id="speak-transcript" class="btn btn-secondary hidden">Speak this transcript</a>' in response.text
    assert "/static/jobs.js?v=17" in response.text


def test_synthesis_page_has_a_nonfatal_transcript_source_message() -> None:
    response = TestClient(main.app).get("/synthesize?from=example-job")

    assert response.status_code == 200
    assert '<p id="transcript-source-message" class="hint hidden" role="status"></p>' in response.text
    assert "/static/synthesize.js?v=4" in response.text


def test_jobs_page_has_a_separate_synthesis_result_section() -> None:
    response = TestClient(main.app).get("/jobs/example-job")

    assert response.status_code == 200
    for element_id in (
        "synthesis-section", "audio-player", "download-wav", "synthesis-preview",
        "synthesis-voice", "synthesis-language", "synthesis-duration",
        "synthesis-sample-rate", "synthesis-byte-size",
    ):
        assert f'id="{element_id}"' in response.text


def test_openapi_document_uses_transcribe_ui_title() -> None:
    response = TestClient(main.app).get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "Transcribe UI"
