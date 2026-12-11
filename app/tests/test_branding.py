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


def test_openapi_document_uses_transcribe_ui_title() -> None:
    response = TestClient(main.app).get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "Transcribe UI"
