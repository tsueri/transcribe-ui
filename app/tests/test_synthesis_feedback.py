"""External page and static-asset behavior for synthesis feedback."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main


def test_synthesis_form_supports_long_documents_and_explains_processing() -> None:
    response = TestClient(main.app).get("/synthesize")

    assert response.status_code == 200
    assert 'id="synthesis-char-counter"' in response.text
    assert 'id="synthesis-validation"' in response.text
    assert 'id="synthesis-file"' in response.text
    assert 'type="file"' in response.text
    assert 'accept=".txt,.md"' in response.text
    assert "Punctuation and capitalization" in response.text
    assert "several minutes" in response.text
    assert "read locally in your browser" in response.text
    assert "only to your self-hosted Nemotron server" in response.text
    assert "/static/synthesize.js?v=5" in response.text


def test_job_page_contains_queue_and_elapsed_feedback_regions() -> None:
    response = TestClient(main.app).get("/jobs/example-job")

    assert response.status_code == 200
    assert 'id="queue-label"' in response.text
    assert 'id="elapsed-label"' in response.text
    assert "/static/jobs.js?v=17" in response.text
