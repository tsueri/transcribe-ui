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
    assert "/static/synthesize.js?v=3" in response.text


def test_synthesis_script_updates_validation_and_reads_text_files_locally() -> None:
    response = TestClient(main.app).get("/static/synthesize.js?v=3")

    assert response.status_code == 200
    assert "synthesisText.addEventListener('input'" in response.text
    assert "capabilities.max_chars" in response.text
    assert "synthesisText.value.trim()" in response.text
    assert "synthesizeBtn.disabled" in response.text
    assert "submitting" in response.text
    assert "synthesisAvailable" in response.text
    assert "new FileReader()" in response.text
    assert "reader.readAsText(file)" in response.text
    assert "synthesisText.value = reader.result" in response.text
    assert "reader.result.slice" not in response.text
    assert "form.append('text', text)" in response.text
    assert "form.append('file'" not in response.text
    assert "Enter some text to synthesize." in response.text
    assert "characters; the maximum is" in response.text


def test_job_page_shows_queue_position_and_creation_based_elapsed_time() -> None:
    client = TestClient(main.app)
    page = client.get("/jobs/example-job")

    assert page.status_code == 200
    assert 'id="queue-label"' in page.text
    assert 'id="elapsed-label"' in page.text
    assert "/static/jobs.js?v=16" in page.text

    script = client.get("/static/jobs.js?v=16")
    assert script.status_code == 200
    assert "job.queue_position" in script.text
    assert "job.queue_name" in script.text
    assert "currentJob.created_at" in script.text
    assert "Date.now()" in script.text
    assert "setInterval(updateElapsedTime, 1000)" in script.text
    assert "clearInterval(elapsedHandle)" in script.text
