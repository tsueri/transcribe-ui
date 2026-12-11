'use strict';

const synthesisForm = document.getElementById('synthesis-form');
const synthesisText = document.getElementById('synthesis-text');
const synthesisLanguage = document.getElementById('synthesis-language');
const synthesisVoice = document.getElementById('synthesis-voice');
const synthesisCharCounter = document.getElementById('synthesis-char-counter');
const synthesisValidation = document.getElementById('synthesis-validation');
const synthesisFile = document.getElementById('synthesis-file');
const synthesisAvailability = document.getElementById('synthesis-availability');
const synthesisUnavailable = document.getElementById('synthesis-unavailable');
const synthesizeBtn = document.getElementById('synthesize-btn');
const synthesizeBtnText = document.getElementById('synthesize-btn-text');
const synthesizeSpinner = document.getElementById('synthesize-spinner');
const errorSection = document.getElementById('error-section');
const errorMessage = document.getElementById('error-message');
const errorDismiss = document.getElementById('error-dismiss');
const transcriptSourceMessage = document.getElementById('transcript-source-message');
const transcriptSourceJobId = new URLSearchParams(window.location.search).get('from');

let submitting = false;
let synthesisAvailable = false;
let synthesisMaxChars = null;

function validateText() {
  const text = synthesisText.value.trim();
  const count = synthesisText.value.length;
  let error = '';
  if (!text) {
    error = 'Enter some text to synthesize.';
  } else if (synthesisMaxChars !== null && text.length > synthesisMaxChars) {
    error = `Text is ${text.length} characters; the maximum is ${synthesisMaxChars}.`;
  }
  return { text, count, error };
}

function updateSubmitState() {
  const validation = validateText();
  const maximum = synthesisMaxChars === null ? '…' : synthesisMaxChars;
  synthesisCharCounter.textContent = `${validation.count} / ${maximum} characters`;
  synthesisValidation.textContent = validation.error;
  synthesisText.setAttribute('aria-invalid', String(
    Boolean(validation.error && synthesisText.value.length > 0),
  ));
  synthesisFile.disabled = submitting;
  synthesizeBtn.disabled = submitting || !synthesisAvailable || Boolean(validation.error);
  return validation;
}

function setSubmitting(active) {
  submitting = active;
  updateSubmitState();
  synthesizeSpinner.classList.toggle('hidden', !active);
  synthesizeBtnText.textContent = active ? 'Creating job...' : 'Synthesize';
}

function showError(message) {
  errorMessage.textContent = message;
  errorSection.classList.remove('hidden');
}

function appendOption(select, value, label) {
  const option = document.createElement('option');
  option.value = value;
  option.textContent = label;
  select.appendChild(option);
}

function populateChoices(capabilities) {
  synthesisVoice.replaceChildren();
  appendOption(synthesisVoice, '', 'Default');
  for (const voice of capabilities.voices) {
    appendOption(synthesisVoice, voice, voice);
  }

  synthesisLanguage.replaceChildren();
  for (const language of capabilities.languages) {
    appendOption(synthesisLanguage, language, language);
  }
  const defaultLanguage = capabilities.default_language || 'en-US';
  synthesisLanguage.value = capabilities.languages.includes(defaultLanguage)
    ? defaultLanguage
    : (capabilities.languages[0] || 'en-US');
}

function showUnavailable() {
  synthesisAvailable = false;
  synthesisAvailability.className = 'status-badge offline';
  synthesisAvailability.textContent = 'Speech synthesis unavailable';
  synthesisUnavailable.classList.remove('hidden');
  synthesisLanguage.disabled = true;
  synthesisVoice.disabled = true;
  updateSubmitState();
}

async function loadCapabilities() {
  try {
    const response = await fetch('/api/synthesis/capabilities');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const capabilities = await response.json();
    const maximum = Number(capabilities.max_chars);
    synthesisMaxChars = Number.isFinite(maximum) && maximum > 0 ? maximum : null;
    populateChoices(capabilities);
    if (!capabilities.available) {
      showUnavailable();
      return;
    }

    synthesisAvailable = true;
    synthesisAvailability.className = 'status-badge online';
    synthesisAvailability.textContent = `Speech model: ${capabilities.model_id}`;
    synthesisUnavailable.classList.add('hidden');
    synthesisLanguage.disabled = false;
    synthesisVoice.disabled = false;
  } catch (_error) {
    showUnavailable();
  }
  updateSubmitState();
}

function showTranscriptSourceMessage(message) {
  transcriptSourceMessage.textContent = message;
  transcriptSourceMessage.classList.remove('hidden');
}

function stripLineLeadingSpeakerLabels(text) {
  return text.replace(/^[ \t]*speaker[_ -]?\d+:[ \t]*/gim, '');
}

async function loadTranscriptPrefill() {
  if (!transcriptSourceJobId) return;

  try {
    const response = await fetch(`/api/jobs/${encodeURIComponent(transcriptSourceJobId)}`);
    if (!response.ok) {
      showTranscriptSourceMessage(response.status === 404
        ? 'The source transcript is missing or has expired. You can still enter text to synthesize.'
        : 'The source transcript could not be loaded. You can still enter text to synthesize.');
      return;
    }

    const job = await response.json();
    if (job.kind === 'synthesize') {
      showTranscriptSourceMessage('The source job is not a transcription. You can still enter text to synthesize.');
      return;
    }
    if (job.status !== 'completed') {
      showTranscriptSourceMessage('The source transcription is not completed yet. You can still enter text to synthesize.');
      return;
    }

    synthesisText.value = stripLineLeadingSpeakerLabels(job.result_text || '');
    updateSubmitState();
  } catch (_error) {
    showTranscriptSourceMessage('The source transcript could not be loaded. You can still enter text to synthesize.');
  }
}

synthesisText.addEventListener('input', () => {
  errorSection.classList.add('hidden');
  updateSubmitState();
});

synthesisFile.addEventListener('change', () => {
  const file = synthesisFile.files[0];
  if (!file) return;

  const filename = file.name.toLowerCase();
  if (!filename.endsWith('.txt') && !filename.endsWith('.md')) {
    showError('Choose a .txt or .md text file.');
    synthesisFile.value = '';
    return;
  }

  errorSection.classList.add('hidden');
  const reader = new FileReader();
  reader.addEventListener('load', () => {
    synthesisText.value = reader.result;
    synthesisFile.value = '';
    updateSubmitState();
  });
  reader.addEventListener('error', () => {
    showError('The text file could not be read. Please try again.');
    synthesisFile.value = '';
  });
  reader.readAsText(file);
});

errorDismiss.addEventListener('click', () => errorSection.classList.add('hidden'));

synthesisForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting || !synthesisAvailable) return;

  const validation = updateSubmitState();
  if (validation.error) {
    showError(validation.error);
    return;
  }
  const text = validation.text;

  setSubmitting(true);
  errorSection.classList.add('hidden');
  try {
    const form = new FormData();
    form.append('text', text);
    form.append('language', synthesisLanguage.value || 'en-US');
    form.append('voice', synthesisVoice.value || '');
    form.append('provider', 'nemotron');

    const response = await fetch('/api/synthesis/jobs', { method: 'POST', body: form });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `HTTP ${response.status}`);
    }
    const job = await response.json();
    if (!job.job_url) throw new Error('Job creation failed.');
    window.location.assign(job.job_url);
  } catch (error) {
    showError(error.message || 'Failed to create synthesis job.');
    setSubmitting(false);
  }
});

updateSubmitState();
loadCapabilities();
loadTranscriptPrefill();
