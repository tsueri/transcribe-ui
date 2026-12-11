'use strict';

const synthesisForm = document.getElementById('synthesis-form');
const synthesisText = document.getElementById('synthesis-text');
const synthesisLanguage = document.getElementById('synthesis-language');
const synthesisVoice = document.getElementById('synthesis-voice');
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

function updateSubmitState() {
  synthesizeBtn.disabled = submitting || !synthesisAvailable;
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

errorDismiss.addEventListener('click', () => errorSection.classList.add('hidden'));

synthesisForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting || !synthesisAvailable) return;

  const text = synthesisText.value.trim();
  if (!text) {
    showError('Enter some text to synthesize.');
    return;
  }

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

loadCapabilities();
loadTranscriptPrefill();
