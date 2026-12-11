'use strict';

const synthesisForm = document.getElementById('synthesis-form');
const synthesisText = document.getElementById('synthesis-text');
const synthesisLanguage = document.getElementById('synthesis-language');
const synthesisVoice = document.getElementById('synthesis-voice');
const synthesizeBtn = document.getElementById('synthesize-btn');
const synthesizeBtnText = document.getElementById('synthesize-btn-text');
const synthesizeSpinner = document.getElementById('synthesize-spinner');
const errorSection = document.getElementById('error-section');
const errorMessage = document.getElementById('error-message');
const errorDismiss = document.getElementById('error-dismiss');

let submitting = false;

function setSubmitting(active) {
  submitting = active;
  synthesizeBtn.disabled = active;
  synthesizeSpinner.classList.toggle('hidden', !active);
  synthesizeBtnText.textContent = active ? 'Creating job...' : 'Synthesize';
}

function showError(message) {
  errorMessage.textContent = message;
  errorSection.classList.remove('hidden');
}

errorDismiss.addEventListener('click', () => errorSection.classList.add('hidden'));

synthesisForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting) return;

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
