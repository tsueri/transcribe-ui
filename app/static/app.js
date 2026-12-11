'use strict';

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');
const fileSize = document.getElementById('file-size');
const clearFileBtn = document.getElementById('clear-file');
const languageSelect = document.getElementById('language-select');
const transcribeBtn = document.getElementById('transcribe-btn');
const btnText = document.getElementById('btn-text');
const btnSpinner = document.getElementById('btn-spinner');
const errorSection = document.getElementById('error-section');
const errorMessage = document.getElementById('error-message');
const errorDismiss = document.getElementById('error-dismiss');
const serverStatus = document.getElementById('server-status');
const providerTabs = document.getElementById('provider-tabs');
const providerDescription = document.getElementById('provider-description');
const providerOptions = document.getElementById('provider-options');
const wordTimestampsRow = document.getElementById('word-timestamps-row');
const wordTimestampsInput = document.getElementById('word-timestamps');
const diarizeInput = document.getElementById('diarize');
const contextBiasEnabledInput = document.getElementById('context-bias-enabled');
const contextBiasRow = document.getElementById('context-bias-row');
const contextBiasInput = document.getElementById('context-bias');
const contextBiasHint = document.getElementById('context-bias-hint');
const formatSrtInput = document.getElementById('format-srt');
const formatVttInput = document.getElementById('format-vtt');

let selectedFile = null;
let activeProvider = 'local';
let mistralEnabled = false;
let nemotronEnabled = false;
let mistralWordTimestamps = false;

const descriptions = {
  local: 'Local model can be used for confidential transcriptions.',
  nemotron:
    'Self-hosted Nemotron 3.5 Transcribe: speaker labels, word timestamps and context terms. '
    + 'Audio stays on your own server (up to 59 minutes per file).',
  mistral:
    'External model can be used for public information. '
    + 'Word-level timestamps and diarization cannot be used together.' + (mistralWordTimestamps ? '' : ' The configured Mistral model offers segment timestamps only.'),
};

function providerAvailable(provider) {
  if (provider === 'mistral') return mistralEnabled;
  if (provider === 'nemotron') return nemotronEnabled;
  return provider === 'local';
}

document.querySelectorAll('.source-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    const provider = tab.dataset.provider;
    if (!provider || !providerAvailable(provider)) return;
    activeProvider = provider;
    refreshProviderUi();
  });
});

async function checkServerHealth() {
  try {
    const res = await fetch('/health');
    const data = await res.json();
    mistralEnabled = !!data.mistral_api_enabled;
    nemotronEnabled = !!data.nemotron_enabled;
    mistralWordTimestamps = !!data.mistral_word_timestamps;
    const parts = [`vLLM ${data.vllm_reachable ? 'online' : 'offline'}`];
    let allOnline = !!data.vllm_reachable;
    if (nemotronEnabled) {
      parts.push(`Nemotron ${data.nemotron_reachable ? 'online' : 'offline'}`);
      allOnline = allOnline && !!data.nemotron_reachable;
    }
    setStatus(allOnline ? 'online' : 'offline', parts.join(' · '));
    refreshProviderUi();
  } catch {
    setStatus('offline', 'App unreachable');
  }
}

function setStatus(state, text) {
  serverStatus.className = `status-badge ${state}`;
  serverStatus.textContent = text;
}

function refreshProviderUi() {
  if (!providerAvailable(activeProvider)) activeProvider = 'local';

  document.querySelectorAll('.source-tab').forEach(tab => {
    const provider = tab.dataset.provider;
    const isActive = provider === activeProvider;
    tab.classList.toggle('hidden', !providerAvailable(provider));
    tab.classList.toggle('active', isActive);
    tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
  });
  providerTabs.classList.toggle('hidden', !mistralEnabled && !nemotronEnabled);

  providerOptions.classList.toggle('hidden', activeProvider === 'local');
  wordTimestampsRow.classList.toggle('hidden', activeProvider === 'mistral' && !mistralWordTimestamps);
  providerDescription.textContent = descriptions[activeProvider];
  syncExclusiveToggles();
  syncContextBiasToggle();
}

// Mistral cannot combine word-level timestamps with diarization; Nemotron can.
function syncExclusiveToggles() {
  const exclusive = activeProvider === 'mistral';
  wordTimestampsInput.disabled = exclusive && diarizeInput.checked;
  diarizeInput.disabled = exclusive && wordTimestampsInput.checked;
  if (exclusive && wordTimestampsInput.disabled) wordTimestampsInput.checked = false;
  if (exclusive && diarizeInput.disabled) diarizeInput.checked = false;
}

wordTimestampsInput.addEventListener('change', syncExclusiveToggles);
diarizeInput.addEventListener('change', syncExclusiveToggles);

function syncContextBiasToggle() {
  const contextBiasEnabled = !!contextBiasEnabledInput.checked;
  contextBiasRow.classList.toggle('hidden', !contextBiasEnabled);
  contextBiasHint.classList.toggle('hidden', !contextBiasEnabled);
}

contextBiasEnabledInput.addEventListener('change', syncContextBiasToggle);

function normalizeContextBias(raw) {
  const terms = String(raw || '')
    .split(',')
    .map(t => t.trim().replace(/\s+/g, ' '))
    .filter(Boolean);

  if (terms.length === 0) {
    throw new Error('Context bias must contain at least one term.');
  }
  if (terms.length > 100) {
    throw new Error('Context bias supports at most 100 terms.');
  }
  for (const term of terms) {
    if (term.length > 100) {
      throw new Error('Context bias terms may be at most 100 characters long.');
    }
    if (!/^[\p{L}\p{N}_ '’.&+/-]+$/u.test(term)) {
      throw new Error("Context bias terms may only contain letters (including accented), numbers, spaces and the characters ' . & + / -");
    }
  }
  return terms.join(',');
}

checkServerHealth();
refreshProviderUi();
setInterval(checkServerHealth, 15000);

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

clearFileBtn.addEventListener('click', e => {
  e.stopPropagation();
  clearFile();
});

transcribeBtn.addEventListener('click', createJob);
errorDismiss.addEventListener('click', () => errorSection.classList.add('hidden'));

function setFile(f) {
  selectedFile = f;
  fileName.textContent = f.name;
  fileSize.textContent = formatBytes(f.size);
  fileInfo.classList.remove('hidden');
  dropZone.classList.add('disabled');
  updateTranscribeBtn();
}

function clearFile() {
  selectedFile = null;
  fileInput.value = '';
  fileInfo.classList.add('hidden');
  dropZone.classList.remove('disabled');
  updateTranscribeBtn();
}

function updateTranscribeBtn() {
  transcribeBtn.disabled = !selectedFile;
}

function setBtnLoading(on) {
  transcribeBtn.disabled = on || !selectedFile;
  btnSpinner.classList.toggle('hidden', !on);
  btnText.textContent = on ? 'Creating job...' : 'Transcribe';
}

function showError(msg) {
  errorMessage.textContent = msg;
  errorSection.classList.remove('hidden');
  setBtnLoading(false);
}

async function createJob() {
  if (!selectedFile) return;
  setBtnLoading(true);

  try {
    const form = new FormData();
    form.append('file', selectedFile);
    form.append('language', (languageSelect.value || 'auto').toLowerCase());
    form.append('provider', activeProvider);

    if (activeProvider !== 'local') {
      form.append('word_timestamps', wordTimestampsInput.checked ? 'true' : 'false');
      form.append('diarize', diarizeInput.checked ? 'true' : 'false');
      form.append('context_bias_enabled', contextBiasEnabledInput.checked ? 'true' : 'false');
      if (contextBiasEnabledInput.checked) {
        const normalizedContextBias = normalizeContextBias(contextBiasInput.value);
        form.append('context_bias', normalizedContextBias);
      }
      form.append('want_srt', formatSrtInput.checked ? 'true' : 'false');
      form.append('want_vtt', formatVttInput.checked ? 'true' : 'false');
    }

    const res = await fetch('/api/jobs', {
      method: 'POST',
      body: form,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    if (!data.job_url) throw new Error('Job creation failed.');
    window.location.assign(data.job_url);
  } catch (e) {
    showError(e.message || 'Failed to create job.');
  }
}

function formatBytes(b) {
  if (b < 1024) return `${b} B`;
  if (b < 1048576) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1048576).toFixed(1)} MB`;
}
