'use strict';

const progressBar = document.getElementById('progress-bar');
const progressLabel = document.getElementById('progress-label');
const queueLabel = document.getElementById('queue-label');
const progressGranularities = document.getElementById('progress-granularities');
const jobTitle = document.getElementById('job-title');
const errorSection = document.getElementById('error-section');
const errorMessage = document.getElementById('error-message');
const resultsSection = document.getElementById('results-section');
const resultsText = document.getElementById('results-text');
const resultsFilename = document.getElementById('results-filename');
const resultsLanguage = document.getElementById('results-language');
const resultsProvider = document.getElementById('results-provider');
const resultsOptions = document.getElementById('results-options');
const resultsGranularities = document.getElementById('results-granularities');
const resultsSubtitleSource = document.getElementById('results-subtitle-source');
const timestampsPanel = document.getElementById('timestamps-panel');
const timestampsOutput = document.getElementById('timestamps-output');
const copyBtn = document.getElementById('copy-btn');
const downloadTxt = document.getElementById('download-txt');
const downloadSrt = document.getElementById('download-srt');
const downloadVtt = document.getElementById('download-vtt');
const subtitleNote = document.getElementById('subtitle-note');
const serverStatus = document.getElementById('server-status');

const jobId = window.location.pathname.split('/').filter(Boolean).pop();
let pollHandle = null;
let currentSubtitleSegments = [];
let currentJob = null;

function buildSegmentsFromWords(words) {
  const segments = [];
  for (const w of words) {
    const text = String(w.word ?? w.text ?? '').trim();
    if (!text) continue;

    const start = Number(w.start);
    const endRaw = Number(w.end);
    if (!Number.isFinite(start) || !Number.isFinite(endRaw)) continue;
    if (endRaw < start) continue;

    const end = endRaw === start ? start + 0.04 : endRaw;
    segments.push({ start, end, text });
  }
  return segments;
}

copyBtn.addEventListener('click', () => {
  navigator.clipboard.writeText(resultsText.value).catch(() => {});
});

downloadTxt.addEventListener('click', () => {
  const file = `${baseName(resultsFilename.textContent || 'transcription')}.txt`;
  const options = currentJob?.options || {};
  const provider = currentJob?.provider || '';
  const segments = Array.isArray(currentJob?.subtitle_segments) ? currentJob.subtitle_segments : [];
  const isDiarized = provider === 'mistral' && !!options.diarize && segments.length > 0;
  const content = isDiarized ? buildDiarizedTxt(segments) : resultsText.value;
  downloadFile(content, file, 'text/plain;charset=utf-8');
});

downloadSrt.addEventListener('click', () => {
  const file = `${baseName(resultsFilename.textContent || 'transcription')}.srt`;
  downloadFile(buildSrt(currentSubtitleSegments), file, 'text/plain;charset=utf-8');
});

downloadVtt.addEventListener('click', () => {
  const file = `${baseName(resultsFilename.textContent || 'transcription')}.vtt`;
  downloadFile(buildVtt(currentSubtitleSegments), file, 'text/vtt;charset=utf-8');
});

async function checkServerHealth() {
  try {
    const res = await fetch('/health');
    const data = await res.json();
    setStatus(data.vllm_reachable ? 'online' : 'offline', data.vllm_reachable ? 'vLLM online' : 'vLLM offline');
  } catch {
    setStatus('offline', 'App unreachable');
  }
}

function setStatus(state, text) {
  serverStatus.className = `status-badge ${state}`;
  serverStatus.textContent = text;
}

async function refreshJob() {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const job = await res.json();
    renderJob(job);
  } catch (e) {
    showError(e.message || 'Failed to load job.');
    stopPolling();
  }
}

function renderJob(job) {
  currentJob = job;
  jobTitle.textContent = `Job ${job.id}`;
  progressBar.style.width = `${Math.max(0, Math.min(100, job.progress || 0))}%`;
  const chunkProgress = job.chunk_progress || {};
  const chunkTotal = Number(chunkProgress.total || 0);
  const chunkCurrent = Number(chunkProgress.current || chunkProgress.completed || 0);
  const chunkSuffix = chunkTotal > 1 ? ` · chunk ${Math.max(1, chunkCurrent)}/${chunkTotal}` : '';
  progressLabel.textContent = `${job.message || job.status} (${job.progress || 0}%)${chunkSuffix}`;

  const provider = job.provider || 'local';
  const granularities = Array.isArray(job.request_timestamp_granularities)
    ? job.request_timestamp_granularities
    : [];
  if (provider === 'mistral') {
    progressGranularities.classList.remove('hidden');
    progressGranularities.textContent = `timestamp_granularities: [${granularities.join(', ')}]`;
  } else {
    progressGranularities.classList.add('hidden');
    progressGranularities.textContent = '';
  }

  if (job.queue_position) {
    const queueName = job.queue_name || job.provider || 'default';
    queueLabel.textContent = `Queue position (${queueName}): ${job.queue_position}`;
  } else if (job.status === 'processing') {
    queueLabel.textContent = 'Processing now';
  } else {
    queueLabel.textContent = '';
  }

  if (job.status === 'completed') {
    const options = job.options || {};

    resultsText.value = job.result_text || '';
    resultsFilename.textContent = job.filename || 'transcription';
    resultsLanguage.textContent = `language: ${job.language || 'auto'}`;
    resultsProvider.textContent = `provider: ${provider}`;

    if (provider === 'mistral') {
      const tsMode = options.word_timestamps ? 'word timestamps on' : 'word timestamps off';
      const diarizeMode = options.diarize ? 'diarization on' : 'diarization off';
      const biasMode = options.context_bias_enabled
        ? `context bias on (${options.context_bias_count || 0})`
        : 'context bias off';
      resultsOptions.textContent = `${tsMode}, ${diarizeMode}, ${biasMode}`;

      if (granularities.length > 0) {
        resultsGranularities.classList.remove('hidden');
        resultsGranularities.textContent = `timestamp_granularities: [${granularities.join(', ')}]`;
      } else {
        resultsGranularities.classList.add('hidden');
        resultsGranularities.textContent = 'timestamp_granularities: []';
      }
    } else {
      resultsOptions.textContent = 'local defaults';
      resultsGranularities.classList.add('hidden');
      resultsGranularities.textContent = '';
    }

    const words = Array.isArray(job.word_timestamps) ? job.word_timestamps : [];
    if (words.length > 0) {
      timestampsPanel.classList.remove('hidden');
      timestampsOutput.textContent = words
        .map(w => `${w.start ?? '?'}-${w.end ?? '?'}: ${w.word ?? w.text ?? ''}`)
        .join('\n');
    } else {
      timestampsPanel.classList.add('hidden');
      timestampsOutput.textContent = '';
    }

    const providerWantsWordSubs = provider === 'mistral' && !!options.word_timestamps;
    const subtitleSegments = Array.isArray(job.subtitle_segments) ? job.subtitle_segments : [];
    const exportSegments = (providerWantsWordSubs && words.length > 0)
      ? buildSegmentsFromWords(words)
      : subtitleSegments;
    const subtitleSource = (providerWantsWordSubs && words.length > 0)
      ? 'word_timestamps'
      : 'subtitle_segments';

    currentSubtitleSegments = exportSegments;
    const canSrt = !!options.want_srt && exportSegments.length > 0;
    const canVtt = !!options.want_vtt && exportSegments.length > 0;
    downloadSrt.classList.toggle('hidden', !canSrt);
    downloadVtt.classList.toggle('hidden', !canVtt);

    if (provider === 'mistral' && (options.want_srt || options.want_vtt)) {
      resultsSubtitleSource.classList.remove('hidden');
      resultsSubtitleSource.textContent = `subtitle source: ${subtitleSource}`;
    } else {
      resultsSubtitleSource.classList.add('hidden');
      resultsSubtitleSource.textContent = '';
    }

    if ((options.want_srt || options.want_vtt) && !(canSrt || canVtt)) {
      subtitleNote.classList.remove('hidden');
      subtitleNote.textContent = 'Timestamps unavailable for this job, subtitle exports were skipped.';
    } else {
      subtitleNote.classList.add('hidden');
      subtitleNote.textContent = '';
    }

    resultsSection.classList.remove('hidden');
    errorSection.classList.add('hidden');
    stopPolling();
  } else if (job.status === 'failed') {
    showError(job.error || 'Job failed.');
    stopPolling();
  }
}

function showError(msg) {
  errorMessage.textContent = msg;
  errorSection.classList.remove('hidden');
}

function startPolling() {
  if (pollHandle) return;
  pollHandle = setInterval(refreshJob, 2000);
}

function stopPolling() {
  if (!pollHandle) return;
  clearInterval(pollHandle);
  pollHandle = null;
}

function baseName(name) {
  return (name || 'transcription').replace(/\.[^.]+$/, '') || 'transcription';
}

function pad2(n) {
  return String(n).padStart(2, '0');
}

function pad3(n) {
  return String(n).padStart(3, '0');
}

function toSrtTime(secs) {
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = Math.floor(secs % 60);
  const ms = Math.round((secs % 1) * 1000);
  return `${pad2(h)}:${pad2(m)}:${pad2(s)},${pad3(ms)}`;
}

function toVttTime(secs) {
  return toSrtTime(secs).replace(',', '.');
}

function buildSrt(segments) {
  return segments.map((seg, i) => (
    `${i + 1}\n${toSrtTime(Number(seg.start || 0))} --> ${toSrtTime(Number(seg.end || 0))}\n${formatCueText(seg)}\n`
  )).join('\n');
}

function buildVtt(segments) {
  const body = segments.map(seg => (
    `${toVttTime(Number(seg.start || 0))} --> ${toVttTime(Number(seg.end || 0))}\n${formatCueText(seg)}\n`
  )).join('\n');
  return `WEBVTT\n\n${body}`;
}

function buildDiarizedTxt(segments) {
  return segments
    .map(seg => {
      const text = (seg.text || '').trim();
      if (!text) return '';
      const speaker = (seg.speaker_id === null || seg.speaker_id === undefined || seg.speaker_id === '')
        ? 'unknown'
        : String(seg.speaker_id);
      return `${speaker}: ${text}`;
    })
    .filter(Boolean)
    .join('\n');
}

function formatCueText(seg) {
  const text = (seg.text || '').trim();
  const speaker = seg.speaker_id;
  if (speaker === null || speaker === undefined || speaker === '') return text;
  return `${speaker}: ${text}`;
}

function downloadFile(content, name, mime) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

checkServerHealth();
setInterval(checkServerHealth, 15000);
refreshJob();
startPolling();
