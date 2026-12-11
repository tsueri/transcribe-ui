'use strict';

const progressBar = document.getElementById('progress-bar');
const progressLabel = document.getElementById('progress-label');
const queueLabel = document.getElementById('queue-label');
const elapsedLabel = document.getElementById('elapsed-label');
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
const speakTranscript = document.getElementById('speak-transcript');
const timestampsPanel = document.getElementById('timestamps-panel');
const timestampsOutput = document.getElementById('timestamps-output');
const copyBtn = document.getElementById('copy-btn');
const downloadTxt = document.getElementById('download-txt');
const downloadSrt = document.getElementById('download-srt');
const downloadVtt = document.getElementById('download-vtt');
const subtitleNote = document.getElementById('subtitle-note');
const serverStatus = document.getElementById('server-status');
const jobModeTitle = document.getElementById('job-mode-title');
const newJobLink = document.getElementById('new-job-link');
const synthesisSection = document.getElementById('synthesis-section');
const audioPlayer = document.getElementById('audio-player');
const downloadWav = document.getElementById('download-wav');
const synthesisPreview = document.getElementById('synthesis-preview');
const synthesisVoice = document.getElementById('synthesis-voice');
const synthesisLanguage = document.getElementById('synthesis-language');
const synthesisDuration = document.getElementById('synthesis-duration');
const synthesisSampleRate = document.getElementById('synthesis-sample-rate');
const synthesisByteSize = document.getElementById('synthesis-byte-size');

const jobId = window.location.pathname.split('/').filter(Boolean).pop();
let pollHandle = null;
let elapsedHandle = null;
let currentSubtitleSegments = [];
let currentJob = null;
let synthesisAvailable = false;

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
  const isDiarized = !!options.diarize && segments.length > 0;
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
    synthesisAvailable = data.nemotron_tts_available === true;
    updateSpeakTranscriptVisibility();
    if (data.nemotron_enabled) {
      setStatus(data.nemotron_reachable ? 'online' : 'offline', `Nemotron ${data.nemotron_reachable ? 'online' : 'offline'}`);
    } else if (data.mistral_api_enabled) {
      setStatus('online', 'Mistral API');
    } else {
      setStatus('offline', 'No provider configured');
    }
  } catch {
    synthesisAvailable = false;
    updateSpeakTranscriptVisibility();
    setStatus('offline', 'App unreachable');
  }
}

function updateSpeakTranscriptVisibility() {
  const canSpeak = synthesisAvailable
    && currentJob?.kind !== 'synthesize'
    && currentJob?.status === 'completed';
  speakTranscript.classList.toggle('hidden', !canSpeak);
  if (canSpeak) speakTranscript.href = `/synthesize?from=${encodeURIComponent(currentJob.id)}`;
}

function setStatus(state, text) {
  serverStatus.className = `status-badge ${state}`;
  serverStatus.textContent = text;
}

function formatElapsedTime(totalSeconds) {
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) return `${hours}h ${pad2(minutes)}m ${pad2(seconds)}s`;
  if (minutes > 0) return `${minutes}m ${pad2(seconds)}s`;
  return `${seconds}s`;
}

function stopElapsedTime() {
  if (elapsedHandle) {
    clearInterval(elapsedHandle);
    elapsedHandle = null;
  }
  elapsedLabel.classList.add('hidden');
  elapsedLabel.textContent = '';
}

function updateElapsedTime() {
  const activeSynthesis = currentJob?.kind === 'synthesize'
    && ['queued', 'processing'].includes(currentJob.status);
  const createdAt = activeSynthesis ? Number(currentJob.created_at) : NaN;
  if (!Number.isFinite(createdAt) || createdAt <= 0) {
    stopElapsedTime();
    return;
  }

  const elapsedSeconds = Math.max(0, Math.floor(Date.now() / 1000 - createdAt));
  elapsedLabel.textContent = `Elapsed: ${formatElapsedTime(elapsedSeconds)} (includes queue time)`;
  elapsedLabel.classList.remove('hidden');
}

function startElapsedTime() {
  if (elapsedHandle) return;
  elapsedHandle = setInterval(updateElapsedTime, 1000);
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
    stopElapsedTime();
  }
}

function renderJob(job) {
  currentJob = job;
  updateSpeakTranscriptVisibility();
  updateElapsedTime();
  if (job.kind === 'synthesize' && ['queued', 'processing'].includes(job.status)) {
    startElapsedTime();
  }
  const isSynthesis = job.kind === 'synthesize';
  jobModeTitle.textContent = isSynthesis ? 'Synthesis Job' : 'Transcription Job';
  newJobLink.href = isSynthesis ? '/synthesize' : '/';
  synthesisSection.classList.add('hidden');
  if (isSynthesis) resultsSection.classList.add('hidden');
  jobTitle.textContent = `Job ${job.id}`;
  progressBar.style.width = `${Math.max(0, Math.min(100, job.progress || 0))}%`;
  const chunkProgress = job.chunk_progress || {};
  const chunkTotal = Number(chunkProgress.total || 0);
  const chunkCurrent = Number(chunkProgress.current || chunkProgress.completed || 0);
  const chunkSuffix = chunkTotal > 1 ? ` · chunk ${Math.max(1, chunkCurrent)}/${chunkTotal}` : '';
  progressLabel.textContent = `${job.message || job.status} (${job.progress || 0}%)${chunkSuffix}`;

  const provider = job.provider || 'nemotron';
  const granularities = Array.isArray(job.request_timestamp_granularities)
    ? job.request_timestamp_granularities
    : [];
  progressGranularities.classList.toggle('hidden', isSynthesis);
  progressGranularities.textContent = `timestamp_granularities: [${granularities.join(', ')}]`;


  if (job.queue_position) {
    const queueName = job.queue_name || job.provider || 'default';
    queueLabel.textContent = `Queue position (${queueName}): ${job.queue_position}`;
  } else if (job.status === 'processing') {
    queueLabel.textContent = 'Processing now';
  } else {
    queueLabel.textContent = '';
  }

  if (job.status === 'completed') {
    if (isSynthesis) {
      renderSynthesisResult(job);
      errorSection.classList.add('hidden');
      stopPolling();
      return;
    }
    const options = job.options || {};

    resultsText.value = job.result_text || '';
    resultsFilename.textContent = job.filename || 'transcription';
    resultsLanguage.textContent = `language: ${job.language || 'auto'}`;
    resultsProvider.textContent = `provider: ${provider}`;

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

    const words = Array.isArray(job.word_timestamps) ? job.word_timestamps : [];
    if (words.length > 0) {
      timestampsPanel.classList.remove('hidden');
      timestampsOutput.textContent = words
        .map(w => `${w.start ?? '?'}-${w.end ?? '?'}: ${w.speaker_id ? `[${w.speaker_id}] ` : ''}${w.word ?? w.text ?? ''}`)
        .join('\n');
    } else {
      timestampsPanel.classList.add('hidden');
      timestampsOutput.textContent = '';
    }

    const subtitleSegments = Array.isArray(job.subtitle_segments) ? job.subtitle_segments : [];
    // Prefer provider-built cues (they respect speaker changes); fall back to timed words.
    const useWords = subtitleSegments.length === 0 && words.length > 0;
    const exportSegments = useWords ? buildSegmentsFromWords(words) : subtitleSegments;
    const subtitleSource = useWords ? 'word_timestamps' : 'subtitle_segments';

    currentSubtitleSegments = exportSegments;
    const canSrt = !!options.want_srt && exportSegments.length > 0;
    const canVtt = !!options.want_vtt && exportSegments.length > 0;
    downloadSrt.classList.toggle('hidden', !canSrt);
    downloadVtt.classList.toggle('hidden', !canVtt);

    if (options.want_srt || options.want_vtt) {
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

function renderSynthesisResult(job) {
  const synthesis = job.synthesis || {};
  const audioUrl = synthesis.audio_url || `/api/jobs/${jobId}/audio`;
  audioPlayer.src = audioUrl;
  downloadWav.href = `${audioUrl}?download=1`;
  synthesisPreview.textContent = job.text_preview || '';
  synthesisVoice.textContent = `voice: ${synthesis.voice || 'Default'}`;
  synthesisLanguage.textContent = `language: ${job.language || 'en-US'}`;
  synthesisDuration.textContent = `duration: ${formatDuration(synthesis.duration_seconds)}`;
  synthesisSampleRate.textContent = `sample rate: ${synthesis.sample_rate ?? '?'} Hz`;
  synthesisByteSize.textContent = `size: ${formatBytes(synthesis.byte_size)}`;
  resultsSection.classList.add('hidden');
  synthesisSection.classList.remove('hidden');
}

function formatDuration(seconds) {
  return Number.isFinite(Number(seconds)) ? `${Number(seconds).toFixed(2)} s` : '?';
}

function formatBytes(bytes) {
  const value = Number(bytes);
  if (!Number.isFinite(value)) return '?';
  if (value < 1024) return `${value} B`;
  if (value < 1048576) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1048576).toFixed(1)} MB`;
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
