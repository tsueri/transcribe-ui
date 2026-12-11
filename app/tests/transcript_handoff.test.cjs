'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const STATIC_DIR = path.join(__dirname, '..', 'static');

class FakeClassList {
  constructor() {
    this.names = new Set();
  }

  add(...names) {
    for (const name of names) this.names.add(name);
  }

  remove(...names) {
    for (const name of names) this.names.delete(name);
  }

  toggle(name, force) {
    const enabled = force === undefined ? !this.names.has(name) : Boolean(force);
    if (enabled) this.names.add(name);
    else this.names.delete(name);
    return enabled;
  }

  contains(name) {
    return this.names.has(name);
  }
}

class FakeElement {
  constructor(tagName = 'div') {
    this.tagName = tagName;
    this.classList = new FakeClassList();
    this.listeners = new Map();
    this.style = {};
    this.children = [];
    this.value = '';
    this.textContent = '';
    this.disabled = false;
    this.href = '';
  }

  addEventListener(type, listener) {
    this.listeners.set(type, listener);
  }

  setAttribute(name, value) {
    this[name] = value;
  }

  appendChild(child) {
    this.children.push(child);
  }

  replaceChildren() {
    this.children = [];
  }
}

function response(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  };
}

function deferred() {
  let resolve;
  const promise = new Promise(res => {
    resolve = res;
  });
  return { promise, resolve };
}

async function flush() {
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
}

function completedTranscription(id = 'source-1') {
  return {
    id,
    status: 'completed',
    progress: 100,
    message: 'Completed',
    filename: 'meeting.wav',
    provider: 'nemotron',
    language: 'en',
    result_text: 'speaker_1: Hello.',
    options: {},
    request_timestamp_granularities: [],
    word_timestamps: [],
    subtitle_segments: [],
  };
}

function loadJobsScript({ fetch, jobId = 'source-1', now = Date.now() }) {
  const elements = new Map();
  const intervals = new Map();
  const clearedIntervals = [];
  let nextInterval = 1;
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new FakeElement());
      return elements.get(id);
    },
    createElement: tagName => new FakeElement(tagName),
  };
  const context = {
    Blob,
    URL,
    Date: { now: () => now },
    clearInterval(handle) {
      clearedIntervals.push(handle);
      intervals.delete(handle);
    },
    console,
    document,
    fetch,
    navigator: { clipboard: { writeText: async () => {} } },
    setInterval(callback, milliseconds) {
      const handle = nextInterval++;
      intervals.set(handle, { callback, milliseconds });
      return handle;
    },
    window: { location: { pathname: `/jobs/${jobId}` } },
  };
  document.getElementById('speak-transcript').classList.add('hidden');
  vm.runInNewContext(fs.readFileSync(path.join(STATIC_DIR, 'jobs.js'), 'utf8'), context);
  return {
    context,
    document,
    elements,
    intervals,
    clearedIntervals,
    advanceTime(milliseconds) { now += milliseconds; },
  };
}

function loadSynthesisScript({ fetch, search = '' }) {
  const elements = new Map();
  const assignedUrls = [];
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new FakeElement());
      return elements.get(id);
    },
    createElement: tagName => new FakeElement(tagName),
  };
  class FakeFormData {
    constructor() {
      this.fields = [];
    }

    append(name, value) {
      this.fields.push([name, value]);
    }
  }
  class FakeFileReader {
    addEventListener(type, listener) {
      this[type] = listener;
    }

    readAsText(file) {
      this.result = file.contents;
      this.load();
    }
  }
  const context = {
    console,
    document,
    fetch,
    FileReader: FakeFileReader,
    FormData: FakeFormData,
    URLSearchParams,
    window: {
      location: {
        search,
        assign: url => assignedUrls.push(url),
      },
    },
  };
  document.getElementById('error-section').classList.add('hidden');
  document.getElementById('transcript-source-message').classList.add('hidden');
  vm.runInNewContext(
    fs.readFileSync(path.join(STATIC_DIR, 'synthesize.js'), 'utf8'),
    context,
  );
  return { assignedUrls, context, document, elements, FakeFormData };
}

function availableCapabilities() {
  return response(200, {
    available: true,
    discovered: true,
    model_id: 'magpietts',
    voices: ['Sofia'],
    languages: ['en-US'],
    default_language: 'en-US',
    max_chars: 10000,
  });
}

test('completed transcription action appears when delayed health reports synthesis available', async () => {
  const health = deferred();
  const job = deferred();
  const { elements } = loadJobsScript({
    fetch(url) {
      if (url === '/health') return health.promise;
      if (url === '/api/jobs/source-1') return job.promise;
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  const action = elements.get('speak-transcript');

  job.resolve(response(200, completedTranscription()));
  await flush();
  assert.equal(action.classList.contains('hidden'), true);

  health.resolve(response(200, {
    nemotron_enabled: true,
    nemotron_reachable: true,
    nemotron_tts_available: true,
  }));
  await flush();

  assert.equal(action.classList.contains('hidden'), false);
  assert.equal(action.href, '/synthesize?from=source-1');
});

test('speak action stays hidden for unavailable synthesis, incomplete jobs, and synthesis jobs', async t => {
  const cases = [
    {
      name: 'synthesis unavailable',
      available: false,
      job: completedTranscription(),
    },
    {
      name: 'transcription incomplete',
      available: true,
      job: { ...completedTranscription(), status: 'processing' },
    },
    {
      name: 'wrong job kind',
      available: true,
      job: {
        ...completedTranscription(),
        kind: 'synthesize',
        synthesis: {},
        text_preview: 'Already speech',
      },
    },
  ];

  for (const testCase of cases) {
    await t.test(testCase.name, async () => {
      const { elements } = loadJobsScript({
        async fetch(url) {
          if (url === '/health') {
            return response(200, {
              nemotron_enabled: true,
              nemotron_reachable: true,
              nemotron_tts_available: testCase.available,
            });
          }
          if (url === '/api/jobs/source-1') return response(200, testCase.job);
          throw new Error(`Unexpected fetch: ${url}`);
        },
      });
      await flush();

      assert.equal(elements.get('speak-transcript').classList.contains('hidden'), true);
    });
  }
});

test('text files load locally into the editable form without an upload request', async () => {
  const requests = [];
  const { elements } = loadSynthesisScript({
    async fetch(url) {
      requests.push(url);
      if (url === '/api/synthesis/capabilities') return availableCapabilities();
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await flush();

  const fileInput = elements.get('synthesis-file');
  fileInput.files = [{ name: 'notes.md', contents: '  Local document.  ' }];
  fileInput.listeners.get('change')();

  assert.equal(elements.get('synthesis-text').value, '  Local document.  ');
  assert.equal(elements.get('synthesis-char-counter').textContent, '19 / 10000 characters');
  assert.equal(elements.get('synthesize-btn').disabled, false);
  assert.equal(fileInput.value, '');
  assert.deepEqual(requests, ['/api/synthesis/capabilities']);
});

test('unsupported files show an error without replacing the current text', async () => {
  const { elements } = loadSynthesisScript({
    async fetch(url) {
      if (url === '/api/synthesis/capabilities') return availableCapabilities();
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await flush();

  const text = elements.get('synthesis-text');
  text.value = 'Keep this text.';
  const fileInput = elements.get('synthesis-file');
  fileInput.files = [{ name: 'recording.wav', contents: 'not text' }];
  fileInput.listeners.get('change')();

  assert.equal(text.value, 'Keep this text.');
  assert.equal(fileInput.value, '');
  assert.equal(elements.get('error-message').textContent, 'Choose a .txt or .md text file.');
  assert.equal(elements.get('error-section').classList.contains('hidden'), false);
});

test('elapsed synthesis time comes from creation time, ticks, and stops on completion', async () => {
  const now = 120000;
  let job = {
    id: 'source-1',
    kind: 'synthesize',
    status: 'processing',
    progress: 30,
    message: 'Synthesizing',
    provider: 'nemotron',
    created_at: 100,
    queue_name: 'nemotron-tts',
    synthesis: {},
  };
  const { elements, intervals, clearedIntervals, advanceTime } = loadJobsScript({
    now,
    async fetch(url) {
      if (url === '/health') return response(200, {});
      if (url === '/api/jobs/source-1') return response(200, job);
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await flush();

  const elapsed = elements.get('elapsed-label');
  assert.equal(elapsed.textContent, 'Elapsed: 20s (includes queue time)');
  const elapsedTimer = [...intervals.values()].find(timer => timer.milliseconds === 1000);
  assert.ok(elapsedTimer);

  advanceTime(5000);
  elapsedTimer.callback();
  assert.equal(elapsed.textContent, 'Elapsed: 25s (includes queue time)');

  job = { ...job, status: 'completed', progress: 100 };
  const pollTimer = [...intervals.values()].find(timer => timer.milliseconds === 2000);
  assert.ok(pollTimer);
  await pollTimer.callback();
  assert.ok(clearedIntervals.length > 0);
  assert.equal(elapsed.textContent, '');
  assert.equal(elapsed.classList.contains('hidden'), true);
});

test('character counter reflects entered whitespace while submission validation uses trimmed text', async () => {
  const { elements } = loadSynthesisScript({
    async fetch(url) {
      if (url === '/api/synthesis/capabilities') return availableCapabilities();
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await flush();

  const text = elements.get('synthesis-text');
  const counter = elements.get('synthesis-char-counter');
  const submitButton = elements.get('synthesize-btn');
  const input = text.listeners.get('input');

  text.value = '  Hello.  ';
  input();
  assert.equal(counter.textContent, '10 / 10000 characters');
  assert.equal(submitButton.disabled, false);

  text.value = ' \n\t ';
  input();
  assert.equal(counter.textContent, '4 / 10000 characters');
  assert.equal(submitButton.disabled, true);
  assert.equal(elements.get('synthesis-validation').textContent, 'Enter some text to synthesize.');
});

test('transcript prefill strips only line-leading labels and remains editable for submission', async () => {
  const requests = [];
  const { assignedUrls, elements } = loadSynthesisScript({
    search: '?from=source-1',
    async fetch(url, options) {
      requests.push({ url, options });
      if (url === '/api/synthesis/capabilities') return availableCapabilities();
      if (url === '/api/jobs/source-1') {
        return response(200, {
          ...completedTranscription(),
          result_text: [
            'speaker_1: Hello.',
            '  SPEAKER_2:\tWorld.',
            'This mentions speaker_3: inline.',
            'Alice: unchanged.',
          ].join('\n'),
        });
      }
      if (url === '/api/synthesis/jobs') {
        return response(202, { job_url: '/jobs/speech-1' });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await flush();

  const text = elements.get('synthesis-text');
  assert.equal(text.value, [
    'Hello.',
    'World.',
    'This mentions speaker_3: inline.',
    'Alice: unchanged.',
  ].join('\n'));
  assert.notEqual(text.readOnly, true);
  assert.notEqual(text.readonly, true);
  assert.equal(elements.get('synthesize-btn').disabled, false);

  text.value = 'Edited transcript.';
  const submit = elements.get('synthesis-form').listeners.get('submit');
  await submit({ preventDefault() {} });

  const creation = requests.find(request => request.url === '/api/synthesis/jobs');
  assert.ok(creation);
  assert.deepEqual(creation.options.body.fields, [
    ['text', 'Edited transcript.'],
    ['language', 'en-US'],
    ['voice', ''],
    ['provider', 'nemotron'],
  ]);
  assert.deepEqual(assignedUrls, ['/jobs/speech-1']);
});

test('missing, incomplete, and wrong-kind sources leave synthesis usable with a clear notice', async t => {
  const cases = [
    {
      name: 'missing or expired',
      source: response(404, { detail: 'Job not found' }),
      message: /missing or (has )?expired/i,
    },
    {
      name: 'incomplete',
      source: response(200, { ...completedTranscription(), status: 'processing' }),
      message: /not completed/i,
    },
    {
      name: 'wrong kind',
      source: response(200, { ...completedTranscription(), kind: 'synthesize' }),
      message: /not a transcription/i,
    },
  ];

  for (const testCase of cases) {
    await t.test(testCase.name, async () => {
      const { elements } = loadSynthesisScript({
        search: '?from=source-1',
        async fetch(url) {
          if (url === '/api/synthesis/capabilities') return availableCapabilities();
          if (url === '/api/jobs/source-1') return testCase.source;
          throw new Error(`Unexpected fetch: ${url}`);
        },
      });
      await flush();

      const notice = elements.get('transcript-source-message');
      assert.equal(notice.classList.contains('hidden'), false);
      assert.match(notice.textContent, testCase.message);
      assert.equal(elements.get('error-section').classList.contains('hidden'), true);
      assert.equal(elements.get('synthesis-text').disabled, false);
      assert.notEqual(elements.get('synthesis-text').readOnly, true);
      assert.equal(elements.get('synthesis-language').disabled, false);
      assert.equal(elements.get('synthesis-voice').disabled, false);
      assert.equal(elements.get('synthesize-btn').disabled, true);

      const text = elements.get('synthesis-text');
      text.value = 'Enter replacement text.';
      text.listeners.get('input')();
      assert.equal(elements.get('synthesize-btn').disabled, false);
    });
  }
});
