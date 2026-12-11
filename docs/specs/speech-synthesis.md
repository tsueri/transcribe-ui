# Speech Synthesis Spec

## Problem Statement

Transcribe UI turns recordings into text, but there is no way to go the other way. The self-hosted Nemotron server already runs a speech-synthesis model (MagpieTTS Multilingual, verified live), so the audio capability exists on the user's own hardware and is simply unreachable from the app. A user who wants to hear a passage read aloud, produce a local voiceover, or listen to a transcript they just made has to leave the app and hand-craft API calls.

## Solution

Add a **Synthesize** mode alongside **Transcribe**. The user pastes or types text (or loads it from a `.txt`/`.md` file), picks a **Voice** and a language, and submits. A **Synthesis Job** is queued, processed on the self-hosted Nemotron server, and the job page offers an inline audio player and a WAV download. A completed **Transcription Job** gains a "Speak this transcript" action that opens the synthesis form with the transcript prefilled, closing the loop between the two halves of the app.

Everything is local: text goes to the same self-hosted server already used for transcription. Voices and languages are discovered from the server at runtime, so the UI always matches the model that is actually loaded. Synthesis has its own queue so it never waits behind a long transcription.

## User Stories

1. As a user, I want a Synthesize mode reachable from the main navigation, so that I can generate speech without learning an API.
2. As a user, I want to paste or type text into a large text area, so that I can synthesize arbitrary prose.
3. As a user, I want to load a `.txt` or `.md` file into the text area, so that I don't have to copy long documents by hand.
4. As a user, I want a live character counter with the maximum, so that I know whether my text fits before submitting.
5. As a user, I want the submit button disabled while the text is empty or over the limit, so that I can't create a job that will fail.
6. As a user, I want whitespace-only text rejected with a clear message, so that I don't get a job containing garbage noise.
7. As a user, I want a Voice selector listing the voices the server actually offers, so that I can choose how the speech sounds.
8. As a user, I want a "Default" voice option, so that I can accept the server's default speaker without choosing.
9. As a user, I want a language selector listing only the languages the loaded model supports, so that I can't pick an unsupported language.
10. As a user, I want no "auto-detect" language option for synthesis, so that I'm not offered a choice that is meaningless when generating speech.
11. As a user, I want a sensible default language, so that I can synthesize English text without touching the selector.
12. As a user, I want the Synthesize mode hidden or clearly disabled when the server has no speech model loaded, so that I don't submit jobs that cannot succeed.
13. As a user, I want a clear message when speech synthesis is unavailable, so that I know it's a server configuration issue rather than a bug.
14. As a user, I want a hint that punctuation and capitalization improve the result, so that I can get better-sounding audio.
15. As a user, I want a hint that long text can take a few minutes, so that a multi-minute job doesn't look broken.
16. As a user, I want my text sent to the self-hosted server only, so that confidential content never leaves my network.
17. As a user, I want my submission to return a shareable job URL, so that I can bookmark or share the result like a transcription job.
18. As a user, I want to see my job's queue position, so that I know how long I'll wait behind other synthesis jobs.
19. As a user, I want to see a clear "synthesizing" state, so that I know work is happening.
20. As a user, I want to see elapsed time while the job runs, so that I have feedback during a multi-minute synthesis.
21. As a user, I want an inline audio player on the finished job, so that I can listen without downloading.
22. As a user, I want a download button for the WAV file, so that I can keep or reuse the audio.
23. As a user, I want the download to have a sensible filename, so that my downloads folder isn't full of unnamed blobs.
24. As a user, I want to see the voice and language used, so that I can tell jobs apart.
25. As a user, I want to see the audio duration and file size, so that I know what I'm about to download.
26. As a user, I want to see a preview of the source text on the job page, so that I can confirm what was spoken.
27. As a user, I want failed jobs to show the server's actual error message, so that I can fix the input instead of guessing.
28. As a user, I want to leave the job page and come back later, so that long jobs don't require me to keep the tab focused.
29. As a user, I want finished audio to expire together with the job, so that old audio doesn't accumulate on the server.
30. As a user, I want a "Speak this transcript" action on a completed transcription, so that I can listen to what I just transcribed.
31. As a user, I want speaker labels stripped from a prefilled transcript, so that "speaker_1:" isn't read aloud.
32. As a user, I want a graceful message if the transcript I came from has expired, so that I understand why the text area is empty.
33. As a user, I want synthesis to proceed even while a long transcription is running, so that I'm not blocked by someone else's hour-long job.
34. As an operator, I want a separate cap on queued synthesis jobs, so that a burst of synthesis can't starve transcription submissions.
35. As an operator, I want a configurable maximum text length, so that I can bound audio size and generation time for my hardware.
36. As an operator, I want a separate synthesis timeout, so that long syntheses don't inherit transcription's very long timeout.
37. As an operator, I want the health endpoint to report whether speech synthesis is available, so that I can verify the deployment at a glance.
38. As an operator, I want documented server flags for loading the speech model, so that I can enable synthesis on my own server.
39. As an operator, I want no new application dependency, so that deployment stays simple.
40. As an operator, I want the app not to expose the server's bearer key to the browser, so that capability discovery doesn't leak credentials.
41. As a user, I want voice selection to keep working across model upgrades, so that a chosen voice doesn't silently become a different speaker.
42. As a user, I want the browser not to need the API key, so that I can use the UI on any machine that can reach the app.

## Implementation Decisions

- **Provider seam.** A new speech-synthesis provider abstraction is introduced, with a Nemotron implementation. It mirrors the existing transcription provider: a frozen request value, a frozen result value, an injectable operation for tests, and base URL / API key accepted as values or callables. File ownership stays with the job layer: the request carries a caller-owned output path, the provider writes to it and never deletes it. This is the seam a future NVIDIA TTS NIM provider would implement.
- **Target stack.** Synthesis targets NeMo-Speech.cpp's OpenAI-compatible speech endpoint, not the TTS NIM. Recorded in ADR 0001; the capability differences (no cloning, no emotion, no SSML, no watermark) are deliberate.
- **One job registry with a kind discriminator.** Transcription and synthesis jobs share the existing in-memory registry, TTL cleanup, queue cap concept, status/progress/error lifecycle, and shareable job URL. A `kind` field distinguishes them, defaulting to transcription when absent so existing records and fixtures keep working.
- **Separate synthesis queue and worker.** Synthesis has its own asyncio queue and a single worker, started and stopped with the app lifespan. One worker matches the server's serialized synthesis runtime.
- **Per-kind queue caps.** The existing cap counts only queued transcription jobs; a new cap counts only queued synthesis jobs. Neither kind can cause the other to be rejected.
- **Job record contents.** A synthesis job stores the trimmed text, its length and a short preview, the requested voice and language, the output audio path, and on completion the audio duration, sample rate, byte size and content type. Transcription-only fields are not set.
- **Serialization.** Job serialization is kind-aware. Common fields stay identical; synthesis jobs additionally expose a synthesis object with the voice, audio URL, duration, sample rate, byte size and content type, plus a text preview and character count. The full source text is never returned in polling responses. A creation timestamp is exposed so the client can display elapsed time. Queue position accounts for both kind and provider.
- **Capabilities discovery.** A read-only endpoint returns availability, the speech model id, voices, languages, a default language, and the maximum character count. It calls the server's model inventory, selects the entry whose capability is speech, and caches the result briefly. When discovery fails it reports unavailability and returns static fallback lists, flagged as not discovered. The bearer key is used only server-side.
- **Health reporting.** The existing health endpoint's model-inventory call is reused to report synthesis availability and the speech model id; no additional request is made.
- **Request to the synthesis server.** The provider sends the text, the language, and a WAV response format, plus the voice only when one was chosen. It does not send a model id, a sample rate, or a speed. Voices are always sent as names, never numeric indices, because speaker index ordering changed between model versions.
- **Validation.** Text is trimmed; empty-after-trim text is rejected (the server returns garbage audio for whitespace-only input). Over-limit text is rejected with the limit in the message. When capabilities were discovered, unknown languages and voices are rejected before a job is created; otherwise the server's own validation is the backstop and its message is surfaced.
- **Audio serving.** The finished WAV is served from its temp file through a dedicated route, inline by default for the audio player and as an attachment when a download is requested. Only completed synthesis jobs with an existing file are served; the path is taken from the job record, never from the request.
- **Artifact lifecycle.** The audio file is created when processing starts, deleted on failure, and deleted by the existing TTL sweep when the job is evicted. It is never deleted on success.
- **Progress model.** Coarse phases only: queued, synthesizing, completed/failed. The server buffers the whole response, so there are no incremental events; the client shows elapsed time instead of a fabricated percentage.
- **Synthesis form.** A new page with a text area, character counter, language and voice selectors, a client-side text-file loader, hints, and the submit button. No server upload of text files.
- **Job page.** The existing job page renders either the transcription result or a synthesis result (audio player, download, metadata, text preview) based on the job kind. Transcription-only controls are hidden for synthesis jobs.
- **Transcript handoff.** A link on completed transcription jobs opens the synthesis page with a job reference; the page fetches that job, strips line-leading speaker labels, and prefills the text area. Missing or incomplete source jobs produce a clear, non-fatal message.
- **Navigation and branding.** A small Transcribe / Synthesize navigation is added to the existing pages. Application branding is unchanged.
- **Configuration.** Three new settings: maximum synthesis characters, maximum queued synthesis jobs, and the synthesis timeout. No new Python dependencies; ffmpeg is not needed for WAV output.
- **Documentation.** README gains the synthesis feature, its settings, the new endpoints, a curl example, and the server flags needed to load a speech model. Compose passes the new settings through. Cache-busting query strings are bumped for touched assets.

## Testing Decisions

- **Test external behavior only.** Assert on HTTP responses, serialized job payloads, files on disk, and provider request/result values. Do not assert on internal helper structure, log lines, or implementation details.
- **Primary seam: the public HTTP API, with a fake Synthesis Provider injected.** This is the highest seam and covers the most behavior: create-job validation and status codes, per-kind queue caps, job record shape, kind-aware serialization, capabilities responses including cache and fallback, audio serving (inline vs attachment, not-found cases, wrong kind), TTL deletion of audio, and synthesis job processing success/failure/cleanup. It follows the existing job API and job processing tests, which already use fresh in-memory state, monkeypatched configuration, and a fake provider.
- **Secondary seam: the Synthesis Provider's public interface, with a fake transport.** Covers request mapping (voice omitted when empty, WAV response format, no model/speed/sample rate), empty and whitespace-only rejection, over-limit rejection, non-WAV or malformed response rejection, HTTP error message extraction, unreachable-server errors, output file writing, duration and sample-rate reading, and capabilities parsing (speech entry present, absent, unauthorized, malformed). This mirrors the existing Nemotron provider tests, which use an injectable operation and a mocked HTTP transport.
- **Reuse existing fixtures and patterns.** Fresh job registry and queues per test, `TestClient` without lifespan for route tests, scripted fake providers for processing, frozen-dataclass equality for request/result shapes.
- **Branding tests extended, not rewritten.** The existing title assertions must keep passing; add coverage for the new page and navigation.
- **No live-server calls in the suite.** The real Nemotron box is exercised only by a manual verification pass, never by pytest.
- **Frontend verified manually.** The form, counter, prefill, audio playback, download, and elapsed-time display are checked against the live server; no browser automation is added.
- **Behavioral coverage that matters most:** whitespace-only text rejected rather than synthesized; an unsupported language or voice rejected before enqueue when discovery succeeded; a transcription job's audio URL returning not-found; audio surviving success and disappearing with TTL; a full transcription queue not rejecting synthesis submissions.

## Out of Scope

- Voice cloning, including reference-audio upload.
- Emotion, style, or instruction-based steering of the voice.
- SSML and phoneme/say-as markup.
- Watermarking (a TTS NIM feature, not present on this stack).
- Streaming or chunked audio playback; responses are buffered end-to-end.
- MP3 or other compressed downloads; WAV only.
- Sample-rate and speech-rate controls.
- Multi-speaker dialogue synthesis.
- A second synthesis provider (NVIDIA TTS NIM), though the provider seam allows it later.
- Client-side text chunking; the server handles long-form synthesis internally.
- Job cancellation, job history/persistence, and a job listing page.
- Authentication, rate limiting, or any change to the app's security posture.
- Rebranding the application.
- Automatic text normalization of numbers and abbreviations; the server may do this, the app only hints at it.

## Further Notes

- Live measurements on the target server (MagpieTTS Multilingual, 22,050 Hz mono PCM16 WAV, 44.1 KB/s): 1,000 characters produced 59.6 s of audio in 16.8 s; 5,000 characters produced 305.5 s in 83.6 s; 10,000 characters produced 604.6 s in 180 s. Throughput is roughly 3.5× realtime on this hardware, so a maximum-length job takes about three minutes and yields about 27 MB.
- Whitespace-only input returns HTTP 200 with a short burst of noise; trimming and rejecting it client- and server-side is a correctness requirement, not polish.
- Voice order on the live box matches Magpie v2602, not the v2607 model card, and the advertised languages exclude Japanese and Chinese despite newer cards listing them. Runtime discovery is therefore load-bearing, and numeric voice indices must never be sent.
- Disk usage is bounded only by the job TTL; a full queue of maximum-length jobs can hold hundreds of megabytes of WAV.
- Whether transcription and synthesis contend on the same server is untested; the app isolates them in separate queues, but the server may still serialize work.
- The browser's character counter and the server's length check count differently for astral characters; the server-side check is authoritative.
- A detailed, file-level implementation plan accompanies this spec in the project's plan documents, and ADR 0001 records the stack decision.
