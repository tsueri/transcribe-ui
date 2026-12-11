# Transcribe UI

Transcribe UI accepts audio and video files for queued transcription, and text for queued speech synthesis. Transcription uses a self-hosted Nemotron server or the external Mistral model; speech synthesis uses the self-hosted Nemotron server. This glossary defines the domain language shared by the application and its design discussions.

## Language

**Transcription**:
The text and optional timing or speaker information produced from an audio or video source.
_Avoid_: recognition, conversion

**Transcription Provider**:
A source of transcription: the self-hosted Nemotron server or the external Mistral model.
_Avoid_: transcription service, backend

**Transcription Job**:
A queued request to transcribe one uploaded audio or video file, with progress and a result or failure.
_Avoid_: task, upload

**Speech Synthesis**:
Audio generated from text by a Synthesis Provider.
_Avoid_: text-to-speech, TTS, voice generation, narration

**Synthesis Provider**:
A source of speech synthesis. Today the self-hosted Nemotron server.
_Avoid_: TTS service, synthesis backend

**Synthesis Job**:
A queued request to synthesize one piece of text into audio, with progress and a result or failure.
_Avoid_: TTS job, generation task

**Voice**:
A speaker identity that a Synthesis Provider renders synthesized text in.
_Avoid_: speaker, voice model
