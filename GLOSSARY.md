# Voxtral UI

Voxtral UI accepts audio and video files for queued transcription using a local vLLM model, a self-hosted Nemotron server, or the external Mistral model. This glossary defines the domain language shared by the application and its design discussions.

## Language

**Transcription**:
The text and optional timing or speaker information produced from an audio or video source.
_Avoid_: recognition, conversion

**Transcription Provider**:
A source of transcription: the local vLLM model, the self-hosted Nemotron server, or the external Mistral model.
_Avoid_: transcription service, backend

**Transcription Job**:
A queued request to transcribe one uploaded audio or video file, with progress and a result or failure.
_Avoid_: task, upload
