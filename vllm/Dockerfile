ARG VLLM_DEVICE=cpu

# ── CPU stage ──────────────────────────────────────────────────────────────────
FROM ubuntu:22.04 AS base-cpu

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    curl \
    libnuma1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir uv

# Install the CPU-specific vLLM build with audio support.
RUN uv pip install --system --no-cache \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    "vllm-cpu==0.15.0" \
    "mistral_common[audio]>=1.8.1" \
    "librosa>=0.9.0"

RUN mkdir -p /root/.cache/huggingface

EXPOSE 8000

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "mistralai/Voxtral-Mini-3B-2507", \
    "--tokenizer_mode", "mistral", \
    "--config_format", "mistral", \
    "--load_format", "mistral", \
    "--host", "0.0.0.0", \
    "--port", "8000"]

# ── GPU stage ──────────────────────────────────────────────────────────────────
# Use the official vLLM image with OpenAI-compatible API.
FROM vllm/vllm-openai:v0.17.1 AS base-gpu

ENV HF_HOME=/root/.cache/huggingface

# Add audio processing extras for Voxtral transcription.
# Note: transformers is already installed by the base vLLM image at a compatible version.
RUN pip install --no-cache-dir \
    "mistral_common[audio]>=1.8.1" \
    "librosa>=0.9.0" \
    "soxr>=0.3.0" \
    "soundfile>=0.12.0"

RUN mkdir -p /root/.cache/huggingface

EXPOSE 8000

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "mistralai/Voxtral-Mini-3B-2507", \
    "--tokenizer_mode", "mistral", \
    "--config_format", "mistral", \
    "--load_format", "mistral", \
    "--host", "0.0.0.0", \
    "--port", "8000"]

# ── Final: select stage based on VLLM_DEVICE build arg ────────────────────────
FROM base-${VLLM_DEVICE} AS final
