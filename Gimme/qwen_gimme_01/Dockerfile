# Reproducible Silico H100 80GB container for QWEN-GIMME-01 (Qwen3.5-4B nested recurrence qualification).
# Base image digest pinned identically to MoralityLabAI/DataGoblin H100 runtime.
# Build from DataGoblin repo root:
#   docker build -f Gimme/qwen_gimme_01/Dockerfile -t qwen-gimme-01:v1 .
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    QWEN_GIMME_ROOT=/opt/qwen_gimme_01/Gimme/qwen_gimme_01

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip git ca-certificates coreutils bash tar gzip curl \
    && rm -rf /var/lib/apt/lists/*

# Install pinned runtime + Triton GatedDeltaNet wheel (zero custom nvcc builds).
COPY Gimme/qwen_gimme_01/requirements.lock.txt /opt/qwen_gimme_01/requirements.lock.txt
RUN python3.12 -m pip install --no-cache-dir --break-system-packages \
    -r /opt/qwen_gimme_01/requirements.lock.txt

# Bake ONLY the self-contained QWEN-GIMME-01 package (zero secrets, zero private raw traces, zero weights).
COPY Gimme/qwen_gimme_01/ /opt/qwen_gimme_01/Gimme/qwen_gimme_01/
RUN chmod +x /opt/qwen_gimme_01/Gimme/qwen_gimme_01/run.sh

# Fail-fast build-time invariant verification on CPU before any GPU allocation.
WORKDIR /opt/qwen_gimme_01/Gimme
ENV PYTHONPATH=/opt/qwen_gimme_01/Gimme
RUN python3.12 -m pytest -q qwen_gimme_01/test_qwen_gimme_01.py

ENTRYPOINT ["/opt/qwen_gimme_01/Gimme/qwen_gimme_01/run.sh"]
CMD ["--mode", "full", "--hard-h100-hours", "10.0"]
