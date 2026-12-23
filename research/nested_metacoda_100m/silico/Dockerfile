# Reproducible Silico GPU image for the 7-Arm Nested Meta-Coda 100M Tournament (60M shard / ~step 209).
# Immutable CUDA 12.6.3 Ubuntu 24.04 runtime digest (matches dg-goose-h100 base).
# Build from DataGoblin repo root:
#   docker build -f research/nested_metacoda_100m/silico/Dockerfile -t nmc-60m-tournament:v1 .
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EVALMATH_ROOT=/opt/evalmath \
    NMC_ROOT=/opt/nmc100m/research/nested_metacoda_100m

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip git ca-certificates coreutils bash tar gzip jq \
    && rm -rf /var/lib/apt/lists/*

# Pin EvalMath preflight/confirm scripts (pure Python stdlib, public repo, zero runtime network needed).
ARG EVALMATH_COMMIT=3f79deadc4aa94baecdbb49031e701ca63289d19
RUN git clone --no-checkout https://github.com/MoralityLabAI/EvalMath.git /opt/evalmath \
    && git -C /opt/evalmath fetch --depth 1 origin "${EVALMATH_COMMIT}" \
    && git -C /opt/evalmath checkout "${EVALMATH_COMMIT}" \
    && test -f /opt/evalmath/skills/evalmath-mechinterp-power/scripts/preflight.py \
    && test -f /opt/evalmath/skills/evalmath-mechinterp-power/scripts/confirm.py \
    && rm -rf /opt/evalmath/.git

# Install minimal locked Python stack (PyTorch cu126 + numpy + tokenizers + huggingface-hub + pytest).
COPY research/nested_metacoda_100m/silico/requirements.lock.txt /opt/nmc100m/requirements.lock.txt
RUN python3.12 -m pip install --no-cache-dir --break-system-packages \
    -r /opt/nmc100m/requirements.lock.txt

# Bake ONLY the preregistered tournament code & manifests (zero private data, zero weights, zero secrets).
COPY research/nested_metacoda_100m/ /opt/nmc100m/research/nested_metacoda_100m/
RUN chmod +x /opt/nmc100m/research/nested_metacoda_100m/silico/run_silico.sh

# Fail-fast build-time verification: verify SHA256SUMS.json & run fast CPU invariants before any GPU RU is spent.
WORKDIR /opt/nmc100m/research/nested_metacoda_100m
RUN python3.12 -m pytest -q silico/test_silico_kit.py test_tournament.py -k "not test_end_to_end_smoke"

ENTRYPOINT ["/opt/nmc100m/research/nested_metacoda_100m/silico/run_silico.sh"]
CMD ["--mode", "gpu", "--pretrain-tokens", "60000000", "--hard-limit-s", "5400"]
