# Reference image for Magenta RealTime 3 parity dumps: upstream magenta-realtime at a pinned commit, JAX on CPU,
# sequence-layers and LiteRT (for the MusicCoCa .tflite graphs). One image: the dependency sets resolve together.
#
# Build (network allowed):
#   docker build -t hartsy-ref:magenta tools/magenta
# Dump (no network, weights read-only, one writable output folder), from Git Bash:
#   MSYS_NO_PATHCONV=1 docker run --rm --network none \
#     -v "E:/Models/magenta-realtime-3:/weights:ro" -v "<out>:/out" \
#     -v "<repo>/tools/magenta:/scripts:ro" hartsy-ref:magenta python /scripts/<dumper>.py ...
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ARG MAGENTA_RT_COMMIT=2adbefaa4d312f8f795deb201d239560e58370eb

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/requirements.lock.txt

# Upstream code is read from the checkout, never installed with its own dependency resolution.
RUN git clone --filter=blob:none https://github.com/magenta/magenta-realtime.git /opt/magenta-realtime \
    && git -C /opt/magenta-realtime checkout --detach "${MAGENTA_RT_COMMIT}" \
    && test "$(git -C /opt/magenta-realtime rev-parse HEAD)" = "${MAGENTA_RT_COMMIT}"

ENV PYTHONPATH=/opt/magenta-realtime \
    JAX_PLATFORMS=cpu \
    MAGENTA_HOME=/tmp/magenta-home \
    HF_HUB_OFFLINE=1
WORKDIR /out
