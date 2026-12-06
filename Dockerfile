# Synapse context debugger: read-only demo that needs no GPU, model weights or API key.
#   docker build -t synapse .  &&  docker run --rm -p 8000:8000 synapse
FROM python:3.12-slim

ARG RELATE_VERSION=v1.2.0
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates make \
 && rm -rf /var/lib/apt/lists/*

# Relate is pinned and verified against the release's SHA256SUMS before it is made executable.
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    base="https://github.com/relatedb/relate/releases/download/${RELATE_VERSION}"; \
    curl -fsSL -o /tmp/SHA256SUMS "${base}/SHA256SUMS"; \
    curl -fsSL -o "/tmp/relate-linux-${arch}" "${base}/relate-linux-${arch}"; \
    (cd /tmp && grep " relate-linux-${arch}\$" SHA256SUMS | sha256sum -c -); \
    install -m 0755 "/tmp/relate-linux-${arch}" /usr/local/bin/relate; \
    relate --version

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock backend/
RUN uv sync --locked --no-dev --project backend

COPY Makefile ./
COPY ops/scripts ./ops/scripts
COPY backend ./backend
COPY graph ./graph
COPY web ./web
ENV RELATE=/usr/local/bin/relate UV_NO_SYNC=1 HOST=0.0.0.0 PORT=8000
# Build both stores at image build time so the container starts instantly and offline.
RUN make demo-store demo-ctx-store

EXPOSE 8000
CMD ["make", "demo"]
