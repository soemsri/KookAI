# Pinned image tag (no :latest). For air-gapped/reproducible builds, pin by
# digest: docker pull python:3.12.4-slim-bookworm && docker inspect --format='{{index .RepoDigests 0}}'
FROM python:3.12.4-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --no-cache-dir "fastapi==0.111.1" "uvicorn==0.30.1" "httpx==0.27.0" \
    "pydantic==2.8.2" "lxml==5.2.2" "beautifulsoup4==4.12.3"

COPY quant ./quant

# Non-root user; read-only-ish runtime. Browser workers run as a separate
# container (see docker-compose) so OOM/stuck browsers cannot kill the API.
RUN useradd --create-home --uid 10001 quant
USER quant
RUN mkdir -p /app/data

EXPOSE 8077

# Control-plane API (Tier 3 control plane). Workers are separate services.
CMD ["uvicorn", "quant.api.app:app", "--host", "0.0.0.0", "--port", "8077"]