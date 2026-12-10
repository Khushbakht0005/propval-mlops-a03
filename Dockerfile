# PropVal Analytics — lean FastAPI backend image (Milestone 2 / EC2 in Milestone 3)
#
#   docker build -t propval-api:1.0.0 .
#   docker run --rm -p 8000:8000 --env-file .env propval-api:1.0.0
#
# The Airflow (Astro) image lives in airflow/Dockerfile.

# ---- builder: compile wheels into an isolated virtualenv -------------------
FROM python:3.12.12-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# ---- runtime: only the venv, the app code and the champion artifacts --------
FROM python:3.12.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_PATH=artifacts/champion/model.joblib \
    METADATA_PATH=artifacts/champion/metrics.json \
    BATCH_STATS_PATH=artifacts/batch_stats.json \
    PREDICTION_LOG_PATH=artifacts/prediction_log.jsonl \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    INFERENCE_MODE=local

RUN groupadd --system --gid 10001 propval \
    && useradd --system --uid 10001 --gid propval --home-dir /app --shell /usr/sbin/nologin propval

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=propval:propval app/ ./app/
# .dockerignore limits this to artifacts/champion/ (+ batch_stats.json if present)
COPY --chown=propval:propval artifacts/ ./artifacts/
RUN test -f artifacts/champion/model.joblib && test -f artifacts/champion/metrics.json

USER propval
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["sh", "-c", "uvicorn app.main:app --host ${API_HOST} --port ${API_PORT}"]
