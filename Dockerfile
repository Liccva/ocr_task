# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

FROM base AS tests

COPY requirements-test.txt .
RUN python -m pip install --no-cache-dir -r requirements-test.txt

COPY ocr_service/ ./ocr_service/
COPY tests/ ./tests/

CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]

FROM base AS ocr

ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True PADDLE_PDX_DISABLE_DEVICE_FALLBACK=True

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://pypi.org/simple -r requirements.txt \
    && python -m pip check

RUN set -eu; \
    mkdir -p /opt/swagger; \
    for file in swagger-ui-bundle.js swagger-ui.css favicon-32x32.png; do \
        curl --fail --location --retry 2 --max-time 120 \
            "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.29.0/$file" --output "/opt/swagger/$file"; \
    done

COPY ocr_service/__init__.py ocr_service/models.py ./ocr_service/
RUN python -m ocr_service.models
COPY ocr_service/ ./ocr_service/

EXPOSE 8000
CMD ["python", "-m", "ocr_service.api"]
