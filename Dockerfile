FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system hemovision \
    && useradd --system --gid hemovision --create-home hemovision

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/models ./data/models

RUN pip install --no-cache-dir --no-compile --upgrade pip \
    && pip install --no-cache-dir --no-compile ".[api]" \
    && find /usr/local/lib/python3.12 -name '__pycache__' -type d -prune -exec rm -rf {} +

USER hemovision

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]

CMD ["uvicorn", "hemovision.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
