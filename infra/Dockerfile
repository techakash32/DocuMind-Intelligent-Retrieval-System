FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY documind ./documind
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=20s --start-period=30s CMD python -m documind doctor --quiet || exit 1
# Build the index first:  docker compose run --rm api python -m documind ingest /data/docs --index-dir /data/index
CMD ["python", "-m", "documind", "serve", "--host", "0.0.0.0", "--port", "8000"]
