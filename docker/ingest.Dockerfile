# Imagen de la ingesta (Fargate / local).
# Build desde la raiz del repo:
#   docker build -f docker/ingest.Dockerfile -t sinca-scraper:dev .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[ingest]"

ENTRYPOINT ["python", "-m", "sinca.ingest"]
