# Imagen de entrenamiento (SageMaker Training Job y smoke local).
# Build desde la raiz del repo:
#   docker build -f docker/train.Dockerfile --build-arg GIT_SHA=<sha> -t sinca-train:<sha> .
ARG GIT_SHA=desconocido
FROM python:3.12-slim

ARG GIT_SHA
ENV GIT_SHA=${GIT_SHA} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# `libgomp1` lo necesita LightGBM (la imagen slim no trae OpenMP).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[train]"

# SageMaker pasa el argumento `train`; el adaptador lo ignora.
ENTRYPOINT ["python", "-m", "sinca.train.sagemaker"]
