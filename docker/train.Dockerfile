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

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[train]"

# SageMaker pasa el argumento `train`; el adaptador lo ignora.
ENTRYPOINT ["python", "-m", "sinca.train.sagemaker"]
