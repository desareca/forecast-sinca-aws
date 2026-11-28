FROM python:3.12-slim

# `libgomp1` lo necesita LightGBM (la imagen slim no trae OpenMP).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev,ingest,dashboard,train]"

CMD ["bash"]
