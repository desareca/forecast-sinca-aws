FROM python:3.12-slim

# `libgomp1` lo necesita LightGBM (la imagen slim no trae OpenMP).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Torch primero desde la rueda CPU (~200 MB); si pip lo resuelve desde PyPI baja CUDA (~2,5 GB).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<2.16"
RUN pip install --no-cache-dir -e ".[dev,ingest,dashboard,train]"

CMD ["bash"]
