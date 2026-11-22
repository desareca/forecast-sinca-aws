# forecast-sinca-aws

Pronóstico a 24 h de MP2.5 y MP10 (y del `ICAP_zona`) en la zona saturada de Temuco y Padre Las Casas, a partir de los datos públicos de SINCA.

**Estado:** en desarrollo.

## Cómo está armado

- **Local:** ingesta manual (SINCA bloquea las IPs de AWS), desarrollo, tests, análisis y MLflow, todo en Docker.
- **AWS:** datos en S3 y entrenamiento (SageMaker Training Jobs). La ingesta de producción está por decidir.

El detalle está en [`decisions.md`](decisions.md). La forma de trabajar con agentes está en [`AGENTS.md`](AGENTS.md).

## Uso local

```bash
cp .env.example .env   # completar las llaves
make test
make up                # MLflow en http://localhost:5000
make down
```

## Ingesta (manual)

```bash
# una vez
docker compose run --rm dev python -m sinca.ingest --mode backfill --from 2021-01-01 --out s3://sinca-data
# antes de entrenar
docker compose run --rm dev python -m sinca.ingest --mode incremental --out s3://sinca-data
docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
```
