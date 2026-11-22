# forecast-sinca-aws

Pronóstico a 24 h de MP2.5 y MP10 (y del `ICAP_zona`) en la zona saturada de Temuco y Padre Las Casas, a partir de los datos públicos de SINCA.

**Estado:** en desarrollo.

## Cómo está armado

- **AWS:** ingesta diaria (Fargate + EventBridge Scheduler → S3) y entrenamiento (SageMaker Training Jobs).
- **Local:** desarrollo, tests, análisis y MLflow, todo en Docker.

El detalle está en [`decisions.md`](decisions.md). La forma de trabajar con agentes está en [`AGENTS.md`](AGENTS.md).

## Uso local

```bash
cp .env.example .env   # completar las llaves
make test
make up                # MLflow en http://localhost:5000
make down
```
