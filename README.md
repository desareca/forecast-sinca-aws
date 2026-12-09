# forecast-sinca-aws

Pronóstico a 24 h de MP2.5 y MP10 (y del `ICAP_zona`) en la zona saturada de Temuco y Padre Las Casas, a partir de los datos públicos de SINCA.

**Estado:** en desarrollo. Hechos: bootstrap, infra de datos (`002`), ingesta (`003`), dashboard de datos (`004`), entrenamiento en AWS (`005`), baseline LightGBM (`006`), descartes (`007`), dashboard de modelos (`008`), DMD (`009`), dashboard DMD (`010`), DMD con entradas (`011`), dashboard DMD con entradas (`012`), lotes de campañas (`lote-campanas`) y dashboard AE + DMD (`dashboard-ae-dmd`). Sigue producción.

## Cómo está armado

- **Local:** ingesta manual (SINCA bloquea las IPs de AWS), desarrollo, tests, análisis y MLflow, todo en Docker.
- **AWS:** datos en S3 y entrenamiento (SageMaker Training Jobs). La ingesta de producción está por decidir.

El detalle está en [`decisions.md`](decisions.md). La forma de trabajar con agentes está en [`AGENTS.md`](AGENTS.md).

## Uso local

```bash
cp .env.example .env   # completar las llaves
make test              # datos sintéticos, < 3 min
make test-real         # solo tests con datos reales (marca `real`); al cerrar un change que toque dashboard o job
make up                # MLflow en http://localhost:5000
make down
```

## Dashboard

Lee `data/`: una copia local de `validated/` y `quarantine/`, y las campañas importadas en `data/training/`. Las conclusiones del EDA están en [`docs/eda.md`](docs/eda.md).

```bash
docker compose run --rm dev python scripts/pull_data.py   # solo lectura de S3
make dashboard                                            # http://localhost:8501
```

- **Datos:** Calidad, Series, Episodios, Relaciones y Meteo.
- **Modelos:** Resumen, Ventanas, Test, Episodios, Época y nivel y Diagnóstico. Se eligen campañas en la barra lateral (las descartadas no aparecen) y se compara por horas comunes (D23) o con todas las horas. Incluye las variantes `<campaña>@bc` y el aviso de las campañas `log1p`.
- **DMD:** Resumen, Espectro, Estabilidad, Familias y Energía. Solo leen el precálculo; no calculan al abrirse.
- **AE:** Reconstrucción, Entrenamiento y Configs.
- Las campañas que no pertenecen a una sección quedan en `Fuera de esta sección`, con el motivo en una línea.

Antes de abrir las páginas DMD y Diagnóstico → DMD hay que generar el precálculo (`data/precalc/`, fuera de git y de S3; ~823 MB con las 11 DMD). Solo calcula lo que falta:

```bash
docker compose run --rm dev python scripts/precalc_dmd.py [campaña …] [--forzar]
```

Si falta un artefacto, la página muestra el `st.error` con el comando; si cambió una fuente (`fuentes.json`), avisa y se recalcula con `--forzar`.

## Ingesta (manual)

Se corre desde local porque SINCA bloquea las IPs de AWS. Escribe en `s3://sinca-data` con las llaves de `.env`.

```bash
# una vez (ya hecho: 2021-01-01 → 2026-11-22)
docker compose run --rm dev python -m sinca.ingest --mode backfill --from 2021-01-01 --out s3://sinca-data
# antes de entrenar
docker compose run --rm dev python -m sinca.ingest --mode incremental --out s3://sinca-data
docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
```

- **Incremental:** retoma 2 días antes de la última fecha validada (la menor entre las 3 estaciones). Es idempotente: repetirlo no duplica filas. Si `validated/` está vacío, falla con `exit=2`: corre el backfill.
- **Destino:** `--out` > `INGEST_OUT` > `data/`. Sin `--out s3://...` escribe en `data/` (sirve para probar).
- **Resultado:** la última línea es `RESULTADO exit=<n>`.
  - `0`: todo bien.
  - `1`: hay una alerta (más de 5 % de nulos en un target, último dato a más de 48 h, o cuarentena sobre 20 %), o un error. Los datos se guardan igual, salvo cuando salta el tope de cuarentena.
  - `2`: rango inválido o `validated/` vacío.
- **Cuarentena:** `quarantine/` guarda las filas rechazadas, con un `reason.json` por motivo. Los datos de SINCA tienen huecos y picos reales; `estado_datos.py` muestra primera y última fecha, filas, duplicados y cuarentenas por serie.

## Datos en S3

```
s3://sinca-data/
├── raw/          # tal como llega
├── validated/    # pasó pandera (6 series MP desde 2021-01-01)
└── quarantine/   # rechazadas, con reason.json
```

## Lotes de campañas

Un lote deja varias campañas en AWS y corren solas, sin ocupar el PC (Step Functions `sinca-lote`, D44). Si la cuota de SageMaker está llena, la corrida espera y reintenta (hasta ~8,5 h) en vez de fallar.

```bash
docker compose run --rm dev python scripts/campaign.py lote campaigns/a.json campaigns/b.json --image-tag <tag> [--concurrencia N] [--nombre X]
docker compose run --rm dev python scripts/campaign.py lote-status <lote>
```

- **Concurrencia:** cuenta campañas, no jobs (cada campaña lanza hasta 6). Por defecto 1; el orden de la lista es el de ejecución.
- **Vuelve sin esperar.** Cada campaña sigue como siempre en `training/<campaña>/` (se importa con `import_run.py`; el lote no importa nada a MLflow).
- **En S3:** `lotes/<lote>/lote.json` y, al terminar, `lotes/<lote>/resumen.json` (estado de cada campaña y del lote: `COMPLETA`, `PARCIAL` o `FALLIDA`). Los lotes no se descartan: se descartan sus campañas.
- Lanzar un lote es una acción del operador (D4).

## Descartar campañas

Las campañas en `s3://sinca-data/training/` nunca se borran: se descartan (D24). Lo descartado no aparece en MLflow ni en `compare.py`, salvo con `--incluir-descartes`.

```bash
docker compose run --rm dev python scripts/campaign.py descartar <campaña> [--run <slug>] --motivo "..."
docker compose run --rm dev python scripts/import_run.py <campaña>   # reconcilia data/ y MLflow
```
