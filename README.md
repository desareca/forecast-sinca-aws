# forecast-sinca-aws

Pronóstico a 24 h de material particulado (MP2.5 y MP10) y del índice de calidad del aire (`ICAP_zona`) en la zona saturada de Temuco y Padre Las Casas, con datos públicos de SINCA. Ingesta local, entrenamiento en AWS (SageMaker + Step Functions) y análisis en un dashboard local.

**Estado:** en desarrollo. La etapa de modelado comparativo está cerrada (persistencia, LightGBM, DMD/DMDc y autoencoder + DMD). El diagnóstico `rho-dmdc` mostró que el DMDc predice mejor que "quieto" (ρ mediana 0,68 en test y 0,72 en valid), así que la línea Koopman con dinámica entrenable y GRU sigue. La puesta en producción está pendiente.

## El problema

En invierno, Temuco y Padre Las Casas tienen episodios críticos de contaminación por leña. Se activa la Gestión de Episodios Críticos (GEC, abril a septiembre) y se decretan alertas según el ICAP del día siguiente. Por eso el proyecto apunta a anticipar los **picos**, no solo a acertar en promedio.

- **6 series objetivo:** MP2.5 y MP10 en las estaciones Ñielol, Las Encinas y Padre Las Casas II.
- **Target:** promedio móvil de 24 h a `t+24h` por serie. El `ICAP_zona` se deriva después con la fórmula oficial: el peor de las 3 estaciones y los 2 contaminantes.
- **Métrica de búsqueda:** RMSE ponderado (`w = 1 + max(0, y − umbral)`, con umbral en ICAP 100), que castiga el error en los picos.
- **Métrica de decisión:** F1 de la clasificación diaria del `ICAP_zona > 100` (día de episodio o no).
- **Validación:** 36 ventanas deslizantes mensuales (2023–2025; train de 2 años y valid de 1 mes) y un test fijo (2026-01-01 → 2026-11-22) que no se usa para elegir nada.

## Arquitectura

```mermaid
flowchart LR
    A[SINCA / Open-Meteo / feriados] --> B[Ingesta local<br/>Docker]
    B --> C[(S3<br/>raw / validated / quarantine)]
    C --> D[Step Functions<br/>lote → campaña]
    D --> E[SageMaker<br/>Training Jobs]
    E --> F[(S3<br/>training/)]
    F --> G[import_run.py]
    G --> H[MLflow local]
    G --> I[Dashboard Streamlit]
```

- **Local (Docker):** ingesta (SINCA bloquea las IPs de AWS), desarrollo, tests, MLflow y dashboard.
- **AWS (Terraform):** S3, ECR, IAM de mínimo privilegio, SageMaker solo para entrenar y dos Step Functions sin Lambda. `sinca-campaign` lanza los jobs de una campaña y `sinca-lote` encadena campañas respetando la cuota de SageMaker. Los experimentos largos corren solos en la nube, sin el PC encendido.
- **Resultados:** S3 es la fuente de verdad. MLflow se reconstruye desde ahí, y las campañas no se borran: se descartan.

## Modelos probados

| Familia | Qué se probó |
|---|---|
| Persistencia | Media de las últimas 24 h. Referencia mínima |
| LightGBM | Por serie, con lags, meteo y calendario; dos conjuntos de features |
| DMD / DMDc | Las 6 series como un solo sistema con retardos (Hankel). Meteo en el estado y calendario como control. Búsqueda de 72 configuraciones (rango, retardos, ridge) |
| AE + DMD | Encoder MLP o Conv1D con dinámica lineal en el espacio latente (A por ridge). Pérdida de reconstrucción + β × predicción, con early stopping por ventana (PyTorch) |
| `log1p` del target | Sobre DMDc y AE, con corrección de sesgo `σ²/2` |

## Resultados (test 2026, 126 396 horas comunes a todos los modelos)

| Modelo | RMSE pond. | RMSE | F1 `ICAP_zona` |
|---|---|---|---|
| Persistencia | 24.90 | 18.03 | 0.65 |
| LightGBM | **23.58** | 17.67 | 0.69 |
| DMDc (meteo en el estado) | 24.72 | **14.94** | 0.69 |
| AE MLP + DMD (β = 0) | 26.19 | 15.60 | **0.72** |
| AE Conv1D + DMD (β = 0) | 26.41 | 15.29 | 0.68 |

Lo aprendido:

- **DMDc** reduce el RMSE horario en un 17 % frente a la persistencia, y lo hace con un modelo lineal e interpretable (modos, espectro, aporte SHAP exacto).
- **Todos los modelos dinámicos subestiman los picos.** Sobre 150 % del umbral de episodio, el sesgo del DMDc es −30 % y el de LightGBM, −7 %. Por eso LightGBM gana en RMSE ponderado.
- **El autoencoder** clasifica mejor los días de episodio (F1 0.72), pero no supera al DMDc dentro de GEC; fuera de GEC sí.
- **`log1p`** mejora las concentraciones bajas y el período fuera de GEC, pero no corrige los picos.
- Entrenar la red y la dinámica juntas (β > 0), el early stopping y una búsqueda centrada en GEC no mejoraron el test.

El detalle de cada experimento está en [`EXPERIMENT-LOG.md`](EXPERIMENT-LOG.md); el EDA, en [`docs/eda.md`](docs/eda.md).

## Dashboard

Un solo dashboard local (Streamlit + Plotly) que fue creciendo con el proyecto:

- **Datos:** calidad, series, episodios, relaciones y meteo.
- **Modelos:** resumen (por versión de calibración), ventanas, test por mes, episodios, error por época y nivel, y diagnóstico (SHAP).
- **Calibración:** resumen por versión con Δ e IC, coeficientes, bloques y series.
- **Dinámica:** espectro, estabilidad, familias de modos, energía y linealidad.
- **AE:** reconstrucción, curvas de entrenamiento y configuraciones.

Los 20 modelos visibles y los 6 sin selector de calibración se definen en [`config/dashboard-modelos.json`](config/dashboard-modelos.json); el resto de las campañas queda oculto en `Fuera de esta sección`, con su motivo.

## Forma de trabajo: desarrollo con agentes

El proyecto se desarrolla con agentes de IA (opencode) sobre [OpenSpec](https://github.com/Fission-AI/OpenSpec), con roles separados:

- **Operador (yo):** decide, aprueba propuestas y cierres, y es el único que corre `terraform apply` y los despliegues iniciales.
- **Arquitecto:** propone cada *change* (`proposal.md`, `design.md`, `tasks.md`), lo corta en tramos y mantiene [`decisions.md`](decisions.md) como fuente de verdad. No implementa.
- **Implementador:** ejecuta los tramos de forma autónoma, con commits atómicos, y se detiene solo ante infraestructura, despliegues o dudas mayores.

Cada tramo (3 a 6 tareas) cabe en una sesión y termina con los tests en verde. Un plugin propio de opencode ([`.opencode/plugins/tramos`](.opencode/plugins/tramos)) abre una sesión nueva al terminar cada tramo, para limitar el contexto. Llevo **20 changes cerrados**, cada uno con su tag. Las reglas completas están en [`AGENTS.md`](AGENTS.md).

## Stack

Python 3.12 · pandas · pandera · LightGBM · PyTorch · MLflow · Streamlit · Plotly · Docker · Terraform · AWS (S3, ECR, IAM, SageMaker, Step Functions) · OpenSpec · opencode · pytest (1 901 tests sintéticos + 282 con datos reales)

## Estructura

```
src/sinca/
├── ingest/      # scraping SINCA, Open-Meteo, feriados, validación pandera
├── features/    # features, target e imputación de meteo
├── train/       # partición, métricas, persistencia, LightGBM, DMD/DMDc, AE+DMD, runner SageMaker
└── dashboard/   # app Streamlit y cálculos
infra/           # Terraform (S3, ECR, IAM, Step Functions)
scripts/         # campañas, importación a MLflow, comparación, precálculo
campaigns/       # definición de cada campaña (JSON)
openspec/        # changes propuestos y archivados
```

## Próximos pasos

- Koopman con dinámica (A) entrenable junto a la red; GRU, también como autoencoder.
- Dinámica por régimen (GEC / fuera de GEC o por nivel) y corrección del residuo con árboles para los picos.
- Producción (inferencia diaria): pendiente de resolver la ingesta automática, ya que SINCA bloquea las IPs de nube.
- Antes de producción: unificar la versión exacta de `torch` entre dev (hoy 2.15) y train (hoy 2.16), y relajar `test_regresion_defaults_busqueda_igual_a_antes` a comparación por tolerancia (hoy compara hashes, frágil ante cambios de torch/CPU).

---

<details>
<summary><b>Operación (uso local, ingesta, campañas)</b></summary>

### Uso local

```bash
cp .env.example .env   # completar las llaves
make test              # datos sintéticos, < 3 min
make test-real         # solo tests con datos reales (marca `real`); al cerrar un change que toque dashboard o job
make up                # MLflow en http://localhost:5000
make down
```

### Dashboard

Lee `data/`: una copia local de `validated/` y `quarantine/`, y las campañas importadas en `data/training/`.

```bash
docker compose run --rm dev python scripts/pull_data.py   # solo lectura de S3
make dashboard                                            # http://localhost:8501
```

- En Modelos, las campañas se eligen en la barra lateral (las descartadas no aparecen) y se comparan por horas comunes (D23) o con todas las horas. Incluye las variantes `<campaña>@bc` y el aviso de las campañas `log1p`.
- Las campañas que no pertenecen a una sección quedan en `Fuera de esta sección`, con el motivo en una línea.

Antes de abrir las páginas DMD y Diagnóstico → DMD hay que generar el precálculo (`data/precalc/`, fuera de git y de S3; ~823 MB con las 11 DMD). Solo calcula lo que falta:

```bash
docker compose run --rm dev python scripts/precalc_dmd.py [campaña …] [--forzar]
```

Si falta un artefacto, la página muestra el `st.error` con el comando; si cambió una fuente (`fuentes.json`), avisa y se recalcula con `--forzar`.

Las páginas Diagnóstico › Redes y Dinámica › Familias / Energía de los modelos `rl-*` (`rl-khp-*` y `rl-ae-*`) leen otro precálculo, también en `data/precalc/` y fuera de git y de S3 (~926 MB con los 7). Igual: calcula solo lo que falta y acepta `--forzar`:

```bash
make precalc-redes
# o: docker compose run --rm dev python scripts/precalc_redes.py [clave …] [--forzar]
```

### Ingesta (manual)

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

### Datos en S3

```
s3://sinca-data/
├── raw/          # tal como llega
├── validated/    # pasó pandera (6 series MP desde 2021-01-01)
├── quarantine/   # rechazadas, con reason.json
├── training/     # una carpeta por campaña
└── lotes/        # lote.json y resumen.json por lote
```

### Lotes de campañas

Un lote deja varias campañas en AWS y corren solas, sin ocupar el PC (Step Functions `sinca-lote`, D44). Si la cuota de SageMaker está llena, la corrida espera y reintenta (hasta ~8,5 h) en vez de fallar.

```bash
docker compose run --rm dev python scripts/campaign.py lote campaigns/a.json campaigns/b.json --image-tag <tag> [--concurrencia N] [--nombre X]
docker compose run --rm dev python scripts/campaign.py lote-status <lote>
```

- **Concurrencia:** cuenta campañas, no jobs (cada campaña lanza hasta 6). Por defecto 1; el orden de la lista es el de ejecución.
- **Vuelve sin esperar.** Cada campaña sigue como siempre en `training/<campaña>/` (se importa con `import_run.py`; el lote no importa nada a MLflow).
- **En S3:** `lotes/<lote>/lote.json` y, al terminar, `lotes/<lote>/resumen.json` (estado de cada campaña y del lote: `COMPLETA`, `PARCIAL` o `FALLIDA`). Los lotes no se descartan: se descartan sus campañas.
- Lanzar un lote es una acción del operador (D4).

### Descartar campañas

Las campañas en `s3://sinca-data/training/` nunca se borran: se descartan (D24). Lo descartado no aparece en MLflow ni en `compare.py`, salvo con `--incluir-descartes`.

```bash
docker compose run --rm dev python scripts/campaign.py descartar <campaña> [--run <slug>] --motivo "..."
docker compose run --rm dev python scripts/import_run.py <campaña>   # reconcilia data/ y MLflow
```

</details>
