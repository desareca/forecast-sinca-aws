## Tramo 1 - Descartes: módulo y comando

- [x] 1.1 `src/sinca/train/descartes.py` (design 1): `load(folder)` y `load_s3(store, campaña)` (ausente = vacío), `add(doc, run|None, motivo, fecha)`, `campana_descartada(doc)`, `runs_descartados(doc)`. Tests: archivo ausente, campaña entera, un run, suma sin perder ítems previos.
- [x] 1.2 `scripts/campaign.py`, función `descartar(campaña, motivo, run=None, store=None, now=None)` (design 2): lee `campaign.json` y el `descartes.json` previo, suma el ítem y escribe solo ese archivo en S3. `fecha` ISO local con segundos. Falla si falta `campaign.json`, si `run` no es una corrida de la campaña o si el ítem ya está descartado (no pisa el motivo). Tests con un `Store` local: descartar un run, la campaña, ya descartado, run inexistente; `campaign.json` queda igual.
- [x] 1.3 `scripts/campaign.py`, CLI: subcomando `descartar <campaña> [--run <slug>] --motivo "..."` (`--motivo` obligatorio). Al terminar imprime el ítem descartado y recuerda correr `import_run.py <campaña>` para reconciliar `data/` y MLflow. Test del parser y de la salida.
- [x] 1.4 Correr `make test`.

> Traspaso: Tramo 1 listo. `src/sinca/train/descartes.py` (load, load_s3, add, campana_descartada, runs_descartados) y `campaign.py descartar` + CLI, con tests. `make test`: 281 en verde. Sigue Tramo 2 (import_run y compare); sin desvíos.

## Tramo 2 - import_run y compare ignoran lo descartado

- [x] 2.1 `scripts/import_run.py`, flag `--incluir-descartes` y campaña descartada (design 3): `fetch` ya baja `descartes.json`; si S3 no lo tiene, escribe uno vacío solo en `data/training/<campaña>/` (no se sube). Con la campaña descartada y sin flag: si el experimento existe y está activo, `delete_experiment`; no calcula ni sube `metricas.parquet`; no crea nada si nunca se importó. Con flag: si el experimento está borrado, `restore_experiment` y sigue el import normal. Tests con MLflow en carpeta temporal: borrar, no crear, restaurar sin duplicar runs, y copia local vacía cuando S3 no tiene `descartes.json` (sin subirla).
- [x] 2.2 `import_run.py`, runs descartados (design 3): `metricas.parquet` se calcula siempre con todos los runs. En MLflow, buscar con `ViewType.ALL`; sin flag, `delete_run` de cada run descartado activo y no registrarlo; con flag o sin descarte, `restore_run` si estaba borrado y crear si falta. El run `_campaña` se trata como descartado mientras haya runs descartados y no haya flag. Tests: descartar un run deja 5 runs de serie y ningún `_campaña`; con flag vuelven los 7; quitar el ítem de `descartes.json` y reimportar restaura.
- [x] 2.3 `src/sinca/train/compare.py` y `scripts/compare.py` (design 4): `build(..., incluir_descartes=False)` lee `descartes.json` local **antes** de cargar predicciones. Excluye las campañas descartadas con un aviso (si quedan menos de 2, `CompareError`) y saca los runs descartados de las predicciones; `--incluir-descartes` no filtra. Si falta `descartes.json` en la copia local de una campaña, avisa con una línea que nombra la campaña y pide correr `import_run.py`, sin excluir nada; un archivo vacío no avisa. Tests: campaña descartada (aviso, 2 restantes), run descartado (sin la serie, sin promedio ni `icap_zona`, fuera de las comunes), menos de 2, con flag, copia ausente (aviso) y copia vacía (sin aviso).
- [x] 2.4 `compare` con campañas de distintas series (design 4): test con una campaña de 6 series y otra de 1 (la serie `pm25-plc2`): sin errores, la serie en común se compara, las comunes no traen promedio ni `icap_zona`, `todas` de la de 6 sí, y `render` y `save` escriben el `.md` (celdas `-`) y el `.parquet`. Si el test falla, corregir `compare.py`.
- [x] 2.5 Correr `make test`.

> Traspaso: Tramo 2 listo. `import_run` reconcilia MLflow desde `descartes.json` (campaña, runs y `_campana`; el flag restaura) y deja la copia local vacía sin subirla; `compare` filtra campañas/runs con avisos y acepta series distintas. `pytest -q` (Docker): 294 en verde. Sigue Tramo 3 (estado en la state machine); sin desvíos.

## Tramo 3 - Estado COMPLETA, PARCIAL o FALLIDA en la state machine

- [x] 3.1 `infra/sfn/campaign.asl.json.tftpl` (design 5): tras `Corridas`, `Estados` (Pass con `$.resultados[*].estado`), `Banderas` (Pass con `fallo` y `exito` por `States.ArrayContains(..., 'FAILED')` y `'SUCCEEDED'`), un `Choice` (`exito == false` → FALLIDA; `fallo == true` → PARCIAL; si no, COMPLETA) y tres `Pass` (`ResumenFallida`, `ResumenParcial`, `ResumenCompleta`) que arman `$.resumen` con `campana`, `estado` y `corridas`, y siguen a `EscribirResumen`. Si el comodín `[*]` no se puede usar dentro del intrínseco, parar (caso 2) y proponer JSONata.
- [x] 3.2 Test de la plantilla en `tests/`: reemplazar los `${...}`, validar que el JSON carga, que todo `Next`, `Default` y `Choices[].Next` apunta a un estado existente, y que desde `Corridas` se llega a `EscribirResumen` por las tres ramas.
- [x] 3.3 Specs de verificación en `campaigns/`: `persistencia-corta.json` (nombre `pers-corta`, modelo `persistencia`, `series` `["pm25-plc2"]`, `ml.m5.large` on-demand, `max_runtime_s` 1800, mismo formato que `lightgbm-corto.json`) y `fallo-total.json` (nombre `fallo-total`, `corridas` con solo `{"run": "pm25-plc2", "modelo": "inexistente"}`, mismo formato que `fallo.json`).
- [x] 3.4 `terraform fmt -check`, `validate` y `plan` en `infra/`: el plan solo debe cambiar `definition` de `aws_sfn_state_machine.campaign` (sin IAM). Anotar el resumen del plan en el traspaso. Correr `make test`.

> Traspaso: Tramo 3 listo. `Estados`/`Banderas`/`PorEstado` y los 3 `Resumen*` (COMPLETA/PARCIAL/FALLIDA) en la plantilla; test `tests/test_sfn_campaign.py`; `campaigns/persistencia-corta.json` y `fallo-total.json`. `fmt -check` y `validate` OK, `pytest` 298 en verde. Plan: `definition` del state machine + reescritura in-place de la política de `sinca-local` con el mismo contenido (la doc depende del ARN del state machine; sin cambios de permisos). El comodín `[*]` en `Parameters` no se puede probar sin `apply`: lo confirma el 4.2. Sigue Tramo 4 (`[OPERADOR]`).

## Tramo 4 - Estado en AWS (COMPLETA, PARCIAL y FALLIDA)

- [x] 4.1 [OPERADOR] Aplicar la state machine. Confirmar al terminar:
  ```powershell
  cd infra; terraform apply
  ```
- [x] 4.2 [OPERADOR] Lanzar `fallo` (una corrida buena y una mala, con la imagen de `006`), esperar a que termine y leer el resumen. Pasar el id impreso y el valor de `estado`:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/fallo.json --image-tag cf89362057ef
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  aws s3 cp s3://sinca-data/training/<campaña>/resumen.json - --profile desareca_dev
  ```
  Verificar `estado` `PARCIAL` (criterio 3).
- [x] 4.3 [OPERADOR] Lanzar `pers-corta` (1 corrida), esperar e importarla. Pasar el id impreso y el valor de `estado`:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/persistencia-corta.json --image-tag cf89362057ef
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  aws s3 cp s3://sinca-data/training/<campaña>/resumen.json - --profile desareca_dev
  docker compose up -d mlflow
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
  Verificar `estado` `COMPLETA`. Esta campaña también sirve para probar el flag en `compare` (tarea 5.4).
- [x] 4.4 [OPERADOR] Lanzar `fallo-total` (1 corrida con modelo inexistente) y leer el resumen. Pasar el id impreso y el valor de `estado`:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/fallo-total.json --image-tag cf89362057ef
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  aws s3 cp s3://sinca-data/training/<campaña>/resumen.json - --profile desareca_dev
  ```
  Verificar `estado` `FALLIDA`.

> Traspaso: Tramo 4 listo. `fallo-20261128-1316` PARCIAL, `pers-corta-20261128-1322` COMPLETA (importada), `fallo-total-20261128-1328` FALLIDA. Desvío: el comodín `[*]` en `Parameters` no funciona (el 4.2 falló en `Banderas`), así que `Estados`, `Banderas`, `PorEstado` y los `Resumen*` quedaron en un solo `Pass` JSONata (commit `d3053af`, aprobado por el operador; el test del tramo 3 ya lo refleja). `pytest`: 297 en verde. Sigue Tramo 5 (`[OPERADOR]`).

## Tramo 5 - Descartar las campañas de timeout y cierre

- [x] 5.1 [OPERADOR] Descartar las 2 campañas de timeout (escribe `descartes.json` en S3, no borra nada). Confirmar al terminar:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py descartar lightgbm-a-20261128-0016 --motivo "MaxRuntimeExceeded: tope 1860 s con ml.m5.large"
  docker compose run --rm dev python scripts/campaign.py descartar lightgbm-b-20261128-0018 --motivo "MaxRuntimeExceeded: tope 1860 s con ml.m5.large"
  ```
- [x] 5.2 [OPERADOR] Reimportar las 2 y verificar que su experimento ya no aparece en MLflow (criterio 1). Pasar la salida del segundo comando:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py lightgbm-a-20261128-0016
  docker compose run --rm dev python scripts/import_run.py lightgbm-b-20261128-0018
  docker compose run --rm dev python -c "from mlflow.tracking import MlflowClient; print([e.name for e in MlflowClient('http://mlflow:5000').search_experiments()])"
  ```
- [x] 5.3 [OPERADOR] Probar el flag en MLflow: con `--incluir-descartes` el experimento de `-0016` vuelve con sus runs; luego reimportar sin flag y verificar que desaparece de nuevo (criterio 2). Confirmar al terminar:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py lightgbm-a-20261128-0016 --incluir-descartes
  docker compose run --rm dev python -c "from mlflow.tracking import MlflowClient; print([e.name for e in MlflowClient('http://mlflow:5000').search_experiments()])"
  docker compose run --rm dev python scripts/import_run.py lightgbm-a-20261128-0016
  ```
- [x] 5.4 [OPERADOR] Probar el flag en `compare` con la campaña de prueba (descartarla con un motivo claro). Reimportar antes la persistencia para que tenga su copia local de descartes (si no, `compare` avisa). Sin flag debe fallar por quedar menos de 2 campañas; con flag debe comparar solo `pm25-plc2`, sin promedio ni `icap_zona` en las comunes. Pasar la salida:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py persistencia-20261127-2352
  docker compose run --rm dev python scripts/campaign.py descartar <pers-corta> --motivo "campaña de verificación de descartes"
  docker compose run --rm dev python scripts/import_run.py <pers-corta>
  docker compose run --rm dev python scripts/compare.py persistencia-20261127-2352 <pers-corta> --nombre descartes-check
  docker compose run --rm dev python scripts/compare.py persistencia-20261127-2352 <pers-corta> --nombre descartes-check --incluir-descartes
  ```
- [x] 5.5 Verificar el criterio de cierre (las 2 campañas de timeout fuera de MLflow y de `compare`; con el flag vuelven a MLflow y `pers-corta` entra en `compare`; nada borrado de S3; `PARCIAL`, `FALLIDA` y `COMPLETA` verificados) y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 5 listo; criterio de cierre cumplido. `lightgbm-a-20261128-0016` y `lightgbm-b-20261128-0018` descartadas: fuera de MLflow y de `compare`; con `--incluir-descartes` vuelven a MLflow y `pers-corta-20261128-1322` entra en `compare`. Nada borrado de S3 (`resumen.json` intactos); PARCIAL, FALLIDA y COMPLETA ya verificados en el tramo 4. `pers-corta` queda descartada en S3 con el motivo de verificación. `pytest`: 297 en verde. Listo para `/opsx-archive`.

## Notas de implementación

- `make` no está en el PATH de esta sesión: `make test` se corrió como `docker compose run --rm dev pytest -q`.
- En `comunes`, una serie que no está en todas las campañas deja filas con `valor` NaN y `n=0` (se ven `-` en el `.md`), no desaparece la fila. El filtro de descartes sí la saca de las claves comunes.
- HALLAZGO: el comodín `$.resultados[*].estado` dentro de `Parameters` no produce array; `States.ArrayContains` falla. `Estados` es ahora un `Pass` con `QueryLanguage: JSONata`. `design.md` (design 5) sigue describiendo `Banderas`/`PorEstado`/`Resumen*`.
- HALLAZGO: en `resumen.json`, `causa` guarda el error de SageMaker completo en una línea (el `.Cause` es un JSON serializado con `\n` escapados, así que el split por `\n` no corta).
- HALLAZGO: `import_run` avisa `incompleta: faltan series…` con campañas de menos series (`aggregate.py` espera las 6).

