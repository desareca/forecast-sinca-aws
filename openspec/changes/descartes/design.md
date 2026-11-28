## Context

Los resultados de `training/<campaña>/` son la fuente de verdad y `sinca-local` no puede borrar en S3 (D-IAM de 002). Hoy no hay forma de marcar una campaña o un run como inservible: se queda en MLflow y entra a `compare`. Dos campañas de `006` (`lightgbm-a-20261128-0016`, `lightgbm-b-20261128-0018`) cayeron por timeout.

`resumen.json` ya marca cada corrida `FAILED` (verificado en la campaña `-0016`), pero no trae un estado global; la ejecución de Step Functions queda `SUCCEEDED`. El bucket está versionado.

## Goals / Non-Goals

**Goals:** descartar sin borrar; que `import_run` y `compare` ignoren lo descartado por defecto; que `resumen.json` diga `COMPLETA` o `PARCIAL`.

**Non-Goals:** ver "Fuera de alcance" de la propuesta.

## Decisions

**1. `descartes.json` aparte de `campaign.json`.**
```
{"campana": {"motivo": "...", "fecha": "..."} | null,
 "runs": {"<slug>": {"motivo": "...", "fecha": "..."}}}
```
`fecha` ISO local con segundos (como `creado` de `campaign.json`). Ausente = nada descartado. Módulo `src/sinca/train/descartes.py` con `load`, `add`, `campana_descartada`, `runs_descartados`; lo usan `campaign.py`, `import_run.py` y `compare`; el dashboard `007` lo reusará.

**2. `descartar` escribe solo en S3.**
`campaign.py descartar <campaña> [--run <slug>] --motivo "..."` (`[OPERADOR]`: crea o sobrescribe un objeto). Lee el `descartes.json` previo y le suma el ítem. Falla si no existe `campaign.json`, si el `--run` no es de la campaña, si el ítem ya está descartado (no pisa el motivo) o si falta `--motivo`. No toca MLflow ni `data/`. Un solo camino: lo demás lo reconcilia `import_run`.

**3. `import_run` reconcilia MLflow desde S3.** El estado de MLflow es función de `descartes.json` y del flag:
```
fetch (baja también descartes.json; si S3 no lo tiene, deja uno vacío solo en data/)
 ├─ campaña descartada, sin flag → borra el experimento si existe y activo; no calcula ni sube nada
 └─ en otro caso:
     ├─ experimento borrado (flag) → restore_experiment
     ├─ cada run: descartado y sin flag → delete_run si está activo
     │            no descartado o con flag → restore_run si estaba borrado; crea si falta
     └─ run `_campaña`: si hay runs descartados y no hay flag, se trata como descartado
```
- `get_experiment_by_name` devuelve también los borrados; por eso se restaura en vez de crear. La búsqueda de runs usa `ViewType.ALL`.
- Una campaña descartada que nunca se importó no crea nada.
- El `descartes.json` vacío local no se sube a S3. Sirve para que `compare` distinga "sin descartes" (archivo vacío) de "copia desactualizada" (archivo ausente).
- `metricas.parquet` de S3 y local **no se recalcula** por un descarte: se calcula siempre con todos los runs y `upload_metricas` sigue igual (sin sobrescribir). El filtro se aplica al consumir.
- `_campaña` sigue la regla de D17 (necesita las 6 series): con un run descartado no hay promedio, así que se oculta en vez de mostrar uno que lo incluya.
- Quitar un ítem de `descartes.json` a mano y reimportar lo restaura; no hace falta comando.

**4. `compare` filtra al cargar.** `load_campaign` lee `data/training/<campaña>/descartes.json` (local, bajado por `import_run`). Por defecto:
- una campaña descartada se excluye con una línea de aviso; si quedan menos de 2, falla como hoy;
- un run descartado se saca de las predicciones. La campaña queda sin esa serie: no hay promedio ni `icap_zona` para ella (D17) y esa serie sale de las horas comunes de todas las campañas comparadas.

Si falta `descartes.json` en la copia local de una campaña (no se ha reimportado), `compare` avisa con una línea que nombra la campaña y sugiere correr `import_run`; no falla y no excluye nada.

`compare` debe aceptar campañas con distintas series (caso `pers-corta`, 1 serie, frente a la persistencia, 6): la serie en común se compara; el promedio y el `icap_zona` no se calculan porque faltan series (D17), y el `.md` los muestra como `-`. El código ya parece cubrirlo (`campaign_rows` e `icap_rows` devuelven vacío si faltan series), pero no tiene test: se agrega.

`check_metricas` no cambia: recorre las filas calculadas y salta las claves que no están. Con `--incluir-descartes` no se filtra nada.

**5. `estado` en `resumen.json`.** En `campaign.asl.json.tftpl`, tras el `Map`:
```
Corridas → Estados (Pass: $.resultados[*].estado)
         → Banderas (Pass: fallo = ArrayContains(estados, 'FAILED'),
                           exito = ArrayContains(estados, 'SUCCEEDED'))
         → Choice: exito == false → ResumenFallida
                   fallo == true  → ResumenParcial
                   default        → ResumenCompleta   (Pass) → EscribirResumen
```
`estado` = `COMPLETA` (ninguna falló), `PARCIAL` (falló alguna y otra terminó bien) o `FALLIDA` (no terminó bien ninguna; es el caso de las campañas de timeout). El detalle sigue por corrida. El estado de la ejecución no cambia. Las campañas viejas no se reescriben: sin `estado` se lee como desconocido. IAM y `sinca-local` no cambian.

## Risks / Trade-offs

- [El comodín `[*]` dentro del intrínseco puede no funcionar en Step Functions] → se prueba con `campaigns/fallo.json` (2 corridas, una mala) tras el `apply`. Si falla, el implementador se detiene y se evalúa JSONata en esos estados.
- [Borrado/restauración de MLflow depende del comportamiento de la v3.1.0] → tests contra un MLflow en carpeta temporal, como los de `test_import_run.py`.
- [Descartar un run deja la campaña sin promedio ni `icap_zona`] → es lo esperado (D17); se documenta en el spec.
- [`compare` usa la copia local de `descartes.json`] → hay que correr `import_run` tras `descartar`. El aviso de `descartar` lo recuerda, y `compare` avisa si la copia no existe. Las campañas ya importadas no la tienen: avisan hasta que se reimporten.

## Cambios a `decisions.md`

Los hace el arquitecto al cerrar: D24 "nunca se borra de S3; se descarta" (formato de `descartes.json`, comando, regla de consumo, válida para el dashboard `007`) y nota de `estado` en la fila de Campañas. Sin servicios ni herramientas nuevas.
