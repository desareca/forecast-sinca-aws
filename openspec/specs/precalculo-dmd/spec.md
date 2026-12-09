# precalculo-dmd Specification

## Purpose
TBD - created by archiving change dashboard-ae-dmd. Update Purpose after archive.
## Requirements
### Requirement: Script de precálculo
`scripts/precalc_dmd.py [campaña …] [--forzar]` (y `make precalc-dmd`) SHALL calcular, por campaña, los artefactos que leen las páginas DMD y escribirlos en `data/precalc/<campaña>/`: SHAP (si no es log1p), empuje (si hay calendario), condición, ventanas y emparejamientos de familias, formas Φ, estabilidad y energía por (banda, modo), reparto por banda, espectro, resumen y `fuentes.json`. Sin campañas SHALL procesar todas las de la sección DMD. SHALL usar el código de las páginas actuales (misma fórmula) y compartir la meteo reimputada de cada ventana entre SHAP y empuje. Solo SHALL leer `data/training/` y `data/validated/`; NO SHALL escribir fuera de `data/precalc/` ni tocar el job.

#### Scenario: Campaña completa
- **GIVEN** una campaña DMDc con calendario sin precálculo
- **WHEN** se corre el script
- **THEN** quedan todos los artefactos en `data/precalc/<campaña>/`, incluido el empuje

#### Scenario: Campaña log1p
- **GIVEN** una campaña log1p sin calendario
- **WHEN** se corre el script
- **THEN** no se escribe `shap.npz` ni `empuje.parquet`, y el resto de los artefactos sí

#### Scenario: Sin escribir fuera
- **WHEN** se corre el script
- **THEN** `data/training/` y `data/validated/` no cambian

### Requirement: Recalcular solo si falta
El script SHALL calcular cada artefacto solo si su archivo no existe. `--forzar` SHALL recalcularlos. Cada archivo SHALL escribirse a un temporal y renombrarse, de modo que un corte no deje archivos a medias. Una corrida repetida SHALL terminar sin recalcular nada y sin cambiar las fechas de modificación.

#### Scenario: Segunda corrida
- **GIVEN** una campaña con todos sus artefactos
- **WHEN** se corre el script de nuevo
- **THEN** no calcula nada y los archivos conservan su fecha de modificación

#### Scenario: Retomar
- **GIVEN** una corrida cortada tras escribir `shap.npz`
- **WHEN** se corre de nuevo
- **THEN** no recalcula `shap.npz` y calcula los que faltan

#### Scenario: Forzar
- **GIVEN** una campaña con todos sus artefactos
- **WHEN** se corre con `--forzar`
- **THEN** todos se reescriben

### Requirement: Fuentes y avisos
`fuentes.json` SHALL guardar, por cada fuente leída (`operadores.npz`, `modos.parquet`, `modos_temporada.parquet`, `configs.json`, `params.json`, `meteo_test.parquet` si existe y los archivos de `validated/` usados), la fecha de modificación (`mtime_ns`) y el tamaño. El dashboard SHALL comparar esos valores con los actuales y, si difieren, mostrar un aviso con las fuentes cambiadas y el comando con `--forzar`, sin recalcular.

#### Scenario: Sin cambios
- **GIVEN** un precálculo y fuentes sin tocar
- **WHEN** se abre una página
- **THEN** no hay aviso

#### Scenario: Fuente más nueva
- **GIVEN** un precálculo y un `modos.parquet` reescrito después
- **WHEN** se abre una página
- **THEN** el aviso nombra `modos.parquet` y sugiere `--forzar`

### Requirement: Formas Φ y tope de disco
`formas.npz` SHALL guardar Φ de cada ventana (modos con Im ≥ 0, columnas a norma 1) en complex64, una clave por ventana. Solo el detalle Forma de Familias SHALL leerla. Si el total de `data/precalc/` pasa de 2 GB, la implementación SHALL detenerse y consultar.

#### Scenario: Φ en complex64
- **WHEN** se escribe `formas.npz`
- **THEN** cada arreglo es complex64 y sus columnas tienen norma 1 (atol 1e-5)

#### Scenario: Familias sin formas
- **GIVEN** `ventanas.parquet` y `pares.parquet` sin `formas.npz`
- **WHEN** se abre Familias
- **THEN** el mapa y la tabla de familias se arman y solo el detalle Forma muestra el error de precálculo faltante

### Requirement: Equivalencia con el cálculo directo
Lo leído de `data/precalc/` SHALL ser igual al cálculo directo con las mismas fuentes: SHAP, empuje, condición, estabilidad, energía, reparto y resumen (atol 1e-6); formas con tolerancia de complex64 (atol 1e-5). Σ SHAP + media SHALL igualar el `y_pred` del test y el `predictions.parquet` del job.

#### Scenario: Campaña sintética
- **GIVEN** una campaña sintética con meteo y calendario
- **WHEN** se compara el precálculo con el cálculo directo
- **THEN** coinciden y Σ SHAP + media = `predicho`

