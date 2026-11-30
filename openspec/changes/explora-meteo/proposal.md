## Why

`dmd-entradas` (011) pone 9 series de meteo SINCA en el estado del DMD con la regla B de D19 (cobertura ≥ 0,5 solo en 2024-2025). En la medición del Tramo 1.4 el estado con meteo baja a ~40 % de filas en test y a ~68 % de pares en 2024-2025 con `h = 96`. No sabemos qué series causan los huecos ni si en otras ventanas (2023, 2026) la cobertura es peor que en 2024-2025. Antes de lanzar 6 campañas en AWS hay que mirar la meteo y decidir qué series entran y con qué regla.

Change **exploratorio** (D13), de solo lectura sobre `data/validated/`. Un solo tramo base y `## Iteraciones`. No toca el modelo ni `train/`.

## What Changes

- Página nueva **Meteo** en la sección Datos (Calidad no la absorbe: ya trae resumen, mapa, cuarentenas y huecos de MP, y esta suma otras tres cosas).
- **Completitud mensual** por (estación, variable) de meteo SINCA, 2021 → 2026, mapa de calor.
- **Huecos de más de 4 h** por (estación, variable): resumen (cantidad, horas totales, hueco mayor) y lista con fecha y duración.
- **% de horas con estado completo** (24 retardos, huecos ≤ 4 h interpolados como D28/D38) por ventana (36 valid + test), con selector de series: todas, sin `Nielol|rhum`, o elegir; barras por ventana y heatmap serie × ventana.
- Check **"Con MP (h)"** (h = 48, 72, 96): combina la meteo elegida con la máscara estricta de MP de D28 y da el % real de horas con estado del DMDc completo.
- `calc/quality.py`: `monthly_completeness` y `target_gaps` ganan parámetros opcionales (variables, rango fijo, sin tope) sin cambiar su resultado por defecto.
- Cierre: `HALLAZGO:` con las cifras, y el arquitecto redacta la propuesta de qué series entran y con qué regla (cobertura por ventana). El operador decide; `dmd-entradas` se retoma con eso.

## Capabilities

### New Capabilities
- `dashboard-meteo`: página Meteo (completitud, huecos > 4 h, estado completo por ventana).

### Modified Capabilities
- `dashboard`: la sección Datos pasa a 5 páginas.

## Impact

`src/sinca/dashboard/` (`calc/quality.py`, `calc/meteo.py` nuevo, `pages/datos/meteo.py` nuevo, `data.py`, `registry.py`) y sus tests. Sin Terraform, sin dependencias nuevas, sin AWS. `dmd-entradas` queda pausado tras el Tramo 3 (D40); su Tramo 4 no se toca hasta cerrar este change.

## Criterio de cierre

1. La página Meteo carga con `data/validated/` real y muestra las tres vistas, con el selector de series.
2. Los cálculos tienen tests con datos sintéticos (hueco de 4 h interpolado y de 5 h no; 28 h sin estado completo por un hueco de 5 h; la máscara de MP exige la hora `t` observada) y `make test` en verde, con `train/` sin cambios.
3. Un `HALLAZGO:` en las notas con: % de estado completo (valid y test) con todas las series y quitando cada una, solo meteo y con MP, ventanas bajo 60 %, y huecos > 4 h por serie. Con MP y `Todas`, el test coincide con el de la medición 1.4 de `dmd-entradas` (±2 puntos).
4. El arquitecto deja la propuesta de series y regla en `decisions.md` para decisión del operador.

## Fuera de alcance

Open-Meteo, `blh` y variables de meteo nuevas; cambiar la regla de MP; cambiar `series_meteo` o la regla B (se propone, no se hace aquí); imputar; otros modelos.
