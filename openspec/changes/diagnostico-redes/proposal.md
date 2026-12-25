## Why

D68 dejó pendiente leer las redes del corte final de los `rl-*`: faltan aportes por serie en Diagnóstico y Familias/Energía de Koopman HP y AE. Se calcula offline en local, sin reentrenar ni tocar S3 (D66–D68).

## What Changes

- **A. Diagnóstico › Redes** para los 7 visibles `rl-khp-*` (con `@x5`) y `rl-ae-*`: aporte por salida y serie, y por grupo de retardo, con gradientes integrados (base `x=0, c=0`, 32 pasos), media de 3 semillas, test. Igual que DMD.
- **B. Dinámica › Familias y Energía**:
  - `rl-khp-*`: modos del bloque lineal del aumentado (`Φ = V_r·w`) y amplitudes sobre train, formato de precálculo DMD; semilla 0.
  - `rl-ae-*`: solo energía en el latente, avisada; Familias no aplica.
- **Precálculo**: `scripts/precalc_redes.py` (`make precalc-redes`), por modelo visible (`<carpeta>` y `@x5`), en `data/precalc/`, atómico, `fuentes.json`, solo si falta, `--forzar`.
- **Controles**: completitud Σ aportes + base ≈ `f(x)`; control lineal exacto; reconstrucción del test ≤ 1e-3 µg/m³.

## Capabilities

### New Capabilities
- `diagnostico-redes`: atribución y dinámica de redes precaculadas y su lectura.

### Modified Capabilities
- `dashboard-modelos`: pestaña Redes y cobertura.
- `dashboard-dmd`: Familias y Energía con Koopman HP y AE.

## Criterio de cierre

`make test` verde; `make precalc-redes` sobre los 7 sin errores y `data/precalc/` < 2 GB; `make test-real` smoke: Redes muestra los 7 con las 4 vistas; Familias carga 4 Koopman y excluye AE con motivo; Energía carga 4 Koopman + 3 AE en latente; completitud dentro de tolerancia en los 7 y control lineal exacto en test; el operador revisa en pantalla.

## Fuera de alcance

Entrenar, S3, cortes 10/20, calibración, elegir modelo, empuje, medias de semillas en Dinámica, salidas de los jobs.

## Impact

`scripts/precalc_redes.py`, `calc/` (atribución, dinámica de redes, cobertura), páginas Diagnóstico y Dinámica, `Makefile`, tests, README y `decisions.md` al cierre.
