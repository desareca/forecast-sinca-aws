## Why

En `koopman` la dinámica entrenada no superó a su `@pre` y ρ(k) quedó cerca de 1 (el latente no es lineal ni se mueve lo suficiente). Este change prueba 4 hiperparámetros (D58–D60) y deja guardado lo necesario para diagnosticar sin reentrenar. Comparativo, no exige ganar.

## What Changes

- Modelo `koopman_hp` (módulo nuevo `koopman_hp.py`; `koopman.py` y sus campañas no cambian). Fijo: encoder MLP, ReLU, calendario, precalentado (E0 = 30), `L_pred` ponderada con los `w` de `rmse_pond`.
- 24 combinaciones: `w_lin` ×1/×5/×20 del valor medido; decoder MLP o lineal (`MP = C·z`); estado aumentado no/sí (`z = [V_rᵀx ; enc(x)]`, V_r fija; con aumentado P entrenable, sin aumentado P fija); r sigmoide o `1 − e^s`.
- Una corrida de 60 épocas con cortes 15/30/45/60; E se elige en valid entre los cortes.
- Dos fases, 4 campañas cada una (aumentado × decoder): búsqueda (24 combos, 12 ventanas + test, 1 semilla) y reajuste (la elegida, 37 ventanas × 3 semillas), para cumplir ≤ 10 h por campaña.
- Salidas: pérdidas por época (con numerador y denominador de `L_lin`), ρ(k) y error de red y dinámica por corte, modos y `cond(P)` por corte, predicciones por hora, `@pre` y `@ridge`, y las redes de las 4 elegidas. Verificación de salidas (parada en la prueba si falta algo).
- `import_run.py --con-redes`; descriptivo y cobertura en Modelos.
- Prueba corta en AWS (`khp-prueba`, descartable) antes de lanzar.

## Capabilities

### New Capabilities
- `koopman-hp`: modelo, pérdida, fases, salidas, redes, verificación, prueba corta y campañas.

### Modified Capabilities
- `campanas`: `import_run.py` no baja `zona/redes/` salvo `--con-redes`.

## Impact

`src/sinca/train/` (`koopman_hp.py` nuevo, `config.py`, `zona.py`), `scripts/import_run.py`, `src/sinca/dashboard/calc/campaigns.py` y `cobertura.py` (solo descriptivo y cobertura), `scripts/analisis_koopman_hp.py`, `campaigns/` (`khp-prueba` y 8 JSON), `EXPERIMENT-LOG.md`. Sin dependencias ni infraestructura nuevas. Gasto esperado ~35–39 h de jobs (~16–18 USD); prueba ≤ 1,5 USD; el máximo por topes se informa tras la prueba.

## Criterio de cierre

1. Prueba corta hecha sin paradas (salidas completas, red reproduce su corte), `w_lin` base y cotas informados; `khp-prueba` descartada.
2. 8 campañas `COMPLETA`, cada una dentro de su `max_runtime_s` y con cota ≤ 10 h.
3. `verificacion.json` de las 8 sin faltantes ni vacíos; 120 redes por campaña de reajuste; en el mismo equipo una red cargada reproduce la predicción de su corte (1e-5, tests sintéticos); en local, la media de las 3 semillas de redes entrenadas en EC2 reproduce la predicción en los 4 cortes (dif. máx. ≤ 1e-2 µg/m³) y el `rmse_pond` de test recalculado con las redes cargadas coincide con el importado a 1e-3.
4. `EXPERIMENT-LOG` con las 5 preguntas, el efecto de cada hiperparámetro, los 3 niveles de D60 y la regla de mejora.
5. `make test` y `make test-real` en verde.

## Fuera de alcance

Dashboard (`dashboard-koopman` sigue pendiente), GRU y Conv1D, log del target, `combinacion`, medir E0, pesos de otras pérdidas, pérdida con los 24 pasos.
