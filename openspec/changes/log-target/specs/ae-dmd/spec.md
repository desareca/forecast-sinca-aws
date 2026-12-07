## ADDED Requirements

### Requirement: AE β = 0 con `log1p`
Con `transformacion = "log1p"` (solo `beta = 0` y `entradas = ["meteo"]`), el AE SHALL entrenar y reconstruir en z-log y predecir los 24 pasos latentes de cada fila, decodificando el instante de cada paso. El **ensamble** de las semillas SHALL ser la media por paso en escala log; luego SHALL aplicarse la vuelta a µg/m³ (design 3 de `log-target`). La búsqueda de 12 configs (`d` {16, 32, 64, 128} × ridge {1e-2, 1e-3, 1e-4}), las 12 ventanas de puntaje (`paso_ventanas` = 3, con 2023-01 reemplazada por 2023-02), las 3 semillas, las 20 épocas fijas sin parada y la selección por F1 dentro del 2 % SHALL ser las de `ae-dmd`, evaluadas con la salida sin corrección. El reajuste de las 37 ventanas SHALL calcular `σ²` con el `train` del ensamble y producir ambas salidas. La reconstrucción del instante `t` (`reconstruccion.parquet`) SHALL ser `expm1` del valor desnormalizado en log, sin tope ni corrección, y `rmse_rec` SHALL quedar en z-log. Con `transformacion` ausente el resultado SHALL ser idéntico al de antes.

#### Scenario: Ensamble en log
- **GIVEN** 3 semillas con pasos distintos
- **WHEN** se ensambla
- **THEN** los pasos son la media en log de las 3 y la predicción sale de `finalizar` sobre esa media

#### Scenario: Equivalencia lineal del AE
- **WHEN** se promedian en z los 24 pasos de una red
- **THEN** el resultado es igual, dentro de 1e-6, al que da `predict_range_ae` antes de desnormalizar

#### Scenario: Misma búsqueda
- **WHEN** corre el AE con `log1p`
- **THEN** `configs.json` trae 12 entradas con las mismas `d` y ridge que la campaña homóloga y `control_test`

#### Scenario: Reconstrucción
- **WHEN** se escribe `reconstruccion.parquet` de una campaña log
- **THEN** está en µg/m³ (`expm1` del log desnormalizado) y `rmse_rec` de `configs.json` está en z-log
