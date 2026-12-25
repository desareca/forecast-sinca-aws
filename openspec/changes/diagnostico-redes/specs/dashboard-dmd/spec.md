## MODIFIED Requirements

### Requirement: Cobertura de las páginas DMD

Las páginas de Dinámica SHALL ofrecer todo modelo visible que tenga la fuente de la página, sin excluir por transformación: Resumen pide `zona/modos.parquet` (solo DMD/DMDc); Energía y Familias aceptan `zona/modos.parquet` y, en `rl-khp-*` y `rl-ae-*`, el precálculo de redes (`data/precalc/<clave>/`); Familias NO SHALL incluir `rl-ae-*` (motivo `AE: sin V_r, sin Φ por serie`) y Energía SÍ los incluye en el latente; Espectro y Estabilidad aceptan `zona/modos.parquet`, `zona/hp_modos.parquet` o `zona/operadores.npz` (los autovalores de la `A` de AE); Linealidad acepta `zona/hp_linealidad.parquet` o, para las DMD/DMDc, `data/comparacion/rho-dmd-offline.parquet`. Diagnóstico → DMD SHALL ofrecer las que tengan además `zona/operadores.npz` y no sean log1p; Diagnóstico → Redes SHALL ofrecer los `rl-khp-*` y `rl-ae-*` con `zona/redes/`. Las campañas fuera de cada una SHALL listarse con su motivo (`sin modos DMD: modelo <x>`, `sin modos Koopman HP: modelo <x>`, `sin hp_linealidad: modelo <x>`, `log1p: Σ SHAP + media ≠ y_pred (expm1)`, `sin operadores`, `AE: sin V_r, sin Φ por serie`). Una campaña log1p SHALL mostrar en las páginas de Dinámica un aviso de que sus modos y operadores están en espacio log1p y no se comparan con los de su homóloga.

#### Scenario: Campaña log en las páginas de Dinámica
- **GIVEN** una campaña con `modos.parquet` y `params.transformacion = "log1p"`
- **WHEN** se arma el selector de Resumen, Espectro, Estabilidad, Familias y Energía
- **THEN** aparece, con el aviso del espacio log1p

#### Scenario: Campaña log en Diagnóstico → DMD
- **GIVEN** la misma campaña
- **WHEN** se arma el selector de Diagnóstico → DMD
- **THEN** no aparece y su motivo es `log1p: Σ SHAP + media ≠ y_pred (expm1)`

#### Scenario: AE en Espectro
- **GIVEN** `rl-ae-mlp` con `operadores.npz`
- **WHEN** se abre Espectro
- **THEN** aparece y muestra los autovalores de su `A`

#### Scenario: AE en Energía
- **GIVEN** `rl-ae-mlp` con el precálculo de redes
- **WHEN** se abre Energía
- **THEN** aparece y muestra la energía en el latente

#### Scenario: AE en Familias
- **GIVEN** `rl-ae-mlp`
- **WHEN** se abre Familias
- **THEN** figura fuera con `AE: sin V_r, sin Φ por serie`

#### Scenario: Koopman en Energía y Familias
- **GIVEN** `rl-khp-ridge` (y `@x5`) con el precálculo de redes
- **WHEN** se abren Energía y Familias
- **THEN** aparecen y leen su precálculo en formato DMD

### Requirement: Las páginas DMD leen el precálculo

Resumen, Espectro y Estabilidad con `modos.parquet` SHALL leer SHAP, empuje, condición, formas, emparejamientos, estabilidad, energía, reparto, espectro y resumen de `data/precalc/<campaña>/` (DMD), sin calcularlos al abrirse la página. En `rl-khp-*` y `rl-ae-*`, Familias y Energía y la pestaña Redes de Diagnóstico SHALL leer su precálculo (`data/precalc/<clave>/`) escrito por `scripts/precalc_redes.py`, sin calcularlo al abrirse. Una página NO SHALL leer `operadores.npz` de DMD ni llamar a la imputación de meteo. Si falta un archivo, SHALL mostrar un error con el comando exacto de `scripts/precalc_dmd.py` o `scripts/precalc_redes.py` según corresponda y no calcular. Si `fuentes.json` indica que una fuente cambió, SHALL mostrar un aviso con las fuentes y el comando con `--forzar`, y seguir mostrando lo guardado. Las cifras SHALL ser las que daba el cálculo directo. Las páginas con `hp_modos.parquet`, `hp_linealidad.parquet` y `hp_corte.parquet` SHALL leer esos archivos del run `zona` directamente, sin precálculo, porque los escribe el job y son livianos.

#### Scenario: Falta el precálculo
- **GIVEN** una campaña sin `data/precalc/<campaña>/shap.npz`
- **WHEN** se abre Diagnóstico → DMD
- **THEN** se muestra un error con `precalc_dmd.py <campaña>` y no se calcula

#### Scenario: Falta el precálculo de redes
- **GIVEN** un `rl-*` sin `data/precalc/<clave>/energia.parquet`
- **WHEN** se abre Energía
- **THEN** se muestra un error con `precalc_redes.py <clave>` y no se calcula

#### Scenario: Fuente cambiada
- **GIVEN** un `operadores.npz` con otra fecha de modificación que la de `fuentes.json`
- **WHEN** se abre una página de esa campaña
- **THEN** se muestra un aviso con `--forzar` y la página sigue mostrando lo guardado

#### Scenario: Sin cálculo al abrir
- **GIVEN** el precálculo completo de una campaña
- **WHEN** se abre cada página de Dinámica
- **THEN** no se llama a `dmd_shap.cargar`, `empuje.calcular`, `modes.condicion` ni a la imputación de meteo

#### Scenario: Igual que el cálculo directo
- **GIVEN** el precálculo de una campaña y el cálculo directo con las mismas fuentes
- **WHEN** se comparan SHAP, empuje, condición y resumen
- **THEN** coinciden (atol 1e-6)

#### Scenario: Koopman HP sin precálculo
- **GIVEN** una campaña `koopman_hp` sin `data/precalc/<campaña>/`
- **WHEN** se abre Espectro, Estabilidad o Linealidad
- **THEN** la página carga desde `zona/hp_*.parquet`, sin error de precálculo

### Requirement: Energía y método

Energía y método SHALL mostrar, por ventana, la energía GEC y la del resto del modo elegido, el número de condición de la matriz de modos y el reparto de energía por banda (%). La condición SHALL leerse del precálculo (`condicion.json`, calculada con `eig(K)` de cada ventana de `operadores.npz`, alineada con `modos.parquet` mediante `sinca.train.modos.ordered_indices`; en `rl-khp-*` con `eig(A)` de la ventana y semilla 0, y en `rl-ae-*` con la `A` latente y semilla 0). NO SHALL haber bootstrap de energía ni de importancia. En las campañas DMD/DMDc con calendario SHALL mostrar además el empuje del calendario, leído del precálculo (`empuje.parquet`): por ventana (36 valid y `test`), la razón `‖B̃·c_t‖ / ‖Ã·x̃_t‖` en el estado reducido, con mediana y p5–p95 sobre las horas usables del tramo `valid` (el `test` en la 37ª), con `c_t` en z-score y la meteo reimputada con el `fit` de cada ventana. En `rl-khp-*` y `rl-ae-*` NO SHALL ofrecerse empuje del calendario. Sin calendario en DMD/DMDc SHALL mostrar un aviso. Una ventana sin horas usables SHALL quedar vacía, sin error.

#### Scenario: Reparto
- **GIVEN** energías de modos repartidas en las bandas diario, semidiario, lento y otras
- **WHEN** se calcula el reparto
- **THEN** suma 100 % por ventana

#### Scenario: Condición
- **GIVEN** un `K` diagonalizable con autovectores ortogonales
- **WHEN** se calcula la condición
- **THEN** vale 1

#### Scenario: Empuje del calendario
- **GIVEN** `Ã = 0` y `B̃c_t` de norma 1 en las horas de una ventana
- **WHEN** se calcula la razón
- **THEN** es muy grande (o infinita) y mediana y p5–p95 se calculan sobre las horas finitas; con `B̃ = 0` la razón es 0

#### Scenario: Campaña sin calendario
- **GIVEN** una campaña DMD/DMDc con `entradas = []` o `["meteo"]`
- **WHEN** se abre Energía y método
- **THEN** el empuje del calendario muestra un aviso y el resto de la página se ve igual

#### Scenario: Red sin empuje
- **GIVEN** `rl-khp-ridge` o `rl-ae-mlp` precalculado
- **WHEN** se abre Energía y método
- **THEN** no se ofrece empuje del calendario y se ve energía, condición y reparto
