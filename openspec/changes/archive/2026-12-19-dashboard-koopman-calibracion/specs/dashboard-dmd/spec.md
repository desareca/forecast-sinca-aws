## MODIFIED Requirements

### Requirement: Selector y filtros de DMD

La barra lateral de Dinámica SHALL ofrecer una sola campaña a la vez, tomada de las carpetas de `data/training/` que cumplan las reglas de D26 (`metricas.parquet` y `resumen.json`, sin descartes ni estado `FALLIDA`) y además tengan `zona/modos.parquet` o `zona/hp_modos.parquet`. NO SHALL omitir campañas por sus entradas: las campañas con meteo, con calendario, sin entradas y las de 009 SHALL aparecer. `entradas`, `h` y `dim_estado` SHALL leerse de `zona/params.json`; sin `entradas` la campaña se trata como 009 (`dim_estado` = 6·h) y con el archivo ausente o ilegible SHALL mantenerse. La misma regla SHALL aplicar a Diagnóstico → DMD (con `zona/operadores.npz`). SHALL ofrecer la banda (diario, semidiario, lento) y el modo de esa banda (defecto 1). SHALL ofrecer familia y semilla solo si `modos.parquet` trae más de un valor. Con `hp_modos.parquet` NO SHALL ofrecer familia y SÍ semilla, corte y momento, estos dos últimos solo si traen más de un valor. Espectro SHALL ofrecer además la ventana. Las claves SHALL ser fijas para que persistan entre páginas y distintas entre DMD y Koopman HP. Sin campañas aplicables SHALL mostrar un aviso. Solo lectura.

#### Scenario: Campaña sin modos
- **GIVEN** una campaña LightGBM sin `zona/modos.parquet` ni `zona/hp_modos.parquet`
- **WHEN** se arma el selector
- **THEN** no aparece

#### Scenario: Familia única
- **GIVEN** un `modos.parquet` con `familia = dmd` y `semilla = 0` en todas las filas
- **WHEN** se arman los filtros
- **THEN** no se muestran familia ni semilla

#### Scenario: Familia múltiple
- **GIVEN** un `modos.parquet` con dos valores de `familia`
- **WHEN** se arman los filtros
- **THEN** se muestra el filtro de familia

#### Scenario: Campaña con meteo
- **GIVEN** una campaña con `zona/modos.parquet` y `entradas = ["meteo"]` en `zona/params.json`
- **WHEN** se arma el selector de Dinámica o el de Diagnóstico → DMD
- **THEN** aparece, con sus `entradas`, `h` y `dim_estado` de `params.json`

#### Scenario: Solo calendario o sin entradas
- **GIVEN** una campaña con `entradas = ["calendario"]` o `entradas = []`
- **WHEN** se arma el selector
- **THEN** aparece

#### Scenario: Campaña de 009
- **GIVEN** una campaña cuyo `zona/params.json` no trae `entradas`
- **WHEN** se arma el selector
- **THEN** aparece, con `entradas` vacías y `dim_estado` = 6·h

#### Scenario: Params ilegible
- **GIVEN** una campaña con `zona/params.json` ilegible
- **WHEN** se arma el selector
- **THEN** aparece y se trata como sin entradas

#### Scenario: Koopman HP con tres semillas
- **GIVEN** una campaña `koopman_hp` con `hp_modos.parquet` de 3 semillas y dos cortes
- **WHEN** se arma el selector de Espectro
- **THEN** se ofrecen semilla, corte y momento, y no se ofrece familia

#### Scenario: Corte único
- **GIVEN** un `hp_modos.parquet` con un solo corte
- **WHEN** se arma el selector
- **THEN** no se ofrece el filtro de corte

### Requirement: Espectro

Espectro SHALL graficar los λ de la ventana elegida en el plano complejo con el círculo unitario, color por banda y los λ con |λ| > 1 marcados. En `2023-01`, `2025-01` y `test` SHALL mostrar en gris los λ de las réplicas del bootstrap (`replica ≥ 1`) cuando la fuente sea `modos.parquet`. Con `hp_modos.parquet` SHALL graficar λ = r·e^{iθ} de la semilla, corte y momento elegidos, solo con θ ≥ 0, y NO SHALL mostrar bootstrap. En ambos casos, si el modo no trae columnas `peso_<slug>`, SHALL avisar que no hay peso por serie.

#### Scenario: Con bootstrap
- **WHEN** se elige la ventana `test` de una campaña DMD
- **THEN** se ven los λ de las 100 réplicas en gris y los del ajuste original por banda

#### Scenario: Sin bootstrap
- **WHEN** se elige la ventana `2023-02` de una campaña DMD
- **THEN** se ven solo los λ del ajuste original

#### Scenario: Koopman HP
- **GIVEN** una campaña con `hp_modos.parquet`
- **WHEN** se abre Espectro en la ventana `test`
- **THEN** se ven sus λ por banda, sin réplicas, y el aviso de que no hay peso por serie

### Requirement: Estabilidad

Estabilidad SHALL graficar, por ventana, |λ| y el período del modo elegido de la banda. Con `modos.parquet`, en `2023-01`, `2025-01` y `test` SHALL agregar p5–p95 del bootstrap, aplicando la misma regla de banda y el mismo k a cada réplica; una réplica sin ese modo se omite y la página muestra el n usado. Con `hp_modos.parquet` SHALL graficar además la vida media `ln(0,5)/ln(r)` del modo elegido por ventana, sin bootstrap y sin comparación de forma Φ, avisando que la forma por serie no aplica. Un `r ≥ 1` SHALL dejar la vida media en vacío.

#### Scenario: Banda de bootstrap
- **GIVEN** réplicas con |λ| del modo 1 diario conocidos
- **WHEN** se calcula la banda
- **THEN** p5 y p95 salen de las réplicas que tienen ese modo y el n es su cantidad

#### Scenario: Koopman HP
- **GIVEN** una campaña con `hp_modos.parquet` y semilla, corte y momento elegidos
- **WHEN** se abre Estabilidad
- **THEN** se ven |λ|, período y vida media por ventana, sin barras de bootstrap ni bloque de Φ

### Requirement: Cobertura de las páginas DMD

Las páginas de Dinámica SHALL ofrecer toda campaña no descartada y no `FALLIDA` que tenga la fuente de la página, sin excluir por transformación: Resumen, Energía y Familias piden `zona/modos.parquet`; Espectro y Estabilidad aceptan `zona/modos.parquet` o `zona/hp_modos.parquet`; Linealidad pide `zona/hp_linealidad.parquet`. Diagnóstico → DMD SHALL ofrecer las que tengan además `zona/operadores.npz` y no sean log1p. Las campañas fuera de cada una SHALL listarse con su motivo (`sin modos DMD: modelo <x>`, `sin modos Koopman HP: modelo <x>`, `sin hp_linealidad: modelo <x>`, `log1p: Σ SHAP + media ≠ y_pred (expm1)`, `sin operadores`). Una campaña log1p SHALL mostrar en las páginas de Dinámica un aviso de que sus modos y operadores están en espacio log1p y no se comparan con los de su homóloga. Energía y Familias SHALL avisar que Koopman HP no trae peso por serie ni Φ.

#### Scenario: Campaña log en las páginas de Dinámica
- **GIVEN** una campaña con `modos.parquet` y `params.transformacion = "log1p"`
- **WHEN** se arma el selector de Resumen, Espectro, Estabilidad, Familias y Energía
- **THEN** aparece, con el aviso del espacio log1p

#### Scenario: Campaña log en Diagnóstico → DMD
- **GIVEN** la misma campaña
- **WHEN** se arma el selector de Diagnóstico → DMD
- **THEN** no aparece y su motivo es `log1p: Σ SHAP + media ≠ y_pred (expm1)`

#### Scenario: AE
- **GIVEN** una campaña AE sin `modos.parquet` ni `hp_modos.parquet`
- **WHEN** se abre una página de Dinámica
- **THEN** figura en "Fuera de esta sección" con `sin modos DMD: modelo ae_dmd`

#### Scenario: Koopman en Energía
- **GIVEN** una campaña `koopman_hp`
- **WHEN** se abre Energía
- **THEN** figura fuera con su motivo y el aviso de que no trae peso por serie

### Requirement: Las páginas DMD leen el precálculo

Resumen, Espectro, Estabilidad, Familias, Energía y la pestaña DMD de Diagnóstico con `modos.parquet` SHALL leer SHAP, empuje, condición, formas, emparejamientos, estabilidad, energía, reparto, espectro y resumen de `data/precalc/<campaña>/`, sin calcularlos al abrirse la página. Una página NO SHALL leer `operadores.npz` ni llamar a la imputación de meteo. Si falta un archivo, SHALL mostrar un error con el comando exacto de `scripts/precalc_dmd.py` y no calcular. Si `fuentes.json` indica que una fuente cambió, SHALL mostrar un aviso con las fuentes y el comando con `--forzar`, y seguir mostrando lo guardado. Las cifras SHALL ser las que daba el cálculo directo. Las páginas con `hp_modos.parquet`, `hp_linealidad.parquet` y `hp_corte.parquet` SHALL leer esos archivos del run `zona` directamente, sin precálculo, porque los escribe el job y son livianos.

#### Scenario: Falta el precálculo
- **GIVEN** una campaña sin `data/precalc/<campaña>/shap.npz`
- **WHEN** se abre Diagnóstico → DMD
- **THEN** se muestra un error con `precalc_dmd.py <campaña>` y no se calcula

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

## ADDED Requirements

### Requirement: Sección Dinámica

El menú SHALL mostrar la sección `Dinámica` (antes `DMD`) con las páginas Resumen, Espectro, Estabilidad, Familias, Energía y Linealidad, en ese orden. La barra lateral de la sección SHALL titularse `Dinámica`. Los títulos de las páginas NO SHALL cambiar.

#### Scenario: Menú
- **WHEN** se abre el dashboard
- **THEN** el menú muestra `Dinámica` con las seis páginas y no muestra `DMD`

#### Scenario: Páginas previas
- **WHEN** se abre Resumen, Espectro, Estabilidad, Familias o Energía
- **THEN** se comportan como antes del change
