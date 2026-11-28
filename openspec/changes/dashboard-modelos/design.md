## Context

El dashboard (D12) tiene la sección Datos y las secciones Modelos y Fase 4 como "próximamente". Ya hay 3 campañas del baseline en `data/training/` (persistencia, LightGBM A y B) y `sinca.train.compare` (D23) sabe calcular métricas por campaña y base (`todas` | `comunes`). D24: lo descartado se ignora.

Estado de los datos locales (verificado):
- `resumen.json` está **doble codificado**: es un string JSON que contiene el JSON. Las campañas previas a 007 no traen `estado`.
- `diagnostico.json` (solo LightGBM, por run): `features_usadas`, `features_excluidas`, `cobertura`, `configs` (`config`, `puntaje`, `ventanas`), `elegida` e `importancia` (ganancia cruda, valores de millones).
- La persistencia no tiene `diagnostico.json`.
- `data/training/` también tiene carpetas sin `metricas.parquet` o sin `resumen.json` (pruebas locales, `smoke`).

## Goals / Non-Goals

**Goals:** 5 páginas de Modelos con selector global; cálculos puros y probados; reusar `compare` sin cambiarlo.

**Non-Goals:** ver "Fuera de alcance" de la propuesta.

## Decisions

**1. Rutas.** La carpeta de campañas es `data_dir()/"training"` (`SINCA_DATA_DIR`, default `data/`). Así los tests usan un fixture sintético bajo el mismo `SINCA_DATA_DIR` de Datos.

**2. Selector de campañas** (`calc/campaigns.py`, puro, sobre una carpeta). Entra una carpeta si:
- tiene `metricas.parquet` y `resumen.json`;
- su `descartes.json` no descarta la campaña (D24; los runs descartados la dejan fuera también, porque quedaría sin promedio ni `icap_zona`);
- su estado no es `FALLIDA`.

Estado: `resumen["estado"]` o, si falta, derivado de `corridas` (todas `SUCCEEDED` = COMPLETA; ninguna = FALLIDA; el resto = PARCIAL). Un `resumen.json` ilegible = campaña fuera, con aviso. La lectura decodifica mientras el resultado sea `str` (el doble encode no se corrige en este change; va como HALLAZGO). Por defecto se preseleccionan las tres del baseline que existan.

**3. Horas "todas" y "comunes"** (`dashboard/models.py`, con `st.cache_data`; clave: campañas ordenadas y `mtime` de sus `metricas.parquet`/`descartes.json`).
- `todas`: tabla de `metricas.parquet` y predicciones de `compare.load_campaign`.
- `comunes` con 2 o más campañas: `compare.build` para la tabla (ya verifica contra `metricas.parquet`) y `compare.common_keys` + `common_predictions` para las páginas que usan predicciones (Test, Episodios).
- `comunes` con 1 campaña = `todas` (`build` exige 2).
- `CompareError` (campañas con otra partición o `y_true` distinto) se muestra con `st.error` y la página se detiene.
- Sin cambios a `compare`. Si hace falta, solo un refactor mínimo, anotado en las notas.
- El tiempo de `build` con los datos reales se mide en el tramo 1; si pasa de ~15 s, spinner y nada más.

**4. Sidebar global de Modelos** (`filters.models_sidebar()`): multiselect de campañas y radio de horas, con claves fijas para que persistan entre las páginas de Modelos. Cada página lo llama y recibe una `Seleccion` (campañas, base). Sin campañas seleccionadas o sin `data/training/`: `st.info`. Filtros propios de cada página (serie, métrica, tramo) también en la barra lateral, como Datos.

**5. Cálculos propios del dashboard** (`calc/`, puros, sin streamlit; el ref no se muestra, D8):
- **sd de valid:** desviación con `ddof=1` de las ventanas valid, por serie y métrica (como `aggregate`).
- **Promedio de 6 series:** valor = media de las series que tienen valor (mostrado "x (k/6)", `k` = series con valor); sd = desviación de la media-por-ventana de las series con valor en esa ventana. Para `rmse_pond`, `rmse`, `mae` y `sesgo` las 6 siempre tienen valor y coincide con el promedio de `metricas.parquet`. Para `rmse_picos` y `sesgo_picos` difiere de él (que exige las 6): se registra como D25 en `decisions.md` al cerrar.
- **Mejor por fila:** el menor valor en `rmse_pond`, `rmse`, `mae` y `rmse_picos`; el más cercano a 0 en sesgo; se resalta por tramo (valid y test aparte).
- **Ventanas:** 36 ventanas valid por serie y métrica; el promedio usa la regla de arriba. Top 5 de mayor error (en sesgo, por valor absoluto). La banda GEC viene de `sinca.features.build` (`GEC_START`/`GEC_END`).
- **Test:** real vs predicho horario con `scattergl`, rangeslider y línea de umbral por contaminante (MP10 150, MP2.5 50); `rmse_pond` por mes con `sinca.train.metrics` y el mismo `n` mínimo de `compare`.
- **Episodios:** `aggregate.zone_frame` sobre las predicciones de la base, filtrado a las 23:00 locales como `aggregate.episode_rows` (día = timestamp de esa fila, solo horas con las 6 series). Matriz de confusión diaria por modelo y tramo (`valid` | `test`), con recall, precisión, F1, accuracy, tasa de falsas alarmas y conteos. Franja: acierto (TP), perdido (FN), falsa alarma (FP), normal (TN). Si falta una serie en una campaña, no hay `icap_zona`: la página lo avisa.
- **Diagnóstico:** solo campañas con `diagnostico.json` en algún run; cada bloque aparece si el json lo trae. Importancia normalizada a % por serie (suma 100). Excluidas con cobertura. Configuraciones ordenadas por `puntaje` (menor = mejor) con la `elegida` marcada.

**6. Páginas.** Paquete `pages/modelos/` con `resumen`, `ventanas`, `test`, `episodios` y `diagnostico`; cada una con `TITLE`, `RANGO` y `render()`, y 5 líneas en el registro (id `modelos_resumen`, etc.; reemplazan `modelos`). Rango `"completo"`: no usan `data.py` ni las capas de `validated/`, salvo la fecha GEC (constante).

**7. Tests.** Fixture sintético de `training/` bajo el `SINCA_DATA_DIR` de `conftest.py`: 3 campañas (persistencia, A y B con diagnóstico), 6 series, pocas ventanas, `resumen.json` doble codificado en una y con `estado` en otra, una campaña descartada y una sin `resumen.json`. Los tests contra los datos reales de `data/training/` (cifras de `baseline.md`, recall y precisión de `metricas.parquet`) se saltan si la carpeta no existe.

## Risks / Trade-offs

- [`compare.build` lento con 3 campañas reales] → caché y medición en el tramo 1; sin optimizar sin una iteración.
- [El doble encode de `resumen.json` puede corregirse más adelante] → la lectura acepta string o dict.
- [Campañas con otras series o partición rompen las horas comunes] → `CompareError` visible, no una excepción.
- [El promedio de picos de la página no coincide con `metricas.parquet`] → se muestra "x (k/6)" y se registra en `decisions.md`.

## Cambios a `decisions.md`

Los hace el arquitecto al cerrar: D25 (promedio de picos "x (k/6)" y sd del promedio, calculados en el dashboard) y el HALLAZGO del doble encode, con `resumen.json` previo a 007 sin `estado`. Sin servicios ni herramientas nuevas.
