Change exploratorio (D13): tramos base 1-4, `## Iteraciones` abierta y cierre (tramo 5). Reglas en `AGENTS.md` ("Changes exploratorios"). Tag al cerrar: `008-dashboard-modelos`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/training/`; todo es local.

## Tramo 1 — Carga de campañas, comunes y sidebar

- [x] 1.1 Crear `dashboard/calc/campaigns.py` (design 2): listar `data_dir()/training`, leer `resumen.json` (decodifica mientras el resultado sea `str`), estado leído o derivado de `corridas`, descartes con `sinca.train.descartes`, y filtrar (`metricas.parquet` + `resumen.json`, sin descartar campaña ni run, no FALLIDA). Tests con carpetas en `tmp_path`: descartada, sin `resumen.json`, estado derivado `PARCIAL`, `resumen.json` doble codificado y `resumen.json` ilegible.
- [x] 1.2 Fixture sintético de `training/` en `tests/dashboard/conftest.py` (design 7): persistencia, A y B con `diagnostico.json`, 6 series, pocas ventanas, una campaña descartada, una sin `resumen.json` y una con `resumen.json` doble codificado.
- [x] 1.3 Crear `dashboard/models.py` (design 3): cargas con `st.cache_data` (clave: campañas y `mtime` de `metricas.parquet`/`descartes.json`) de la tabla por base (`todas` = `metricas.parquet`; `comunes` = `compare.build` con 2 o más campañas, igual a `todas` con 1) y de las predicciones por base (`compare.load_campaign` + `common_predictions`), más `diagnostico.json` por run. `CompareError` sale como un objeto de error, no como excepción. Sin cambiar `compare` salvo un refactor mínimo, anotado.
- [x] 1.4 Agregar a `filters.py` `models_sidebar()` (design 4): multiselect de campañas (por defecto las tres del baseline si existen) y radio de horas (comunes | todas), con claves fijas, que devuelve una `Seleccion`. Sin campañas o sin `data/training/`: `st.info`.
- [x] 1.5 Crear el paquete `pages/modelos/` con las 5 páginas como esqueleto (`resumen`, `ventanas`, `test`, `episodios`, `diagnostico`: `TITLE`, `RANGO = "completo"` y `render()` que llama a `models_sidebar()` y muestra el título), registrarlas (reemplazan `modelos`) y actualizar el test del registro. El smoke las recorre con el fixture. `make test` en verde.
- [x] 1.6 Medir con `data/training/` real la carga de `comunes` con la selección por defecto y el selector (campañas listadas) y anotar los tiempos en el traspaso. Sin optimizar.

> Traspaso: Tramo 1 hecho (1.1-1.5): selector de campañas y base comunes/todas con caché, 5 páginas esqueleto registradas y smoke en verde (`pytest -q`: 321 passed). Medido con `data/` real: selector 0.06 s (las 3 del baseline), tabla de comunes 2.3 s, predicciones comunes 0.8 s, diagnósticos 0.07 s; `rmse_pond` promedio 18.46/19.41/19.28 (valid) y 25.11/23.58/23.26 (test), igual a `baseline.md`. Sin cambios en `compare`. Sigue el Tramo 2 (Resumen).

## Tramo 2 — Resumen

- [x] 2.1 Crear `dashboard/calc/model_summary.py` (design 5): sd de valid por serie y métrica desde las ventanas (`ddof=1`), fila promedio "x (k/6)" con su sd, diferencia contra la persistencia y mejor por fila y tramo (sesgo: más cerca de 0). Tests: sd conocida, promedio de picos con 4 de 6 series, mejor en sesgo con -3 / +1 / +8.
- [x] 2.2 Crear la página Resumen: tarjeta por campaña (estado, `rmse_pond` de test, diferencia contra persistencia y valid) y tabla de `rmse_pond` (6 series y promedio; por modelo, valid media ± sd y test) con el mejor resaltado.
- [x] 2.3 Agregar a Resumen la grilla de `rmse`, `mae`, `sesgo`, `rmse_picos` y `sesgo_picos` y el bloque `icap_zona` (rmse, recall y precisión; sin `ref`).
- [x] 2.4 Test contra los datos reales (se salta si falta `data/training/`): `rmse_pond` promedio en comunes, valid 18.46 / 19.41 / 19.28 y test 25.11 / 23.58 / 23.26. El mismo flujo se prueba con el fixture sintético. `make test` en verde.

> Traspaso: Tramo 2 hecho (2.1-2.4): `calc/model_summary.py` (media y sd ddof=1, promedio "x (k/6)", mejor por fila y `icap_zona`) y la página Resumen con tarjetas, tabla de `rmse_pond`, grilla de 5 métricas y bloque ICAP. Comunes con datos reales igual a `baseline.md` (valid 18.46/19.41/19.28, test 25.11/23.58/23.26); `pytest -q`: 332 passed. Sigue el Tramo 3 (Ventanas y Test).

## Tramo 3 — Ventanas y Test

- [x] 3.1 Crear `dashboard/calc/windows.py`: serie por ventana (serie o promedio, métrica), banda GEC (`sinca.features.build`) y las 5 ventanas de mayor error (sesgo por valor absoluto). Tests con errores conocidos y orden.
- [x] 3.2 Crear la página Ventanas: línea por modelo en las 36 ventanas valid con banda GEC, filtros de serie (+ promedio) y métrica, y tabla de las 5 ventanas de mayor error.
- [x] 3.3 Crear `dashboard/calc/test_series.py`: real vs predicho horario por serie y modelo, umbral del contaminante, y `rmse_pond` por mes del test con `sinca.train.metrics`. Tests: un valor por mes y modelo; coincide con `metrics` sobre las mismas filas.
- [x] 3.4 Crear la página Test: real vs predicho horario (`scattergl`, rangeslider/barra de rango, línea de umbral), filtro de serie, y barras de error por mes y modelo. `make test` en verde.

> Traspaso: Tramo 3 hecho (3.1-3.4): `calc/windows.py` (serie por ventana, banda GEC y top 5 por campaña), página Ventanas, `calc/test_series.py` (horario y `rmse_pond` por mes con `metrics`) y página Test con `scattergl` y barras mensuales. `pytest -q`: 343 passed. Sigue el Tramo 4 (Episodios y Diagnóstico).

## Tramo 4 — Episodios y Diagnóstico

- [x] 4.1 Crear `dashboard/calc/model_episodes.py` (design 5): `aggregate.zone_frame` sobre las predicciones, filtrado a las 23:00 como `aggregate.episode_rows`; matriz de confusión diaria por modelo y tramo, KPIs (recall, precisión, F1, accuracy, tasa de falsas alarmas, conteos), franja y días con fallo. Tests: TP 8 / FN 2 / FP 4 / TN 86 da 0.80 / 0.667 / 0.727 / 0.94 y 4/90; recall y precisión coinciden con las filas `icap_zona` de `metricas.parquet` en "todas" (fixture y, si existe, datos reales).
- [x] 4.2 Crear la página Episodios: KPIs por modelo, franja diaria (acierto, perdido, falsa alarma, normal), tabla de días con fallo filtrable por modelo y filtro de tramo (valid | test). Aviso si una campaña no tiene `icap_zona`.
- [x] 4.3 Crear `dashboard/calc/diagnostics.py`: importancia normalizada a % por serie, excluidas con cobertura y tabla de configuraciones por puntaje con la elegida marcada. Tests: 50 / 30 / 20 suman 100 %; orden por puntaje y elegida marcada.
- [x] 4.4 Crear la página Diagnóstico: solo campañas con `diagnostico.json`, cada bloque solo si el json lo trae (importancia lado a lado, excluidas con cobertura, configuraciones), filtro de serie. Sin la persistencia y sin análisis DMD/Koopman. `make test` en verde.

> Traspaso: Tramo 4 hecho (4.1-4.4): `calc/model_episodes.py` (confusión diaria de `ICAP_zona`, KPIs, franja y días con fallo; recall y precisión iguales a `metricas.parquet` en "todas", fixture y datos reales) con la página Episodios; `calc/diagnostics.py` (importancia %, excluidas y configuraciones) con la página Diagnóstico. `pytest -q`: 351 passed. Sigue el Tramo 5: 5.1 (correr las 5 páginas con `data/` real) y luego las paradas [OPERADOR] 5.2 y 5.4.

## Iteraciones

> Reglas en `AGENTS.md` ("Changes exploratorios"). El operador agrega ítems abajo con el formato `- [ ] I<n> [<página o módulo>] <qué>`; el implementador toma 1 a 3 por sesión, en orden, un commit por ítem y `make test` en verde. Una página nueva, una fuente de datos o una dependencia nueva pasa por el arquitecto. Tras unos 4 ítems hechos, el implementador pregunta si seguir o cerrar. Las iteraciones no cambian el criterio de cierre.

- [x] I1 [resumen] El verde de "mejor" tiene poco contraste con el texto blanco en tema oscuro; fijar color de texto legible en ambos temas. (84a8017)
- [x] I2 [resumen] En la fila promedio, valid: mostrar la cantidad de ventanas con valor en vez del promedio (o además). Toca D25: lo decide el arquitecto. (descartado por el operador)
- [x] I3 [resumen] Transponer la tabla de `rmse_pond`: filas campaña (primero todos los test, luego los valid), columnas series + promedio. (84a8017)
- [x] I4 [resumen] "Otras métricas": una métrica por fila, cada una en un expander que se despliegue y oculte. (84a8017)
- [x] I5 [ventanas] Transponer la tabla de las 5 ventanas de mayor error, para cuando haya más modelos. (3c179e5)
- [x] I6 [test] El rangeslider del gráfico real contra predicho se pierde en tema oscuro; darle colores visibles en ambos temas. (78e8959)
- [x] I7 [episodios] Franja diaria: barra más gruesa y modelos más juntos, lo más parecido a un heatmap sin cambiar el gráfico. (20e9c1c)
- [x] I8 [resumen, ventanas] Quitar los textos "Horas comunes: …" y los avisos de `descartes.json` faltante. (5f56300)
- [x] I9 [resumen] Icono de tooltip en cada métrica con cómo se calcula, lacónico. (revertido: el operador prefiere la grilla sin tooltips; e5877ef)
- [x] I10 [resumen] Quitar "Sin `ref`." del texto de ICAP_zona. (5f56300)
- [x] I11 [test] La línea del valor real con un color de buen contraste en modo claro y oscuro (no solo el fondo del selector). (cc91f0b)
- [x] I12 [episodios] Juntar un poco más los modelos en la franja diaria. (5129480)
- [x] I13 [diagnostico] Quitar el aviso "Sin `diagnostico.json`: <campaña>". (6ac7a65)
- [x] I14 [diagnostico] Quitar el "Sin análisis DMD/Koopman." de Configuraciones. (6ac7a65)

## Tramo 5 — Cierre

- [x] 5.1 Correr las 5 páginas con `data/training/` real (runner del smoke con `SINCA_DATA_DIR=data`) y anotar tiempos y errores.
- [x] 5.2 [OPERADOR] Levantar el dashboard, recorrer las 5 páginas con la selección por defecto y agregar a `## Iteraciones` los ítems que quiera:
  ```powershell
  docker compose up dashboard   # http://localhost:8501
  ```
- [x] 5.3 Verificar el criterio de cierre y dejarlo escrito en el traspaso: (1) las 5 páginas cargan con la selección por defecto sin error; (2) Resumen en comunes coincide con `baseline.md`; (3) una descartada no aparece en el selector; (4) recall y precisión de Episodios coinciden con `metricas.parquet`; (5) `make test` en verde.
- [x] 5.4 [OPERADOR] Confirmar el cierre. Después, el arquitecto lleva el promedio de picos "x (k/6)" (D25) y los `HALLAZGO:` a `decisions.md`, actualiza `README.md` y el spec, y el implementador corre `/opsx-archive` y crea el tag `008-dashboard-modelos`.

> Traspaso: Tramo 5 cerrado; el operador confirmó el cierre (5.4). Las 22 tareas están hechas y las iteraciones I1 a I14 cerradas (I2 descartada, I9 revertida). Las 5 páginas cargan sin error con `data/` real; Resumen en comunes igual a `baseline.md`; descartadas fuera del selector; recall y precisión de Episodios iguales a `metricas.parquet`; `pytest -q`: 351 passed. Queda solo lo del arquitecto (D25 "x (k/6)", `HALLAZGO:` del doble encode, `README.md` y spec) y después `/opsx-archive` con el tag `008-dashboard-modelos`.

## Notas de implementación

- HALLAZGO: `resumen.json` está doble codificado (un string JSON que contiene el JSON) y las campañas previas a 007 no traen `estado`. El dashboard lo decodifica y deriva el estado; no se corrige el origen en este change.
- La sd de valid que muestra Resumen es la dispersión entre las 36 ventanas (no la incertidumbre de la media), y es grande con datos reales: 15-18 en `rmse_pond` porque el error de invierno (jun-ago) triplica al de verano.
- 2.2 y 2.3 comparten un solo commit: son el mismo archivo de página.
- El día de Episodios se guarda como texto `YYYY-MM-DD`: normalizar la medianoche en Santiago falla en el salto DST (2024-09-08 00:00 no existe).
- 5.1: sin excepciones; Streamlit avisa que `use_container_width` está deprecado (afecta a Datos y Modelos por igual).
- I1, I3 e I4 comparten un commit (`84a8017`): son el mismo archivo de página. El resaltado ahora es verde oscuro con texto blanco, legible en ambos temas.
- I2 no se hizo: el operador dejó así la fila promedio (el "x (k/6)" es el número de series, no de ventanas).
- I6 cambia la línea del valor real a gris medio (`#6b7280`) para que se vea en ambos temas; el rangeslider queda con fondo gris claro y borde.
- I8, I9 e I10 comparten un commit (`5f56300`): tocan `resumen.py`. El tooltip iba en un icono `:material/info:` a la derecha de cada expander; I9 se revirtió (`e5877ef`) porque el operador prefiere la grilla sin tooltips.
- I11: la línea del valor real queda en violeta (`#a855f7`), legible sobre fondo claro y oscuro. El rangeslider vuelve al fondo por defecto (aeeb470): el color propio no era necesario con la línea visible.
- I12: alto de la franja = máx(60 + 24 por modelo, 20 + 30 por fila de leyenda), contando el título "Estado" como una fila (3013ae4).
- Corregido al cierre (arquitecto): solo los `diagnostico.json` de A traen `features_excluidas` vacío. B los trae en las 6 series y el bloque se muestra (verificado con `calc.diagnostics.excluidas`); con A y B seleccionadas, A aparece con NaN en esa tabla.
