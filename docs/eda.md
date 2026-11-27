# EDA de datos

Las 4 preguntas de la exploración de datos, con su respuesta, su cifra y la
página del dashboard que la respalda. Las cifras salen de
`sinca.dashboard.calc` sobre `data/` (copia local de `validated/` y
`quarantine/`, pull del 2026-11-23, último dato validado el 2026-11-21).

Rango "completo" (2021-01-01 a 2026-11-21) para Calidad. Rango "eda"
(2021-01-01 a 2025-12-31) para Series, Episodios y Relaciones.

## 1. Calidad: ¿hay huecos o cuarentenas que obliguen a imputar o excluir?

**Respuesta:** Hay huecos, pero pocos. La completitud horaria va de 96,7 %
(Las Encinas MP10) a 99,4 % (Ñielol MP2,5). Los huecos largos del target
están en Las Encinas. Las cuarentenas son 2.085 filas: 2.083 son covariables
de meteo y 2 son picos de MP en Las Encinas. El dashboard no imputa: una hora
sin dato queda sin target y sus lags quedan en NaN. Imputar o excluir queda
para el arquitecto.

**Cifra:** completitud horaria por serie (51.623 h esperadas): 96,7 % a 99,4 %.
Huecos más largos del target: Las Encinas MP10, 724 h (22-dic-2022 a
20-ene-2023), 291 h (25-ene a 6-feb-2024) y 118 h (6-ago a 11-ago-2026).
Cuarentenas: 1.721 humedad, 276 temperatura, 86 presión (covariables) y 2 MP.

**Página / gráfico:** Calidad (rango completo): tabla resumen, heatmap de
completitud mensual, cuarentenas por motivo y estación, huecos más largos.

## 2. Series: ¿qué estacionalidades y diferencias GEC vs resto justifican calendario y Fourier?

**Respuesta:** Sí. La diferencia GEC/resto es grande, sobre todo en MP2,5.
El ciclo diario y el anual son fuertes; el semanal es chico. En GEC, MP es
1,9 a 2,7 veces el resto en MP10 y 4,7 a 5,1 veces en MP2,5. El ciclo diario
en GEC tiene pico entre las 20 y 22 h y mínimo entre las 5 y 6 h. El semanal
en GEC varía poco (±7 %) y en resto casi no varía. Los feriados casi no
correlacionan con el target. Septiembre completo cuenta como GEC en el perfil
mensual (pendiente de confirmar).

**Cifra:** media diaria GEC / resto: Las Encinas MP10 49,1 / 20,9; Ñielol MP10
36,5 / 19,3; Padre Las Casas II MP10 63,4 / 23,9; Las Encinas MP2,5 40,9 / 8,5;
Ñielol MP2,5 30,2 / 6,4; Padre Las Casas II MP2,5 55,2 / 10,9 (µg/m³).
Padre Las Casas II MP10 por hora en GEC: pico 135,7 (20 h), mínimo 29,0 (5 h).
Por mes, Padre Las Casas II MP10: enero 19,4; julio 77,0 (máximo). Por día de
la semana, Padre Las Casas II MP2,5 en GEC: 51,2 (mié) a 59,1 (dom). Correlación
con el target: `fourier_annual_cos` −0,54 (Las Encinas MP10); `dow_sin`,
`dow_cos` e `is_holiday` entre −0,03 y 0,03.

**Página / gráfico:** Series (rango eda): serie diaria con ventana GEC y
umbral; perfiles horario y semanal GEC vs resto; perfil mensual; distribución
por estación.

## 3. Episodios: ¿cuántos días con `ICAP_zona > 100` por año y quién los produce?

**Respuesta:** 360 días entre 2021 y 2025: 81, 85, 74, 71 y 49 por año. Casi
todos los produce MP2,5 de Padre Las Casas II (297 de 360, 82,5 %). Le siguen
MP2,5 de Las Encinas (47) y de Ñielol (16). MP10 no es origen de ningún día
sobre 100. Hay 188 días sobre 200, 99 sobre 300 y ninguno sobre 500. Las
horas con peso `w > 1` son 7,3 % en media de las 6 series; Padre Las Casas II
MP2,5 llega a 19,3 %.

**Cifra:** días con `ICAP_zona > 100` por año: 2021 81, 2022 85, 2023 74, 2024
71, 2025 49. Por origen del máximo: Padre Las Casas II MP2,5 297; Las Encinas
MP2,5 47; Ñielol MP2,5 16. Por tramo: > 200: 188; > 300: 99; > 500: 0. Los 10
peores días tienen ICAP_zona 500, todos de Padre Las Casas II MP2,5 (mayo y
junio de 2021 y 2022). KPI horas con `w > 1`: Padre Las Casas II MP2,5 19,3 %,
Las Encinas MP2,5 13,2 %, Ñielol MP2,5 7,5 %, MP10 entre 0,1 % y 2,8 %.

**Página / gráfico:** Episodios (rango eda): KPIs, días por año y tramo, origen
del máximo, calendario semanal, peores días.

## 4. Relaciones: ¿qué lags de MP y meteo conviene usar y cuánto se parecen las estaciones?

**Respuesta:** La MP depende mucho de su pasado: a 1 h la correlación es alta
y a 24 h hay un pico diario. La temperatura es la variable de meteo con más
relación, con correlación negativa y lag de 0 a 17 h. La presión sube con
unas 12 h de lag y el viento baja con 0 a 4 h. La humedad y la radiación
tienen poca relación o pocos pares (ver H1). La altura de capa límite se
relaciona negativamente con MP. En MP2,5 el mejor lag es 0 h; en MP10, 13 a
14 h. Las Encinas y Padre Las Casas II se parecen (r cerca de 0,8). Ñielol se
parece menos (r 0,5 a 0,65). Padre Las Casas II domina el `ICAP_zona` diario.

**Cifra:** ACF horaria por serie: lag 1 h 0,81 a 0,88; lag 24 h 0,37 a 0,58;
lag 12 h 0,16 a 0,38; lag 168 h 0,18 a 0,37. ACF diaria: lag 1 día 0,66 a
0,81; lag 7 días 0,24 a 0,49. Mejor lag MP vs temperatura: Las Encinas MP10
−0,38 (15 h); Las Encinas MP2,5 −0,41 (0 h); Ñielol MP2,5 −0,41 (1 h); Padre
Las Casas II MP2,5 −0,39 (17 h, con temperatura en solo 39 % de las horas).
Mejor lag MP vs BLH: MP2,5 −0,26 a −0,28 (lag 0 h); MP10 −0,23 a −0,24 (13 a
14 h). Correlación horaria entre series: Las Encinas con Padre Las Casas II
0,81 a 0,83; Ñielol con las otras 0,51 a 0,65. ICAP_zona diario con Padre Las
Casas II: 0,98 (MP10) y 0,99 (MP2,5). Features vs target: `lag_1h` 0,52 a 0,58;
`gec_window` 0,49 a 0,57; `met_temp_lag24` −0,39 a −0,45 (Las Encinas).

**Página / gráfico:** Relaciones (rango eda, modo Diario): correlación entre
series e `ICAP_zona`, ACF y PACF, MP vs meteo, MP vs BLH, features vs target.
