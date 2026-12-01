# dashboard Specification

## Purpose
TBD - created by archiving change dashboard-datos. Update Purpose after archive.
## Requirements
### Requirement: Dashboard extensible por registro
El dashboard SHALL armar su navegación desde un registro de páginas, agrupadas por sección (Datos, Modelos, DMD). Cada página SHALL ser un módulo con título, rango y `render()`. Agregar una página SHALL requerir solo el módulo y una línea en el registro. Datos SHALL tener sus 5 páginas, Modelos sus 5 páginas y DMD sus 5 páginas.

#### Scenario: Páginas del registro
- **WHEN** se construye el registro
- **THEN** la sección Datos tiene Calidad, Series, Episodios, Relaciones y Meteo, Modelos tiene Resumen, Ventanas, Test, Episodios y Diagnóstico, y DMD tiene Resumen, Espectro, Estabilidad, Familias y Energía y método

#### Scenario: Página nueva
- **WHEN** se agrega un módulo con `render()` y una línea en el registro
- **THEN** aparece en el menú y el smoke test la recorre sin cambios adicionales

### Requirement: Rango de datos por página
Cada página SHALL declarar su rango: "completo" o "eda". "eda" SHALL excluir todo dato con `timestamp` desde 2026-01-01 y SHALL aplicarse a los datos de entrada antes de construir las features.

#### Scenario: Corte eda
- **GIVEN** datos hasta 2026-11
- **WHEN** una página "eda" carga los datos
- **THEN** el último `timestamp` es de 2025-12-31 y ningún target usa datos de 2026

#### Scenario: Rango completo
- **WHEN** Calidad carga los datos
- **THEN** incluye 2026 completo

### Requirement: Cálculos puros y probados
Los cálculos de cada página SHALL vivir en funciones sin dependencia de Streamlit y con tests con fixtures. Las páginas SHALL limitarse a graficar.

#### Scenario: Completitud y huecos
- **GIVEN** una serie horaria con un hueco de 5 horas conocido
- **WHEN** se calculan completitud mensual y huecos
- **THEN** el hueco aparece con inicio, fin y 5 horas, y la completitud del mes baja en esa proporción

### Requirement: Episodios por día calendario
Un día SHALL ser de episodio si `ICAP_zona > 100`. El ICAP de un día en una serie SHALL salir del promedio del día calendario (00–23 h) con al menos 18 horas válidas; `ICAP_zona` del día es el máximo de las series disponibles, y el origen del máximo es la serie que lo produce. Episodios SHALL mostrar además el porcentaje de horas con peso `w > 1` (target sobre el umbral: MP10 150, MP2.5 50), por serie y en promedio.

#### Scenario: Promedio con pocas horas
- **GIVEN** un día con 17 horas válidas en una serie
- **WHEN** se calcula su ICAP del día
- **THEN** esa serie no aporta ese día

#### Scenario: Máximo entre series
- **GIVEN** un día en que MP2.5 de Las Encinas da ICAP 120 y las demás series dan menos
- **WHEN** se calcula `ICAP_zona`
- **THEN** vale 120, el origen es Las Encinas MP2.5 y el día cuenta como episodio

#### Scenario: Horas con peso mayor que 1
- **GIVEN** una serie MP10 con 10 de 100 filas con target sobre 150
- **WHEN** se calcula el KPI
- **THEN** da 10 %

### Requirement: Smoke test de todas las páginas
Un test SHALL recorrer todas las páginas del registro con datos de prueba y fallar si alguna lanza un error.

#### Scenario: Una página rota
- **GIVEN** una página que lanza una excepción en `render()`
- **WHEN** corre el smoke test
- **THEN** el test falla y nombra la página

### Requirement: Modo exploratorio
`tasks.md` SHALL tener un tramo base acotado y una sección `## Iteraciones` abierta con ítems de una línea, ejecutables sin pasar por el arquitecto salvo que pidan una página, fuente de datos o dependencia nuevas.

#### Scenario: Ítem que pide una página nueva
- **WHEN** un ítem de Iteraciones pide una página que no existe
- **THEN** el implementador se detiene y lo consulta con el arquitecto

