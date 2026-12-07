## ADDED Requirements

### Requirement: Partición GEC y fuera de GEC
`scripts/split_gec.py` SHALL recibir 1 o más campañas importadas y calcular, sobre las horas comunes de las campañas dadas (D23), las métricas separadas en GEC (1 abr–15 sep) y fuera de GEC, por campaña y tramo (`valid` con las ventanas juntas, `test` y `ref`). La hora SHALL asignarse por el `timestamp` de la fila `t` en hora local. Por zona SHALL entregar `rmse_pond` y `rmse` (medias de las 6 series) y, del `ICAP_zona`, el F1 con tp, fp, fn, tn y días, calculados con las horas de esa zona. Un F1 sin denominador SHALL quedar nulo. NO SHALL modificar `metricas.parquet`. Salida: `data/comparacion/<nombre>-gec.md` y `.parquet`.

#### Scenario: Corte de GEC
- **GIVEN** predicciones con horas del 15 y del 16 de septiembre
- **WHEN** se parten
- **THEN** las del 15 van a GEC y las del 16 a fuera de GEC

#### Scenario: Horas comunes
- **WHEN** una campaña no predice una hora que otra sí
- **THEN** esa hora no cuenta en ninguna de las dos zonas

#### Scenario: F1 nulo
- **WHEN** una zona no tiene episodios reales ni predichos
- **THEN** el F1 queda nulo y tp, fp, fn, tn y días se informan igual

#### Scenario: Metricas.parquet intacto
- **WHEN** corre el script
- **THEN** ningún `metricas.parquet` cambia
