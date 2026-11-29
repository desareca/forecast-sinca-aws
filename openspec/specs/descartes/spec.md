# descartes

## Purpose

Descartar campañas o runs sin borrar nada de S3, y hacer que el import a MLflow y la comparación los ignoren por defecto.
## Requirements
### Requirement: Archivo de descartes
Una campaña SHALL poder descartarse sin borrar nada de S3, mediante `training/<campaña>/descartes.json`, aparte de `campaign.json` (que no se modifica). El archivo SHALL tener la forma `{"campana": {"motivo", "fecha"} | null, "runs": {"<slug>": {"motivo", "fecha"}}}`. Un archivo ausente SHALL significar que nada está descartado.

#### Scenario: Campaña entera
- **WHEN** se descarta una campaña
- **THEN** `descartes.json` tiene `campana` con motivo y fecha, y `campaign.json` queda igual

#### Scenario: Sin archivo
- **WHEN** una campaña no tiene `descartes.json`
- **THEN** ninguna campaña ni run figura como descartado

### Requirement: Comando descartar
`campaign.py descartar <campaña> [--run <slug>] --motivo "..."` SHALL escribir solo en S3 el ítem descartado (la campaña, o el run con `--run`) sin perder los ítems previos. SHALL fallar si falta `--motivo`, si no existe `campaign.json`, si el `--run` no es una corrida de la campaña o si el ítem ya está descartado. En una campaña multiserie (run `zona`) SHALL aceptar solo el descarte de la campaña completa y rechazar `--run`. NO SHALL tocar `data/` ni MLflow.

#### Scenario: Descartar un run
- **WHEN** se corre `descartar <campaña> --run pm25-enc --motivo "timeout"`
- **THEN** `runs` de `descartes.json` incluye `pm25-enc` con motivo y fecha, y el resto del archivo no cambia

#### Scenario: Ya descartado
- **WHEN** se descarta otra vez el mismo ítem
- **THEN** el comando termina con error y el motivo original queda igual

#### Scenario: Run inexistente
- **WHEN** el `--run` no es una corrida de la campaña
- **THEN** el comando termina con error y no escribe

#### Scenario: Run de una campaña multiserie
- **WHEN** se corre `descartar <campaña-dmd> --run pm25-enc --motivo "x"`
- **THEN** el comando termina con error que indica que la campaña multiserie se descarta entera y no escribe

#### Scenario: Campaña multiserie entera
- **WHEN** se corre `descartar <campaña-dmd> --motivo "x"`
- **THEN** `descartes.json` tiene `campana` con motivo y fecha

### Requirement: Lo descartado se ignora por defecto
`import_run.py` y `compare.py` SHALL ignorar las campañas y los runs descartados, y SHALL aceptar `--incluir-descartes` para considerarlos.

#### Scenario: Campaña descartada en la comparación
- **WHEN** se comparan 3 campañas y una está descartada, sin el flag
- **THEN** la comparación usa las otras 2 y avisa cuál excluyó

#### Scenario: Con el flag
- **WHEN** se corre `compare.py ... --incluir-descartes`
- **THEN** la campaña descartada entra en la comparación

