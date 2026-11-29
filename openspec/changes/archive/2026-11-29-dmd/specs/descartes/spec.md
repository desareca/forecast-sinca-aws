## MODIFIED Requirements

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
