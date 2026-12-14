## ADDED Requirements

### Requirement: Redes de campaña fuera del import por defecto
`import_run.py <campaña>` NO SHALL bajar `zona/redes/` salvo con `--con-redes`. Con la bandera SHALL bajarlas a `data/training/<campaña>/zona/redes/`. El resto del import (métricas, MLflow, descartes) NO SHALL cambiar.

#### Scenario: Sin la bandera
- **WHEN** la campaña trae `zona/redes/` con 120 archivos y se corre `import_run.py <campaña>`
- **THEN** `data/training/<campaña>/zona/` no tiene `redes/` y el resto se baja igual

#### Scenario: Con la bandera
- **WHEN** se corre `import_run.py <campaña> --con-redes`
- **THEN** los 120 archivos quedan en `data/training/<campaña>/zona/redes/`
