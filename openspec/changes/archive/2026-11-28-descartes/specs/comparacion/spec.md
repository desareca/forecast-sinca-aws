## ADDED Requirements

### Requirement: Descartes en la comparación
`compare.py` SHALL excluir por defecto, según el `descartes.json` de `data/training/<campaña>/`, las campañas descartadas (con un aviso que nombra la campaña) y los runs descartados de las demás. Un run descartado SHALL dejar a su campaña sin esa serie: sin promedio de las 6 series ni `icap_zona`, y esa serie queda fuera de las horas comunes. Con `--incluir-descartes` NO SHALL filtrar nada. Si tras excluir quedan menos de 2 campañas, el script SHALL terminar con error.

#### Scenario: Campaña descartada
- **WHEN** se comparan persistencia, A y B, y B está descartada
- **THEN** la comparación se hace con persistencia y A, y el script avisa que excluyó B

#### Scenario: Run descartado
- **WHEN** el run `pm25-enc` de A está descartado
- **THEN** A no tiene `pm25-enc`, promedio ni `icap_zona`, y `pm25-enc` no cuenta en las horas comunes

#### Scenario: Menos de 2 campañas
- **WHEN** quedan menos de 2 campañas tras excluir
- **THEN** el script termina con error

#### Scenario: Con el flag
- **WHEN** se corre con `--incluir-descartes`
- **THEN** las campañas y runs descartados entran como cualquier otro y la consistencia con `metricas.parquet` se verifica igual

### Requirement: Copia local de descartes
Si falta `descartes.json` en `data/training/<campaña>/`, `compare.py` SHALL avisar con una línea que nombra la campaña y pide correr `import_run.py`, y SHALL seguir sin excluir nada de esa campaña.

#### Scenario: Copia ausente
- **WHEN** una campaña importada antes de este change no tiene `descartes.json` local
- **THEN** el script avisa que corra `import_run.py <campaña>` y compara igual

#### Scenario: Copia vacía
- **WHEN** `descartes.json` local está vacío
- **THEN** el script no avisa

### Requirement: Campañas con distintas series
`compare.py` SHALL aceptar campañas con distintos conjuntos de series. Las horas comunes SHALL incluir solo las series presentes en todas; el promedio de las 6 series y el `icap_zona` SHALL calcularse solo para las campañas y bases que tengan las 6 series, y quedar vacíos en las demás.

#### Scenario: Una serie frente a seis
- **WHEN** se comparan la persistencia (6 series) y una campaña de 1 serie
- **THEN** la comparación incluye esa serie en las dos, y las comunes no traen promedio ni `icap_zona`
