## REMOVED Requirements

### Requirement: Sección AE y selector
**Reason**: la sección AE pasa a los modelos `rl-ae-*` y `rl-khp-*` y a los archivos `hp_*`.
**Migration**: ver `Sección AE con los modelos visibles` de `dashboard-relanzamiento`.

### Requirement: Reconstrucción por serie
**Reason**: la reconstrucción sale de `zona/hp_reconstruccion.parquet` (valid y test, con timestamp).
**Migration**: ver `Reconstrucción desde hp_reconstruccion` de `dashboard-relanzamiento`.

### Requirement: Curvas de entrenamiento
**Reason**: las curvas salen de `zona/hp_curvas.json`.
**Migration**: ver `Entrenamiento desde hp_curvas` de `dashboard-relanzamiento`.

### Requirement: Configs de la búsqueda
**Reason**: `configs.json` de los `rl-*` trae `elegida`, `configs` y `sin_eleccion`, sin búsqueda GEC.
**Migration**: ver `Configs de los relanzados` de `dashboard-relanzamiento`.
