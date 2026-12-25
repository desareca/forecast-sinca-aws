## REMOVED Requirements

### Requirement: Roles de calibración por modelo
**Reason**: los roles (`cal-*`, `calep-*`, G1/G2) salen del dashboard; Calibración usa las tres versiones de cada modelo (D67).
**Migration**: ver `Calibración sobre las tres versiones` de `dashboard-relanzamiento`.

### Requirement: Resumen de Calibración
**Reason**: se rehace sobre las tres versiones, con más cifras y sin veredicto D65.
**Migration**: ver `Resumen de Calibración por versión` de `dashboard-relanzamiento`.

### Requirement: Coeficientes de calibración
**Reason**: los coeficientes salen de `zona/calibracion_v0.json` y `calibracion_v241.json`, con controles por modelo; sin G2.
**Migration**: ver `Coeficientes por modelo` de `dashboard-relanzamiento`.

### Requirement: Bloques apartados
**Reason**: se lee `zona/bloques.json` del modelo, no `calibracion.json.bloques` de un rol.
**Migration**: ver `Bloques por modelo` de `dashboard-relanzamiento`.

### Requirement: Series observadas y calibradas
**Reason**: la serie compara sin calibrar, V0 y V2+V4+V1 contra el observado visible.
**Migration**: ver `Series por modelo` de `dashboard-relanzamiento`.
