## MODIFIED Requirements

### Requirement: Dashboard extensible por registro
El dashboard SHALL armar su navegación desde un registro de páginas, agrupadas por sección (Datos, Modelos, Fase 4). Cada página SHALL ser un módulo con título, rango y `render()`. Agregar una página SHALL requerir solo el módulo y una línea en el registro. Modelos SHALL tener sus 5 páginas y Fase 4 sus 4 páginas.

#### Scenario: Páginas del registro
- **WHEN** se construye el registro
- **THEN** la sección Datos tiene Calidad, Series, Episodios y Relaciones, Modelos tiene Resumen, Ventanas, Test, Episodios y Diagnóstico, y Fase 4 tiene Resumen, Espectro, Estabilidad y Energía y método

#### Scenario: Página nueva
- **WHEN** se agrega un módulo con `render()` y una línea en el registro
- **THEN** aparece en el menú y el smoke test la recorre sin cambios adicionales
