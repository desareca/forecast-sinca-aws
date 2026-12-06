# AGENTS.md

Leer antes de actuar: este archivo. El arquitecto lee además `decisions.md`; el implementador no, y trabaja con `proposal.md`, `design.md` y `tasks.md` del change.

## Roles

- **Operador:** decide. Corre lo que es solo suyo (ver "Tareas del operador"). Aprueba propuestas, cierres y push.
- **`arquitecto`:** piensa y planifica. No implementa.
  - Explora y redacta `proposal.md`, `design.md` y `tasks.md` (`/opsx-explore`, `/opsx-propose`).
  - Copia en `design.md` las decisiones de `decisions.md` que el change necesita.
  - Corta `tasks.md` en tramos (ver abajo) y marca las paradas `[OPERADOR]`.
  - Propone el criterio de cierre. El operador lo aprueba. No inventa criterios nuevos después.
  - Al cerrar un change: revisa las notas del implementador y actualiza `decisions.md` y `README.md`.
  - Si un tramo crece más de lo previsto, lo vuelve a cortar.
  - Solo edita `openspec/`, `decisions.md` y `README.md`. Commitea sus artefactos (`docs(openspec): ...`); no hace push.
- **`implementador`** (por defecto): ejecuta `tasks.md` (`/opsx-apply`) y archiva (`/opsx-archive`).
  - Avanza solo, sin pedir permiso por cada paso.
  - No rediseña, no cambia criterios ni agrega tareas fuera de `tasks.md`, salvo los ítems de `## Iteraciones` en un change exploratorio (ver abajo).
  - Si algo no calza pero no bloquea, lo anota en `## Notas de implementación` de `tasks.md` y sigue.

## Flujo de un change

1. Arquitecto: conversa la propuesta (texto, sin tocar disco) y, con el visto bueno del operador, corre `/opsx-propose <nombre>`.
2. Operador: revisa los tramos, las paradas y el criterio de cierre en `tasks.md`.
3. Implementador: `/opsx-apply <nombre>`. **Un tramo por sesión** (o 1 a 3 ítems de `## Iteraciones`). Entre tramos, pase automático (ver "Tramos").
4. Cierre: el arquitecto revisa las notas; con la orden del operador, el implementador corre `/opsx-archive`, crea el tag `<nombre>` (ej. `001-bootstrap`) y pide el push.

Un solo change abierto a la vez.

## Tramos

- `tasks.md` agrupa las tareas en `## Tramo N — <objetivo>`, de 3 a 6 tareas cada uno.
- Cada tramo cabe en una sesión y termina con `make test` en verde.
- Al terminar un tramo, el implementador llena la línea `> Traspaso:` del tramo con lo que quedó hecho, lo que sigue y cualquier desvío, en 2 o 3 líneas. La sesión siguiente parte leyendo esa línea.
- **Pase de tramo:** con el traspaso lleno, el implementador llama a `siguiente_tramo` con el nombre del change y termina su respuesta. Se abre sola una sesión nueva en la misma ventana con `/opsx-apply <nombre>`. Solo si se cumple todo:
  - `make test` en verde.
  - Quedan tareas sin marcar en algún `## Tramo`.
  - En este tramo no se agregó nada a `## Notas de implementación` (incluye `HALLAZGO:`).
  - El tramo no terminó en una parada (ver "Cuándo se detiene el implementador").
- Si el tramo siguiente parte con `[OPERADOR]`, el pase igual se hace: la sesión nueva se detiene ahí.
- Si `siguiente_tramo` responde que no se pasa, el implementador se detiene y reporta.
- Si un tramo se alarga, el implementador termina la tarea en curso, deja el traspaso y hace el pase con las mismas condiciones.
- Si el operador escribe `> Traspaso:` en el chat, el implementador llena la línea `> Traspaso:` vigente de `tasks.md` y hace el pase (es orden del operador: no aplican las condiciones).

## Tests

- `make test` usa solo datos sintéticos y corre en pocos minutos.
- Todo test que lea datos reales (`data/training/`, `data/validated/`) lleva la marca `real` y no corre por defecto. Las verificaciones sobre todas las campañas reales también son `real`.
- `make test-real` (sin `make`: `docker compose run --rm dev pytest -q -m real`) se corre solo al cerrar un change que toque el dashboard o el job, o cuando `tasks.md` lo pida.
- Durante un tramo, correr solo los tests de lo que se tocó. `make test` completo, una vez al final del tramo.
- Si un comando largo se corta por tiempo, no relanzarlo: revisar `docker ps`, detener el contenedor que siga corriendo y consultar.

## Changes exploratorios

Solo los declara el arquitecto en `proposal.md`. `tasks.md` trae tramos base y una sección `## Iteraciones`.

- El operador agrega ahí ítems de una línea: `- [ ] I<n> [<página o módulo>] <qué>`.
- El implementador toma 1 a 3 ítems por sesión, en orden, sin pasar por el arquitecto. Un commit por ítem y `make test` en verde. Marca `[x]` con el hash.
- Se detiene (caso 2) si un ítem pide una página nueva, una fuente de datos o una dependencia nueva. Eso lo decide el arquitecto.
- Lo probado que no sirve se borra del código y queda una línea en `## Notas de implementación`.
- Un hallazgo que afecte features, partición o decisiones se anota como `HALLAZGO:` en las notas, sin recomendaciones de modelado. El arquitecto lo lleva a `decisions.md` al cerrar.
- Tras unos 4 ítems hechos desde la última consulta, el implementador pregunta si seguir o cerrar. Las iteraciones no cambian el criterio de cierre.
- En `## Iteraciones` no hay pase de tramo: al terminar los ítems de la sesión, reporta y se detiene.

## Cuándo se detiene el implementador

Solo en estos casos:

1. **Tarea `[OPERADOR]`:** deja el comando exacto en un bloque y espera a que el operador confirme que lo corrió.
2. **Bloqueo o duda mayor:** no la resuelve inventando; explica en 2 o 3 líneas y ofrece opciones.
3. **Fin del tramo sin pase:** no se cumplen las condiciones del pase, o es el último tramo.
4. **Changes exploratorios:** al terminar los ítems de `## Iteraciones` de la sesión, y tras unos 4 ítems desde la última consulta pregunta si seguir o cerrar.
5. **Campaña o lote lanzado:** verifica que partió, informa el tiempo estimado de término y se detiene, sin seguimiento ni pase. El operador vuelve pasado ese tiempo.
6. **Cierre:** `/opsx-archive` y el push a GitHub solo con la orden del operador.

## Tareas del operador

Son `[OPERADOR]` siempre (solo el operador):

1. **Infraestructura y permisos:** `terraform apply/destroy` (IAM, roles, state machines, buckets).
2. **Primer uso de algo nuevo en AWS:** la primera ejecución de una state machine o componente recién desplegado. Validado eso, su uso pasa al implementador.
3. **Borrar o sobrescribir datos:** S3 (`validated/`, `training/`), imágenes de ECR o historial de git. Incluye la ingesta a `validated/`.
4. **Cuenta y credenciales:** `.env`, llaves, el perfil `desareca_dev`, cuotas y presupuesto.
5. **Gasto fuera de lo aprobado:** campañas que no están en el `tasks.md` aprobado, o con otra instancia (p. ej. GPU), otra concurrencia u otro `max_runtime_s`.
6. **Decisiones:** aprobar propuesta y criterio de cierre, elegir entre opciones y confirmar el cierre.

Con consulta previa: push a GitHub (ver "Commits y push").

El implementador hace solo, sin parada:

- Push de la imagen `sinca-train` a ECR y lanzar las campañas o lotes del `tasks.md` aprobado, siempre desde el contenedor con las llaves de `sinca-local` (nunca `desareca_dev`).
- Verificar que partieron (`status`, `lote-status`; sin seguimiento después), importarlas (`import_run.py`) y descartarlas (`descartar`, solo agrega `descartes.json`).
- Si una campaña falla o se pasa de lo previsto, no la relanza: anota y consulta (caso 2).

## Commits y push

- Un commit por tarea. Conventional commits en español, de una línea y como máximo 60 caracteres.
  - Tipos: `feat`, `fix`, `test`, `docs`, `infra`, `chore`.
  - Ejemplo: `feat(ingesta): porta scraper SINCA`.
- Se trabaja sobre `main`. El tag se crea al cerrar el change.
- **Push:** solo al cierre del change o si el operador lo pide. El implementador pregunta antes, con este formato:
  `Push a main: <n> commits — <qué sube, en 1 línea>`

## Estilo

- Lacónico y en lenguaje simple. Primero el resultado.
- Sin repetir el plan ni narrar los pasos.
- Reporte de fin de tramo: qué se hizo, el estado de los tests y qué sigue. Máximo 5 líneas.

## Reglas fijas

- **Credenciales:** solo en `.env` (gitignored). Nunca en código, commits ni documentos. `.env.example` lleva placeholders.
- **AWS:**
  - Terraform y la CLI en el host usan siempre `--profile desareca_dev`, nunca `default`.
  - Los contenedores usan las llaves de `.env`.
- No escribir el Account ID, usuarios ni rutas personales en archivos versionados.
- **IAM:** mínimo privilegio. Nunca `*FullAccess` ni `AdministratorAccess`.
- **Desarrollo y tests:** en Docker (`make test`).
- **Sin sobreingeniería:**
  - Lo mínimo que cumpla el criterio de cierre.
  - Ningún servicio AWS ni herramienta que no esté en `decisions.md` o en el `design.md` del change.
- Ningún target de `make` corre `terraform apply/destroy` ni `git push`.
- Si algo no está en `decisions.md` (arquitecto) o en el `design.md` del change (implementador) y es ambiguo, se pregunta una sola vez.
- Si el operador dice que algo está hecho o que cierta evidencia basta, se acepta.
