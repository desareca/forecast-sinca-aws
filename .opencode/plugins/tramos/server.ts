// Parte servidor (opencode v2): registra siguiente_tramo.
// Antes de anotar el pase revisa tasks.md: deben quedar tareas en "## Tramo"
// y debe haber avance desde el ultimo pase (evita ciclos). Si no, no pasa.
// El pase queda en el metadata del resultado; la parte TUI lo ejecuta.
import { Plugin } from "@opencode/plugin"
import { Schema } from "effect"
import { existsSync, readFileSync } from "node:fs"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"

// Raiz del repo: este archivo vive en <repo>/.opencode/plugins/tramos/.
// No depende del directorio de trabajo del servidor (process.cwd() puede ser otro).
const RAIZ = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..", "..")

function rutaTasks(change: string): string | undefined {
  for (const base of [RAIZ, process.cwd()]) {
    const ruta = join(base, "openspec", "changes", change, "tasks.md")
    if (existsSync(ruta)) return ruta
  }
  return undefined
}

const NOMBRE = /^[a-z0-9][a-z0-9-]*$/

// Cuenta tareas solo en secciones "## Tramo" (ignora Iteraciones y notas).
function contar(texto: string) {
  let enTramo = false
  let hechas = 0
  let pendientes = 0
  for (const linea of texto.split(/\r?\n/)) {
    if (linea.startsWith("## ")) enTramo = linea.startsWith("## Tramo")
    else if (enTramo && /^\s*- \[[xX]\]/.test(linea)) hechas++
    else if (enTramo && /^\s*- \[ \]/.test(linea)) pendientes++
  }
  return { hechas, pendientes }
}

export default Plugin.define({
  id: "tramos",
  async setup(ctx) {
    const ultimo = new Map<string, number>() // change -> tareas hechas en el ultimo pase

    const noPasa = (motivo: string) => ({
      content: `No se pasa de tramo: ${motivo}. Detente y reporta al operador.`,
      metadata: {},
    })

    const reg = await ctx.tool.transform((tools) => {
      tools.add({
        name: "siguiente_tramo",
        options: { codemode: false },
        description:
          "Anota un pase de tramo para la sesión actual. Cuando la sesión termine, se abre una sesión nueva con /opsx-apply <change>. Llamar solo al cerrar un tramo limpio (AGENTS.md, Tramos), con el traspaso lleno.",
        input: Schema.Struct({ change: Schema.String }),
        execute: async ({ change }) => {
          if (!NOMBRE.test(change)) return noPasa(`nombre de change inválido (${change})`)

          const ruta = rutaTasks(change)
          let texto: string
          try {
            if (ruta === undefined) throw new Error("sin tasks.md")
            texto = readFileSync(ruta, "utf8")
          } catch {
            return noPasa(`no encontré openspec/changes/${change}/tasks.md`)
          }

          const { hechas, pendientes } = contar(texto)
          if (pendientes === 0) return noPasa("no quedan tareas en los tramos")
          const previo = ultimo.get(change)
          if (previo !== undefined && hechas <= previo) return noPasa("sin avance desde el último pase")
          ultimo.set(change, hechas)

          return {
            content: `Pase anotado (${change}, ${pendientes} tareas pendientes). Termina tu respuesta; la sesión nueva se abre sola.`,
            metadata: { tramo: change },
          }
        },
      })
    })
    return () => reg.dispose()
  },
})
