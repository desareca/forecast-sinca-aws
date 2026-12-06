// Parte TUI (opencode v2): aviso de carga, guarda el pase y lo ejecuta al terminar la sesión.
// Las guardias (tareas pendientes, avance) estan en server.ts.
import { Plugin } from "@opencode/plugin/tui"

const COMANDO = "opsx-apply"

export default Plugin.define({
  id: "tramos",
  setup(ctx) {
    const pases = new Map<string, string>() // sesión -> change anotado

    ctx.ui.toast.show({ message: "plugin tramos cargado", variant: "info" })

    // La herramienta terminó con pase anotado: guardarlo para esa sesión.
    const offTool = ctx.data.on("session.tool.success", (e) => {
      const tramo = e.data.metadata?.tramo
      if (typeof tramo === "string") pases.set(e.data.sessionID, tramo)
    })

    // La sesión quedó inactiva (equivalente v2 de session.idle).
    const offIdle = ctx.data.on("session.execution.succeeded", async (e) => {
      const origen = e.data.sessionID
      const change = pases.get(origen)
      if (change === undefined) return
      pases.delete(origen)

      try {
        const directory = ctx.data.session.get(origen)?.location.directory
        const nueva = await ctx.client.session.create(directory ? { location: { directory } } : {})
        // Misma pestaña: la nueva toma el lugar de la anterior, que se cierra (la sesión no se borra).
        const lugar = ctx.ui.tabs.list().findIndex((t) => t.sessionID === origen)
        ctx.ui.tabs.open(nueva.id)
        if (lugar >= 0) ctx.ui.tabs.move(nueva.id, lugar)
        ctx.ui.router.navigate({ type: "session", sessionID: nueva.id })
        ctx.ui.tabs.close(origen)
        await ctx.client.session.command({ sessionID: nueva.id, name: COMANDO, text: change })
      } catch (err) {
        ctx.ui.toast.show({ message: `Pase fallido: ${String(err)}`, variant: "error" })
      }
    })

    return () => {
      offTool()
      offIdle()
    }
  },
})
