"""Analisis local de las 8 campanas de `koopman_hp` (design 17).

Lee `data/training/<campana>/zona/` de las campanas de busqueda y reajuste y
escribe en `data/comparacion/` una tabla por pregunta y por hiperparametro:

- `koopman-hp-analisis-p1-movimiento.md`: `quieto/den_lin` y `rho` por k, combo
  y corte.
- `koopman-hp-analisis-p2-errores.md`: error de red frente a error de dinamica
  en ug/m3 y `rho`.
- `koopman-hp-analisis-p3-curvas.md`: `lin`, `num_lin` y `den_lin` inicio,
  final y razon.
- `koopman-hp-analisis-p4-rho-ventana.md`: `rho` por ventana (mes) y zona.
- `koopman-hp-analisis-p5-pendiente.md`: pendiente de `lin` en las ultimas 15
  epocas y cambio entre cortes.
- `koopman-hp-analisis-hiper-<hiper>.md`: efecto marginal de cada
  hiperparametro en valid y test.
- `koopman-hp-analisis-semilla0.md` (si hay redes locales): búsqueda semilla 0
  frente a reajuste en el test (informativo).

Las funciones puras viven en `sinca.train.hp_analisis` (task 13.1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.train import hp_analisis as ha

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
OUT_DIR = ROOT / "data" / "comparacion"


def _json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(valor, nd: int = 4) -> str:
    if valor is None:
        return ""
    if isinstance(valor, (bool, np.bool_)):
        return "si" if bool(valor) else "no"
    if isinstance(valor, (int, np.integer)):
        return str(int(valor))
    if isinstance(valor, (float, np.floating)):
        if not np.isfinite(valor):
            return ""
        return f"{float(valor):.{nd}g}"
    return str(valor)


def md_table(df: pd.DataFrame, nd: int = 4) -> str:
    """Tabla markdown simple, sin depender de `tabulate`."""
    if df is None or df.empty:
        return "(sin filas)"
    cabecera = [str(c) for c in df.columns]
    lineas = [
        "| " + " | ".join(cabecera) + " |",
        "| " + " | ".join("---" for _ in cabecera) + " |",
    ]
    for fila in df.itertuples(index=False, name=None):
        celdas = [_fmt(v, nd).replace("|", "\\|") for v in fila]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def _escribir(path: Path, titulo: str, descripcion: str, tabla: pd.DataFrame, nd: int = 4):
    texto = f"# {titulo}\n\n{descripcion}\n\n{md_table(tabla, nd=nd)}\n"
    path.write_text(texto, encoding="utf-8")
    return path


def cargar_campanas(data_dir: Path) -> list[dict]:
    """Descubre las campanas `koopman_hp` de busqueda y reajuste importadas."""
    salida: list[dict] = []
    for carpeta in sorted(Path(data_dir).iterdir()):
        if not carpeta.is_dir():
            continue
        zona = carpeta / "zona"
        campaign = _json(carpeta / "campaign.json")
        if not campaign or campaign.get("modelo") != "koopman_hp":
            continue
        if not (zona / "hp_linealidad.parquet").is_file():
            continue
        params_doc = _json(zona / "params.json", {}) or {}
        params = params_doc.get("params") or {}
        configs_doc = _json(zona / "configs.json", {}) or {}
        elegida = params.get("elegida") or configs_doc.get("elegida")
        if not elegida and configs_doc.get("configs"):
            for fila in configs_doc["configs"]:
                if fila.get("elegida"):
                    elegida = {
                        "w_lin_factor": fila.get("w_lin_factor"),
                        "param_r": fila.get("param_r"),
                        "corte": fila.get("corte"),
                    }
                    break
        if not elegida:
            continue
        fase = str(params.get("fase") or "busqueda")
        combo_elegido = f"x{int(elegida['w_lin_factor'])}_{elegida['param_r']}"
        salida.append(
            {
                "campana": carpeta.name,
                "carpeta": carpeta,
                "zona": zona,
                "fase": fase,
                "aumentado": bool(params.get("aumentado", False)),
                "decoder": str(params.get("decoder", "mlp")),
                "entradas": list(params.get("entradas") or ["meteo", "calendario"]),
                "elegida": {
                    "w_lin_factor": int(elegida["w_lin_factor"]),
                    "param_r": str(elegida["param_r"]),
                    "corte": int(elegida["corte"]),
                },
                "combo_elegido": combo_elegido,
                "configs": configs_doc,
            }
        )
    return salida


def _meta(campana: dict) -> dict:
    return {
        "campana": campana["campana"],
        "fase": campana["fase"],
        "aumentado": campana["aumentado"],
        "decoder": campana["decoder"],
    }


def cargar_tablas(campanas: list[dict]):
    lineales: list[pd.DataFrame] = []
    errores: list[pd.DataFrame] = []
    curvas: list[dict] = []
    configs: list[dict] = []
    for campana in campanas:
        meta = _meta(campana)
        zona = campana["zona"]
        lin = pd.read_parquet(zona / "hp_linealidad.parquet")
        err = pd.read_parquet(zona / "hp_error.parquet")
        for nombre, valor in meta.items():
            lin[nombre] = valor
            err[nombre] = valor
        lineales.append(lin)
        errores.append(err)
        doc = _json(zona / "hp_curvas.json", {}) or {}
        for curva in doc.get("curvas") or []:
            curvas.append({**curva, **meta})
        if campana["fase"] == "busqueda":
            for fila in campana["configs"].get("configs") or []:
                item = {**meta, **{k: v for k, v in fila.items() if k != "combo"}}
                item.setdefault("w_lin_factor", (fila.get("combo") or {}).get("w_lin_factor"))
                item.setdefault("param_r", (fila.get("combo") or {}).get("param_r"))
                configs.append(item)
    tabla_lin = pd.concat(lineales, ignore_index=True) if lineales else pd.DataFrame()
    tabla_err = pd.concat(errores, ignore_index=True) if errores else pd.DataFrame()
    return tabla_lin, tabla_err, curvas, pd.DataFrame(configs)


# --- Preguntas ----------------------------------------------------------------
def pregunta_1(linealidad: pd.DataFrame) -> pd.DataFrame:
    """`quieto/den_lin` y `rho` por k, combo y corte (variante aprendida)."""
    datos = linealidad[linealidad["variante"] == "aprendida"]
    return ha.movimiento_por_k(
        datos,
        claves=(
            "campana",
            "fase",
            "aumentado",
            "decoder",
            "combo",
            "corte",
            "tramo",
            "k",
        ),
    ).sort_values(["fase", "campana", "combo", "corte", "tramo", "k"])


def pregunta_2(error: pd.DataFrame, linealidad: pd.DataFrame) -> pd.DataFrame:
    """Error de red frente a error de dinamica en ug/m3 y `rho`."""
    claves = (
        "campana",
        "fase",
        "aumentado",
        "decoder",
        "combo",
        "corte",
        "tramo",
        "k",
    )
    datos_err = error[error["variante"] == "aprendida"]
    datos_lin = linealidad[linealidad["variante"] == "aprendida"]
    return ha.error_red_dinamica(datos_err, datos_lin, claves=claves).sort_values(
        ["fase", "campana", "combo", "corte", "tramo", "k"]
    )


def pregunta_3(curvas: list[dict]) -> pd.DataFrame:
    """`lin`, `num_lin` y `den_lin` inicio, final y razon (mediana por campana/combo)."""
    detalle = ha.resumen_curvas(curvas)
    if detalle.empty:
        return detalle
    return (
        detalle.groupby(["campana", "combo", "campo"], sort=True, dropna=False)
        .agg(
            n=("epocas", "size"),
            epocas=("epocas", "median"),
            inicio=("inicio", "median"),
            final=("final", "median"),
            razon=("razon", "median"),
        )
        .reset_index()
        .sort_values(["campana", "combo", "campo"])
    )


def pregunta_4(linealidad: pd.DataFrame, campanas: list[dict]) -> pd.DataFrame:
    """`rho` por ventana (mes) y zona para la combinacion elegida de cada campana."""
    partes = []
    for campana in campanas:
        elegida = campana["elegida"]
        datos = linealidad[
            (linealidad["campana"] == campana["campana"])
            & (linealidad["combo"] == campana["combo_elegido"])
            & (linealidad["corte"] == elegida["corte"])
            & (linealidad["variante"] == "aprendida")
        ]
        if datos.empty:
            continue
        partes.append(
            ha.rho_por_ventana(
                datos,
                claves=(
                    "campana",
                    "fase",
                    "aumentado",
                    "decoder",
                    "combo",
                    "corte",
                    "tramo",
                    "ventana",
                    "zona",
                ),
            )
        )
    if not partes:
        return pd.DataFrame()
    return pd.concat(partes, ignore_index=True).sort_values(
        ["fase", "campana", "tramo", "ventana", "zona"]
    )[["campana", "fase", "combo", "corte", "tramo", "ventana", "zona", "n", "rho"]]


def pregunta_5(curvas: list[dict], campo: str = "lin", n: int = 15) -> pd.DataFrame:
    """Pendiente de `lin` en las ultimas 15 epocas y cambio entre cortes."""
    filas = []
    for curva in curvas:
        historial = curva.get("historial") or []
        if not historial:
            continue
        valores = ha.valores_cortes(historial, campo=campo)
        cambios = ha.cambios_entre_cortes(historial, campo=campo)
        filas.append(
            {
                "campana": curva.get("campana"),
                "fase": curva.get("fase"),
                "combo": curva.get("combo"),
                "epocas": len(historial),
                "pendiente": ha.pendiente_ultimas(historial, campo=campo, n=n),
                **{f"lin_{c}": valores.get(c, np.nan) for c in ha.CORTES},
                "cambio_15_30": cambios.get(30, np.nan),
                "cambio_30_45": cambios.get(45, np.nan),
                "cambio_45_60": cambios.get(60, np.nan),
            }
        )
    if not filas:
        return pd.DataFrame()
    detalle = pd.DataFrame(filas)
    return (
        detalle.groupby(["campana", "fase", "combo"], sort=True, dropna=False)
        .agg(
            n=("epocas", "size"),
            epocas=("epocas", "median"),
            pendiente=("pendiente", "median"),
            lin_15=("lin_15", "median"),
            lin_30=("lin_30", "median"),
            lin_45=("lin_45", "median"),
            lin_60=("lin_60", "median"),
            cambio_15_30=("cambio_15_30", "median"),
            cambio_30_45=("cambio_30_45", "median"),
            cambio_45_60=("cambio_45_60", "median"),
        )
        .reset_index()
        .sort_values(["fase", "campana", "combo"])
    )


def _semilla0(campanas: list[dict], data_dir: Path) -> pd.DataFrame | None:
    """Búsqueda semilla 0 frente a reajuste en el test (informativo)."""
    con_redes = []
    for campana in campanas:
        if campana["fase"] != "reajuste":
            continue
        corte = campana["elegida"]["corte"]
        red = campana["zona"] / "redes" / f"test_s0_c{corte}.pt"
        if red.is_file():
            con_redes.append((campana, red))
    if not con_redes:
        return None
    from sinca.ingest.store import Store
    from sinca.train import aedmd, koopman_hp, partition, zona_frame

    frame = zona_frame.load(
        Store(str(Path(data_dir).parent)), entradas=con_redes[0][0]["entradas"]
    )
    ventana = zona_frame.ventana_data(frame, partition.TEST_WINDOW)
    ini, fin = ventana.tramos["test"]
    columnas = [
        "pm25-plc2",
        "pm10-plc2",
        "pm25-nie",
        "pm10-nie",
        "pm25-enc",
        "pm10-enc",
    ]
    busquedas = {
        (c["aumentado"], c["decoder"]): c
        for c in campanas
        if c["fase"] == "busqueda"
    }
    filas = []
    for campana, red in con_redes:
        busqueda = busquedas.get((campana["aumentado"], campana["decoder"]))
        if busqueda is None:
            continue
        cargado = koopman_hp.cargar_red(red.read_bytes())
        a, b = koopman_hp._matriz_y_b(cargado["dinamica"], ventana)
        pred = np.asarray(
            aedmd.predict_range_ae(ventana, cargado["red"], a, b, 144, 24, ini, fin),
            dtype=float,
        )
        hp = pd.read_parquet(busqueda["zona"] / "hp_predicciones.parquet")
        elegida = busqueda["elegida"]
        filas_hp = hp[
            (hp["tramo"] == "test")
            & (hp["combo"] == busqueda["combo_elegido"])
            & (pd.to_numeric(hp["corte"], errors="coerce") == elegida["corte"])
            & (hp["variante"] == "aprendida")
        ]
        if filas_hp.empty:
            continue
        ref = filas_hp[columnas].to_numpy(dtype=float)
        filas.append(
            {
                "reajuste": campana["campana"],
                "busqueda": busqueda["campana"],
                "combo": busqueda["combo_elegido"],
                "corte": elegida["corte"],
                "dif_max": ha.dif_maxima(pred, ref),
                "filas": int(np.isfinite(pred).sum()),
            }
        )
    if not filas:
        return None
    return pd.DataFrame(filas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analisis local de koopman_hp.")
    parser.add_argument("--data", default=str(DATA_DIR), help="carpeta data/training")
    parser.add_argument("--out", default=str(OUT_DIR), help="carpeta de salida")
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    campanas = cargar_campanas(data_dir)
    if not campanas:
        print(f"ERROR: no hay campanas koopman_hp en {data_dir}", file=sys.stderr)
        return 1
    linealidad, error, curvas, configs = cargar_tablas(campanas)
    escritos = []

    escritos.append(
        _escribir(
            out_dir / "koopman-hp-analisis-p1-movimiento.md",
            "koopman-hp P1: movimiento y rho por k, combo y corte",
            "Variante aprendida; se suman ventanas, semillas, zonas y tramos. "
            "`rho = sqrt(sum(num_lin)/sum(quieto))`; `quieto_den = sum(quieto)/sum(den_lin)`.",
            pregunta_1(linealidad),
        )
    )
    escritos.append(
        _escribir(
            out_dir / "koopman-hp-analisis-p2-errores.md",
            "koopman-hp P2: error de red frente a error de dinamica",
            "Variante aprendida; RMSE en ug/m3 sobre todas las series y horas de la clave. "
            "MLP frente a lineal se lee en `decoder`.",
            pregunta_2(error, linealidad),
        )
    )
    escritos.append(
        _escribir(
            out_dir / "koopman-hp-analisis-p3-curvas.md",
            "koopman-hp P3: lin, num_lin y den_lin por epoca",
            "Mediana por campana, combo y campo de inicio, final y razon (final/inicio) "
            "de cada corrida.",
            pregunta_3(curvas),
        )
    )
    escritos.append(
        _escribir(
            out_dir / "koopman-hp-analisis-p4-rho-ventana.md",
            "koopman-hp P4: rho por ventana (mes) y zona",
            "Combinacion elegida de cada campana, variante aprendida, por tramo y zona.",
            pregunta_4(linealidad, campanas),
        )
    )
    escritos.append(
        _escribir(
            out_dir / "koopman-hp-analisis-p5-pendiente.md",
            "koopman-hp P5: pendiente de lin en las ultimas 15 epocas y cortes",
            "Mediana por campana y combo; `cambio_X` es lin en ese corte menos el corte anterior.",
            pregunta_5(curvas),
        )
    )

    marginal = ha.marginales(configs)
    for hiper in ha.HIPERPARAMETROS:
        tabla = marginal[marginal["hiperparametro"] == hiper]
        escritos.append(
            _escribir(
                out_dir / f"koopman-hp-analisis-hiper-{hiper}.md",
                f"koopman-hp marginal: {hiper}",
                "Promedio por nivel sobre los 96 candidatos de las 4 busquedas. "
                "`valid_*` = `puntaje`/`f1` de las 12 ventanas; `test_*` = 1 semilla (solo describe).",
                tabla,
                nd=5,
            )
        )

    semilla0 = _semilla0(campanas, data_dir)
    if semilla0 is not None:
        escritos.append(
            _escribir(
                out_dir / "koopman-hp-analisis-semilla0.md",
                "koopman-hp semilla 0: busqueda frente a reajuste (informativo)",
                "Red de reajuste `test_s0_c<E>.pt` cargada en local y predicha en el test frente a "
                "`hp_predicciones` de la busqueda (misma combinacion, corte y variante aprendida).",
                semilla0,
            )
        )

    print(f"campanas: {', '.join(c['campana'] for c in campanas)}")
    for ruta in escritos:
        print(f"escrito: {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
