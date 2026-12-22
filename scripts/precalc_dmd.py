"""Precálculo del DMD: escribe `data/precalc/<campaña>/` (design 8).

Sin argumentos procesa las campañas de la sección DMD (las que traen
`zona/modos.parquet`, incluida la log1p). Cada artefacto se calcula solo si
falta; `--forzar` lo recalcula. Un corte a mitad deja los artefactos terminados
y la siguiente corrida retoma.

Los cálculos son los mismos del dashboard (`dmd_shap.cargar`, `empuje.calcular`,
`modes.*`, `familias.*`): se mueve la llamada, no la fórmula. El `ZonaFrame` se
lee una vez por campaña y se comparte, así la meteo se imputa una vez por
ventana. La guardia de calce del SHAP corre al calcular: si falla, el artefacto
no se escribe.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.dashboard.calc import (
    campaigns,
    cobertura,
    dmd_shap,
    dmd_summary,
    empuje,
    familias,
    modes,
    precalc,
)
from sinca.dashboard.data import data_dir
from sinca.ingest.store import DATA_FILE, Store
from sinca.train import partition, zona_frame

# Artefactos de la base: `modos.parquet` y `params.json`, este último para la
# forma de Φ (h y meteo). `ventanas`, `pares` y `formas` van siempre.
BASE = (
    precalc.VENTANAS_FILE,
    precalc.PARES_FILE,
    precalc.FORMAS_FILE,
)
# Derivados de `modos.parquet`: estabilidad, energía y reparto.
MODOS = (
    precalc.ESTABILIDAD_FILE,
    precalc.ENERGIA_FILE,
    precalc.REPARTO_FILE,
)
# Espectro y las cifras del Resumen, también desde `modos.parquet`.
RESUMENES = (precalc.ESPECTRO_FILE, precalc.RESUMEN_FILE)

# Fuentes que leen los artefactos: el run `zona` de la campaña y `validated/`.
FUENTES_ZONA: tuple[str, ...] = (
    "params.json",
    "configs.json",
    campaigns.MODOS_FILE,
    campaigns.TEMPORADA_FILE,
    campaigns.OPERADORES_FILE,
    "meteo_test.parquet",
)


def campanas(directory: str | Path, nombres=None) -> list[str]:
    """Campañas a procesar: las pedidas o todas las de la sección DMD."""
    if nombres:
        return [str(nombre) for nombre in nombres]
    incluidas, _ = cobertura.seccion(cobertura.DMD, Path(directory))
    return list(dict.fromkeys(item.carpeta.name for item in incluidas))


def plan(directory: str | Path, campana: str) -> tuple[campaigns.ZonaInfo, tuple[str, ...]]:
    """Artefactos que corresponden a la campaña, en orden.

    Las log1p no llevan SHAP (Σ SHAP + media ≠ y_pred tras `expm1`); el empuje
    solo existe con calendario.
    """
    folder = Path(directory) / campaigns.TRAINING_DIR / campana
    info = campaigns.zona_info(folder)
    nombres: list[str] = []
    if not campaigns.es_log(folder):
        nombres.append(precalc.SHAP_FILE)
        if "calendario" in info.entradas:
            nombres.append(precalc.EMPUJE_FILE)
    nombres.append(precalc.CONDICION_FILE)
    nombres.extend(BASE)
    nombres.extend(MODOS)
    nombres.extend(RESUMENES)
    return info, tuple(nombres)


def _condicion(zona: Path) -> dict[str, float]:
    """Condición de `W` por ventana, como `models.load_condicion`."""
    with np.load(zona / campaigns.OPERADORES_FILE) as data:
        ventanas = sorted(name[:-2] for name in data.files if name.endswith("_K"))
        return {
            ventana: modes.condicion(data[f"{ventana}_K"])
            for ventana in ventanas
        }


def _operadores(zona: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`K` y `U` de cada ventana, en el orden de la partición (test al final)."""
    with np.load(zona / campaigns.OPERADORES_FILE) as data:
        orden = [*partition.windows(), partition.TEST_WINDOW]
        return {
            ventana: (data[f"{ventana}_K"], data[f"{ventana}_U"])
            for ventana in orden
            if f"{ventana}_K" in data.files and f"{ventana}_U" in data.files
        }


def _forma_phi(zona: Path) -> dict[str, np.ndarray]:
    """`Phi = U W` por ventana, completo (no solo Im >= 0), como `models`."""
    return {
        ventana: modes.formas_complejas(K, U)
        for ventana, (K, U) in _operadores(zona).items()
    }


def _modos_frame(zona: Path) -> pd.DataFrame:
    return pd.read_parquet(zona / campaigns.MODOS_FILE)


def _temporada_frame(zona: Path) -> pd.DataFrame:
    return pd.read_parquet(zona / campaigns.TEMPORADA_FILE)


def _configs(zona: Path) -> dict:
    path = zona / campaigns.CONFIGS_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fuentes(directory: Path, campana: str) -> dict:
    """Huellas de las fuentes leídas: el run `zona` y `validated/`."""
    folder = directory / campaigns.TRAINING_DIR / campana
    zona = folder / campaigns.ZONA_DIR
    rutas: dict[str, Path] = {
        nombre: zona / nombre for nombre in FUENTES_ZONA
    }
    rutas["campaign.json"] = folder / "campaign.json"
    store = Store(str(directory))
    for key in store.list("validated/"):
        if key.endswith(DATA_FILE):
            rutas[key] = directory / key
    return precalc.fuentes(directory, rutas)


def _cifras(
    zona: Path,
    info: campaigns.ZonaInfo,
    modos: pd.DataFrame,
    temporada: pd.DataFrame,
    condicion: dict[str, float],
) -> dmd_summary.Cifras:
    return dmd_summary.Cifras(
        modos=modos,
        temporada=temporada,
        configs=_configs(zona),
        condicion=condicion,
        info=info,
    )


def _estabilidad(frame: pd.DataFrame, formas: dict[str, np.ndarray]) -> pd.DataFrame:
    """Modo elegido por (banda, modo) en cada ventana, con la similitud de Φ."""
    filas: list[pd.DataFrame] = []
    for banda in modes.BANDAS:
        for modo in range(1, modes.cuantos_modos(frame, banda) + 1):
            tabla = modes.estabilidad(frame, banda, modo)
            similitud = modes.similitudes(frame, formas, banda, modo)
            tabla = tabla.merge(similitud, on="ventana", how="left")
            filas.append(tabla.assign(banda=banda, modo=modo))
    columnas = ["banda", "modo", *modes.ESTABILIDAD_COLUMNS, "similitud"]
    filas = [tabla for tabla in filas if not tabla.empty]
    if not filas:
        return pd.DataFrame(columns=columnas)
    return pd.concat(filas, ignore_index=True)[columnas]


def _energia(frame: pd.DataFrame, temporada: pd.DataFrame) -> pd.DataFrame:
    """Energía GEC/resto del modo elegido por (banda, modo) en cada ventana."""
    filas: list[pd.DataFrame] = []
    for banda in modes.BANDAS:
        for modo in range(1, modes.cuantos_modos(frame, banda) + 1):
            tabla = modes.energia_modo(frame, temporada, banda, modo)
            filas.append(tabla.assign(banda=banda, modo=modo))
    columnas = ["banda", "modo", *modes.ENERGIA_COLUMNS]
    filas = [tabla for tabla in filas if not tabla.empty]
    if not filas:
        return pd.DataFrame(columns=columnas)
    return pd.concat(filas, ignore_index=True)[columnas]


def _escribir_parquet(
    directory: Path, campana: str, nombre: str, tabla: pd.DataFrame
) -> None:
    with precalc.temporal(precalc.ruta(directory, campana, nombre)) as tmp:
        tabla.to_parquet(tmp, index=False)


def _escribir_json(directory: Path, campana: str, nombre: str, doc) -> None:
    with precalc.temporal(precalc.ruta(directory, campana, nombre)) as tmp:
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


def _escribir_npz(
    directory: Path, campana: str, nombre: str, arrays: dict[str, np.ndarray]
) -> None:
    with precalc.temporal(precalc.ruta(directory, campana, nombre)) as tmp:
        np.savez(tmp, **arrays)


def procesar(
    directory: str | Path, campana: str, forzar: bool = False
) -> dict:
    """Calcula los artefactos que faltan de una campaña (o todos con `forzar`)."""
    directory = Path(directory)
    folder = directory / campaigns.TRAINING_DIR / campana
    zona = folder / campaigns.ZONA_DIR
    info, nombres = plan(directory, campana)
    resultado: dict = {
        "campana": campana,
        "hechos": [],
        "omitidos": [],
        "errores": [],
        "tiempos": {},
    }
    pendientes = tuple(
        nombre
        for nombre in nombres
        if forzar or not precalc.existe(directory, campana, nombre)
    )
    resultado["omitidos"] = [
        nombre for nombre in nombres if nombre not in pendientes
    ]
    if not pendientes:
        return resultado
    if not (zona / campaigns.OPERADORES_FILE).is_file():
        resultado["errores"].append(
            f"sin zona/{campaigns.OPERADORES_FILE}: no hay modos que precacular"
        )
        return resultado

    store = Store(str(directory))
    cache: dict = {
        "frame": None,
        "preparado": None,
        "modos": None,
        "temporada": None,
        "formas": None,
        "condicion": None,
    }

    def frame():
        if cache["frame"] is None:
            cache["frame"] = zona_frame.load(store, entradas=info.entradas)
        return cache["frame"]

    def preparado():
        if cache["preparado"] is None:
            cache["preparado"] = familias.cargar(_operadores(zona))
        return cache["preparado"]

    def modos_frame():
        if cache["modos"] is None:
            cache["modos"] = _modos_frame(zona)
        return cache["modos"]

    def temporada():
        if cache["temporada"] is None:
            cache["temporada"] = _temporada_frame(zona)
        return cache["temporada"]

    def formas_phi():
        if cache["formas"] is None:
            cache["formas"] = _forma_phi(zona)
        return cache["formas"]

    def condicion():
        if cache["condicion"] is None:
            cache["condicion"] = _condicion(zona)
        return cache["condicion"]

    for nombre in pendientes:
        inicio = time.perf_counter()
        try:
            if nombre == precalc.SHAP_FILE:
                shap = dmd_shap.cargar(store, zona, campana, frame=frame())
                with precalc.temporal(
                    precalc.ruta(directory, campana, nombre)
                ) as tmp:
                    dmd_shap.guardar(shap, tmp)
            elif nombre == precalc.EMPUJE_FILE:
                tabla = empuje.calcular(store, zona, frame=frame())
                _escribir_parquet(directory, campana, nombre, tabla)
            elif nombre == precalc.CONDICION_FILE:
                _escribir_json(directory, campana, nombre, condicion())
            elif nombre == precalc.VENTANAS_FILE:
                _escribir_parquet(
                    directory,
                    campana,
                    nombre,
                    familias.tabla_ventanas(preparado().ventanas),
                )
            elif nombre == precalc.PARES_FILE:
                _escribir_parquet(directory, campana, nombre, preparado().pares)
            elif nombre == precalc.FORMAS_FILE:
                _escribir_npz(
                    directory,
                    campana,
                    nombre,
                    familias.formas_npz(preparado().ventanas),
                )
            elif nombre == precalc.ESTABILIDAD_FILE:
                _escribir_parquet(
                    directory,
                    campana,
                    nombre,
                    _estabilidad(modos_frame(), formas_phi()),
                )
            elif nombre == precalc.ENERGIA_FILE:
                _escribir_parquet(
                    directory,
                    campana,
                    nombre,
                    _energia(modos_frame(), temporada()),
                )
            elif nombre == precalc.REPARTO_FILE:
                _escribir_parquet(
                    directory, campana, nombre,
                    modes.reparto_ventanas(modos_frame(), temporada()),
                )
            elif nombre == precalc.ESPECTRO_FILE:
                _escribir_parquet(
                    directory, campana, nombre, modes.con_banda(modos_frame())
                )
            elif nombre == precalc.RESUMEN_FILE:
                cifras = _cifras(
                    zona, info, modos_frame(), temporada(), condicion()
                )
                _escribir_json(
                    directory, campana, nombre, dmd_summary.valores(cifras)
                )
            resultado["hechos"].append(nombre)
        except Exception as exc:  # noqa: BLE001 - se informa y se sigue
            resultado["errores"].append(f"{nombre}: {exc}")
        finally:
            resultado["tiempos"][nombre] = time.perf_counter() - inicio
    if resultado["hechos"]:
        try:
            precalc.escribir_fuentes(directory, campana, fuentes(directory, campana))
        except Exception as exc:  # noqa: BLE001 - se informa y se sigue
            resultado["errores"].append(f"{precalc.FUENTES_FILE}: {exc}")
    return resultado


def tamano(directory: str | Path) -> int:
    """Bytes ocupados por `data/precalc/`."""
    root = Path(directory) / precalc.PRECALC_DIR
    if not root.is_dir():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _mb(bytes_: int) -> str:
    return f"{bytes_ / 1024 / 1024:.1f} MB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campanas", nargs="*", metavar="campaña")
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="recalcula los artefactos ya escritos",
    )
    args = parser.parse_args(argv)

    directory = data_dir()
    nombres = campanas(directory, args.campanas)
    if not nombres:
        print("Sin campañas de la sección DMD en data/training/.")
        return 0

    errores = 0
    for campana in nombres:
        resultado = procesar(directory, campana, forzar=args.forzar)
        for nombre in resultado["omitidos"]:
            print(f"{campana}/{nombre}: ya estaba")
        for nombre in resultado["hechos"]:
            segundos = resultado["tiempos"][nombre]
            print(f"{campana}/{nombre}: {segundos:.1f} s")
        for error in resultado["errores"]:
            print(f"{campana}: {error}", file=sys.stderr)
        errores += len(resultado["errores"])

    print(f"data/{precalc.PRECALC_DIR}: {_mb(tamano(directory))}")
    return 1 if errores else 0


if __name__ == "__main__":
    raise SystemExit(main())
