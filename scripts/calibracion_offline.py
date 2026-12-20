"""Calibracion offline sin reentrenar (D67, design 7).

Lee las campanas importadas de `data/training/` y `data/validated/` (local,
sin S3) y escribe, por campana, las alternas calibradas (`predictions_v0`,
`predictions_v241` y, en Koopman, `predictions_x5_v0`, `predictions_x5_v241`)
y los coeficientes en `zona/calibracion_v0.json` y `calibracion_v241.json`.

Etapa `hp` (AE y Koopman): ajusta con las filas de bloques del ensamble en el
corte final de `hp_predicciones.parquet`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.ingest.store import Store
from sinca.train import (
    calibracion,
    calibracion_offline as co,
    descartes,
    dmdc,
    gec,
    partition,
    zona_frame,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
OUT_DIR = ROOT / "data" / "comparacion"

CAMPANAS_AE = ("rl-ae-mlp", "rl-ae-mlp-cal", "rl-ae-conv")
CAMPANAS_KOOPMAN = ("rl-khp-modal", "rl-khp-ridge")
CAMPANAS_HP = (*CAMPANAS_AE, *CAMPANAS_KOOPMAN)
CAMPANAS_DMD = (
    "dmd-sin-pesos",
    "dmd-con-pesos",
    "dmd-cal-sin-pesos",
    "dmd-cal-con-pesos",
    "dmd-meteo-sin-pesos",
    "dmd-meteo-con-pesos",
    "dmd-meteo-cal-sin-pesos",
    "dmda-meteo-sin-pesos",
    "dmda-meteo-cal-sin-pesos",
    "dmda-meteo-log",
)
CAMPANAS = (*CAMPANAS_HP, *CAMPANAS_DMD)
MODELOS_HP = ("ae_dmd", "koopman_hp")
COMBO_X1 = "x1_sigmoide"
COMBO_X5 = "x5_sigmoide"
VENTANAS: tuple[str, ...] = (*partition.windows(), partition.TEST_WINDOW)
TOLERANCIA_RECONSTRUCCION = 1e-3


class FaltaDato(RuntimeError):
    """Dato de entrada ausente: el script se detiene sin escribir salidas."""


class VerificacionFallida(RuntimeError):
    """La prediccion reconstruida no reproduce `predictions.parquet`."""


def _json(path: Path, default=None):
    if not Path(path).is_file():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- Resolucion de campanas (design 1) --------------------------------------
def encontrar_campana(data_dir: str | Path, nombre: str) -> Path:
    """Carpeta mas nueva no descartada con `campaign.json.nombre == nombre`."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FaltaDato(f"falta {data_dir}")
    encontradas: list[Path] = []
    for carpeta in sorted(data_dir.iterdir()):
        if not carpeta.is_dir():
            continue
        doc = _json(carpeta / "campaign.json", {}) or {}
        if doc.get("nombre") != nombre:
            continue
        if descartes.campana_descartada(descartes.load(carpeta)):
            continue
        encontradas.append(carpeta)
    if not encontradas:
        raise FaltaDato(
            f"no se encontro la campana {nombre} no descartada en {data_dir}"
        )
    return encontradas[-1]


def _leer_params(carpeta: Path) -> dict:
    path = carpeta / "zona" / "params.json"
    doc = _json(path)
    if not isinstance(doc, dict):
        raise FaltaDato(f"falta {path}")
    elegida = doc.get("elegida")
    if not isinstance(elegida, dict) or elegida.get("corte") is None:
        raise FaltaDato(f"{path} no trae elegida con corte")
    return {"corte": int(elegida["corte"])}


def _validar_hp(carpeta: Path) -> tuple[str, int]:
    doc = _json(carpeta / "campaign.json")
    if not isinstance(doc, dict):
        raise FaltaDato(f"falta {carpeta / 'campaign.json'}")
    modelo = str(doc.get("modelo"))
    if modelo not in MODELOS_HP:
        raise FaltaDato(f"{carpeta.name}: modelo {modelo!r} fuera de la etapa hp")
    hp = carpeta / "zona" / "hp_predicciones.parquet"
    if not hp.is_file():
        raise FaltaDato(f"falta {hp}")
    return modelo, _leer_params(carpeta)["corte"]


# --- Etapa dmd (design 1, 3 y 4) ----------------------------------------------
def _info_dmd(carpeta: Path, ventanas: tuple[str, ...] | list[str]) -> dict:
    """Modelo, entradas, `h`, `m` y operadores de una campana DMD/DMDc."""
    doc = _json(carpeta / "campaign.json")
    if not isinstance(doc, dict):
        raise FaltaDato(f"falta {carpeta / 'campaign.json'}")
    modelo = str(doc.get("modelo"))
    if modelo not in co.MODELOS_DMD:
        raise FaltaDato(f"{carpeta.name}: modelo {modelo!r} fuera de la etapa dmd")
    params = doc.get("params") or {}
    entradas = tuple(str(item) for item in (params.get("entradas") or ()))
    transformacion = str(params.get("transformacion", "ninguna"))
    zona_params = _json(carpeta / "zona" / "params.json")
    if not isinstance(zona_params, dict):
        raise FaltaDato(f"falta {carpeta / 'zona' / 'params.json'}")
    elegida = zona_params.get("elegida")
    if not isinstance(elegida, dict) or "h" not in elegida:
        raise FaltaDato(f"{carpeta.name}: params.json sin elegida con h")
    h = int(elegida["h"])
    m = elegida.get("m")
    m = None if m is None else int(m)
    operadores = carpeta / "zona" / "operadores.npz"
    if not operadores.is_file():
        raise FaltaDato(f"falta {operadores}")
    sufijos = ("K", "U") + (("B",) if "calendario" in entradas else ())
    with np.load(operadores) as data:
        claves = set(data.files)
    faltan = [
        f"{ventana}_{sufijo}"
        for ventana in ventanas
        for sufijo in sufijos
        if f"{ventana}_{sufijo}" not in claves
    ]
    if faltan:
        muestra = ", ".join(faltan[:4])
        extra = "" if len(faltan) <= 4 else f" y {len(faltan) - 4} mas"
        raise FaltaDato(f"operadores.npz incompleto: faltan {muestra}{extra}")
    meteo_test = None
    path_meteo = carpeta / "zona" / "meteo_test.parquet"
    if "meteo" in entradas and path_meteo.is_file():
        meteo_test = pd.read_parquet(path_meteo)
    return {
        "carpeta": carpeta,
        "modelo": modelo,
        "entradas": entradas,
        "transformacion": transformacion,
        "h": h,
        "m": m,
        "operadores": operadores,
        "meteo_test": meteo_test,
    }


def verificar_reconstruccion(
    carpeta: str | Path,
    frame: zona_frame.ZonaFrame,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> float:
    """Puerta: la prediccion reconstruida de valid y test iguala la guardada.

    Devuelve la diferencia maxima (ug/m3) y levanta `VerificacionFallida` si
    supera `TOLERANCIA_RECONSTRUCCION` o no se puede alinear.
    """
    if ventanas is None:
        ventanas = VENTANAS
    carpeta = Path(carpeta)
    info = _info_dmd(carpeta, ventanas)
    bases: dict[str, pd.DataFrame] = {}
    for slug in co.SERIES:
        path = carpeta / slug / "predictions.parquet"
        if not path.is_file():
            raise FaltaDato(f"falta {path}")
        bases[slug] = pd.read_parquet(path)
    max_dif = 0.0
    with np.load(info["operadores"]) as datos:
        for nombre in ventanas:
            tramo = (
                partition.TEST_WINDOW
                if nombre == partition.TEST_WINDOW
                else "valid"
            )
            guardada = (
                info["meteo_test"] if nombre == partition.TEST_WINDOW else None
            )
            ventana = zona_frame.ventana_data(
                frame,
                nombre,
                meteo=guardada,
                transformacion=info["transformacion"],
            )
            K, U, B = co.leer_operadores(datos, nombre)
            ini, fin = ventana.tramos[tramo]
            pred = co.predecir_rango(
                ventana,
                K,
                U,
                info["h"],
                ini,
                fin,
                modelo=info["modelo"],
                B=B,
                m=info["m"],
            )
            for s, slug in enumerate(co.SERIES):
                dif = co.diferencia_maxima(
                    bases[slug], ventana, pred, s, tramo
                )
                if not np.isfinite(dif) or dif > TOLERANCIA_RECONSTRUCCION:
                    raise VerificacionFallida(
                        f"{carpeta.name}: {nombre}/{tramo} {slug} "
                        f"no reproduce predictions.parquet "
                        f"(max |dif| = {dif:.6g} ug/m3)"
                    )
                max_dif = max(max_dif, dif)
    return max_dif


def calibrar_dmd(
    carpeta: str | Path,
    frame: zona_frame.ZonaFrame,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict[str, list[Path]]:
    """Ajusta con el train y escribe las alternas de una campana DMD/DMDc."""
    if ventanas is None:
        ventanas = VENTANAS
    carpeta = Path(carpeta)
    verificar_reconstruccion(carpeta, frame, ventanas)
    info = _info_dmd(carpeta, ventanas)
    contextos: dict[str, co.ContextoVentana] = {}
    filas_v0: list[dict] = []
    filas_v241: list[dict] = []
    with np.load(info["operadores"]) as datos:
        for nombre in ventanas:
            guardada = (
                info["meteo_test"] if nombre == partition.TEST_WINDOW else None
            )
            ventana = zona_frame.ventana_data(
                frame,
                nombre,
                meteo=guardada,
                transformacion=info["transformacion"],
            )
            contextos[nombre] = co.contexto_ventana(ventana)
            K, U, B = co.leer_operadores(datos, nombre)
            ini, fin = ventana.tramos["train"]
            pred = co.predecir_rango(
                ventana,
                K,
                U,
                info["h"],
                ini,
                fin,
                modelo=info["modelo"],
                B=B,
                m=info["m"],
            )
            target = np.asarray(ventana.target[ini : fin + 1], dtype=float)
            x_t = calibracion.media_movil_24h(ventana.raw)[ini : fin + 1]
            mask_gec = gec.zone_mask(ventana.index[ini : fin + 1])
            for s, slug in enumerate(co.SERIES):
                a, b, n = co.ajustar_v0(
                    target[:, s], pred[:, s], ventana.umbrales[s]
                )
                a2, b2, c2, n2 = co.ajustar_v241(
                    target[:, s],
                    pred[:, s],
                    x_t[:, s],
                    ventana.umbrales[s],
                    mask_gec,
                )
                filas_v0.append(
                    co.fila_parametros(ventana.nombre, slug, a, b, n)
                )
                filas_v241.append(
                    co.fila_parametros(
                        ventana.nombre, slug, a2, b2, n2, c=c2
                    )
                )
    return co.guardar_campana(
        carpeta, filas_v0, filas_v241, contextos, ajuste="dmdc"
    )


# --- Etapa hp (design 3 y 4) -------------------------------------------------
def _ajustar_bloques(
    hp_path: Path,
    ventana,
    corte: int,
    combo: str | None,
    nombre_combo: str | None,
) -> tuple[list[dict], list[dict]]:
    datos = co.leer_bloques(hp_path, ventana, corte, combo=combo)
    filas_v0: list[dict] = []
    filas_v241: list[dict] = []
    for s, slug in enumerate(co.SERIES):
        a, b, n = co.ajustar_v0(
            datos.y[:, s], datos.yhat[:, s], datos.umbrales[s]
        )
        a2, b2, c2, n2 = co.ajustar_v241(
            datos.y[:, s],
            datos.yhat[:, s],
            datos.x_t[:, s],
            datos.umbrales[s],
            datos.mask_gec,
        )
        filas_v0.append(
            co.fila_parametros(
                ventana.nombre, slug, a, b, n, combo=nombre_combo
            )
        )
        filas_v241.append(
            co.fila_parametros(
                ventana.nombre, slug, a2, b2, n2, c=c2, combo=nombre_combo
            )
        )
    return filas_v0, filas_v241


def calibrar_hp(
    carpeta: str | Path,
    frame: zona_frame.ZonaFrame,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict[str, list[Path]]:
    """Ajusta y escribe las alternas de una campana AE o Koopman."""
    if ventanas is None:
        ventanas = VENTANAS
    carpeta = Path(carpeta)
    modelo, corte = _validar_hp(carpeta)
    hp_path = carpeta / "zona" / "hp_predicciones.parquet"
    koopman = modelo == "koopman_hp"

    contextos: dict[str, co.ContextoVentana] = {}
    filas_v0: list[dict] = []
    filas_v241: list[dict] = []
    filas_x5_v0: list[dict] = []
    filas_x5_v241: list[dict] = []
    for nombre in ventanas:
        ventana = zona_frame.ventana_data(frame, nombre)
        contextos[nombre] = co.contexto_ventana(ventana)
        combos = ((COMBO_X1, COMBO_X1), (COMBO_X5, COMBO_X5)) if koopman else (
            (None, None),
        )
        for combo, etiqueta in combos:
            v0, v241 = _ajustar_bloques(
                hp_path, ventana, corte, combo, etiqueta
            )
            if koopman and combo == COMBO_X5:
                filas_x5_v0.extend(v0)
                filas_x5_v241.extend(v241)
            else:
                filas_v0.extend(v0)
                filas_v241.extend(v241)

    kwargs: dict = {"ajuste": "bloques"}
    if koopman:
        kwargs["filas_x5_v0"] = filas_x5_v0
        kwargs["filas_x5_v241"] = filas_x5_v241
    return co.guardar_campana(
        carpeta, filas_v0, filas_v241, contextos, **kwargs
    )


# --- Rho de linealidad (design 5) ---------------------------------------------
_RHO_DMDC = None


def _cargar_rho_dmdc():
    """`scripts/rho_dmdc.py` cargado por ruta (como en sus tests)."""
    global _RHO_DMDC
    if _RHO_DMDC is None:
        path = Path(__file__).resolve().parent / "rho_dmdc.py"
        spec = importlib.util.spec_from_file_location(
            "calibracion_offline_rho_dmdc", path
        )
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)
        _RHO_DMDC = modulo
    return _RHO_DMDC


def medir_rho_campana(
    carpeta: str | Path,
    frame: zona_frame.ZonaFrame,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> list[dict]:
    """Filas de rho de una campana DMD/DMDc con `medir_tramo`."""
    if ventanas is None:
        ventanas = VENTANAS
    carpeta = Path(carpeta)
    info = _info_dmd(carpeta, ventanas)
    rho_dmdc_mod = _cargar_rho_dmdc()
    filas: list[dict] = []
    with np.load(info["operadores"]) as datos:
        for nombre in ventanas:
            tramo = (
                partition.TEST_WINDOW
                if nombre == partition.TEST_WINDOW
                else "valid"
            )
            guardada = (
                info["meteo_test"] if nombre == partition.TEST_WINDOW else None
            )
            ventana = zona_frame.ventana_data(
                frame,
                nombre,
                meteo=guardada,
                transformacion=info["transformacion"],
            )
            K, U, B = co.leer_operadores(datos, nombre)
            # `medir_tramo` pide entero; sin `m` en elegida, dmdc usa el default.
            m = dmdc.METEO_DELAYS if info["m"] is None else info["m"]
            filas.extend(
                rho_dmdc_mod.medir_tramo(
                    ventana,
                    tramo,
                    carpeta.name,
                    info["h"],
                    m,
                    K,
                    U,
                    B,
                )
            )
    return filas


def generar_rho(
    data_dir: str | Path,
    out_dir: str | Path = OUT_DIR,
    nombres: tuple[str, ...] | list[str] | None = None,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> Path:
    """Escribe `rho-dmd-offline.parquet` de las DMD/DMDc incluidas."""
    if nombres is None:
        nombres = CAMPANAS_DMD
    if ventanas is None:
        ventanas = VENTANAS
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    rho_dmdc_mod = _cargar_rho_dmdc()
    store = Store(str(data_dir.parent))
    frames: dict[tuple[str, ...], zona_frame.ZonaFrame] = {}
    filas: list[dict] = []
    for nombre in nombres:
        carpeta = encontrar_campana(data_dir, nombre)
        entradas = _entradas_campana(carpeta)
        if entradas not in frames:
            frames[entradas] = zona_frame.load(store, entradas=entradas)
        filas.extend(
            medir_rho_campana(carpeta, frames[entradas], ventanas)
        )
    tabla = pd.DataFrame(filas, columns=list(rho_dmdc_mod.COLUMNAS_SUMAS))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rho-dmd-offline.parquet"
    tabla.to_parquet(path, index=False)
    return path


# --- Orquestacion -------------------------------------------------------------
def _entradas_campana(carpeta: Path) -> tuple[str, ...]:
    doc = _json(carpeta / "campaign.json", {}) or {}
    params = doc.get("params") or {}
    return tuple(str(item) for item in (params.get("entradas") or ()))


def calibrar_campanas(
    data_dir: str | Path,
    nombres: tuple[str, ...] | list[str],
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict[str, dict[str, list[Path]]]:
    data_dir = Path(data_dir)
    store = Store(str(data_dir.parent))
    frames: dict[tuple[str, ...], zona_frame.ZonaFrame] = {}
    salidas: dict[str, dict[str, list[Path]]] = {}
    for nombre in nombres:
        carpeta = encontrar_campana(data_dir, nombre)
        doc = _json(carpeta / "campaign.json", {}) or {}
        modelo = str(doc.get("modelo"))
        if modelo in co.MODELOS_DMD:
            entradas = _entradas_campana(carpeta)
            if entradas not in frames:
                frames[entradas] = zona_frame.load(store, entradas=entradas)
            salidas[nombre] = calibrar_dmd(carpeta, frames[entradas], ventanas)
            continue
        if () not in frames:
            frames[()] = zona_frame.load(store)
        salidas[nombre] = calibrar_hp(carpeta, frames[()], ventanas)
    return salidas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibracion offline V0 y V2+V4+V1 (D67)."
    )
    parser.add_argument(
        "--data", default=str(DATA_DIR), help="carpeta data/training"
    )
    parser.add_argument(
        "--out", default=str(OUT_DIR), help="carpeta de salida"
    )
    parser.add_argument(
        "--campana", default=None, help="nombre de una campana (opcional)"
    )
    args = parser.parse_args(argv)

    if args.campana is not None:
        if args.campana not in CAMPANAS:
            print(
                f"ERROR: campana desconocida: {args.campana!r} "
                f"(se esperan {', '.join(CAMPANAS)})",
                file=sys.stderr,
            )
            return 1
        nombres = (args.campana,)
    else:
        nombres = CAMPANAS

    try:
        salidas = calibrar_campanas(args.data, nombres)
    except (FaltaDato, VerificacionFallida) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for nombre, escritos in salidas.items():
        archivos = [p for lista in escritos.values() for p in lista]
        print(f"{nombre}: {len(archivos)} archivos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
