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
import json
import sys
from pathlib import Path

from sinca.ingest.store import Store
from sinca.train import calibracion_offline as co, descartes, partition, zona_frame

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


class FaltaDato(RuntimeError):
    """Dato de entrada ausente: el script se detiene sin escribir salidas."""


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


# --- Orquestacion -------------------------------------------------------------
def calibrar_campanas(
    data_dir: str | Path,
    nombres: tuple[str, ...] | list[str],
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict[str, dict[str, list[Path]]]:
    data_dir = Path(data_dir)
    store = Store(str(data_dir.parent))
    frame = zona_frame.load(store)
    salidas: dict[str, dict[str, list[Path]]] = {}
    for nombre in nombres:
        carpeta = encontrar_campana(data_dir, nombre)
        salidas[nombre] = calibrar_hp(carpeta, frame, ventanas)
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
        if args.campana not in CAMPANAS_HP:
            print(
                f"ERROR: campana desconocida: {args.campana!r} "
                f"(se esperan {', '.join(CAMPANAS_HP)})",
                file=sys.stderr,
            )
            return 1
        nombres = (args.campana,)
    else:
        nombres = CAMPANAS_HP

    try:
        salidas = calibrar_campanas(args.data, nombres)
    except FaltaDato as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for nombre, escritos in salidas.items():
        archivos = [p for lista in escritos.values() for p in lista]
        print(f"{nombre}: {len(archivos)} archivos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
