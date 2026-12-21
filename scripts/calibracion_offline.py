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
    aggregate,
    calibracion,
    calibracion_offline as co,
    compare,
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


# --- Tabla de comparacion (design 6) ------------------------------------------
VERSIONES_TABLA: tuple[str, ...] = ("sin", "v0", "v241")
METRICAS_TABLA: tuple[str, ...] = (
    "rmse_pond_valid",
    "f1_valid",
    "rmse_pond_test",
    "f1_test",
)
COLUMNAS_TABLA: tuple[str, ...] = (
    "modelo",
    "familia",
    *(
        f"{version}_{metrica}"
        for version in VERSIONES_TABLA
        for metrica in METRICAS_TABLA
    ),
    "horas_valid",
    "horas_test",
)
FAMILIAS_MODELO = {
    "ae_dmd": "ae",
    "koopman_hp": "koopman",
    "dmd": "dmd",
    "dmd_entradas": "dmdc",
}


def _modelos_tabla(
    data_dir: str | Path, nombres: tuple[str, ...] | list[str]
) -> list[dict]:
    modelos: list[dict] = []
    for nombre in nombres:
        carpeta = encontrar_campana(data_dir, nombre)
        doc = _json(carpeta / "campaign.json", {}) or {}
        modelo_cfg = str(doc.get("modelo"))
        familia = FAMILIAS_MODELO.get(modelo_cfg)
        if familia is None:
            raise FaltaDato(
                f"{carpeta.name}: modelo {modelo_cfg!r} fuera de la tabla"
            )
        modelos.append(
            {
                "nombre": str(nombre),
                "carpeta": carpeta,
                "familia": familia,
                "x5": False,
            }
        )
        if familia == "koopman":
            modelos.append(
                {
                    "nombre": f"{nombre}@x5",
                    "carpeta": carpeta,
                    "familia": familia,
                    "x5": True,
                }
            )
    return modelos


def _ids_version(carpeta: Path, x5: bool) -> dict[str, str]:
    if x5:
        return {
            "sin": f"{carpeta.name}@x5",
            "v0": f"{carpeta.name}@x5v0",
            "v241": f"{carpeta.name}@x5v241",
        }
    return {
        "sin": carpeta.name,
        "v0": f"{carpeta.name}@v0",
        "v241": f"{carpeta.name}@v241",
    }


def _alternas_completas(carpeta: Path, x5: bool) -> bool:
    archivos = (
        co.archivo_alterna("v0", x5),
        co.archivo_alterna("v241", x5),
    )
    return all(
        (carpeta / slug / archivo).is_file()
        for slug in co.SERIES
        for archivo in archivos
    )


def _valor_comun(
    tabla: pd.DataFrame,
    campana: str,
    serie: str,
    ventana: str,
    tramo: str,
    metrica: str,
) -> float:
    sel = (
        (tabla["campana"].astype(str) == str(campana))
        & (tabla["base"] == compare.COMUNES)
        & (tabla["serie"].astype(str) == str(serie))
        & (tabla["ventana"].astype(str) == str(ventana))
        & (tabla["tramo"].astype(str) == str(tramo))
        & (tabla["metrica"].astype(str) == str(metrica))
    )
    if not bool(sel.any()):
        return float("nan")
    return float(tabla.loc[sel, "valor"].iloc[0])


def _metricas_version(tabla: pd.DataFrame, campana: str) -> dict[str, float]:
    return {
        "rmse_pond_valid": _valor_comun(
            tabla,
            campana,
            aggregate.CAMPANA_SERIES,
            aggregate.MEDIA,
            "valid",
            "rmse_pond",
        ),
        "f1_valid": _valor_comun(
            tabla,
            campana,
            aggregate.ICAP_SERIES,
            aggregate.TOTAL,
            "valid",
            "f1",
        ),
        "rmse_pond_test": _valor_comun(
            tabla,
            campana,
            aggregate.CAMPANA_SERIES,
            aggregate.MEDIA,
            "test",
            "rmse_pond",
        ),
        "f1_test": _valor_comun(
            tabla,
            campana,
            aggregate.ICAP_SERIES,
            aggregate.TEST_WINDOW,
            "test",
            "f1",
        ),
    }


def _horas_de_predicciones(predictions: pd.DataFrame) -> tuple[int, int]:
    stamps = pd.DatetimeIndex(predictions["timestamp"])
    tramos = predictions["tramo"].astype(str)
    return (
        int(stamps[tramos == "valid"].nunique()),
        int(stamps[tramos == "test"].nunique()),
    )


def _horas_comunes(data_dir: str | Path, ids: list[str]) -> tuple[int, int]:
    campanas = []
    for name in ids:
        base, alterna = compare.split_alterna(name)
        doc, _ = compare.load_descartes(data_dir, base)
        campanas.append(
            compare.load_campaign(
                data_dir,
                base,
                doc,
                False,
                alterna=alterna,
                nombre=name,
            )
        )
    keys = compare.common_keys(campanas).to_frame(index=False)
    stamps = pd.DatetimeIndex(keys["timestamp"])
    tramos = keys["tramo"].astype(str)
    return (
        int(stamps[tramos == "valid"].nunique()),
        int(stamps[tramos == "test"].nunique()),
    )


def _fila_sin_alternas(
    data_dir: str | Path, ids: dict[str, str]
) -> tuple[pd.DataFrame, int, int]:
    name = ids["sin"]
    base, alterna = compare.split_alterna(name)
    doc, _ = compare.load_descartes(data_dir, base)
    campana = compare.load_campaign(
        data_dir, base, doc, False, alterna=alterna, nombre=name
    )
    rows = compare.campaign_rows(
        name, compare.COMUNES, campana.predictions, campana.pollutants
    )
    tabla = pd.DataFrame(rows, columns=list(compare.COLUMNS))
    horas_valid, horas_test = _horas_de_predicciones(campana.predictions)
    return tabla, horas_valid, horas_test


def calcular_tabla(
    data_dir: str | Path,
    nombres: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Una fila por modelo con `sin`, `v0` y `v241` en horas comunes."""
    if nombres is None:
        nombres = CAMPANAS
    data_dir = Path(data_dir)
    filas: list[dict] = []
    for modelo in _modelos_tabla(data_dir, nombres):
        carpeta = modelo["carpeta"]
        ids = _ids_version(carpeta, modelo["x5"])
        fila: dict = {
            "modelo": modelo["nombre"],
            "familia": modelo["familia"],
        }
        if _alternas_completas(carpeta, modelo["x5"]):
            comparacion = compare.build(
                [ids["sin"], ids["v0"], ids["v241"]],
                data_dir,
                modelo["nombre"],
            )
            tabla = comparacion.tabla
            horas_valid, horas_test = _horas_comunes(
                data_dir, [ids["sin"], ids["v0"], ids["v241"]]
            )
            for version in VERSIONES_TABLA:
                valores = _metricas_version(tabla, ids[version])
                for metrica in METRICAS_TABLA:
                    fila[f"{version}_{metrica}"] = valores[metrica]
        else:
            tabla, horas_valid, horas_test = _fila_sin_alternas(data_dir, ids)
            valores = _metricas_version(tabla, ids["sin"])
            for metrica in METRICAS_TABLA:
                fila[f"sin_{metrica}"] = valores[metrica]
            for version in ("v0", "v241"):
                for metrica in METRICAS_TABLA:
                    fila[f"{version}_{metrica}"] = float("nan")
        fila["horas_valid"] = int(horas_valid)
        fila["horas_test"] = int(horas_test)
        filas.append(fila)
    return pd.DataFrame(filas, columns=list(COLUMNAS_TABLA))


def _fmt_tabla(columna: str, valor) -> str:
    if columna in ("modelo", "familia"):
        return str(valor)
    if columna.startswith("horas_"):
        return str(int(valor))
    if valor is None or pd.isna(valor):
        return "-"
    digitos = 4 if "_f1_" in columna else 2
    return f"{float(valor):.{digitos}f}"


def render_tabla(tabla: pd.DataFrame) -> str:
    """Markdown con la misma tabla, sin texto interpretativo."""
    cabecera = list(tabla.columns)
    lineas = [
        "# calibracion-offline",
        "",
        "| " + " | ".join(cabecera) + " |",
        "|" + "---|" * len(cabecera),
    ]
    for fila in tabla.itertuples(index=False, name=None):
        celdas = [
            _fmt_tabla(col, valor).replace("|", "\\|")
            for col, valor in zip(cabecera, fila)
        ]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def escribir_tabla(
    data_dir: str | Path,
    out_dir: str | Path = OUT_DIR,
    nombres: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Path]:
    """Escribe `calibracion-offline.parquet` y `.md`."""
    tabla = calcular_tabla(data_dir, nombres)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "calibracion-offline.parquet"
    md_path = out_dir / "calibracion-offline.md"
    tabla.to_parquet(parquet_path, index=False)
    md_path.write_text(render_tabla(tabla), encoding="utf-8")
    return {"parquet": parquet_path, "md": md_path}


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
        extras: dict[str, Path] = {}
        if args.campana is None:
            extras["rho"] = generar_rho(args.data, args.out)
            extras.update(escribir_tabla(args.data, args.out))
    except (FaltaDato, VerificacionFallida, compare.CompareError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for nombre, escritos in salidas.items():
        archivos = [p for lista in escritos.values() for p in lista]
        print(f"{nombre}: {len(archivos)} archivos")
    for extra in extras.values():
        print(f"escrito: {extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
