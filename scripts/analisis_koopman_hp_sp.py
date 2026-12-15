"""Analisis local de `koopman-hp-sp` (design 9 y 10).

Lee `data/training/<campana>/zona/` de `khp-mlp-sp`, `khp-mlp-aug-sp`,
`khp-mlp` y `khp-mlp-aug` y escribe en `data/comparacion/`:

- `koopman-hp-sp-pareado.md`: analisis 1 (pareado con semilla 0, x1 y x5, los
  4 cortes, dias de busqueda, filas comunes del par) y lectura de la regla D61.
- `koopman-hp-sp-semisillas.md`: analisis 2 (efecto de aumentado y `w_lin` con
  las 3 semillas: media y rango de cada metrica).

Las funciones puras viven en `sinca.train.hp_sp_analisis`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.ingest.store import Store
from sinca.train import dmd, hp_sp_analisis as ha, zona_frame

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
OUT_DIR = ROOT / "data" / "comparacion"

SERIES = (
    "pm25-plc2",
    "pm10-plc2",
    "pm25-nie",
    "pm10-nie",
    "pm25-enc",
    "pm10-enc",
)
BASES = ("khp-mlp-sp", "khp-mlp-aug-sp", "khp-mlp", "khp-mlp-aug")
PARES = (
    ("khp-mlp-sp", "khp-mlp", False),
    ("khp-mlp-aug-sp", "khp-mlp-aug", True),
)
FACTORES_BUSQUEDA = (0.2, 1.0, 5.0)
FACTORES_PAR = (1.0, 5.0)
CORTES = (15, 30, 45, 60)
SEMILLAS = (0, 1, 2)
COLS = ("ventana", "tramo", "variante", "combo", "corte", "semilla", "timestamp", *SERIES)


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


def _combo_id(factor: float, param_r: str = "sigmoide") -> str:
    factor = float(factor)
    texto = str(int(factor)) if factor.is_integer() else f"{factor:g}"
    return f"x{texto}_{param_r}"


def _factor_label(factor: float) -> str:
    factor = float(factor)
    texto = str(int(factor)) if factor.is_integer() else f"{factor:g}"
    return f"x{texto}"


def _encontrar_campana(data_dir: Path, nombre: str) -> Path:
    encontradas: list[Path] = []
    for carpeta in sorted(Path(data_dir).iterdir()):
        if not carpeta.is_dir():
            continue
        doc = _json(carpeta / "campaign.json")
        if doc and doc.get("nombre") == nombre:
            encontradas.append(carpeta)
    if not encontradas:
        raise FileNotFoundError(f"no se encontro la campana {nombre} en {data_dir}")
    return encontradas[-1]


def _cargar_predicciones(carpeta: Path, semillas: list[int]) -> pd.DataFrame:
    path = carpeta / "zona" / "hp_predicciones.parquet"
    filtros = [
        ("variante", "==", "aprendida"),
        ("tramo", "==", "valid"),
        ("semilla", "in", [int(s) for s in semillas]),
    ]
    df = pd.read_parquet(path, columns=list(COLS), filters=filtros)
    df["corte"] = pd.to_numeric(df["corte"], errors="coerce").astype("Int64")
    df["semilla"] = pd.to_numeric(df["semilla"], errors="coerce").astype("Int64")
    return df


def _indexar(
    df: pd.DataFrame, vents: dict[str, zona_frame.Ventana]
) -> dict[tuple[str, str, int, int], np.ndarray]:
    """Predicciones por (ventana, combo, corte, semilla), alineadas al valid."""
    salida: dict[tuple[str, str, int, int], np.ndarray] = {}
    claves = ["ventana", "combo", "corte", "semilla"]
    for (ventana, combo, corte, semilla), grupo in df.groupby(claves, sort=False):
        if pd.isna(corte) or pd.isna(semilla) or ventana not in vents:
            continue
        vent = vents[str(ventana)]
        ini, fin = vent.tramos["valid"]
        idx = vent.index[ini : fin + 1]
        grupo = grupo.sort_values("timestamp")
        ts = pd.DatetimeIndex(grupo["timestamp"])
        if len(ts) != len(idx) or not ts.equals(idx):
            raise ValueError(
                f"timestamps distintos en {ventana}/{combo}/c{corte}/s{semilla}"
            )
        salida[(str(ventana), str(combo), int(corte), int(semilla))] = grupo[
            list(SERIES)
        ].to_numpy(dtype=float)
    return salida


def _pred(arrs, ventana, combo, corte, semilla):
    return arrs.get((str(ventana), str(combo), int(corte), int(semilla)))


def _agregar(mediciones: list[dict]) -> dict:
    if not mediciones:
        return {
            "tp": 0, "fp": 0, "fn": 0, "tn": 0, "dias": 0,
            "f1": None, "rmse_pond": float("nan"), "sesgo": float("nan"),
            "sesgo_picos": float("nan"),
        }
    return ha.agregar_metricas(mediciones)


# --- Analisis 1 ---------------------------------------------------------------
def analisis_pareado(
    preds: dict[str, dict], vents: dict[str, zona_frame.Ventana]
) -> pd.DataFrame:
    filas: list[dict] = []
    for sin_nombre, con_nombre, aumentado in PARES:
        for factor in FACTORES_PAR:
            combo = _combo_id(factor)
            for corte in CORTES:
                mediciones = {sin_nombre: [], con_nombre: []}
                for ventana, vent in vents.items():
                    a = _pred(preds[sin_nombre], ventana, combo, corte, 0)
                    b = _pred(preds[con_nombre], ventana, combo, corte, 0)
                    if a is None or b is None:
                        continue
                    comunes = ha.filas_comunes_par(a, b)
                    if not comunes.any():
                        continue
                    mediciones[sin_nombre].append(
                        ha.metricas_tramo(vent, a, filas=comunes)
                    )
                    mediciones[con_nombre].append(
                        ha.metricas_tramo(vent, b, filas=comunes)
                    )
                for nombre, pesos in ((sin_nombre, "sin"), (con_nombre, "con")):
                    metricas = _agregar(mediciones[nombre])
                    filas.append(
                        {
                            "aumentado": bool(aumentado),
                            "factor": float(factor),
                            "corte": int(corte),
                            "pesos": pesos,
                            "campana": nombre,
                            **metricas,
                        }
                    )
    return pd.DataFrame(filas)


def _metricas_ensamble(
    arrs: dict, vents: dict[str, zona_frame.Ventana], aumentado: bool
) -> dict[tuple[float, int], dict]:
    """Metricas del ensamble (semilla -1) por (factor, corte)."""
    combos = [(factor, _combo_id(factor)) for factor in FACTORES_BUSQUEDA]
    mediciones: dict[tuple[float, int], list[dict]] = {
        (factor, corte): [] for factor, _ in combos for corte in CORTES
    }
    for ventana, vent in vents.items():
        arrays = {}
        lista = []
        for factor, combo in combos:
            for corte in CORTES:
                arr = _pred(arrs, ventana, combo, corte, -1)
                arrays[(factor, corte)] = arr
                if arr is not None:
                    lista.append(arr)
        if not lista:
            continue
        comunes = dmd.common_rows(lista)
        if not comunes.any():
            continue
        for (factor, corte), arr in arrays.items():
            if arr is None:
                continue
            mediciones[(factor, corte)].append(
                ha.metricas_tramo(vent, arr, filas=comunes)
            )
    return {clave: _agregar(vals) for clave, vals in mediciones.items()}


def _corte_elegido(
    carpeta: Path,
    arrs: dict,
    vents: dict[str, zona_frame.Ventana],
) -> dict:
    doc = _json(carpeta / "zona" / "configs.json", {}) or {}
    elegida = doc.get("elegida") or {}
    elegida_row = next(
        (row for row in doc.get("configs") or [] if row.get("elegida")), {}
    )
    factor = float(elegida.get("w_lin_factor"))
    corte = int(elegida.get("corte"))
    aumentado = bool(
        (_json(carpeta / "zona" / "params.json", {}) or {})
        .get("params", {})
        .get("aumentado", False)
    )
    ensamble = _metricas_ensamble(arrs, vents, aumentado).get((factor, corte), {})
    return {
        "campana": carpeta.name,
        "combo": _combo_id(factor, str(elegida.get("param_r", "sigmoide"))),
        "corte": corte,
        "tp": elegida_row.get("tp"),
        "fp": elegida_row.get("fp"),
        "fn": elegida_row.get("fn"),
        "dias": elegida_row.get("dias"),
        "tn": (
            None
            if elegida_row.get("dias") is None
            else int(elegida_row["dias"])
            - int(elegida_row.get("tp") or 0)
            - int(elegida_row.get("fp") or 0)
            - int(elegida_row.get("fn") or 0)
        ),
        "sesgo": ensamble.get("sesgo"),
        "sesgo_picos": ensamble.get("sesgo_picos"),
        "rmse_pond": ensamble.get("rmse_pond", elegida_row.get("puntaje")),
        "f1": ensamble.get("f1", elegida_row.get("f1")),
        "test_rmse_pond": elegida_row.get("test_rmse_pond"),
        "test_f1": elegida_row.get("test_f1"),
    }


def _menor_rmse_por_campana(carpeta: Path) -> dict:
    doc = _json(carpeta / "zona" / "configs.json", {}) or {}
    filas = [
        {"corte": int(row["corte"]), "rmse_pond": row.get("puntaje")}
        for row in doc.get("configs") or []
        if row.get("w_lin_factor") == 5.0
    ]
    return {"campana": carpeta.name, "corte": ha.corte_menor_rmse_pond(filas)}


# --- Analisis 2 ---------------------------------------------------------------
def analisis_semillas(
    preds: dict[str, dict], vents: dict[str, zona_frame.Ventana]
) -> pd.DataFrame:
    filas: list[dict] = []
    for campana, aumentado in (
        ("khp-mlp-sp", False),
        ("khp-mlp-aug-sp", True),
    ):
        arrs = preds[campana]
        comunes_por_semilla: dict[tuple[str, int], np.ndarray] = {}
        for ventana, vent in vents.items():
            for semilla in SEMILLAS:
                lista = [
                    arr
                    for factor in FACTORES_BUSQUEDA
                    for corte in CORTES
                    if (
                        arr := _pred(
                            arrs, ventana, _combo_id(factor), corte, semilla
                        )
                    )
                    is not None
                ]
                if lista:
                    comunes_por_semilla[(ventana, semilla)] = dmd.common_rows(lista)
        for factor in FACTORES_BUSQUEDA:
            combo = _combo_id(factor)
            for corte in CORTES:
                por_semilla: list[dict] = []
                for semilla in SEMILLAS:
                    mediciones = []
                    for ventana, vent in vents.items():
                        arr = _pred(arrs, ventana, combo, corte, semilla)
                        comunes = comunes_por_semilla.get((ventana, semilla))
                        if arr is None or comunes is None or not comunes.any():
                            continue
                        mediciones.append(
                            ha.metricas_tramo(vent, arr, filas=comunes)
                        )
                    metricas = _agregar(mediciones)
                    por_semilla.append({"semilla": semilla, **metricas})
                resumen = ha.resumir_semillas(por_semilla)
                fila = {
                    "aumentado": bool(aumentado),
                    "factor": float(factor),
                    "corte": int(corte),
                }
                for metrica in ha.METRICAS_SEMILLAS:
                    fila[f"{metrica}_media"] = resumen[metrica]["media"]
                    fila[f"{metrica}_rango"] = resumen[metrica]["rango"]
                filas.append(fila)
    return pd.DataFrame(filas)


# --- Escritura -----------------------------------------------------------------
def _texto_regla(regla: dict) -> str:
    lineas = [
        "Regla D61 (fijada antes de lanzar): pareada con semilla 0, en x1 y x5, "
        "en los 4 cortes, sobre los dias de busqueda; se confirma si en al menos "
        "3 de los 4 cortes de cada factor `fp <= 20` y `sesgo_picos <= 0`.",
        "",
    ]
    for factor, dato in regla["por_factor"].items():
        detalles = []
        for item in dato["cortes"]:
            estado = "cumple" if item["ok"] else "no cumple"
            detalles.append(
                f"c{item['corte']}: fp={_fmt(item['fp'])}, "
                f"sesgo_picos={_fmt(item['sesgo_picos'])} ({estado})"
            )
        lineas.append(
            f"- **{_factor_label(factor)}**: {dato['n_ok']}/4 cortes cumplen; "
            + "; ".join(detalles)
            + f" -> {'cumple' if dato['cumple'] else 'no cumple'}."
        )
    lineas.append("")
    if regla["cumple"]:
        lineas.append("**Regla: se confirma.**")
    else:
        lineas.append(
            "**Regla: no se confirma.** Parada y consulta; no se lanza nada mas."
        )
    lineas.append(
        "El sesgo medio y el corte elegido (ensamble de 3 semillas) se informan "
        "y no deciden; `khp-mlp-aug-sp` informa y no decide."
    )
    return "\n".join(lineas)


def _escribir_pareado(
    out_dir: Path,
    pareado: pd.DataFrame,
    regla: dict,
    elegidos: list[dict],
    menores: list[dict],
) -> Path:
    descripcion = (
        "Semilla 0, x1 y x5, cortes 15/30/45/60, 12 ventanas de busqueda "
        "(~220 dias), filas comunes del par por ventana. `ICAP_zona` y metricas "
        "medias de las 6 series. `khp-mlp-sp` frente a `khp-mlp` y "
        "`khp-mlp-aug-sp` frente a `khp-mlp-aug`."
    )
    partes = [
        "# koopman-hp-sp analisis 1: pareado sin pesos frente a con pesos",
        "",
        descripcion,
        "",
        "## Lectura de la regla (D61)",
        "",
        _texto_regla(regla),
        "",
        "## Corte elegido de cada campana (ensamble de 3 semillas)",
        "",
        "Solo informa; no decide. `test_*` es la descripcion de test.",
        "",
        md_table(pd.DataFrame(elegidos)),
        "",
        "Corte con menor `rmse_pond` del ensamble (informativo): "
        + "; ".join(
            f"{item['campana']}: c{item['corte']}" for item in menores
        ),
        "",
    ]
    columnas = [
        "aumentado", "factor", "pesos", "campana",
        "tp", "fp", "fn", "tn", "dias",
        "sesgo", "sesgo_picos", "rmse_pond", "f1",
    ]
    for corte in CORTES:
        tabla = pareado[pareado["corte"] == corte][columnas].copy()
        partes.append(f"## Corte {corte}")
        partes.append("")
        partes.append(md_table(tabla))
        partes.append("")
    path = out_dir / "koopman-hp-sp-pareado.md"
    path.write_text("\n".join(partes), encoding="utf-8")
    return path


def _escribir_semillas(out_dir: Path, tabla: pd.DataFrame) -> Path:
    partes = [
        "# koopman-hp-sp analisis 2: aumentado y w_lin con 3 semillas",
        "",
        "12 ventanas de busqueda (~220 dias), `ICAP_zona` y metricas medias de "
        "las 6 series; filas comunes de los 12 candidatos por ventana y semilla; "
        "media y rango entre semillas 0, 1 y 2. Solo describe.",
        "",
    ]
    columnas = ["corte"]
    for metrica in ha.METRICAS_SEMILLAS:
        columnas.extend([f"{metrica}_media", f"{metrica}_rango"])
    for aumentado in (False, True):
        for factor in FACTORES_BUSQUEDA:
            bloque = tabla[
                (tabla["aumentado"] == aumentado) & (tabla["factor"] == factor)
            ]
            partes.append(
                f"## aumentado={_fmt(aumentado)} factor={_factor_label(factor)}"
            )
            partes.append("")
            partes.append(md_table(bloque[columnas]))
            partes.append("")
    path = out_dir / "koopman-hp-sp-semisillas.md"
    path.write_text("\n".join(partes), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analisis local de koopman-hp-sp.")
    parser.add_argument("--data", default=str(DATA_DIR), help="carpeta data/training")
    parser.add_argument("--out", default=str(OUT_DIR), help="carpeta de salida")
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    carpetas = {nombre: _encontrar_campana(data_dir, nombre) for nombre in BASES}
    frame = zona_frame.load(Store(str(data_dir.parent)), entradas=())
    primera = _cargar_predicciones(carpetas["khp-mlp-sp"], [0, 1, 2, -1])
    ventanas_nombres = sorted(
        str(v)
        for v in primera["ventana"].dropna().unique()
        if str(v) != "test"
    )
    vents = {
        nombre: zona_frame.ventana_data(frame, nombre)
        for nombre in ventanas_nombres
    }

    preds: dict[str, dict] = {}
    for nombre in BASES:
        semillas = [0, 1, 2, -1] if nombre.endswith("-sp") else [0]
        if nombre == "khp-mlp-sp":
            df = primera
        else:
            df = _cargar_predicciones(carpetas[nombre], semillas)
        preds[nombre] = _indexar(df, vents)
        print(f"campana {nombre}: {len(preds[nombre])} series indexadas")

    pareado = analisis_pareado(preds, vents)
    sin_pesos = pareado[
        (pareado["pesos"] == "sin") & (pareado["campana"] == "khp-mlp-sp")
    ]
    regla = ha.leer_regla(
        [
            {
                "factor": row["factor"],
                "corte": row["corte"],
                "fp": row["fp"],
                "sesgo_picos": row["sesgo_picos"],
            }
            for _, row in sin_pesos.iterrows()
        ]
    )
    elegidos = [
        _corte_elegido(carpetas[nombre], preds[nombre], vents)
        for nombre in ("khp-mlp-sp", "khp-mlp-aug-sp")
    ]
    menores = [
        _menor_rmse_por_campana(carpetas[nombre])
        for nombre in ("khp-mlp-sp", "khp-mlp-aug-sp")
    ]

    semillas = analisis_semillas(preds, vents)

    escritos = [
        _escribir_pareado(out_dir, pareado, regla, elegidos, menores),
        _escribir_semillas(out_dir, semillas),
    ]
    for ruta in escritos:
        print(f"escrito: {ruta}")
    for factor, dato in regla["por_factor"].items():
        print(
            f"regla {_factor_label(factor)}: {dato['n_ok']}/4 "
            f"{'cumple' if dato['cumple'] else 'no cumple'}"
        )
    print(f"regla D61: {'se confirma' if regla['cumple'] else 'NO se confirma'}")
    for item in elegidos:
        print(
            f"elegida {item['campana']}: {item['combo']} c{item['corte']} "
            f"rmse_pond={_fmt(item['rmse_pond'])} f1={_fmt(item['f1'])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
