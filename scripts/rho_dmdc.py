"""Rho del DMDc por ventana, tramo, k y zona (design 1-9, D62).

Lee las 2 campanas DMDc (`dmda-meteo-cal-sin-pesos` que decide y
`dmda-meteo-sin-pesos` que informa), arma las ventanas con el codigo del job
(`zona_frame`, `dmdc.states_in`, `dmd.state_mask`) y escribe en
`data/comparacion/`:

- `rho-dmdc.md`: tablas de rho por k y la regla D62.
- `rho-dmdc.parquet`: sumas por celda (campana, ventana, tramo, k, zona,
  version), incluida la referencia `khp-mlp-sp` (version `latente`).

Las funciones puras de calculo viven en `sinca.train.rho_dmdc`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.ingest.store import Store
from sinca.train import (
    aedmd,
    dmdc,
    gec,
    partition,
    rho_dmdc as rd,
    zona_frame,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
OUT_DIR = ROOT / "data" / "comparacion"

CAMPANA_DECIDE = "dmda-meteo-cal-sin-pesos"
CAMPANA_INFORMA = "dmda-meteo-sin-pesos"
CAMPANA_KHP = "khp-mlp-sp"
VERSION_LATENTE = "latente"
REF_COL = "khp-mlp-sp (latente, solo referencia)"
COLUMNAS_SUMAS: tuple[str, ...] = (
    "campana",
    "ventana",
    "tramo",
    "k",
    "zona",
    "version",
    "num",
    "quieto",
    "n",
)
ZONAS_TABLA: tuple[tuple[str | None, str], ...] = (
    (None, "juntos"),
    (gec.ZONA_GEC, "gec"),
    (gec.ZONA_FUERA, "fuera"),
)
TRAMOS_TABLA: tuple[str, ...] = ("valid", "valid_busqueda", "test")


class FaltaDato(RuntimeError):
    """Dato de entrada ausente: el script se detiene sin escribir la tabla."""


# --- Lectura y validacion -----------------------------------------------------
def _json(path: Path, default=None):
    if not Path(path).is_file():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _encontrar_campana(data_dir: Path, nombre: str) -> Path:
    exacta = Path(data_dir) / nombre
    if exacta.is_dir():
        return exacta
    encontradas: list[Path] = []
    for carpeta in sorted(Path(data_dir).iterdir()):
        if not carpeta.is_dir():
            continue
        doc = _json(carpeta / "campaign.json", {}) or {}
        if doc.get("nombre") == nombre:
            encontradas.append(carpeta)
    if not encontradas:
        raise FaltaDato(f"no se encontro la campana {nombre} en {data_dir}")
    return encontradas[-1]


def _validar_validated(store: Store) -> None:
    for prefix in ("validated/sinca", "validated/open_meteo", "validated/feriados"):
        keys = [
            key for key in store.list(prefix) if key.endswith("data.parquet")
        ]
        if not keys:
            raise FaltaDato(f"falta data/{prefix} con data.parquet")


def _leer_params(zona_dir: Path) -> dict:
    path = Path(zona_dir) / "params.json"
    doc = _json(path)
    if not isinstance(doc, dict):
        raise FaltaDato(f"falta {path}")
    elegida = doc.get("elegida")
    if (
        not isinstance(elegida, dict)
        or "h" not in elegida
        or "m" not in elegida
    ):
        raise FaltaDato(f"{path} no trae elegida con h y m")
    entradas = tuple(str(item) for item in (doc.get("entradas") or []))
    return {
        "h": int(elegida["h"]),
        "m": int(elegida["m"]),
        "entradas": entradas,
    }


def _ventanas() -> tuple[str, ...]:
    return (*partition.windows(), partition.TEST_WINDOW)


def _validar_operadores(
    path: Path, ventanas: tuple[str, ...], con_calendario: bool
) -> None:
    if not Path(path).is_file():
        raise FaltaDato(f"falta {path}")
    with np.load(path) as data:
        claves = set(data.files)
    sufijos = ("K", "U", "B") if con_calendario else ("K", "U")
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


def _elegida_khp(zona_dir: Path) -> tuple[str, int]:
    """Combo y corte elegidos de `configs.json`; si no trae elegida, menor puntaje."""
    path = Path(zona_dir) / "configs.json"
    doc = _json(path)
    if not isinstance(doc, dict):
        raise FaltaDato(f"falta {path}")
    elegida = doc.get("elegida")
    if not isinstance(elegida, dict):
        filas = [
            row
            for row in (doc.get("configs") or [])
            if isinstance(row, dict) and row.get("puntaje") is not None
        ]
        if not filas:
            raise FaltaDato(f"{path} no trae elegida ni configs con puntaje")
        elegida = min(filas, key=lambda row: float(row["puntaje"]))
    factor_valor = elegida.get("w_lin_factor")
    if factor_valor is None:
        factor_valor = (elegida.get("combo") or {}).get("w_lin_factor")
    param_r = elegida.get("param_r")
    if param_r is None:
        param_r = (elegida.get("combo") or {}).get("param_r")
    if factor_valor is None or param_r is None or elegida.get("corte") is None:
        raise FaltaDato(f"{path}: elegida sin w_lin_factor, param_r o corte")
    factor = float(factor_valor)
    texto = str(int(factor)) if factor.is_integer() else str(factor)
    return f"x{texto}_{param_r}", int(elegida["corte"])


def leer_referencia(
    zona_dir: str | Path, campana: str = CAMPANA_KHP
) -> pd.DataFrame:
    """Sumas de `khp-mlp-sp` desde `hp_linealidad.parquet` (design 7).

    Filtra semilla 0, variante aprendida, combo y corte de la elegida y
    `k in K_PASOS`; devuelve las sumas por (ventana, tramo, k, zona) con
    `version = latente`. Si falta la tabla o no hay filas del combo/corte,
    levanta `FaltaDato`.
    """
    zona_dir = Path(zona_dir)
    lin_path = zona_dir / "hp_linealidad.parquet"
    if not lin_path.is_file():
        raise FaltaDato(f"falta {lin_path}")
    combo, corte = _elegida_khp(zona_dir)
    df = pd.read_parquet(lin_path)
    requeridas = {"ventana", "tramo", "semilla", "combo", "corte", "zona",
                  "variante", "k", "num_lin", "quieto", "n"}
    faltan = sorted(requeridas - set(df.columns))
    if faltan:
        raise FaltaDato(f"{lin_path} sin columnas: {', '.join(faltan)}")
    semilla = pd.to_numeric(df["semilla"], errors="coerce")
    corte_col = pd.to_numeric(df["corte"], errors="coerce")
    k_col = pd.to_numeric(df["k"], errors="coerce")
    sel = (
        (semilla == 0)
        & (df["variante"] == "aprendida")
        & (df["combo"] == combo)
        & (corte_col == corte)
        & k_col.isin(rd.K_PASOS)
    )
    sub = df[sel].copy()
    if sub.empty:
        raise FaltaDato(
            f"{lin_path} sin filas para semilla 0, aprendida, {combo}, corte {corte}"
        )
    sub["k"] = pd.to_numeric(sub["k"]).astype(int)
    sumas = (
        sub.groupby(["ventana", "tramo", "k", "zona"], dropna=False, sort=True)[
            ["num_lin", "quieto", "n"]
        ]
        .sum()
        .reset_index()
        .rename(columns={"num_lin": "num"})
    )
    sumas["campana"] = str(campana)
    sumas["version"] = VERSION_LATENTE
    return sumas[list(COLUMNAS_SUMAS)]


# --- Medidas por ventana ------------------------------------------------------
def preparar_tramo(
    ventana: zona_frame.Ventana,
    tramo: str,
    h: int,
    m: int,
    con_control: bool = True,
) -> dict | None:
    """Estados y control del tramo, con `lo = max(ini, h-1, m-1)` (design 4)."""
    if tramo not in ventana.tramos:
        return None
    ini, fin = ventana.tramos[tramo]
    meteo_lo = int(m) - 1 if ventana.meteo is not None else 0
    lo = max(int(ini), int(h) - 1, meteo_lo)
    if lo > fin:
        return None
    n = fin - lo + 1
    if n <= 1:
        return None
    states = dmdc.states_in(ventana, int(h), lo, fin, int(m))
    control = None
    if con_control:
        if ventana.c is None:
            raise FaltaDato(f"ventana {ventana.nombre}: falta control de calendario")
        control = rd.control_pasos(
            ventana.c, np.arange(lo, fin + 1), rd.MAX_K
        )
    return {
        "lo": int(lo),
        "fin": int(fin),
        "n": int(n),
        "states": states,
        "control": control,
    }


def medir_tramo(
    ventana: zona_frame.Ventana,
    tramo: str,
    campana: str,
    h: int,
    m: int,
    K: np.ndarray,
    U: np.ndarray,
    B: np.ndarray | None,
) -> list[dict]:
    """Sumas por (version, zona) de un tramo y ventana (design 4-6)."""
    prep = preparar_tramo(
        ventana, tramo, h, m, con_control=B is not None
    )
    if prep is None:
        return []
    lo, fin, n = prep["lo"], prep["fin"], prep["n"]
    states = prep["states"]
    control = prep["control"]
    x_hat = rd.rollout(
        states, K, U, B=B, control=control, pasos=rd.K_PASOS
    )
    observado = np.asarray(ventana.observado, dtype=bool)
    raw_mp = np.asarray(ventana.raw, dtype=float)[:, : rd.MP_SERIES]
    filas: list[dict] = []
    for k in rd.K_PASOS:
        if n - k <= 0:
            continue
        m_filas = n - k
        idx = np.arange(lo, lo + m_filas)
        x_t = states[:m_filas]
        x_futuro = states[k:]
        medidas = rd.medidas(x_t, x_hat[k][:m_filas], x_futuro)
        valida = rd.mascara_filas(
            idx,
            lo,
            fin,
            k,
            x_t,
            x_futuro,
            observado[idx],
            observado[idx + k],
            raw_mp[idx + k],
            control=None if control is None else control[:m_filas],
        )
        zona = rd.zona_de(ventana.index[idx])
        filas.extend(
            rd.sumas_celda(
                medidas,
                valida,
                zona,
                ventana.nombre,
                tramo,
                k,
                campana=campana,
            )
        )
    return filas


def _medir_campana(
    store: Store,
    carpeta: Path,
    params: dict,
) -> list[dict]:
    zona_dir = carpeta / "zona"
    frame = zona_frame.load(store, entradas=params["entradas"])
    meteo_test = None
    path_meteo = zona_dir / "meteo_test.parquet"
    if "meteo" in params["entradas"] and path_meteo.is_file():
        meteo_test = pd.read_parquet(path_meteo)
    con_calendario = "calendario" in params["entradas"]
    filas: list[dict] = []
    with np.load(zona_dir / "operadores.npz") as data:
        for nombre in _ventanas():
            tramo = (
                partition.TEST_WINDOW
                if nombre == partition.TEST_WINDOW
                else "valid"
            )
            guardada = meteo_test if nombre == partition.TEST_WINDOW else None
            ventana = zona_frame.ventana_data(frame, nombre, meteo=guardada)
            K = np.asarray(data[f"{nombre}_K"], dtype=float)
            U = np.asarray(data[f"{nombre}_U"], dtype=float)
            B = (
                np.asarray(data[f"{nombre}_B"], dtype=float)
                if con_calendario
                else None
            )
            filas.extend(
                medir_tramo(
                    ventana,
                    tramo,
                    carpeta.name,
                    params["h"],
                    params["m"],
                    K,
                    U,
                    B,
                )
            )
    return filas


# --- Tabla y regla ------------------------------------------------------------
def ventanas_valid_con_filas(
    sumas: pd.DataFrame,
    campanas: list[str],
    ventanas: tuple[str, ...] | list[str],
) -> dict[str, dict]:
    """Ventanas valid con y sin filas por campana, en el orden pedido."""
    ventanas = tuple(str(v) for v in ventanas)
    salida: dict[str, dict] = {}
    for campana in campanas:
        base = sumas[
            (sumas["campana"].astype(str) == str(campana))
            & (sumas["tramo"] == "valid")
        ]
        presentes = set(base["ventana"].astype(str))
        salida[str(campana)] = {
            "total": len(ventanas),
            "con_filas": [v for v in ventanas if v in presentes],
            "sin_filas": [v for v in ventanas if v not in presentes],
        }
    return salida


def _sin_filas_txt(ventanas: list[str]) -> str:
    if not ventanas:
        return "ninguna"
    return ", ".join(f"`{v}`" for v in ventanas)


def _mapa_rho(
    base: pd.DataFrame,
    claves: tuple[str, ...],
    tramo_reporte: str | None = None,
) -> dict[tuple, float]:
    """Mapa `(claves..., zona) -> rho` con la mediana entre ventanas."""
    datos = base
    if tramo_reporte is not None:
        datos = base.assign(tramo_reporte=tramo_reporte)
    salida: dict[tuple, float] = {}
    for zona_arg, zona_label in ZONAS_TABLA:
        med = rd.mediana_rho(datos, zona=zona_arg, claves=claves)
        for fila in med.itertuples(index=False):
            valores = fila._asdict()
            clave = tuple(valores[c] for c in claves) + (zona_label,)
            salida[clave] = float(valores["rho"])
    return salida


def tabla_rho(
    sumas_dmdc: pd.DataFrame,
    sumas_ref: pd.DataFrame,
    campanas: list[str] | None = None,
    ventanas_busqueda: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Tabla larga de rho por campana, version, tramo, zona y k (design 6 y 9)."""
    if campanas is None:
        campanas = list(dict.fromkeys(sumas_dmdc["campana"]))
    if ventanas_busqueda is None:
        ventanas_busqueda = tuple(aedmd.ventanas_busqueda(3))
    ventanas_busqueda = tuple(str(v) for v in ventanas_busqueda)

    mapa: dict[tuple, float] = {}
    dmdc_valid = sumas_dmdc[sumas_dmdc["tramo"] == "valid"]
    dmdc_test = sumas_dmdc[sumas_dmdc["tramo"] == "test"]
    claves_dmdc = ("campana", "version", "tramo_reporte", "k")
    mapa.update(
        _mapa_rho(dmdc_valid, claves_dmdc, tramo_reporte="valid")
    )
    mapa.update(
        _mapa_rho(
            dmdc_valid[dmdc_valid["ventana"].isin(ventanas_busqueda)],
            claves_dmdc,
            tramo_reporte="valid_busqueda",
        )
    )
    mapa.update(_mapa_rho(dmdc_test, claves_dmdc, tramo_reporte="test"))

    ref_valid = sumas_ref[sumas_ref["tramo"] == "valid"]
    ref_test = sumas_ref[sumas_ref["tramo"] == "test"]
    claves_ref = ("tramo_reporte", "k")
    ref_mapa: dict[tuple, float] = {}
    ref_mapa.update(
        _mapa_rho(ref_valid, claves_ref, tramo_reporte="valid_busqueda")
    )
    ref_mapa.update(_mapa_rho(ref_test, claves_ref, tramo_reporte="test"))

    filas: list[dict] = []
    for campana in campanas:
        for version in rd.VERSIONES:
            for tramo in TRAMOS_TABLA:
                for _, zona_label in ZONAS_TABLA:
                    for k in rd.K_PASOS:
                        rho = mapa.get(
                            (str(campana), version, tramo, int(k), zona_label),
                            float("nan"),
                        )
                        if tramo == "valid":
                            ref = float("nan")
                        else:
                            ref = ref_mapa.get(
                                (tramo, int(k), zona_label), float("nan")
                            )
                        filas.append(
                            {
                                "campana": str(campana),
                                "version": version,
                                "tramo": tramo,
                                "zona": zona_label,
                                "k": int(k),
                                "rho": float(rho),
                                REF_COL: float(ref),
                            }
                        )
    return pd.DataFrame(
        filas,
        columns=["campana", "version", "tramo", "zona", "k", "rho", REF_COL],
    )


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


def render_md(
    tabla: pd.DataFrame,
    regla: dict,
    campanas: list[str],
    decide: str,
    resumen_valid: dict[str, dict] | None = None,
) -> str:
    lineas = [
        "# rho-dmdc: rho del DMDc por k y zona",
        "",
        "DMDc en z-score (estado de `dmdc.states_in`), k = 1, 4, 8, 12, 16, "
        "20, 24. `rho = sqrt(sum num / sum quieto)`.",
        "`valid`: mediana entre las ventanas valid con filas (ver "
        "`Ventanas valid con filas`); `valid_busqueda`: mediana "
        "entre las 12 ventanas de `ventanas_busqueda(3)` (las de "
        "`khp-mlp-sp`); `test`: la ventana test.",
        "`juntos`: GEC y fuera juntos; `gec` y `fuera`: por la hora local "
        "de `t`.",
        f"La columna `{REF_COL}` es de `khp-mlp-sp` (semilla 0, aprendida), "
        "en el latente de 128 dimensiones; solo referencia, no entra en la "
        "regla.",
        "",
    ]
    if resumen_valid is not None:
        lineas.append("## Ventanas valid con filas")
        lineas.append("")
        for campana in campanas:
            info = resumen_valid.get(str(campana))
            if info is None:
                continue
            sin_filas = info["sin_filas"]
            lineas.append(
                f"- `{campana}`: {len(info['con_filas'])} de "
                f"{info['total']} con filas; sin filas: "
                f"{_sin_filas_txt(sin_filas)}."
            )
        lineas.append("")
    lineas.extend([
        "## Regla D62",
        "",
        f"- Campana que decide: `{decide}`, version `mp` (bloque MP).",
        f"- `M_test`: {_fmt(regla['m_test'])}",
        f"- `M_valid`: {_fmt(regla['m_valid'])}",
        f"- Veredicto: **{regla['veredicto']}**",
        "",
        "El estado completo, GEC / fuera, la otra campana y la columna "
        "`khp-mlp-sp` informan y no deciden.",
        "",
    ])
    for campana in campanas:
        lineas.append(f"## {campana}")
        lineas.append("")
        lineas.append(
            "Campaña que decide (bloque MP)."
            if campana == decide
            else "Campaña informativa; no decide."
        )
        for version in rd.VERSIONES:
            bloque = tabla[
                (tabla["campana"] == campana)
                & (tabla["version"] == version)
            ]
            lineas.append("")
            lineas.append(f"### {version}")
            lineas.append("")
            lineas.append(
                md_table(bloque[["tramo", "zona", "k", "rho", REF_COL]])
            )
        lineas.append("")
    return "\n".join(lineas).rstrip() + "\n"


# --- CLI ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rho del DMDc por ventana, tramo, k y zona (D62)."
    )
    parser.add_argument(
        "--data", default=str(DATA_DIR), help="carpeta data/training"
    )
    parser.add_argument(
        "--out", default=str(OUT_DIR), help="carpeta de salida"
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    try:
        store = Store(str(data_dir.parent))
        _validar_validated(store)
        carpetas = {
            clave: _encontrar_campana(data_dir, clave)
            for clave in (CAMPANA_DECIDE, CAMPANA_INFORMA, CAMPANA_KHP)
        }
        params: dict[str, dict] = {}
        for clave in (CAMPANA_DECIDE, CAMPANA_INFORMA):
            zona_dir = carpetas[clave] / "zona"
            params[clave] = _leer_params(zona_dir)
            _validar_operadores(
                zona_dir / "operadores.npz",
                _ventanas(),
                "calendario" in params[clave]["entradas"],
            )
        sumas_ref = leer_referencia(carpetas[CAMPANA_KHP] / "zona")

        sumas: list[dict] = []
        for clave in (CAMPANA_DECIDE, CAMPANA_INFORMA):
            sumas.extend(
                _medir_campana(store, carpetas[clave], params[clave])
            )
        sumas_dmdc = pd.DataFrame(sumas, columns=list(COLUMNAS_SUMAS))
        if sumas_dmdc.empty:
            raise FaltaDato("sin filas medidas en las campanas DMDc")

        decide = carpetas[CAMPANA_DECIDE].name
        campanas = [
            carpetas[CAMPANA_DECIDE].name,
            carpetas[CAMPANA_INFORMA].name,
        ]
        regla = rd.regla_d62(sumas_dmdc, campana=decide, version="mp")
        tabla = tabla_rho(sumas_dmdc, sumas_ref, campanas=campanas)
        resumen_valid = ventanas_valid_con_filas(
            sumas_dmdc, campanas, partition.windows()
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        sumas_parquet = pd.concat(
            [sumas_dmdc, sumas_ref], ignore_index=True
        )[list(COLUMNAS_SUMAS)]
        path_parquet = out_dir / "rho-dmdc.parquet"
        sumas_parquet.to_parquet(path_parquet, index=False)
        path_md = out_dir / "rho-dmdc.md"
        path_md.write_text(
            render_md(
                tabla, regla, campanas, decide,
                resumen_valid=resumen_valid,
            ),
            encoding="utf-8",
        )
    except FaltaDato as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for campana in campanas:
        info = resumen_valid[campana]
        sin_filas = ", ".join(info["sin_filas"]) or "ninguna"
        print(
            f"ventanas valid con filas: {campana} "
            f"{len(info['con_filas'])}/{info['total']}; "
            f"sin filas: {sin_filas}"
        )
    print(
        f"M_test={_fmt(regla['m_test'])} "
        f"M_valid={_fmt(regla['m_valid'])}"
    )
    print(f"veredicto D62: {regla['veredicto']}")
    print(f"escrito: {path_md}")
    print(f"escrito: {path_parquet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
