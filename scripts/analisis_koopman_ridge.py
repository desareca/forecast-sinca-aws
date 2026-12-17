"""Analisis local de `koopman-ridge` frente a `khp-mlp-lc` (D64, design 13).

Lee `data/training/<campana>/zona/` de las 4 campanas `khp-rid-*`, de
`khp-mlp-lc` y del DMDc cal `dmda-meteo-cal-sin-pesos` y escribe
`data/comparacion/koopman-ridge-analisis.md` con la regla D64, el pareado A
contra lc y lo informado (puntos 1 a 9). Las funciones puras viven en
`sinca.train.hp_rid_analisis`.

Control: con las filas de `khp-mlp-lc`, `@pre` debe dar F1 0,77 y `rmse_pond`
18,59 (dos decimales); si no, el script se detiene sin escribir (caso 2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.ingest.store import Store
from sinca.train import hp_rid_analisis as hr, zona_frame
from sinca.train import hp_sp_analisis as ha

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
COLS = (
    "ventana",
    "combo",
    "corte",
    "semilla",
    "timestamp",
    *SERIES,
)
CAMPANAS = hr.CAMPANAS
REFERENCIA = hr.REFERENCIA
CAMPANA_A = hr.CAMPANA_A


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


def _leer_predicciones(
    carpeta: Path, tramo: str, variante: str, semillas
) -> pd.DataFrame:
    path = carpeta / "zona" / "hp_predicciones.parquet"
    filtros = [
        ("tramo", "==", str(tramo)),
        ("variante", "==", str(variante)),
        ("semilla", "in", [int(s) for s in semillas]),
    ]
    df = pd.read_parquet(path, columns=list(COLS), filters=filtros)
    df["corte"] = pd.to_numeric(df["corte"], errors="coerce").astype("Int64")
    df["semilla"] = pd.to_numeric(df["semilla"], errors="coerce").astype("Int64")
    return df


def _indexar_combo(
    df: pd.DataFrame, vents: dict[str, zona_frame.Ventana], tramo: str
) -> dict[tuple[str, str, int, int], np.ndarray]:
    salida: dict[tuple[str, str, int, int], np.ndarray] = {}
    claves = ["ventana", "combo", "corte", "semilla"]
    for (ventana, combo, corte, semilla), grupo in df.groupby(
        claves, sort=False
    ):
        if (
            pd.isna(corte)
            or pd.isna(semilla)
            or str(ventana) not in vents
            or combo is None
        ):
            continue
        vent = vents[str(ventana)]
        ini, fin = vent.tramos[tramo]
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


def _indexar_pre(
    df: pd.DataFrame, vents: dict[str, zona_frame.Ventana], tramo: str
) -> dict[tuple[str, int], np.ndarray]:
    salida: dict[tuple[str, int], np.ndarray] = {}
    for (ventana, semilla), grupo in df.groupby(
        ["ventana", "semilla"], sort=False
    ):
        if pd.isna(semilla) or str(ventana) not in vents:
            continue
        vent = vents[str(ventana)]
        ini, fin = vent.tramos[tramo]
        idx = vent.index[ini : fin + 1]
        grupo = grupo.sort_values("timestamp")
        ts = pd.DatetimeIndex(grupo["timestamp"])
        if len(ts) != len(idx) or not ts.equals(idx):
            raise ValueError(f"timestamps distintos en {ventana}/pre/s{semilla}")
        salida[(str(ventana), int(semilla))] = grupo[list(SERIES)].to_numpy(
            dtype=float
        )
    return salida


def _por_ventana_pre(
    arrs: dict[tuple[str, int], np.ndarray],
    vents: dict[str, zona_frame.Ventana],
) -> dict[str, np.ndarray | None]:
    salida: dict[str, np.ndarray | None] = {}
    for ventana in vents:
        salida[str(ventana)] = hr.pre_referencia(
            {s: arrs.get((str(ventana), int(s))) for s in hr.SEMILLAS}
        )
    return salida


def _por_ventana_combo(
    arrs: dict[tuple[str, str, int, int], np.ndarray],
    vents: dict[str, zona_frame.Ventana],
    elegida: dict,
) -> dict[str, np.ndarray | None]:
    return {
        str(ventana): arrs.get(
            (
                str(ventana),
                str(elegida["combo"]),
                int(elegida["corte"]),
                -1,
            )
        )
        for ventana in vents
    }


def _preds_celdas(
    arrs: dict[tuple[str, str, int, int], np.ndarray],
    vents: dict[str, zona_frame.Ventana],
    factores=hr.FACTORES,
    cortes=hr.CORTES_PAR,
) -> dict[tuple[str, float, int], np.ndarray]:
    salida: dict[tuple[str, float, int], np.ndarray] = {}
    for ventana in vents:
        for factor in factores:
            combo = hr.combo_id(factor)
            for corte in cortes:
                arr = arrs.get((str(ventana), str(combo), int(corte), -1))
                if arr is not None:
                    salida[(str(ventana), float(factor), int(corte))] = arr
    return salida


def _cargar_dmdc(data_dir: Path) -> pd.DataFrame:
    carpeta = _encontrar_campana(data_dir, hr.CAMPANA_DMDC)
    partes: list[pd.DataFrame] = []
    for slug in SERIES:
        df = pd.read_parquet(
            carpeta / slug / "predictions.parquet",
            columns=["ventana", "tramo", "timestamp", "y_pred"],
        )
        df = df.rename(columns={"y_pred": slug}).set_index(
            ["ventana", "tramo", "timestamp"]
        )[[slug]]
        partes.append(df)
    wide = partes[0]
    for parte in partes[1:]:
        wide = wide.join(parte, how="outer")
    return wide.reset_index()


def _dmdc_por_ventana(
    wide: pd.DataFrame,
    vents: dict[str, zona_frame.Ventana],
    tramo: str,
) -> dict[str, np.ndarray]:
    salida: dict[str, np.ndarray] = {}
    for nombre, vent in vents.items():
        sub = wide[
            (wide["ventana"].astype(str) == str(nombre))
            & (wide["tramo"].astype(str) == str(tramo))
        ]
        if sub.empty:
            continue
        sub = sub.set_index("timestamp")
        ini, fin = vent.tramos[tramo]
        idx = vent.index[ini : fin + 1]
        salida[str(nombre)] = (
            sub.reindex(idx)[list(SERIES)].to_numpy(dtype=float)
        )
    return salida


def _evaluar_dmdc(
    vents: dict[str, zona_frame.Ventana],
    preds_chosen: dict[str, dict[str, np.ndarray | None]],
    dmdc_vents: dict[str, np.ndarray],
    tramo: str,
) -> list[dict]:
    filas: list[dict] = []
    for campana, preds in preds_chosen.items():
        med_camp: list[dict] = []
        med_dmdc: list[dict] = []
        for ventana, vent in vents.items():
            pred = preds.get(str(ventana))
            dmdc = dmdc_vents.get(str(ventana))
            if pred is None or dmdc is None:
                continue
            comunes = ha.filas_comunes_par(pred, dmdc)
            if not comunes.any():
                continue
            med_camp.append(
                ha.metricas_tramo(vent, pred, filas=comunes, tramo=tramo)
            )
            med_dmdc.append(
                ha.metricas_tramo(vent, dmdc, filas=comunes, tramo=tramo)
            )
        agg_camp = ha.agregar_metricas(med_camp)
        agg_dmdc = ha.agregar_metricas(med_dmdc)
        for etiqueta, agg in (
            (campana, agg_camp),
            ("dmdc_cal", agg_dmdc),
        ):
            filas.append(
                {
                    "campana": campana,
                    "modelo": etiqueta,
                    "tramo": tramo,
                    **{col: agg.get(col) for col in hr.COLUMNAS_METRICAS},
                }
            )
    return filas


def _control_pre_a_lc(
    pre_a_valid: dict[tuple[str, int], np.ndarray],
    pre_lc_valid: dict[tuple[str, int], np.ndarray],
    pre_a_test: dict[tuple[str, int], np.ndarray],
    pre_lc_test: dict[tuple[str, int], np.ndarray],
    vents_valid: dict[str, zona_frame.Ventana],
) -> dict:
    difs: list[float] = []
    for ventana in vents_valid:
        for semilla in hr.SEMILLAS:
            d = hr.diferencia_max(
                pre_a_valid.get((str(ventana), int(semilla))),
                pre_lc_valid.get((str(ventana), int(semilla))),
            )
            if d is not None:
                difs.append(float(d))
    for semilla in hr.SEMILLAS:
        d = hr.diferencia_max(
            pre_a_test.get(("test", int(semilla))),
            pre_lc_test.get(("test", int(semilla))),
        )
        if d is not None:
            difs.append(float(d))
    max_dif = float(max(difs)) if difs else None
    return {
        "comparaciones": len(difs),
        "dif_max": max_dif,
        "tolerancia": hr.TOLERANCIA_PRE_A,
        "cumple": bool(
            max_dif is not None and max_dif <= hr.TOLERANCIA_PRE_A
        ),
    }


def _texto_regla(
    reglas: dict[str, dict],
    agg: dict[str, dict],
    elegidas: dict[str, dict],
    ref: dict,
) -> str:
    lineas = [
        "Regla D64 (fijada antes de lanzar): en valid, filas comunes de las 4 "
        "elegidas y la referencia `@pre` de `khp-mlp-lc` (media de semillas "
        "0, 1 y 2). Mejora si (i) o (ii).",
        "",
    ]
    for campana in CAMPANAS:
        elegida = elegidas[campana]
        metricas = agg[campana]
        regla = reglas[campana]
        lineas.append(
            f"- **{campana}** ({elegida['combo']} c{elegida['corte']}): "
            f"`rmse_pond` {_fmt(metricas.get('rmse_pond'))} vs ref "
            f"{_fmt(ref.get('rmse_pond'))} (0,98x = "
            f"{_fmt(0.98 * ref.get('rmse_pond'))}); F1 "
            f"{_fmt(metricas.get('f1'))} vs ref {_fmt(ref.get('f1'))} "
            f"(ref - 0,03 = {_fmt(ref.get('f1') - 0.03)}, ref + 0,03 = "
            f"{_fmt(ref.get('f1') + 0.03)}). (i) "
            f"{'si' if regla['i'] else 'no'}; (ii) "
            f"{'si' if regla['ii'] else 'no'} -> "
            f"{'mejora' if regla['mejora'] else 'no mejora'}."
        )
    mejoran = [c for c in CAMPANAS if reglas[c]["mejora"]]
    lineas.append("")
    if mejoran:
        lineas.append(
            f"**Lectura: hay mejora en {', '.join(mejoran)}.** Pase al cierre."
        )
    else:
        lineas.append(
            "**Lectura: ninguna campana mejora.** Parada y consulta (caso 2); "
            "no se lanza nada mas."
        )
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analisis local de koopman-ridge."
    )
    parser.add_argument("--data", default=str(DATA_DIR), help="carpeta data/training")
    parser.add_argument("--out", default=str(OUT_DIR), help="carpeta de salida")
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)

    carpetas = {
        nombre: _encontrar_campana(data_dir, nombre)
        for nombre in [*CAMPANAS, REFERENCIA]
    }
    carpetas_dmdc = _encontrar_campana(data_dir, hr.CAMPANA_DMDC)

    # Predicciones de valid y test: aprendida semilla -1 y @pre semillas 0..2.
    aprendidas_valid: dict[str, dict] = {}
    aprendidas_test: dict[str, dict] = {}
    pre_valid: dict[str, dict] = {}
    pre_test: dict[str, dict] = {}
    elegidas: dict[str, dict] = {}
    for nombre, carpeta in carpetas.items():
        configs = _json(carpeta / "zona" / "configs.json", {}) or {}
        if nombre in CAMPANAS:
            elegidas[nombre] = hr.elegida_campana(configs.get("configs") or [])
        df_valid = _leer_predicciones(carpeta, "valid", "aprendida", [-1])
        df_test = _leer_predicciones(carpeta, "test", "aprendida", [-1])
        df_pre_valid = _leer_predicciones(
            carpeta, "valid", "pre", hr.SEMILLAS
        )
        df_pre_test = _leer_predicciones(carpeta, "test", "pre", hr.SEMILLAS)
        if nombre == REFERENCIA or nombre == CAMPANA_A:
            pre_valid[nombre] = df_pre_valid
            pre_test[nombre] = df_pre_test
        aprendidas_valid[nombre] = df_valid
        aprendidas_test[nombre] = df_test

    # Ventanas valid a partir de las predicciones de referencia.
    ventanas_valid = sorted(
        str(v)
        for v in pre_valid[REFERENCIA]["ventana"].dropna().unique()
        if str(v) != "test"
    )
    frame = zona_frame.load(Store(str(data_dir.parent)), entradas=())
    vents_valid = {
        nombre: zona_frame.ventana_data(frame, nombre)
        for nombre in ventanas_valid
    }
    vents_test = {"test": zona_frame.ventana_data(frame, "test")}

    # Control @pre de khp-mlp-lc con sus propias filas (solo esas filas).
    arrs_pre_lc_valid = _indexar_pre(
        pre_valid[REFERENCIA], vents_valid, "valid"
    )
    pre_lc_valid = _por_ventana_pre(arrs_pre_lc_valid, vents_valid)
    mediciones_pre: list[dict] = []
    for nombre, vent in vents_valid.items():
        pred = pre_lc_valid.get(str(nombre))
        if pred is not None:
            mediciones_pre.append(ha.metricas_tramo(vent, pred))
    agg_pre_lc = ha.agregar_metricas(mediciones_pre)
    control_ok = hr.control_pre(agg_pre_lc.get("f1"), agg_pre_lc.get("rmse_pond"))
    if not control_ok:
        print(
            f"control @pre khp-mlp-lc: F1={_fmt(agg_pre_lc.get('f1'), 4)} "
            f"rmse_pond={_fmt(agg_pre_lc.get('rmse_pond'), 4)}; "
            "se esperaba F1 0,77 y rmse_pond 18,59"
        )
        print("parada (caso 2): no se escribe el analisis")
        return 2

    # Indices de las elegidas y @pre en valid y test.
    chosen_valid: dict[str, dict[str, np.ndarray | None]] = {}
    chosen_test: dict[str, dict[str, np.ndarray | None]] = {}
    arrs_aprendidas: dict[str, dict[tuple[str, str, int, int], np.ndarray]] = {}
    for nombre, carpeta in carpetas.items():
        arrs_valid = _indexar_combo(
            aprendidas_valid[nombre], vents_valid, "valid"
        )
        arrs_test = _indexar_combo(
            aprendidas_test[nombre], vents_test, "test"
        )
        arrs_aprendidas[nombre] = arrs_valid
        if nombre in CAMPANAS:
            chosen_valid[nombre] = _por_ventana_combo(
                arrs_valid, vents_valid, elegidas[nombre]
            )
            chosen_test[nombre] = _por_ventana_combo(
                arrs_test, vents_test, elegidas[nombre]
            )

    arrs_pre_lc_test = _indexar_pre(pre_test[REFERENCIA], vents_test, "test")
    pre_lc_test = _por_ventana_pre(arrs_pre_lc_test, vents_test)

    # Regla D64 en valid, filas comunes de las 4 elegidas y la referencia.
    mediciones: dict[str, list[dict]] = {
        clave: [] for clave in [*CAMPANAS, "lc_pre"]
    }
    for nombre, vent in vents_valid.items():
        preds = {campana: chosen_valid[campana].get(str(nombre)) for campana in CAMPANAS}
        preds["lc_pre"] = pre_lc_valid.get(str(nombre))
        metricas = hr.metricas_en_comunes(vent, preds, tramo="valid")
        for clave, valores in metricas.items():
            if valores is not None:
                mediciones[clave].append(valores)
    agg = hr.agregar_por_campana(mediciones)
    ref = agg["lc_pre"]
    reglas = {
        campana: hr.evaluar_regla(
            agg[campana].get("rmse_pond"),
            agg[campana].get("f1"),
            ref.get("rmse_pond"),
            ref.get("f1"),
        )
        for campana in CAMPANAS
    }

    # Test comun de las 4 elegidas y la referencia.
    preds_test = {campana: chosen_test[campana].get("test") for campana in CAMPANAS}
    preds_test["lc_pre"] = pre_lc_test.get("test")
    metricas_test = hr.metricas_en_comunes(
        vents_test["test"], preds_test, tramo="test"
    )

    # Pareado A contra lc en x1 y x5, cortes 15 y 30, filas comunes.
    preds_a_celdas = _preds_celdas(
        arrs_aprendidas[CAMPANA_A], vents_valid, hr.FACTORES, hr.CORTES_PAR
    )
    preds_lc_celdas = _preds_celdas(
        arrs_aprendidas[REFERENCIA], vents_valid, hr.FACTORES, hr.CORTES_PAR
    )
    pareado = hr.pareado_a_lc(
        vents_valid, preds_a_celdas, preds_lc_celdas
    )

    # DMDc cal en valid y test, filas comunes con cada elegida.
    dmdc_wide = _cargar_dmdc(data_dir)
    dmdc_valid = _dmdc_por_ventana(dmdc_wide, vents_valid, "valid")
    dmdc_test = _dmdc_por_ventana(dmdc_wide, vents_test, "test")
    filas_dmdc_valid = _evaluar_dmdc(
        vents_valid, chosen_valid, dmdc_valid, "valid"
    )
    filas_dmdc_test = _evaluar_dmdc(
        vents_test, chosen_test, dmdc_test, "test"
    )

    # Brecha, recortes, rho k=24 y hp_corte de cada campana.
    filas_brecha: list[dict] = []
    filas_recortes: list[dict] = []
    filas_rho: list[dict] = []
    for campana in CAMPANAS:
        elegida = elegidas[campana]
        hc = pd.read_parquet(
            carpetas[campana] / "zona" / "hp_corte.parquet"
        )
        for tramo in ("valid", "test"):
            for corte in hr.CORTES:
                fila = hr.brecha_corte(
                    hc, elegida["combo"], corte, tramo=tramo
                )
                filas_brecha.append({"campana": campana, **fila})
        sub_hc = hc[hc["combo"].astype(str) == str(elegida["combo"])]
        for (tramo, corte), grupo in sub_hc.groupby(
            ["tramo", "corte"], sort=True
        ):
            filas_recortes.append(
                {
                    "campana": campana,
                    "tramo": str(tramo),
                    "corte": int(corte),
                    "recortes_media": float(
                        pd.to_numeric(grupo["recortes"], errors="coerce").mean()
                    ),
                    "rho_ridge_max": float(
                        pd.to_numeric(
                            grupo["rho_ridge"], errors="coerce"
                        ).max()
                    ),
                }
            )
        lin = pd.read_parquet(
            carpetas[campana] / "zona" / "hp_linealidad.parquet"
        )
        filas_rho.append(
            {
                "campana": campana,
                "elegida": f"{elegida['combo']} c{elegida['corte']}",
                "rho_k24": hr.rho_k24(
                    lin, elegida["combo"], int(elegida["corte"])
                ),
            }
        )

    # Control @pre de A contra lc.
    pre_a_valid = _indexar_pre(
        pre_valid.get(CAMPANA_A), vents_valid, "valid"
    )
    pre_lc_valid_arrs = _indexar_pre(
        pre_valid[REFERENCIA], vents_valid, "valid"
    )
    pre_a_test = _indexar_pre(
        pre_test.get(CAMPANA_A), vents_test, "test"
    )
    pre_lc_test_arrs = _indexar_pre(
        pre_test[REFERENCIA], vents_test, "test"
    )
    control_a = _control_pre_a_lc(
        pre_a_valid, pre_lc_valid_arrs, pre_a_test, pre_lc_test_arrs, vents_valid
    )

    # Rho sin las 2 direcciones principales: lo escribe el script de data/tmp.
    sin2_path = out_dir / "koopman-ridge-rho-sin2.json"
    filas_sin2: list[dict] = []
    if sin2_path.is_file():
        datos = json.loads(sin2_path.read_text(encoding="utf-8"))
        if isinstance(datos, dict):
            filas_sin2 = list(datos.get("filas") or [])
        elif isinstance(datos, list):
            filas_sin2 = datos
        columnas_sin2 = [
            "campana",
            "elegida",
            "rho_sin2_valid",
            "rho_sin2_test",
            "var2_valid",
            "var2_test",
        ]
        if filas_sin2:
            columnas_sin2 = [
                col for col in columnas_sin2 if col in filas_sin2[0]
            ]
            filas_sin2 = [
                {col: fila.get(col) for col in columnas_sin2}
                for fila in filas_sin2
            ]

    # Tablas de salida.
    filas_elegidas: list[dict] = []
    for campana in CAMPANAS:
        filas_elegidas.append(
            {
                "campana": campana,
                "elegida": f"{elegidas[campana]['combo']} "
                f"c{elegidas[campana]['corte']}",
                **{
                    col: agg[campana].get(col)
                    for col in hr.COLUMNAS_METRICAS
                },
            }
        )
    filas_elegidas.append(
        {
            "campana": "khp-mlp-lc @pre",
            "elegida": "@pre (media semillas 0, 1, 2)",
            **{col: ref.get(col) for col in hr.COLUMNAS_METRICAS},
        }
    )
    filas_regla = [
        {
            "campana": campana,
            "elegida": f"{elegidas[campana]['combo']} "
            f"c{elegidas[campana]['corte']}",
            "rmse_pond": agg[campana].get("rmse_pond"),
            "ref_rmse_pond": ref.get("rmse_pond"),
            "f1": agg[campana].get("f1"),
            "ref_f1": ref.get("f1"),
            "i": reglas[campana]["i"],
            "ii": reglas[campana]["ii"],
            "mejora": reglas[campana]["mejora"],
        }
        for campana in CAMPANAS
    ]
    filas_test: list[dict] = []
    for clave, etiqueta in (
        *[(c, c) for c in CAMPANAS],
        ("lc_pre", "khp-mlp-lc @pre"),
    ):
        metricas = metricas_test.get(clave) or {}
        filas_test.append(
            {
                "campana": etiqueta,
                **{col: metricas.get(col) for col in hr.COLUMNAS_METRICAS},
            }
        )
    filas_picos: list[dict] = []
    for clave, etiqueta in (
        *[(c, c) for c in CAMPANAS],
        ("lc_pre", "khp-mlp-lc @pre"),
    ):
        metricas_t = metricas_test.get(clave) or {}
        filas_picos.append(
            {
                "campana": etiqueta,
                "valid_sesgo_picos": agg[clave].get("sesgo_picos"),
                "test_sesgo_picos": metricas_t.get("sesgo_picos"),
            }
        )
    filas_dmdc = filas_dmdc_valid + filas_dmdc_test
    columnas_metricas = list(hr.COLUMNAS_METRICAS)
    columnas_pareado = [
        "factor",
        "corte",
        "campana",
        *columnas_metricas,
    ]
    partes = [
        "# koopman-ridge: regla D64, pareado e informados",
        "",
        "12 ventanas de busqueda, valid, filas comunes por ventana. "
        "F1 y `rmse_pond` del ensamble de 3 semillas (`semilla = -1`); "
        "`@pre` como media de las semillas 0, 1 y 2. La referencia es "
        "`@pre` de `khp-mlp-lc`.",
        "",
        "## Control `@pre` de `khp-mlp-lc`",
        "",
        f"- F1 = {_fmt(agg_pre_lc.get('f1'), 4)} (esperado 0,77 a dos "
        f"decimales); `rmse_pond` = {_fmt(agg_pre_lc.get('rmse_pond'), 4)} "
        f"(esperado 18,59 a dos decimales): **cumple**.",
        "",
        "## Elegidas y regla D64 (valid, filas comunes)",
        "",
        md_table(pd.DataFrame(filas_elegidas)),
        "",
        _texto_regla(reglas, agg, elegidas, ref),
        "",
        "### Veredicto por campana",
        "",
        md_table(pd.DataFrame(filas_regla)),
        "",
        "## Pareado `khp-rid-a` contra `khp-mlp-lc` (valid, filas comunes)",
        "",
        "Factor x1 y x5, cortes 15 y 30, mismas filas y semillas. Solo "
        "informa; aislar el efecto de ridge por epoca (`lc` entrena 60 "
        "epocas y A, 30).",
        "",
        md_table(pareado[columnas_pareado]),
        "",
        "## Informado (no decide)",
        "",
        "### Test (filas comunes de las 4 elegidas y la referencia)",
        "",
        md_table(pd.DataFrame(filas_test)),
        "",
        "### Sesgo de picos (valid y test)",
        "",
        md_table(pd.DataFrame(filas_picos)),
        "",
        "### DMDc cal `dmda-meteo-cal-sin-pesos` (filas comunes con cada elegida)",
        "",
        md_table(
            pd.DataFrame(filas_dmdc)[
                ["campana", "modelo", "tramo", *columnas_metricas]
            ]
        ),
        "",
        "### Brecha `rmse_train` / `rmse_eval` (mediana de ventanas, 3 semillas)",
        "",
        md_table(pd.DataFrame(filas_brecha)),
        "",
        "### ρ a k = 24 (valid, mediana de 12 ventanas y 3 semillas, GEC y fuera juntos)",
        "",
        md_table(pd.DataFrame(filas_rho)),
        "",
        "### ρ sin las 2 direcciones principales (semilla 0, 4 ventanas valid y test)",
        "",
        md_table(pd.DataFrame(filas_sin2))
        if filas_sin2
        else "(pendiente: correr el script de `data/tmp` de la tarea 7.3 y "
        "volver a generar este archivo)",
        "",
        "### Recortes por corte (combo elegido)",
        "",
        md_table(pd.DataFrame(filas_recortes)),
        "",
        "### Control `@pre` de `khp-rid-a` contra `khp-mlp-lc`",
        "",
        md_table(pd.DataFrame([control_a])),
        "",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "koopman-ridge-analisis.md"
    path.write_text("\n".join(partes), encoding="utf-8")
    print(f"escrito: {path}")
    print(
        f"control @pre lc: F1={_fmt(agg_pre_lc.get('f1'), 4)} "
        f"rmse_pond={_fmt(agg_pre_lc.get('rmse_pond'), 4)} cumple"
    )
    for campana in CAMPANAS:
        print(
            f"{campana}: {elegidas[campana]['combo']} "
            f"c{elegidas[campana]['corte']} "
            f"rmse={_fmt(agg[campana].get('rmse_pond'), 4)} "
            f"f1={_fmt(agg[campana].get('f1'), 4)} "
            f"i={reglas[campana]['i']} ii={reglas[campana]['ii']} "
            f"mejora={reglas[campana]['mejora']}"
        )
    print(
        f"referencia lc @pre: rmse={_fmt(ref.get('rmse_pond'), 4)} "
        f"f1={_fmt(ref.get('f1'), 4)}"
    )
    print(
        f"control @pre A vs lc: dif_max={_fmt(control_a['dif_max'], 3)} "
        f"cumple={control_a['cumple']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
