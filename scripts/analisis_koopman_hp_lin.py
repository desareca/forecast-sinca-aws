"""Analisis local de `koopman-hp-lin` frente a `khp-mlp-sp` (design 10).

Lee `data/training/<campana>/zona/` de `khp-mlp-lc` y `khp-mlp-sp` y escribe
`data/comparacion/koopman-hp-lin-analisis.md` con la regla D63 (elegida de cada
campana), el pareado por factor y corte y, solo informados, test, GEC / fuera,
sesgo de picos, `@ridge` y `@pre`. Las funciones puras viven en
`sinca.train.hp_lin_analisis`.

Control: la elegida de `khp-mlp-sp` debe dar rho = 1,03 (dos decimales) con la
mediana de 3 semillas; si no, el script se detiene sin escribir (caso 2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.ingest.store import Store
from sinca.train import gec, hp_lin_analisis as hl, zona_frame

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
    "tramo",
    "variante",
    "combo",
    "corte",
    "semilla",
    "timestamp",
    *SERIES,
)
CAMPANAS: tuple[tuple[str, str], ...] = (
    ("lc", hl.CAMPANA_LC),
    ("sp", hl.CAMPANA_SP),
)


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


def _elegida(carpeta: Path) -> dict:
    doc = _json(carpeta / "zona" / "configs.json", {}) or {}
    elegida = doc.get("elegida") or {}
    filas = doc.get("configs") or []
    factor_valor = elegida.get("w_lin_factor")
    if factor_valor is None:
        factor_valor = (elegida.get("combo") or {}).get("w_lin_factor")
    param_r = elegida.get("param_r")
    if param_r is None:
        param_r = (elegida.get("combo") or {}).get("param_r")
    corte = elegida.get("corte")
    if factor_valor is None or param_r is None or corte is None:
        raise ValueError(f"{carpeta} sin elegida completa")
    factor = float(factor_valor)
    corte_i = int(corte)
    fila = next(
        (row for row in filas if row.get("elegida")),
        {},
    )
    if not fila:
        fila = next(
            (
                row
                for row in filas
                if row.get("w_lin_factor") == factor
                and int(row.get("corte", -1)) == corte_i
                and row.get("param_r") == param_r
            ),
            {},
        )
    return {
        "campana": carpeta.name,
        "factor": factor,
        "param_r": str(param_r),
        "corte": corte_i,
        "combo": hl.combo_id(factor, str(param_r)),
        "fila": fila,
    }


def _leer_validos(carpeta: Path, variante: str, semillas) -> pd.DataFrame:
    path = carpeta / "zona" / "hp_predicciones.parquet"
    filtros = [
        ("tramo", "==", "valid"),
        ("variante", "==", variante),
        ("semilla", "in", [int(s) for s in semillas]),
    ]
    df = pd.read_parquet(path, columns=list(COLS), filters=filtros)
    df["corte"] = pd.to_numeric(df["corte"], errors="coerce").astype("Int64")
    df["semilla"] = pd.to_numeric(df["semilla"], errors="coerce").astype("Int64")
    return df


def _indexar_combo(
    df: pd.DataFrame, vents: dict[str, zona_frame.Ventana]
) -> dict[tuple[str, str, int, int], np.ndarray]:
    salida: dict[tuple[str, str, int, int], np.ndarray] = {}
    claves = ["ventana", "combo", "corte", "semilla"]
    for (ventana, combo, corte, semilla), grupo in df.groupby(
        claves, sort=False
    ):
        if pd.isna(corte) or pd.isna(semilla) or str(ventana) not in vents:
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


def _indexar_pre(
    df: pd.DataFrame, vents: dict[str, zona_frame.Ventana]
) -> dict[tuple[str, int], np.ndarray]:
    salida: dict[tuple[str, int], np.ndarray] = {}
    for (ventana, semilla), grupo in df.groupby(
        ["ventana", "semilla"], sort=False
    ):
        if pd.isna(semilla) or str(ventana) not in vents:
            continue
        vent = vents[str(ventana)]
        ini, fin = vent.tramos["valid"]
        idx = vent.index[ini : fin + 1]
        grupo = grupo.sort_values("timestamp")
        ts = pd.DatetimeIndex(grupo["timestamp"])
        if len(ts) != len(idx) or not ts.equals(idx):
            raise ValueError(f"timestamps distintos en {ventana}/pre/s{semilla}")
        salida[(str(ventana), int(semilla))] = grupo[list(SERIES)].to_numpy(
            dtype=float
        )
    return salida


def _por_ventana_elegida(
    arrs: dict[tuple[str, str, int, int], np.ndarray],
    elegida: dict,
    vents: dict[str, zona_frame.Ventana],
) -> dict[str, np.ndarray | None]:
    return {
        ventana: arrs.get(
            (ventana, elegida["combo"], int(elegida["corte"]), -1)
        )
        for ventana in vents
    }


def _por_ventana_pre(
    arrs: dict[tuple[str, int], np.ndarray],
    vents: dict[str, zona_frame.Ventana],
) -> dict[str, np.ndarray | None]:
    salida: dict[str, np.ndarray | None] = {}
    for ventana in vents:
        salida[ventana] = hl.ensamble_semillas(
            {s: arrs.get((ventana, int(s))) for s in hl.SEMILLAS}
        )
    return salida


def _texto_regla(
    regla: dict,
    control_txt: str,
    det_lc: dict,
    det_sp: dict,
    elegida_lc: dict,
    elegida_sp: dict,
    rho_lc_cortes: dict,
    rho_sp_cortes: dict,
    f1_lc: float,
    f1_sp: float,
    rmse_lc: float,
    rmse_sp: float,
) -> str:
    factor_lc = float(elegida_lc["factor"])
    factor_texto = (
        str(int(factor_lc)) if factor_lc.is_integer() else f"{factor_lc:g}"
    )
    lineas = [
        "Regla D63 (fijada antes de lanzar): en valid con la elegida de cada "
        "campana. Mejora si (a1), (a2), (b) y (c).",
        "",
        f"- **Control `khp-mlp-sp`** ({elegida_sp['combo']} "
        f"c{elegida_sp['corte']}): rho = {_fmt(det_sp['rho'], 3)} "
        f"(semillas {_fmt(det_sp['por_semilla'].get(0), 3)} / "
        f"{_fmt(det_sp['por_semilla'].get(1), 3)} / "
        f"{_fmt(det_sp['por_semilla'].get(2), 3)}); se esperaba 1,03 -> "
        f"{control_txt}.",
        f"- **(a1)** rho de `khp-mlp-lc` ({elegida_lc['combo']} "
        f"c{elegida_lc['corte']}) = {_fmt(det_lc['rho'], 3)}; rho < 1 -> "
        f"{'cumple' if regla['a1'] else 'no cumple'}.",
    ]
    detalles = []
    n_ok = 0
    for corte in hl.CORTES:
        a = rho_lc_cortes.get(int(corte))
        b = rho_sp_cortes.get(int(corte))
        ok = (
            a is not None
            and b is not None
            and np.isfinite(a)
            and np.isfinite(b)
            and float(a) < float(b)
        )
        n_ok += int(ok)
        detalles.append(
            f"c{corte}: lc={_fmt(a, 3)} vs sp={_fmt(b, 3)} "
            f"({'ok' if ok else 'no'})"
        )
    lineas.append(
        f"- **(a2)** factor x{factor_texto}, rho lc < rho sp en "
        f"{n_ok}/4 cortes (" + "; ".join(detalles) + f") -> "
        f"{'cumple' if regla['a2'] else 'no cumple'}."
    )
    lineas.append(
        f"- **(b)** F1 ensamble: lc={_fmt(f1_lc)} vs sp={_fmt(f1_sp)} "
        f"(lc >= sp - 0,03) -> {'cumple' if regla['b'] else 'no cumple'}."
    )
    lineas.append(
        f"- **(c)** `rmse_pond` ensamble: lc={_fmt(rmse_lc)} vs "
        f"sp={_fmt(rmse_sp)} (lc <= 1,02 * sp = "
        f"{_fmt(1.02 * float(rmse_sp) if rmse_sp is not None else None)}) -> "
        f"{'cumple' if regla['c'] else 'no cumple'}."
    )
    lineas.append("")
    if regla["mejora"]:
        lineas.append("**Lectura: la regla da mejora.**")
    else:
        lineas.append(
            "**Lectura: la regla NO da mejora.** Parada y consulta (caso 2); "
            "no se lanza nada mas."
        )
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analisis local de koopman-hp-lin."
    )
    parser.add_argument("--data", default=str(DATA_DIR), help="carpeta data/training")
    parser.add_argument("--out", default=str(OUT_DIR), help="carpeta de salida")
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)

    carpetas = {
        clave: _encontrar_campana(data_dir, nombre)
        for clave, nombre in CAMPANAS
    }
    lineales = {
        clave: pd.read_parquet(carpetas[clave] / "zona" / "hp_linealidad.parquet")
        for clave, _ in CAMPANAS
    }
    ventanas_busqueda = sorted(
        str(v)
        for v in lineales["sp"].loc[
            lineales["sp"]["tramo"] == "valid", "ventana"
        ]
        .dropna()
        .unique()
        if str(v) != "test"
    )
    elegidas = {clave: _elegida(carpetas[clave]) for clave, _ in CAMPANAS}

    rho_det: dict[str, dict[tuple[float, int], dict]] = {}
    for clave, _ in CAMPANAS:
        mapa: dict[tuple[float, int], dict] = {}
        for factor in hl.FACTORES:
            combo = hl.combo_id(factor)
            for corte in hl.CORTES:
                mapa[(float(factor), int(corte))] = hl.rho_de_linealidad(
                    lineales[clave],
                    combo,
                    corte,
                    variante="aprendida",
                    ventanas=ventanas_busqueda,
                )
        rho_det[clave] = mapa

    det_lc = rho_det["lc"][
        (elegidas["lc"]["factor"], int(elegidas["lc"]["corte"]))
    ]
    det_sp = rho_det["sp"][
        (elegidas["sp"]["factor"], int(elegidas["sp"]["corte"]))
    ]
    control_ok = hl.control_sp(det_sp["rho"])
    if not control_ok:
        print(
            f"control khp-mlp-sp: rho={_fmt(det_sp['rho'], 4)}; "
            "se esperaba 1,03 a dos decimales"
        )
        print("parada (caso 2): no se escribe el analisis")
        return 2

    frame = zona_frame.load(Store(str(data_dir.parent)), entradas=())
    vents = {
        nombre: zona_frame.ventana_data(frame, nombre)
        for nombre in ventanas_busqueda
    }

    preds: dict[str, dict] = {}
    for clave, _ in CAMPANAS:
        carpeta = carpetas[clave]
        df_ap = _leer_validos(carpeta, "aprendida", [-1])
        df_ri = _leer_validos(carpeta, "ridge", [-1])
        df_pre = _leer_validos(carpeta, "pre", list(hl.SEMILLAS))
        preds[clave] = {
            "aprendida": _indexar_combo(df_ap, vents),
            "ridge": _indexar_combo(df_ri, vents),
            "pre": _indexar_pre(df_pre, vents),
        }
        print(
            f"campana {dict(CAMPANAS)[clave]}: "
            f"{len(preds[clave]['aprendida'])} series aprendidas indexadas"
        )

    preds_eleg = {
        clave: _por_ventana_elegida(
            preds[clave]["aprendida"], elegidas[clave], vents
        )
        for clave, _ in CAMPANAS
    }
    par_eleg = hl.metricas_ensamble_par(
        vents, preds_eleg["lc"], preds_eleg["sp"]
    )
    f1_lc = par_eleg["lc"]["f1"]
    f1_sp = par_eleg["sp"]["f1"]
    rmse_lc = par_eleg["lc"]["rmse_pond"]
    rmse_sp = par_eleg["sp"]["rmse_pond"]
    factor_lc = float(elegidas["lc"]["factor"])
    rho_lc_cortes = {
        int(c): rho_det["lc"][(factor_lc, int(c))]["rho"]
        for c in hl.CORTES
    }
    rho_sp_cortes = {
        int(c): rho_det["sp"][(factor_lc, int(c))]["rho"]
        for c in hl.CORTES
    }
    regla = hl.evaluar_regla_d63(
        det_lc["rho"],
        rho_lc_cortes,
        rho_sp_cortes,
        f1_lc,
        f1_sp,
        rmse_lc,
        rmse_sp,
    )

    preds_celdas = {"lc": {}, "sp": {}}
    for clave, _ in CAMPANAS:
        arrs = preds[clave]["aprendida"]
        for ventana in vents:
            for factor in hl.FACTORES:
                combo = hl.combo_id(factor)
                for corte in hl.CORTES:
                    arr = arrs.get((ventana, combo, int(corte), -1))
                    if arr is not None:
                        preds_celdas[clave][
                            (str(ventana), float(factor), int(corte))
                        ] = arr
    pareado = hl.pareado_por_celda(
        vents,
        preds_celdas["lc"],
        preds_celdas["sp"],
        {
            clave_k: det["rho"]
            for clave_k, det in rho_det["lc"].items()
        },
        {
            clave_k: det["rho"]
            for clave_k, det in rho_det["sp"].items()
        },
    )

    zona_mediciones = {zona: [] for zona in gec.ZONAS}
    for ventana, vent in vents.items():
        for zona in gec.ZONAS:
            m = hl.metricas_par_zona(
                vent,
                preds_eleg["lc"].get(ventana),
                preds_eleg["sp"].get(ventana),
                zona,
            )
            if m is not None:
                zona_mediciones[zona].append(m)
    filas_zona: list[dict] = []
    for zona in gec.ZONAS:
        agregado = hl.agregar_par(zona_mediciones[zona])
        for clave, etiqueta in (
            ("lc", hl.CAMPANA_LC),
            ("sp", hl.CAMPANA_SP),
        ):
            filas_zona.append(
                {"campana": etiqueta, "zona": zona, **agregado[clave]}
            )

    preds_ridge = {
        clave: _por_ventana_elegida(
            preds[clave]["ridge"], elegidas[clave], vents
        )
        for clave, _ in CAMPANAS
    }
    par_ridge = hl.metricas_ensamble_par(
        vents, preds_ridge["lc"], preds_ridge["sp"]
    )
    preds_pre = {
        clave: _por_ventana_pre(preds[clave]["pre"], vents)
        for clave, _ in CAMPANAS
    }
    par_pre = hl.metricas_ensamble_par(vents, preds_pre["lc"], preds_pre["sp"])
    rho_ridge = {}
    for clave, _ in CAMPANAS:
        elegida = elegidas[clave]
        rho_ridge[clave] = hl.rho_de_linealidad(
            lineales[clave],
            elegida["combo"],
            int(elegida["corte"]),
            variante="ridge",
            ventanas=ventanas_busqueda,
        )["rho"]

    filas_eleg: list[dict] = []
    filas_test: list[dict] = []
    for clave, etiqueta in (("lc", hl.CAMPANA_LC), ("sp", hl.CAMPANA_SP)):
        elegida = elegidas[clave]
        det = det_lc if clave == "lc" else det_sp
        metricas = par_eleg[clave]
        filas_eleg.append(
            {
                "campana": etiqueta,
                "elegida": f"{elegida['combo']} c{elegida['corte']}",
                "rho": det["rho"],
                "rho_s0": det["por_semilla"].get(0),
                "rho_s1": det["por_semilla"].get(1),
                "rho_s2": det["por_semilla"].get(2),
                "tp": metricas.get("tp"),
                "fp": metricas.get("fp"),
                "fn": metricas.get("fn"),
                "tn": metricas.get("tn"),
                "dias": metricas.get("dias"),
                "sesgo": metricas.get("sesgo"),
                "sesgo_picos": metricas.get("sesgo_picos"),
                "rmse_pond": metricas.get("rmse_pond"),
                "f1": metricas.get("f1"),
            }
        )
        fila = elegida["fila"]
        filas_test.append(
            {
                "campana": etiqueta,
                "elegida": f"{elegida['combo']} c{elegida['corte']}",
                "test_rmse_pond": fila.get("test_rmse_pond"),
                "test_f1": fila.get("test_f1"),
            }
        )

    filas_ridge_pre: list[dict] = []
    for clave, etiqueta in (("lc", hl.CAMPANA_LC), ("sp", hl.CAMPANA_SP)):
        det = det_lc if clave == "lc" else det_sp
        filas_ridge_pre.append(
            {
                "campana": etiqueta,
                "rho_aprendida": det["rho"],
                "rho_ridge": rho_ridge[clave],
                "f1_ridge": par_ridge[clave].get("f1"),
                "rmse_ridge": par_ridge[clave].get("rmse_pond"),
                "f1_pre": par_pre[clave].get("f1"),
                "rmse_pre": par_pre[clave].get("rmse_pond"),
            }
        )

    columnas_metricas = [
        "tp", "fp", "fn", "tn", "dias", "sesgo", "sesgo_picos",
        "rmse_pond", "f1",
    ]
    partes = [
        "# koopman-hp-lin: regla D63, pareado e informados",
        "",
        "12 ventanas de busqueda (~220 dias), valid, filas comunes del par por "
        "ventana. `rho` = mediana de `M_rho(0)`, `M_rho(1)` y `M_rho(2)` de "
        "`hp_linealidad` (GEC y fuera juntos, k 4 a 24). F1 y `rmse_pond` del "
        "ensamble de 3 semillas (`semilla = -1`); `@pre` como media de las "
        "semillas 0, 1 y 2.",
        "",
        "## Elegida de cada campana (valid)",
        "",
        md_table(pd.DataFrame(filas_eleg)),
        "",
        "## Regla D63",
        "",
        _texto_regla(
            regla,
            "cumple" if control_ok else "no cumple",
            det_lc,
            det_sp,
            elegidas["lc"],
            elegidas["sp"],
            rho_lc_cortes,
            rho_sp_cortes,
            f1_lc,
            f1_sp,
            rmse_lc,
            rmse_sp,
        ),
        "",
        "## Pareado por factor y corte",
        "",
        "Mismas filas, semillas, factores y cortes; solo informa.",
        "",
    ]
    columnas_pareado = [
        "factor", "campana", "rho", *columnas_metricas,
    ]
    for corte in hl.CORTES:
        bloque = pareado[pareado["corte"] == int(corte)]
        partes.append(f"### Corte {corte}")
        partes.append("")
        partes.append(md_table(bloque[columnas_pareado]))
        partes.append("")
    partes.extend(
        [
            "## Informado (no decide)",
            "",
            "### Test (solo descripcion)",
            "",
            md_table(pd.DataFrame(filas_test)),
            "",
            "### GEC / fuera (elegida, ensamble valid)",
            "",
            md_table(
                pd.DataFrame(filas_zona)[
                    ["campana", "zona", *columnas_metricas]
                ]
            ),
            "",
            "### @ridge y @pre (elegida de cada campana, valid)",
            "",
            md_table(pd.DataFrame(filas_ridge_pre)),
            "",
            "`sesgo_picos` de la elegida va en la tabla de elegida y en el "
            "pareado; solo informa.",
            "",
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "koopman-hp-lin-analisis.md"
    path.write_text("\n".join(partes), encoding="utf-8")
    print(f"escrito: {path}")
    print(
        f"control sp: rho={_fmt(det_sp['rho'], 4)} "
        f"({'cumple' if control_ok else 'no cumple'})"
    )
    for clave, etiqueta in (("lc", hl.CAMPANA_LC), ("sp", hl.CAMPANA_SP)):
        det = det_lc if clave == "lc" else det_sp
        metricas = par_eleg[clave]
        print(
            f"elegida {etiqueta}: {elegidas[clave]['combo']} "
            f"c{elegidas[clave]['corte']} rho={_fmt(det['rho'], 4)} "
            f"f1={_fmt(metricas.get('f1'))} "
            f"rmse_pond={_fmt(metricas.get('rmse_pond'))}"
        )
    print(
        f"regla D63: a1={regla['a1']} a2={regla['a2']} "
        f"b={regla['b']} c={regla['c']} -> "
        f"{'mejora' if regla['mejora'] else 'NO mejora'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
