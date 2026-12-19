"""Analisis local de `calibracion-salida` Grupo 1 (D65, design 11).

Lee `data/training/<campana>/zona/` de las 4 campanas `cal-*` y de sus
referencias originales, y escribe `data/comparacion/calibracion-salida-g1.md`
con la tabla en filas comunes, la regla D65 con el intervalo por bloques de
semanas, los criterios (a1), (a2) y (b) para seguir al Grupo 2 y lo informado
(test, `a` y `b` por serie, bloques, brecha, sesgo de picos y tiempos contra
cota). Las funciones puras viven en `sinca.train.calibracion_analisis`.

Control: la `alternativa` de `cal-dmdc` debe igualar a
`dmda-meteo-cal-sin-pesos`; si no, el script se detiene sin escribir (caso 2).
Falla si falta una campana o su `verificacion.json` tiene faltantes.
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
from sinca.train import calibracion_analisis as ca
from sinca.train import hp_rid_analisis as hr, hp_sp_analisis as ha, zona_frame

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
CAMPANAS = ("cal-dmdc", "cal-ae-b0", "cal-khp-lc", "cal-khp-rid-c")
ORIGINALES = {
    "cal-dmdc": "dmda-meteo-cal-sin-pesos",
    "cal-ae-b0": "aedmdg-mlp-b0",
    "cal-khp-lc": "khp-mlp-lc",
    "cal-khp-rid-c": "khp-rid-c",
}
# Cota por campana de 4.3 (segundos, design 10).
COTAS_S = {
    "cal-dmdc": 2595.0,
    "cal-ae-b0": 2776.9,
    "cal-khp-lc": 2368.5,
    "cal-khp-rid-c": 519.1,
}
A1_ALTERNATIVA_REF = 18.0
SEMILLAS = (0, 1, 2)

# Grupo 2 (calibracion por epoca, design 7, 8 y 11).
CAMPANAS_G2 = ("calep-ae-b0", "calep-khp-lc", "calep-khp-rid-c")
CONTROLES_G2 = {
    "calep-ae-b0": "calep-ae-b0-ctl",
    "calep-khp-lc": "calep-khp-lc-ctl",
    "calep-khp-rid-c": "calep-khp-rid-c-ctl",
}
G1_DE_G2 = {
    "calep-ae-b0": "cal-ae-b0",
    "calep-khp-lc": "cal-khp-lc",
    "calep-khp-rid-c": "cal-khp-rid-c",
}
ORIGINALES_G2 = {
    "calep-ae-b0": "aedmdg-mlp-b0",
    "calep-khp-lc": "khp-mlp-lc",
    "calep-khp-rid-c": "khp-rid-c",
}
# Cota por campana de 8.3 (segundos, design 10).
COTAS_S_G2 = {
    "calep-ae-b0": 4540.5,
    "calep-ae-b0-ctl": 4965.8,
    "calep-khp-lc": 2563.4,
    "calep-khp-lc-ctl": 2239.1,
    "calep-khp-rid-c": 540.3,
    "calep-khp-rid-c-ctl": 494.7,
}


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


def _verificar_salidas(carpeta: Path, nombre: str) -> None:
    doc = _json(carpeta / "zona" / "verificacion.json")
    if doc and doc.get("faltan"):
        faltan = ", ".join(str(x) for x in doc["faltan"])
        raise RuntimeError(f"{nombre}: verificacion.json con faltantes: {faltan}")


def _cargar_wide_series(carpeta: Path, archivo: str) -> pd.DataFrame:
    partes: list[pd.DataFrame] = []
    for slug in SERIES:
        path = carpeta / slug / archivo
        if not path.is_file():
            raise FileNotFoundError(f"falta {path}")
        df = pd.read_parquet(
            path, columns=["ventana", "tramo", "timestamp", "y_pred"]
        )
        df = df.rename(columns={"y_pred": slug}).set_index(
            ["ventana", "tramo", "timestamp"]
        )[[slug]]
        partes.append(df)
    wide = partes[0]
    for parte in partes[1:]:
        wide = wide.join(parte, how="outer")
    return wide.reset_index()


def _elegida_koopman(carpeta: Path) -> tuple[str, int]:
    cfg = _json(carpeta / "zona" / "configs.json", {}) or {}
    elegida = cfg.get("elegida") or {}
    factor = elegida.get("w_lin_factor")
    param_r = elegida.get("param_r")
    corte = elegida.get("corte")
    if factor is None or corte is None:
        raise ValueError(f"{carpeta.name}: configs.json sin elegida completa")
    combo = hr.combo_id(float(factor), str(param_r or "sigmoide"))
    return combo, int(corte)


def _cargar_hp(carpeta: Path) -> dict[str, pd.DataFrame]:
    combo, corte = _elegida_koopman(carpeta)
    path = carpeta / "zona" / "hp_predicciones.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"falta {path}")
    df = pd.read_parquet(
        path,
        columns=[
            "variante",
            "corte",
            "combo",
            "semilla",
            "tramo",
            "ventana",
            "timestamp",
            *SERIES,
        ],
    )
    df = df[
        (pd.to_numeric(df["semilla"], errors="coerce") == -1)
        & (df["combo"].astype(str) == str(combo))
        & (pd.to_numeric(df["corte"], errors="coerce") == int(corte))
    ]
    salida: dict[str, pd.DataFrame] = {}
    for variante in ("aprendida", "sin_calibrar"):
        sub = df[df["variante"].astype(str) == variante]
        if not sub.empty:
            salida[variante] = sub[
                ["ventana", "tramo", "timestamp", *SERIES]
            ].reset_index(drop=True)
    return salida


def _cargar_modelo(data_dir: Path, nombre: str) -> dict:
    carpeta = _encontrar_campana(data_dir, nombre)
    _verificar_salidas(carpeta, nombre)
    doc = _json(carpeta / "campaign.json", {}) or {}
    modelo = doc.get("modelo")
    if not modelo:
        params_doc = _json(carpeta / "zona" / "params.json", {}) or {}
        modelo = params_doc.get("modelo")
    if modelo == "koopman_hp":
        hp = _cargar_hp(carpeta)
        calibrada = hp.get("aprendida")
        alternativa = hp.get("sin_calibrar")
    else:
        calibrada = _cargar_wide_series(carpeta, "predictions.parquet")
        con_bc = all(
            (carpeta / slug / "predictions_bc.parquet").is_file()
            for slug in SERIES
        )
        alternativa = (
            _cargar_wide_series(carpeta, "predictions_bc.parquet")
            if con_bc
            else None
        )
    if calibrada is None:
        raise FileNotFoundError(f"{nombre}: sin predicciones calibradas")
    return {
        "carpeta": carpeta,
        "modelo": modelo,
        "calibrada": calibrada,
        "alternativa": alternativa,
    }


def _por_ventana(wide: pd.DataFrame, vents: dict, tramo: str) -> dict:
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
        salida[str(nombre)] = sub.reindex(idx)[list(SERIES)].to_numpy(
            dtype=float
        )
    return salida


def _metricas_grupo(vents: dict, preds: dict[str, dict], tramo: str):
    etiquetas = list(preds)
    mediciones: dict[str, list[dict]] = {k: [] for k in etiquetas}
    comunes_por_ventana: dict[str, np.ndarray] = {}
    horas = 0
    for nombre, vent in vents.items():
        arrays = [preds[k].get(str(nombre)) for k in etiquetas]
        if any(arr is None for arr in arrays):
            continue
        comunes = ca.filas_comunes(arrays)
        comunes_por_ventana[str(nombre)] = comunes
        horas += int(comunes.sum())
        for k, arr in zip(etiquetas, arrays):
            mediciones[k].append(
                ha.metricas_tramo(vent, arr, filas=comunes, tramo=tramo)
            )
    agregadas = {
        k: (ha.agregar_metricas(filas) if filas else None)
        for k, filas in mediciones.items()
    }
    return agregadas, comunes_por_ventana, horas


def _max_diff_wide(a: pd.DataFrame, b: pd.DataFrame):
    claves = ["ventana", "tramo", "timestamp"]
    m = a.merge(
        b,
        on=claves,
        how="outer",
        suffixes=("_a", "_b"),
        indicator=True,
    )
    if not bool((m["_merge"] == "both").all()):
        return None
    max_dif = 0.0
    n = 0
    for slug in SERIES:
        x = m[f"{slug}_a"].to_numpy(dtype=float)
        y = m[f"{slug}_b"].to_numpy(dtype=float)
        fin_x = np.isfinite(x)
        fin_y = np.isfinite(y)
        if not np.array_equal(fin_x, fin_y):
            return None
        ok = fin_x & fin_y
        if ok.any():
            max_dif = max(max_dif, float(np.max(np.abs(x[ok] - y[ok]))))
            n += int(ok.sum())
    return max_dif, n


def _resumen_calibracion(carpeta: Path) -> list[dict]:
    doc = _json(carpeta / "zona" / "calibracion.json")
    if not doc:
        raise FileNotFoundError(f"falta calibracion.json en {carpeta}")
    filas = doc.get("filas") or []
    por_serie: dict[str, dict[str, list[float]]] = {}
    for fila in filas:
        serie = str(fila.get("serie"))
        a = fila.get("a")
        b = fila.get("b")
        if a is None or b is None:
            continue
        a = float(a)
        b = float(b)
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        item = por_serie.setdefault(serie, {"a": [], "b": []})
        item["a"].append(a)
        item["b"].append(b)
    salida: list[dict] = []
    for serie in SERIES:
        vals = por_serie.get(serie, {"a": [], "b": []})
        a = np.asarray(vals["a"], dtype=float)
        b = np.asarray(vals["b"], dtype=float)
        if len(a) == 0:
            salida.append(
                {
                    "serie": serie,
                    "n": 0,
                    "a_med": np.nan,
                    "b_med": np.nan,
                    "a_min": np.nan,
                    "a_max": np.nan,
                    "b_min": np.nan,
                    "b_max": np.nan,
                }
            )
            continue
        salida.append(
            {
                "serie": serie,
                "n": int(len(a)),
                "a_med": float(np.median(a)),
                "b_med": float(np.median(b)),
                "a_min": float(np.min(a)),
                "a_max": float(np.max(a)),
                "b_min": float(np.min(b)),
                "b_max": float(np.max(b)),
            }
        )
    return salida


def _resumen_bloques(carpeta: Path, campana: str) -> tuple[dict | None, list[dict]]:
    doc = _json(carpeta / "zona" / "calibracion.json") or {}
    bloques = doc.get("bloques")
    if not isinstance(bloques, dict) or not bloques:
        return None, []
    pct = np.asarray(
        [float(v.get("pares_perdidos_pct")) for v in bloques.values() if v],
        dtype=float,
    )
    resumen = {
        "campana": campana,
        "ventanas": len(bloques),
        "pct_medio": float(np.nanmean(pct)) if pct.size else np.nan,
        "pct_min": float(np.nanmin(pct)) if pct.size else np.nan,
        "pct_max": float(np.nanmax(pct)) if pct.size else np.nan,
    }
    dias_filas: list[dict] = []
    for serie in SERIES:
        valores = []
        for reg in bloques.values():
            if not reg:
                continue
            dias = reg.get("dias_episodio") or {}
            if serie in dias and dias[serie] is not None:
                valores.append(float(dias[serie]))
        arr = np.asarray(valores, dtype=float)
        dias_filas.append(
            {
                "campana": campana,
                "serie": serie,
                "n_ventanas": int(arr.size),
                "dias_med": float(np.median(arr)) if arr.size else np.nan,
                "dias_min": float(np.min(arr)) if arr.size else np.nan,
                "dias_max": float(np.max(arr)) if arr.size else np.nan,
            }
        )
    return resumen, dias_filas


def _brecha_metricas(carpeta: Path, campana: str) -> list[dict]:
    path = carpeta / "metricas.parquet"
    if not path.is_file():
        return []
    df = pd.read_parquet(path)
    if "metrica" not in df.columns or "tramo" not in df.columns:
        return []
    df = df[
        (df["metrica"].astype(str) == "rmse_pond")
        & (df["serie"].astype(str).isin(SERIES))
        & (df["tramo"].astype(str).isin(("train", "valid")))
        & (~df["ventana"].astype(str).isin(("media", "sd", "test", "ref")))
    ].copy()
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna(subset=["valor"])
    if df.empty:
        return []
    por_ventana = (
        df.groupby(["tramo", "ventana"])["valor"].mean().reset_index()
    )
    train = por_ventana.loc[por_ventana["tramo"] == "train", "valor"]
    valid = por_ventana.loc[por_ventana["tramo"] == "valid", "valor"]
    if train.empty or valid.empty:
        return []
    rmse_train = float(train.mean())
    rmse_eval = float(valid.mean())
    cociente = (
        float(rmse_eval / rmse_train) if rmse_train != 0 else np.nan
    )
    return [
        {
            "campana": campana,
            "tramo": "valid",
            "rmse_train": rmse_train,
            "rmse_eval": rmse_eval,
            "cociente": cociente,
            "n": int(len(valid)),
            "fuente": "metricas.parquet",
        }
    ]


def _brecha_koopman(carpeta: Path, campana: str) -> list[dict]:
    path = carpeta / "zona" / "hp_corte.parquet"
    if not path.is_file():
        return []
    combo, corte = _elegida_koopman(carpeta)
    df = pd.read_parquet(path)
    filas: list[dict] = []
    for tramo in ("valid", "test"):
        fila = hr.brecha_corte(
            df, combo, corte, tramo=tramo, semillas=SEMILLAS
        )
        filas.append(
            {
                "campana": campana,
                "tramo": tramo,
                "rmse_train": fila["rmse_train"],
                "rmse_eval": fila["rmse_eval"],
                "cociente": fila["cociente"],
                "n": fila["n"],
                "fuente": "hp_corte.parquet",
            }
        )
    return filas


def _cargar_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script_cal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cargar_variantes_script():
    path = ROOT / "scripts" / "calibracion_variantes.py"
    spec = importlib.util.spec_from_file_location("calibracion_variantes_cal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiempos_lote(lote_id: str, campanas=CAMPANAS) -> dict:
    campaign = _cargar_campaign_script()
    result = campaign.lote_status(lote_id)
    tiempos: dict[str, dict] = {}
    nombres = sorted(campanas, key=len, reverse=True)
    for item in result.get("campanas", []):
        campana_id = str(item.get("campana", ""))
        logica = None
        for nombre in nombres:
            if campana_id == nombre or campana_id.startswith(nombre + "-"):
                logica = nombre
                break
        if logica is None:
            continue
        corridas = item.get("corridas") or []
        corrida = next(
            (c for c in corridas if c.get("run") == "zona"),
            corridas[0] if corridas else {},
        )
        tiempos[logica] = {
            "tiempo_s": corrida.get("tiempo_s"),
            "facturable_s": corrida.get("facturable_s"),
            "estado": item.get("estado"),
        }
    return tiempos


def _texto_criterios(criterios: list[dict], a1_ok: bool, b_ok: bool) -> str:
    partes = []
    partes.append(
        f"(a1) `cal-dmdc` calibrado dentro de 1 % de 17,3: "
        f"{'si' if a1_ok else 'no'}."
    )
    for fila in criterios:
        if fila["campana"] in ("cal-ae-b0", "cal-khp-lc", "cal-khp-rid-c"):
            partes.append(
                f"(a2) {fila['campana']}: {fila['a2']}."
            )
    partes.append(
        f"(b) `alternativa` sin degradar la original: "
        f"{'si' if b_ok else 'no'}."
    )
    seguir = bool(a1_ok and b_ok)
    if seguir:
        lectura = (
            "**Lectura: se cumplen (a1) y (b); se puede seguir al Grupo 2.** "
            "(a2) solo se informa; la regla (i)/(ii) no decide."
        )
    else:
        fallas = []
        if not a1_ok:
            fallas.append("(a1)")
        if not b_ok:
            fallas.append("(b)")
        lectura = (
            f"**Lectura: parada; falla {' y '.join(fallas)}.** "
            "No se recomienda seguir al Grupo 2."
        )
    return " ".join(partes) + "\n\n" + lectura


def _g1_v241(info_g1: dict, frame, vents: dict, comunes: dict) -> dict:
    """Metricas de V2+V4+V1 del Grupo 1 sobre las filas comunes dadas."""
    variants = _cargar_variantes_script()
    ventanas_uso = {v: vents[v] for v in comunes}
    if info_g1["modelo"] == "koopman_hp":
        resultado = variants._variantes_koopman(
            info_g1["carpeta"], frame, ventanas_uso, comunes
        )
    else:
        alt = variants._por_ventana(
            info_g1["alternativa"], ventanas_uso, "valid"
        )
        resultado = variants._variantes_ae(
            info_g1["carpeta"], frame, ventanas_uso, comunes, alt
        )
    return resultado["V2+V4+V1"]


def _control_identidad(carpeta: Path) -> tuple[int, int]:
    doc = _json(carpeta / "zona" / "calibracion.json") or {}
    filas = doc.get("filas") or []
    ok = 0
    for fila in filas:
        try:
            a = float(fila.get("a"))
            b = float(fila.get("b"))
            c = float(fila.get("c"))
        except (TypeError, ValueError):
            continue
        if a == 0.0 and b == 1.0 and c == 0.0:
            ok += 1
    return ok, len(filas)


def _main_grupo2(data_dir: Path, out_dir: Path, lote: str | None) -> int:
    prueba: dict[str, dict] = {}
    for nombre in CAMPANAS_G2:
        cal = _cargar_modelo(data_dir, nombre)
        control = _cargar_modelo(data_dir, CONTROLES_G2[nombre])
        original = _cargar_modelo(data_dir, ORIGINALES_G2[nombre])
        g1 = _cargar_modelo(data_dir, G1_DE_G2[nombre])
        if cal["alternativa"] is None:
            raise FileNotFoundError(f"{nombre}: falta la salida alternativa")
        prueba[nombre] = {
            "cal": cal,
            "control": control,
            "original": original,
            "g1": g1,
        }

    frame = zona_frame.load(Store(str(data_dir.parent)), entradas=())
    cache: dict[str, object] = {}

    def ventana(nombre: str):
        if nombre not in cache:
            cache[nombre] = zona_frame.ventana_data(frame, nombre)
        return cache[nombre]

    filas_valid_tabla: list[dict] = []
    filas_test_tabla: list[dict] = []
    filas_regla: list[dict] = []
    filas_abc: list[dict] = []
    identidades: list[str] = []
    filas_bloques: list[dict] = []
    filas_dias: list[dict] = []
    filas_brecha: list[dict] = []
    resultados: dict[str, dict] = {}

    for nombre in CAMPANAS_G2:
        cal = prueba[nombre]["cal"]
        control = prueba[nombre]["control"]
        orig = prueba[nombre]["original"]
        g1 = prueba[nombre]["g1"]
        cal_wide = cal["calibrada"]
        ctl_wide = control["calibrada"]
        orig_wide = orig["calibrada"]
        alt_wide = cal["alternativa"]

        ventanas_validas = sorted(
            set(
                str(v)
                for df in (orig_wide, ctl_wide, cal_wide, alt_wide)
                for v in df.loc[
                    df["tramo"].astype(str) == "valid", "ventana"
                ].dropna().unique()
                if str(v) != "test"
            )
        )
        vents = {v: ventana(v) for v in ventanas_validas}
        preds_valid = {
            "original": _por_ventana(orig_wide, vents, "valid"),
            "control": _por_ventana(ctl_wide, vents, "valid"),
            "calibrada": _por_ventana(cal_wide, vents, "valid"),
            "alternativa": _por_ventana(alt_wide, vents, "valid"),
        }
        agg_valid, comunes_valid, horas_valid = _metricas_grupo(
            vents, preds_valid, "valid"
        )

        vents_test = {"test": ventana("test")}
        preds_test = {
            "original": _por_ventana(orig_wide, vents_test, "test"),
            "control": _por_ventana(ctl_wide, vents_test, "test"),
            "calibrada": _por_ventana(cal_wide, vents_test, "test"),
            "alternativa": _por_ventana(alt_wide, vents_test, "test"),
        }
        agg_test, _comunes_test, horas_test = _metricas_grupo(
            vents_test, preds_test, "test"
        )

        g1_v241 = _g1_v241(g1, frame, vents, comunes_valid)

        etiquetas = {
            "original": ORIGINALES_G2[nombre],
            "control": CONTROLES_G2[nombre],
            "calibrada": nombre,
            "alternativa": f"{nombre} alternativa",
        }
        for clave in ("original", "control", "calibrada", "alternativa"):
            valores = agg_valid.get(clave) or {}
            filas_valid_tabla.append(
                {
                    "campana": nombre,
                    "fila": etiquetas[clave],
                    "rmse_pond": valores.get("rmse_pond"),
                    "f1": valores.get("f1"),
                    "tp": valores.get("tp"),
                    "fp": valores.get("fp"),
                    "fn": valores.get("fn"),
                    "tn": valores.get("tn"),
                    "sesgo_picos": valores.get("sesgo_picos"),
                    "dias": valores.get("dias"),
                    "horas_comunes": horas_valid,
                }
            )
            valores_t = agg_test.get(clave) or {}
            filas_test_tabla.append(
                {
                    "campana": nombre,
                    "fila": etiquetas[clave],
                    "rmse_pond": valores_t.get("rmse_pond"),
                    "f1": valores_t.get("f1"),
                    "tp": valores_t.get("tp"),
                    "fp": valores_t.get("fp"),
                    "fn": valores_t.get("fn"),
                    "tn": valores_t.get("tn"),
                    "sesgo_picos": valores_t.get("sesgo_picos"),
                    "dias": valores_t.get("dias"),
                    "horas_comunes": horas_test,
                }
            )
        filas_valid_tabla.append(
            {
                "campana": nombre,
                "fila": f"Grupo 1 {G1_DE_G2[nombre]} V2+V4+V1",
                "rmse_pond": g1_v241.get("rmse_pond"),
                "f1": g1_v241.get("f1"),
                "tp": g1_v241.get("tp"),
                "fp": g1_v241.get("fp"),
                "fn": g1_v241.get("fn"),
                "tn": g1_v241.get("tn"),
                "sesgo_picos": g1_v241.get("sesgo_picos"),
                "dias": g1_v241.get("dias"),
                "horas_comunes": horas_valid,
            }
        )

        agg_cal = agg_valid.get("calibrada") or {}
        agg_ctl = agg_valid.get("control") or {}
        regla = ca.evaluar_grupo2(agg_cal, agg_ctl)

        vents_uso = {v: vents[v] for v in comunes_valid}
        filas_masc = {v: comunes_valid[v] for v in comunes_valid}
        est_cal = ca.estadisticas_semanas(
            vents_uso,
            {v: preds_valid["calibrada"][v] for v in comunes_valid},
            filas=filas_masc,
            tramo="valid",
        )
        est_ctl = ca.estadisticas_semanas(
            vents_uso,
            {v: preds_valid["control"][v] for v in comunes_valid},
            filas=filas_masc,
            tramo="valid",
        )
        boot = ca.bootstrap_diferencia(est_cal, est_ctl)
        filas_regla.append(
            {
                "campana": nombre,
                "referencia": CONTROLES_G2[nombre],
                "rmse_ref": agg_ctl.get("rmse_pond"),
                "f1_ref": agg_ctl.get("f1"),
                "rmse_cal": agg_cal.get("rmse_pond"),
                "f1_cal": agg_cal.get("f1"),
                "dif_rmse": boot["rmse_pond"]["dif"],
                "ic_rmse": f"[{_fmt(boot['rmse_pond']['lo'])}, "
                f"{_fmt(boot['rmse_pond']['hi'])}]",
                "dif_f1": boot["f1"]["dif"],
                "ic_f1": f"[{_fmt(boot['f1']['lo'])}, {_fmt(boot['f1']['hi'])}]",
                "i": regla["i"],
                "ii": regla["ii"],
                "veredicto": regla["veredicto"],
            }
        )

        carpeta = cal["carpeta"]
        doc_cal = _json(carpeta / "zona" / "calibracion.json")
        if not doc_cal:
            raise FileNotFoundError(f"falta calibracion.json en {carpeta}")
        for fila in ca.resumen_parametros(
            doc_cal.get("filas") or [],
            SERIES,
            campos=("a", "b", "c"),
            por_epoca=True,
        ):
            filas_abc.append({"campana": nombre, **fila})
        ok_ctl, n_ctl = _control_identidad(control["carpeta"])
        identidades.append(
            f"`{CONTROLES_G2[nombre]}`: {ok_ctl}/{n_ctl} filas en identidad"
        )

        res_bloques, dias = _resumen_bloques(carpeta, nombre)
        if res_bloques is not None:
            filas_bloques.append(res_bloques)
            filas_dias.extend(dias)

        if cal["modelo"] == "koopman_hp":
            filas_b = _brecha_koopman(carpeta, nombre)
        else:
            filas_b = _brecha_metricas(carpeta, nombre)
        if not filas_b:
            filas_b = [
                {
                    "campana": nombre,
                    "tramo": "valid",
                    "rmse_train": np.nan,
                    "rmse_eval": np.nan,
                    "cociente": np.nan,
                    "n": 0,
                    "fuente": "no disponible",
                }
            ]
        filas_brecha.extend(filas_b)

        resultados[nombre] = {
            "agg_valid": agg_valid,
            "agg_test": agg_test,
            "regla": regla,
            "boot": boot,
            "horas_valid": horas_valid,
            "horas_test": horas_test,
            "carpeta": carpeta,
        }

    nombres_tiempos = list(CAMPANAS_G2) + [
        CONTROLES_G2[c] for c in CAMPANAS_G2
    ]
    tiempos: dict[str, dict] = {}
    if lote:
        tiempos = _tiempos_lote(lote, nombres_tiempos)
    filas_tiempos: list[dict] = []
    for nombre in nombres_tiempos:
        carpeta = _encontrar_campana(data_dir, nombre)
        doc = _json(carpeta / "campaign.json", {}) or {}
        max_runtime = doc.get("max_runtime_s")
        cota_s = COTAS_S_G2.get(nombre)
        info_t = tiempos.get(nombre, {})
        tiempo_s = info_t.get("tiempo_s")
        facturable_s = info_t.get("facturable_s")
        filas_tiempos.append(
            {
                "campana": nombre,
                "tiempo_s": tiempo_s,
                "facturable_s": facturable_s,
                "cota_s": cota_s,
                "max_runtime_s": max_runtime,
                "tiempo_cota": (
                    float(tiempo_s) / cota_s
                    if tiempo_s is not None and cota_s
                    else None
                ),
                "dentro_max": (
                    bool(float(tiempo_s) <= float(max_runtime))
                    if tiempo_s is not None and max_runtime
                    else None
                ),
            }
        )

    columnas_metricas = [
        "campana",
        "fila",
        "rmse_pond",
        "f1",
        "tp",
        "fp",
        "fn",
        "tn",
        "sesgo_picos",
        "dias",
        "horas_comunes",
    ]
    df_valid = pd.DataFrame(filas_valid_tabla)[columnas_metricas]
    df_test = pd.DataFrame(filas_test_tabla)[columnas_metricas]
    df_regla = pd.DataFrame(filas_regla)
    df_abc = pd.DataFrame(filas_abc)
    df_bloques = pd.DataFrame(filas_bloques)
    df_dias = pd.DataFrame(filas_dias)
    df_brecha = pd.DataFrame(filas_brecha)
    df_tiempos = pd.DataFrame(filas_tiempos)

    lectura = []
    for fila in filas_regla:
        veredicto = str(fila["veredicto"])
        if veredicto == "no":
            texto = "no cumple (i) ni (ii) contra su control"
        else:
            texto = f"mejora ({veredicto}) contra su control"
        lectura.append(f"- `{fila['campana']}`: {texto}.")

    partes = [
        "# calibracion-salida: Grupo 2 (regla D65 contra el control e informados)",
        "",
        "Filas comunes en valid por campana (original, control, calibrada, "
        "alternativa sin calibrar y Grupo 1 con V2+V4+V1); `rmse_pond` y F1 "
        "primero. Ensamble de 3 semillas donde aplica.",
        "",
        "En AE β0 con `L_cal` la red ya no es β0 puro: la comparación limpia "
        "es contra su control. Contra el Grupo 1 con V2+V4+V1 del mismo "
        "modelo solo informa.",
        "",
        "## Tabla en valid (filas comunes)",
        "",
        md_table(df_valid),
        "",
        "## Regla D65 contra el control (valid, filas comunes)",
        "",
        "Referencia de la regla: el control de la misma campana (`a = 0`, "
        "`b = 1`, `c = 0`). Regla (i) / (ii) de D64/D65 sobre los valores "
        "puntuales; el intervalo es bootstrap por bloques de semanas "
        f"(n = {ca.N_BOOT}, semilla {ca.SEED_BOOT}) de la diferencia "
        "calibrada - control, informativo.",
        "",
        md_table(df_regla),
        "",
        "## Lectura",
        "",
        *lectura,
        "",
        "## Informado (no decide)",
        "",
        "### Test (filas comunes)",
        "",
        md_table(df_test),
        "",
        "### `a`, `b` y `c` por serie y epoca (calibradas: mediana, minimo y maximo)",
        "",
        md_table(df_abc),
        "",
        "### Controles",
        "",
        "- " + "; ".join(identidades) + ".",
        "",
        "### Bloques apartados: % de pares de train perdidos",
        "",
        md_table(df_bloques),
        "",
        "### Bloques apartados: dias con episodio por serie",
        "",
        md_table(df_dias),
        "",
        "### Brecha train/valid",
        "",
        md_table(df_brecha),
        "",
        "### Tiempos contra cota",
        "",
        md_table(df_tiempos),
        "",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibracion-salida-g2.md"
    path.write_text("\n".join(partes), encoding="utf-8")
    print(f"escrito: {path}")
    for nombre in CAMPANAS_G2:
        r = resultados[nombre]
        regla = r["regla"]
        print(
            f"{nombre}: rmse cal={_fmt(r['agg_valid']['calibrada'].get('rmse_pond'))} "
            f"ctl={_fmt(r['agg_valid']['control'].get('rmse_pond'))} "
            f"f1 cal={_fmt(r['agg_valid']['calibrada'].get('f1'))} "
            f"ctl={_fmt(r['agg_valid']['control'].get('f1'))} "
            f"veredicto={regla['veredicto']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analisis local de calibracion-salida (Grupo 1 o Grupo 2)."
    )
    parser.add_argument("--data", default=str(DATA_DIR), help="carpeta data/training")
    parser.add_argument("--out", default=str(OUT_DIR), help="carpeta de salida")
    parser.add_argument(
        "--grupo",
        choices=("1", "2"),
        default="1",
        help="grupo a analizar (por defecto 1)",
    )
    parser.add_argument(
        "--lote",
        default=None,
        help="id de lote AWS para leer tiempos reales (opcional)",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    if args.grupo == "2":
        return _main_grupo2(data_dir, out_dir, args.lote)
    prueba_por_campana: dict[str, dict] = {}
    for nombre in CAMPANAS:
        info = _cargar_modelo(data_dir, nombre)
        if info["alternativa"] is None:
            raise FileNotFoundError(f"{nombre}: falta la salida alternativa")
        original = _cargar_modelo(data_dir, ORIGINALES[nombre])
        prueba_por_campana[nombre] = {"cal": info, "original": original}

    # Control de filas: alternativa de cal-dmdc == dmda-meteo-cal-sin-pesos.
    cal_dmdc = prueba_por_campana["cal-dmdc"]
    diff = _max_diff_wide(
        cal_dmdc["cal"]["alternativa"], cal_dmdc["original"]["calibrada"]
    )
    if diff is None or diff[0] is None or diff[0] > 1e-9:
        if diff is None:
            detalle = "diferencia de claves"
        else:
            detalle = f"dif max = {_fmt(diff[0], 4)}"
        print(f"control cal-dmdc alternativa vs original: {detalle}; parada (caso 2)")
        return 2
    max_diff_control, n_control = diff
    if n_control <= 0:
        print("control cal-dmdc alternativa vs original: sin celdas; parada (caso 2)")
        return 2

    frame = zona_frame.load(Store(str(data_dir.parent)), entradas=())
    cache_ventanas: dict[str, object] = {}

    def ventana(nombre: str):
        if nombre not in cache_ventanas:
            cache_ventanas[nombre] = zona_frame.ventana_data(frame, nombre)
        return cache_ventanas[nombre]

    resultados: dict[str, dict] = {}
    filas_valid_tabla: list[dict] = []
    filas_test_tabla: list[dict] = []
    filas_regla: list[dict] = []
    filas_criterios: list[dict] = []

    for nombre in CAMPANAS:
        original_nombre = ORIGINALES[nombre]
        cal = prueba_por_campana[nombre]["cal"]
        orig = prueba_por_campana[nombre]["original"]
        cal_wide = cal["calibrada"]
        alt_wide = cal["alternativa"]
        orig_wide = orig["calibrada"]

        ventanas_validas = sorted(
            set(
                str(v)
                for df in (orig_wide, cal_wide, alt_wide)
                for v in df.loc[
                    df["tramo"].astype(str) == "valid", "ventana"
                ].dropna().unique()
                if str(v) != "test"
            )
        )
        vents = {v: ventana(v) for v in ventanas_validas}
        preds_valid = {
            "original": _por_ventana(orig_wide, vents, "valid"),
            "alternativa": _por_ventana(alt_wide, vents, "valid"),
            "calibrada": _por_ventana(cal_wide, vents, "valid"),
        }
        agg_valid, comunes_valid, horas_valid = _metricas_grupo(
            vents, preds_valid, "valid"
        )

        # Test (ventana "test").
        vents_test = {"test": ventana("test")}
        preds_test = {
            "original": _por_ventana(orig_wide, vents_test, "test"),
            "alternativa": _por_ventana(alt_wide, vents_test, "test"),
            "calibrada": _por_ventana(cal_wide, vents_test, "test"),
        }
        agg_test, _comunes_test, horas_test = _metricas_grupo(
            vents_test, preds_test, "test"
        )

        etiquetas = {
            "original": original_nombre,
            "alternativa": f"{nombre} alternativa",
            "calibrada": nombre,
        }
        for clave in ("original", "alternativa", "calibrada"):
            valores = agg_valid.get(clave) or {}
            filas_valid_tabla.append(
                {
                    "campana": nombre,
                    "fila": etiquetas[clave],
                    "rmse_pond": valores.get("rmse_pond"),
                    "f1": valores.get("f1"),
                    "tp": valores.get("tp"),
                    "fp": valores.get("fp"),
                    "fn": valores.get("fn"),
                    "tn": valores.get("tn"),
                    "sesgo_picos": valores.get("sesgo_picos"),
                    "dias": valores.get("dias"),
                    "horas_comunes": horas_valid,
                }
            )
            valores_t = agg_test.get(clave) or {}
            filas_test_tabla.append(
                {
                    "campana": nombre,
                    "fila": etiquetas[clave],
                    "rmse_pond": valores_t.get("rmse_pond"),
                    "f1": valores_t.get("f1"),
                    "tp": valores_t.get("tp"),
                    "fp": valores_t.get("fp"),
                    "fn": valores_t.get("fn"),
                    "tn": valores_t.get("tn"),
                    "sesgo_picos": valores_t.get("sesgo_picos"),
                    "dias": valores_t.get("dias"),
                    "horas_comunes": horas_test,
                }
            )

        agg_orig = agg_valid.get("original") or {}
        agg_alt = agg_valid.get("alternativa") or {}
        agg_cal = agg_valid.get("calibrada") or {}
        regla = ca.evaluar_regla(
            agg_cal.get("rmse_pond"),
            agg_cal.get("f1"),
            agg_alt.get("rmse_pond"),
            agg_alt.get("f1"),
        )

        # Bootstrap de semanas calibrada - alternativa sobre las filas comunes.
        vents_uso = {v: vents[v] for v in comunes_valid}
        filas_masc = {
            clave: {
                v: comunes_valid[v]
                for v in comunes_valid
            }
            for clave in ("calibrada", "alternativa")
        }
        preds_cal_uso = {
            v: preds_valid["calibrada"][v] for v in comunes_valid
        }
        preds_alt_uso = {
            v: preds_valid["alternativa"][v] for v in comunes_valid
        }
        est_cal = ca.estadisticas_semanas(
            vents_uso, preds_cal_uso, filas=filas_masc["calibrada"], tramo="valid"
        )
        est_alt = ca.estadisticas_semanas(
            vents_uso, preds_alt_uso, filas=filas_masc["alternativa"], tramo="valid"
        )
        boot = ca.bootstrap_diferencia(est_cal, est_alt)
        filas_regla.append(
            {
                "campana": nombre,
                "referencia": f"{nombre} alternativa",
                "rmse_ref": agg_alt.get("rmse_pond"),
                "f1_ref": agg_alt.get("f1"),
                "rmse_cal": agg_cal.get("rmse_pond"),
                "f1_cal": agg_cal.get("f1"),
                "dif_rmse": boot["rmse_pond"]["dif"],
                "ic_rmse": f"[{_fmt(boot['rmse_pond']['lo'])}, "
                f"{_fmt(boot['rmse_pond']['hi'])}]",
                "dif_f1": boot["f1"]["dif"],
                "ic_f1": f"[{_fmt(boot['f1']['lo'])}, {_fmt(boot['f1']['hi'])}]",
                "i": regla["i"],
                "ii": regla["ii"],
                "veredicto": ca.veredicto(regla),
            }
        )

        a1 = (
            ca.criterio_a1(agg_cal.get("rmse_pond"), ca.A1_REFERENCIA)
            if nombre == "cal-dmdc"
            else None
        )
        a2_texto = (
            "no aplica"
            if nombre == "cal-dmdc"
            else (
                "baja"
                if ca.baja_rmse(agg_cal.get("rmse_pond"), agg_alt.get("rmse_pond"))
                else "no baja"
            )
        )
        b_ok = ca.criterio_b(
            agg_alt.get("rmse_pond"),
            agg_alt.get("f1"),
            agg_orig.get("rmse_pond"),
            agg_orig.get("f1"),
        )
        filas_criterios.append(
            {
                "campana": nombre,
                "a1": "si" if a1 else ("no" if a1 is False else ""),
                "a2": a2_texto,
                "b": "si" if b_ok else "no",
                "rmse_cal": agg_cal.get("rmse_pond"),
                "rmse_alt": agg_alt.get("rmse_pond"),
                "rmse_orig": agg_orig.get("rmse_pond"),
                "f1_cal": agg_cal.get("f1"),
                "f1_alt": agg_alt.get("f1"),
                "f1_orig": agg_orig.get("f1"),
            }
        )
        resultados[nombre] = {
            "agg_valid": agg_valid,
            "agg_test": agg_test,
            "regla": regla,
            "boot": boot,
            "a1": a1,
            "b": b_ok,
            "horas_valid": horas_valid,
            "horas_test": horas_test,
            "episodios_valid": int(
                (agg_cal.get("tp") or 0) + (agg_cal.get("fn") or 0)
            ),
            "carpeta": cal["carpeta"],
        }

    a1_ok = bool(resultados["cal-dmdc"]["a1"])
    b_ok = all(bool(resultados[c]["b"]) for c in CAMPANAS)

    # Informados: a y b por serie, bloques, brecha, tiempos.
    filas_ab: list[dict] = []
    for nombre in CAMPANAS:
        carpeta = resultados[nombre]["carpeta"]
        for fila in _resumen_calibracion(carpeta):
            filas_ab.append({"campana": nombre, **fila})

    filas_bloques: list[dict] = []
    filas_dias: list[dict] = []
    for nombre in CAMPANAS:
        resumen, dias = _resumen_bloques(resultados[nombre]["carpeta"], nombre)
        if resumen is not None:
            filas_bloques.append(resumen)
            filas_dias.extend(dias)

    filas_brecha: list[dict] = []
    for nombre in CAMPANAS:
        carpeta = resultados[nombre]["carpeta"]
        modelo = prueba_por_campana[nombre]["cal"]["modelo"]
        if modelo == "koopman_hp":
            filas = _brecha_koopman(carpeta, nombre)
        else:
            filas = _brecha_metricas(carpeta, nombre)
        if not filas:
            filas = [
                {
                    "campana": nombre,
                    "tramo": "valid",
                    "rmse_train": np.nan,
                    "rmse_eval": np.nan,
                    "cociente": np.nan,
                    "n": 0,
                    "fuente": "no disponible",
                }
            ]
        filas_brecha.extend(filas)

    tiempos: dict[str, dict] = {}
    if args.lote:
        tiempos = _tiempos_lote(args.lote)
    filas_tiempos: list[dict] = []
    for nombre in CAMPANAS:
        carpeta = resultados[nombre]["carpeta"]
        doc = _json(carpeta / "campaign.json", {}) or {}
        max_runtime = doc.get("max_runtime_s")
        cota_s = COTAS_S.get(nombre)
        info_t = tiempos.get(nombre, {})
        tiempo_s = info_t.get("tiempo_s")
        facturable_s = info_t.get("facturable_s")
        filas_tiempos.append(
            {
                "campana": nombre,
                "tiempo_s": tiempo_s,
                "facturable_s": facturable_s,
                "cota_s": cota_s,
                "max_runtime_s": max_runtime,
                "tiempo_cota": (
                    float(tiempo_s) / cota_s
                    if tiempo_s is not None and cota_s
                    else None
                ),
                "dentro_max": (
                    bool(float(tiempo_s) <= float(max_runtime))
                    if tiempo_s is not None and max_runtime
                    else None
                ),
            }
        )

    # Control de filas para la fila alternativa de a1 (18,0).
    alt_dmdc = resultados["cal-dmdc"]["agg_valid"].get("alternativa") or {}
    a1_alt_ok = ca.criterio_a1(
        alt_dmdc.get("rmse_pond"), A1_ALTERNATIVA_REF, ca.A1_TOLERANCIA
    )

    filas_a1 = [
        {
            "campana": "cal-dmdc",
            "fila": "calibrada",
            "rmse_pond": resultados["cal-dmdc"]["agg_valid"]["calibrada"].get(
                "rmse_pond"
            ),
            "referencia": ca.A1_REFERENCIA,
            "cumple": "si" if resultados["cal-dmdc"]["a1"] else "no",
            "horas_comunes": resultados["cal-dmdc"]["horas_valid"],
            "episodios": resultados["cal-dmdc"]["episodios_valid"],
        },
        {
            "campana": "cal-dmdc",
            "fila": "alternativa",
            "rmse_pond": alt_dmdc.get("rmse_pond"),
            "referencia": A1_ALTERNATIVA_REF,
            "cumple": "si" if a1_alt_ok else "no",
            "horas_comunes": resultados["cal-dmdc"]["horas_valid"],
            "episodios": resultados["cal-dmdc"]["episodios_valid"],
        },
    ]

    columnas_metricas = [
        "campana",
        "fila",
        "rmse_pond",
        "f1",
        "tp",
        "fp",
        "fn",
        "tn",
        "sesgo_picos",
        "dias",
        "horas_comunes",
    ]
    df_valid = pd.DataFrame(filas_valid_tabla)[columnas_metricas]
    df_test = pd.DataFrame(filas_test_tabla)[columnas_metricas]
    df_regla = pd.DataFrame(filas_regla)
    df_criterios = pd.DataFrame(filas_criterios)
    df_a1 = pd.DataFrame(filas_a1)
    df_ab = pd.DataFrame(filas_ab)
    df_bloques = pd.DataFrame(filas_bloques)
    df_dias = pd.DataFrame(filas_dias)
    df_brecha = pd.DataFrame(filas_brecha)
    df_tiempos = pd.DataFrame(filas_tiempos)

    partes = [
        "# calibracion-salida: Grupo 1 (regla D65 e informados)",
        "",
        "Filas comunes en valid por campana (original, alternativa y calibrada); "
        "`rmse_pond` y F1 primero. Ensamble de 3 semillas donde aplica.",
        "",
        "## Control de filas",
        "",
        f"- `alternativa` de `cal-dmdc` vs `dmda-meteo-cal-sin-pesos`: "
        f"dif max = {_fmt(max_diff_control, 4)} en {n_control} celdas: "
        f"**cumple**.",
        "",
        "## Tabla en valid (filas comunes)",
        "",
        md_table(df_valid),
        "",
        "## Regla D65 (calibrada contra su referencia en valid, filas comunes)",
        "",
        "Referencia de la regla: `alternativa` sin calibrar de la misma red. "
        "Regla (i) / (ii) de D64/D65 sobre los valores puntuales; el intervalo "
        f"es bootstrap por bloques de semanas (n = {ca.N_BOOT}, semilla "
        f"{ca.SEED_BOOT}) de la diferencia calibrada - referencia, informativo.",
        "",
        md_table(df_regla),
        "",
        _texto_criterios(filas_criterios, a1_ok, b_ok),
        "",
        "## Criterios para seguir al Grupo 2 (D65)",
        "",
        md_table(df_criterios),
        "",
        "### (a1) `cal-dmdc` frente a la referencia local (mismas filas)",
        "",
        md_table(df_a1),
        "",
        "## Informado (no decide)",
        "",
        "### Test (filas comunes)",
        "",
        md_table(df_test),
        "",
        "### `a` y `b` por serie (mediana, minimo y maximo)",
        "",
        md_table(df_ab),
        "",
        "### Bloques apartados: % de pares de train perdidos",
        "",
        md_table(df_bloques),
        "",
        "### Bloques apartados: dias con episodio por serie",
        "",
        md_table(df_dias),
        "",
        "### Brecha train/valid",
        "",
        md_table(df_brecha),
        "",
        "### Tiempos contra cota",
        "",
        md_table(df_tiempos),
        "",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibracion-salida-g1.md"
    path.write_text("\n".join(partes), encoding="utf-8")
    print(f"escrito: {path}")
    print(
        f"control cal-dmdc alternativa vs original: dif_max="
        f"{_fmt(max_diff_control, 4)} cumple"
    )
    for nombre in CAMPANAS:
        r = resultados[nombre]
        print(
            f"{nombre}: rmse cal={_fmt(r['agg_valid']['calibrada'].get('rmse_pond'))} "
            f"alt={_fmt(r['agg_valid']['alternativa'].get('rmse_pond'))} "
            f"orig={_fmt(r['agg_valid']['original'].get('rmse_pond'))} "
            f"f1 cal={_fmt(r['agg_valid']['calibrada'].get('f1'))} "
            f"alt={_fmt(r['agg_valid']['alternativa'].get('f1'))} "
            f"veredicto={ca.veredicto(r['regla'])} a1={r['a1']} b={r['b']}"
        )
    print(f"a1={a1_ok} b={b_ok} seguir={bool(a1_ok and b_ok)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
