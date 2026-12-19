"""Variantes de calibracion V0-V7 y V2+V4+V1 (exploratorio, tarea 5.5b).

Lee las campanas ya importadas (`cal-dmdc`, `cal-ae-b0`, `cal-khp-lc`,
`cal-khp-rid-c` y sus originales) y escribe
`data/comparacion/calibracion-variantes.md` con `rmse_pond / F1 / fn / fp`
en valid sobre las mismas filas comunes de 5.4.

- DMDc: se reconstruye train/valid desde `operadores.npz` y `params.json`;
  ajuste por ventana sobre todo el train (como `dmdc_variantes.py`).
- AE: ajuste por ventana a nivel de ensamble: promedio de semillas en los
  bloques (`bloques_predicciones.parquet`) y en valid (`predictions_bc`
  ya es el promedio de semillas).
- Koopman: ajuste por (ventana, semilla, corte, combo) sobre los bloques
  de esa semilla y aplicacion por semilla sobre `sin_calibrar`, promediando
  las 3 semillas.
- V2+V4+V1: mascara GEC, tramo sobre la media movil 24 h de `raw` (`V4`) y
  afin acotada (`V0` con `a <= 0`, `b >= 1`) ajustados en filas GEC.

Control: V0 en DMDc reproduce la fila calibrada de 5.4; V0 en AE beta0 debe
caer en 19,09 +-1 % (18,90-19,28) o se detiene (caso 2).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.ingest.store import Store
from sinca.train import (
    calibracion,
    calibracion_analisis as ca,
    dmdc,
    gec,
    hp_rid_analisis as hr,
    hp_sp_analisis as ha,
    partition,
    zona_frame,
)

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
COLUMNAS = {
    "cal-dmdc": "DMDc",
    "cal-ae-b0": "AE β0",
    "cal-khp-lc": "khp-lc",
    "cal-khp-rid-c": "khp-rid-c",
}
VARIANTES = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V2+V4+V1")
SEMILLAS = (0, 1, 2)
ALPHA = calibracion.ALPHA
AE_CONTROL = (18.90, 19.28)
CONTROLES_54 = {
    "cal-dmdc": 17.31,
    "cal-ae-b0": 19.09,
    "cal-khp-lc": 19.13,
    "cal-khp-rid-c": 18.82,
}


# --- Ajustes (portados de `data/tmp/dmdc_variantes.py`) -----------------------
def _wls(y, yhat, umbral, mask=None, alpha: float = ALPHA):
    """WLS ponderado con `w = 1 + alpha * max(0, y - umbral)`."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(yhat)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if not ok.any():
        return 0.0, 1.0
    yk, xk, uk = y[ok], yhat[ok], umbral[ok]
    w = calibracion.pesos(yk, uk, alpha)
    S = float(np.sum(w))
    if not np.isfinite(S) or S <= 0:
        return 0.0, 1.0
    yw = float(np.sum(w * yk) / S)
    xw = float(np.sum(w * xk) / S)
    dx = xk - xw
    den = float(np.sum(w * dx * dx))
    if not np.isfinite(den) or den <= 0:
        return 0.0, 1.0
    b = float(np.sum(w * dx * (yk - yw)) / den)
    a = yw - b * xw
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0, 1.0
    return float(a), float(b)


def _ajustar_constrenido(y, yhat, umbral, mask=None, alpha: float = ALPHA):
    """WLS con `a <= 0`, `b >= 1` (candidatos de frontera)."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(yhat)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if not ok.any():
        return 0.0, 1.0
    yk, xk, uk = y[ok], yhat[ok], umbral[ok]
    w = calibracion.pesos(yk, uk, alpha)
    S = float(np.sum(w))
    if not np.isfinite(S) or S <= 0:
        return 0.0, 1.0
    yw = float(np.sum(w * yk) / S)
    xw = float(np.sum(w * xk) / S)
    dx = xk - xw
    Sxx = float(np.sum(w * dx * dx))
    Sxy = float(np.sum(w * dx * (yk - yw)))
    a0, b0 = 0.0, 1.0
    if Sxx > 0:
        b0 = Sxy / Sxx
        a0 = yw - b0 * xw
    cands = []
    if np.isfinite(a0) and np.isfinite(b0) and a0 <= 0 and b0 >= 1:
        cands.append((a0, b0))
    a_b1 = min(0.0, yw - xw)
    cands.append((a_b1, 1.0))
    den0 = float(np.sum(w * xk * xk))
    b_a0 = max(1.0, float(np.sum(w * xk * yk) / den0)) if den0 > 0 else 1.0
    cands.append((0.0, b_a0))
    cands.append((0.0, 1.0))

    def sse(a, b):
        e = yk - (a + b * xk)
        return float(np.sum(w * e * e))

    a, b = min(cands, key=lambda ab: (sse(*ab), ab))
    return float(a), float(b)


def _ajustar_tramo(y, yhat, z, umbral, mask=None, alpha: float = ALPHA):
    """`c >= 0` en `yhat + c * max(0, z)` (`z` ya viene recortado)."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    z = np.asarray(z, dtype=float)
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(yhat) & np.isfinite(z)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if not ok.any():
        return 0.0
    yk, xk, zk, uk = y[ok], yhat[ok], z[ok], umbral[ok]
    w = calibracion.pesos(yk, uk, alpha)
    den = float(np.sum(w * zk * zk))
    if not np.isfinite(den) or den <= 0:
        return 0.0
    num = float(np.sum(w * zk * (yk - xk)))
    c = max(0.0, num / den) if np.isfinite(num / den) else 0.0
    return float(c)


def _aplicar_ab(yhat, a, b):
    return np.maximum(0.0, a + b * np.asarray(yhat, dtype=float))


def _z4(x_t, k, shape):
    xv = np.where(np.isfinite(x_t), x_t, 0.0)
    return np.maximum(0.0, xv - k)


def _fechas_locales(timestamps):
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is None:
        idx = idx.tz_localize(partition.TZ)
    return idx.tz_convert(partition.TZ).date


def _ajustar_unidad(y, yhat, x_t, umbral, mask_gec, timestamps, alpha=ALPHA):
    """Ajusta V0-V7 y V2+V4+V1 por serie. Arrays `(n, 6)`."""
    n, n_series = y.shape
    out = {v: {} for v in VARIANTES}
    fechas = _fechas_locales(timestamps)
    for s in range(n_series):
        k = float(umbral[s])
        ys = y[:, s]
        xs = yhat[:, s]
        xr = x_t[:, s]
        z3 = np.maximum(0.0, np.where(np.isfinite(xs), xs, 0.0) - k)
        z4 = _z4(xr, k, n)
        # V0
        a0, b0 = _wls(ys, xs, k, alpha=alpha)
        # V1
        a1, b1 = _ajustar_constrenido(ys, xs, k, alpha=alpha)
        # V2
        a2, b2 = _wls(ys, xs, k, mask=mask_gec, alpha=alpha)
        # V3: tramo sobre yhat
        c3 = _ajustar_tramo(ys, xs, z3, k, alpha=alpha)
        # V4: tramo sobre la media movil 24 h de raw
        c4 = _ajustar_tramo(ys, xs, z4, k, alpha=alpha)
        # V5: encogida por dias con episodio
        ep = np.isfinite(ys) & (ys > k)
        n_ep = len(set(np.asarray(fechas)[ep].tolist()))
        lam = n_ep / (n_ep + 10.0)
        a5 = lam * a0
        b5 = lam * b0 + (1.0 - lam) * 1.0
        # V7: log1p
        ok = np.isfinite(ys) & np.isfinite(xs) & (ys >= 0)
        if ok.any():
            ly = np.log1p(ys)
            lx = np.log1p(np.maximum(xs, 0.0))
            w = calibracion.pesos(ys, k, alpha)
            okw = ok & np.isfinite(ly) & np.isfinite(lx)
            if okw.any():
                wk = w[okw]
                S = float(wk.sum())
                lyw = float((wk * ly[okw]).sum() / S)
                lxw = float((wk * lx[okw]).sum() / S)
                d = lx[okw] - lxw
                den = float((wk * d * d).sum())
                if den > 0:
                    b7 = float((wk * d * (ly[okw] - lyw)).sum() / den)
                    a7 = float(lyw - b7 * lxw)
                else:
                    a7, b7 = 0.0, 1.0
            else:
                a7, b7 = 0.0, 1.0
        else:
            a7, b7 = 0.0, 1.0
        # V2+V4+V1: V4 y afin acotada solo en filas GEC
        cv = _ajustar_tramo(ys, xs, z4, k, mask=mask_gec, alpha=alpha)
        xs_corr = np.where(np.isfinite(xs), xs + cv * z4, np.nan)
        av, bv = _ajustar_constrenido(
            ys, xs_corr, k, mask=mask_gec, alpha=alpha
        )
        out["V0"][s] = (a0, b0)
        out["V1"][s] = (a1, b1)
        out["V2"][s] = (a2, b2)
        out["V3"][s] = c3
        out["V4"][s] = c4
        out["V5"][s] = (a5, b5)
        out["V7"][s] = (a7, b7)
        out["V2+V4+V1"][s] = (av, bv, cv)
    # V6: compartida por contaminante (pm25: 0,2,4; pm10: 1,3,5)
    for cols in ((0, 2, 4), (1, 3, 5)):
        ys = np.concatenate([y[:, s] for s in cols])
        xs = np.concatenate([yhat[:, s] for s in cols])
        us = np.concatenate(
            [np.full(n, float(umbral[s])) for s in cols]
        )
        a6, b6 = _wls(ys, xs, us, alpha=alpha)
        for s in cols:
            out["V6"][s] = (a6, b6)
    return out


def _aplicar_variante(variant, params, yhat, x_t, umbral, mask_gec):
    """Aplica una variante a `yhat` `(n, 6)`."""
    out = np.empty_like(yhat, dtype=float)
    for s in range(yhat.shape[1]):
        k = float(umbral[s])
        yh = yhat[:, s]
        z4 = _z4(x_t[:, s], k, len(yh))
        p = params[variant][s]
        if variant in ("V0", "V1", "V5", "V6"):
            a, b = p
            out[:, s] = _aplicar_ab(yh, a, b)
        elif variant == "V2":
            a, b = p
            out[:, s] = np.where(
                mask_gec, _aplicar_ab(yh, a, b), np.maximum(0.0, yh)
            )
        elif variant == "V3":
            z3 = np.maximum(0.0, np.where(np.isfinite(yh), yh, 0.0) - k)
            out[:, s] = np.maximum(0.0, yh + p * z3)
        elif variant == "V4":
            out[:, s] = np.maximum(0.0, yh + p * z4)
        elif variant == "V7":
            a, b = p
            out[:, s] = np.maximum(
                0.0, np.expm1(a + b * np.log1p(np.maximum(yh, 0.0)))
            )
        elif variant == "V2+V4+V1":
            a, b, c = p
            corr = np.where(np.isfinite(yh), yh + c * z4, np.nan)
            out[:, s] = np.where(
                mask_gec, _aplicar_ab(corr, a, b), np.maximum(0.0, yh)
            )
        else:
            raise ValueError(variant)
    return out


# --- Lectura de campanas (como `scripts/analisis_calibracion.py`) -------------
def _json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _encontrar_campana(data_dir: Path, nombre: str) -> Path:
    encontradas = []
    for carpeta in sorted(Path(data_dir).iterdir()):
        if not carpeta.is_dir():
            continue
        doc = _json(carpeta / "campaign.json")
        if doc and doc.get("nombre") == nombre:
            encontradas.append(carpeta)
    if not encontradas:
        raise FileNotFoundError(f"no se encontro la campana {nombre}")
    return encontradas[-1]


def _cargar_wide_series(carpeta: Path, archivo: str) -> pd.DataFrame:
    partes = []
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
    salida = {}
    for variante in ("aprendida", "sin_calibrar"):
        sub = df[df["variante"].astype(str) == variante]
        if not sub.empty:
            salida[variante] = sub[
                ["ventana", "tramo", "timestamp", *SERIES]
            ].reset_index(drop=True)
    return salida


def _cargar_modelo(carpeta: Path, modelo: str | None = None) -> dict:
    doc = _json(carpeta / "campaign.json", {}) or {}
    modelo = modelo or doc.get("modelo")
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
        raise FileNotFoundError(f"{carpeta.name}: sin predicciones calibradas")
    return {
        "carpeta": carpeta,
        "modelo": modelo,
        "calibrada": calibrada,
        "alternativa": alternativa,
    }


def _por_ventana(wide: pd.DataFrame, vents: dict, tramo: str) -> dict:
    salida = {}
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


def _xt_all(vent) -> np.ndarray:
    raw = np.asarray(vent.raw, dtype=float)
    out = np.empty_like(raw)
    for s in range(raw.shape[1]):
        out[:, s] = (
            pd.Series(raw[:, s]).rolling(24, min_periods=1).mean().to_numpy()
        )
    return out


def _agg_metricas(vents, preds, comunes, tramo="valid"):
    meds = []
    for nombre, vent in vents.items():
        arr = preds.get(str(nombre))
        if arr is None:
            continue
        mask = comunes.get(str(nombre))
        if tramo == "valid" and mask is None:
            continue
        meds.append(ha.metricas_tramo(vent, arr, filas=mask, tramo=tramo))
    return ha.agregar_metricas(meds) if meds else None


# --- DMDc ---------------------------------------------------------------------
def _pred_operadores(vent, ops, cfg, tramo):
    ini, fin = vent.tramos[tramo]
    A = ops[f"{vent.nombre}_K"]
    B = ops[f"{vent.nombre}_B"] if f"{vent.nombre}_B" in ops else None
    V = ops[f"{vent.nombre}_U"]
    return dmdc.predict_range(
        vent, A, B, V, int(cfg["h"]), ini, fin, m=cfg.get("m")
    )


def _variantes_dmdc(carpeta, frame, vents, comunes):
    params = _json(carpeta / "zona" / "params.json")
    cfg = params["elegida"]
    ops = np.load(carpeta / "zona" / "operadores.npz")
    medidas = {v: [] for v in VARIANTES}
    for nombre, vent in vents.items():
        ini_tr, fin_tr = vent.tramos["train"]
        y_tr = np.asarray(vent.target[ini_tr : fin_tr + 1], dtype=float)
        x_tr = _pred_operadores(vent, ops, cfg, "train")
        idx_tr = vent.index[ini_tr : fin_tr + 1]
        xt_all = _xt_all(vent)
        x_t_tr = xt_all[ini_tr : fin_tr + 1]
        mask_tr = gec.zone_mask(idx_tr)
        params_v = _ajustar_unidad(
            y_tr,
            x_tr,
            x_t_tr,
            vent.umbrales,
            mask_tr,
            idx_tr,
            alpha=ALPHA,
        )
        ini_v, fin_v = vent.tramos["valid"]
        yh_v = _pred_operadores(vent, ops, cfg, "valid")
        x_t_v = xt_all[ini_v : fin_v + 1]
        mask_v = gec.zone_mask(vent.index[ini_v : fin_v + 1])
        for v in VARIANTES:
            arr = _aplicar_variante(
                v, params_v, yh_v, x_t_v, vent.umbrales, mask_v
            )
            medidas[v].append(
                ha.metricas_tramo(
                    vent, arr, filas=comunes[str(nombre)], tramo="valid"
                )
            )
    return {v: ha.agregar_metricas(medidas[v]) for v in VARIANTES}


# --- AE -----------------------------------------------------------------------
def _bloques_ae(carpeta, frame, vents):
    df = pd.read_parquet(
        carpeta / "zona" / "bloques_predicciones.parquet",
        columns=["ventana", "semilla", "serie", "timestamp", "y_true", "y_pred"],
    )
    df["ventana"] = df["ventana"].astype(str)
    salida = {}
    for nombre, vent in vents.items():
        sub = df[df["ventana"] == str(nombre)]
        if sub.empty:
            raise FileNotFoundError(f"bloques sin ventana {nombre}")
        agg = (
            sub.groupby(["serie", "timestamp"], as_index=False)[
                ["y_true", "y_pred"]
            ]
            .mean()
            .sort_values(["timestamp", "serie"])
        )
        piv_y = agg.pivot(index="timestamp", columns="serie", values="y_true")
        piv_p = agg.pivot(index="timestamp", columns="serie", values="y_pred")
        if not list(piv_y.columns) == list(SERIES):
            piv_y = piv_y[list(SERIES)]
            piv_p = piv_p[list(SERIES)]
        ts = pd.DatetimeIndex(piv_y.index)
        pos = vent.index.get_indexer(ts)
        if (pos < 0).any():
            raise ValueError(f"bloques fuera de la ventana {nombre}")
        xt = _xt_all(vent)[pos]
        salida[str(nombre)] = {
            "y": piv_y.to_numpy(dtype=float),
            "yhat": piv_p.to_numpy(dtype=float),
            "x_t": xt,
            "mask": gec.zone_mask(ts),
            "umbral": np.asarray(vent.umbrales, dtype=float),
            "ts": ts,
        }
    return salida


def _variantes_ae(carpeta, frame, vents, comunes, alt_por_ventana):
    bloques = _bloques_ae(carpeta, frame, vents)
    params_v = {}
    for nombre in vents:
        b = bloques[str(nombre)]
        params_v[str(nombre)] = _ajustar_unidad(
            b["y"],
            b["yhat"],
            b["x_t"],
            b["umbral"],
            b["mask"],
            b["ts"],
            alpha=ALPHA,
        )
    medidas = {v: [] for v in VARIANTES}
    for nombre, vent in vents.items():
        ini, fin = vent.tramos["valid"]
        yh = alt_por_ventana[str(nombre)]
        x_t = _xt_all(vent)[ini : fin + 1]
        mask_v = gec.zone_mask(vent.index[ini : fin + 1])
        for v in VARIANTES:
            arr = _aplicar_variante(
                v,
                params_v[str(nombre)],
                yh,
                x_t,
                vent.umbrales,
                mask_v,
            )
            medidas[v].append(
                ha.metricas_tramo(
                    vent, arr, filas=comunes[str(nombre)], tramo="valid"
                )
            )
    return {v: ha.agregar_metricas(medidas[v]) for v in VARIANTES}


# --- Koopman ------------------------------------------------------------------
def _unidades_koopman(carpeta, frame, vents):
    """Unidades (ventana, semilla, combo, corte) con sus bloques."""
    cal_doc = _json(carpeta / "zona" / "calibracion.json")
    filas = cal_doc.get("filas") or []
    claves = {}
    for fila in filas:
        key = (str(fila["ventana"]), int(fila["semilla"]))
        par = (str(fila["combo"]), int(fila["corte"]))
        if key in claves and claves[key] != par:
            raise ValueError(f"{key}: mas de un combo/corte en calibracion")
        claves[key] = par
    df = pd.read_parquet(
        carpeta / "zona" / "bloques_predicciones.parquet",
        columns=["ventana", "semilla", "serie", "timestamp", "y_true", "y_pred"],
    )
    df["ventana"] = df["ventana"].astype(str)
    unidades = {}
    for nombre, vent in vents.items():
        xt_all = _xt_all(vent)
        for semilla in SEMILLAS:
            key = (str(nombre), int(semilla))
            if key not in claves:
                continue
            sub = df[
                (df["ventana"] == str(nombre))
                & (pd.to_numeric(df["semilla"], errors="coerce") == semilla)
            ]
            if sub.empty:
                raise FileNotFoundError(f"bloques sin {key}")
            sub = sub.sort_values(["timestamp", "serie"])
            piv_y = sub.pivot(
                index="timestamp", columns="serie", values="y_true"
            )[list(SERIES)]
            piv_p = sub.pivot(
                index="timestamp", columns="serie", values="y_pred"
            )[list(SERIES)]
            ts = pd.DatetimeIndex(piv_y.index)
            pos = vent.index.get_indexer(ts)
            if (pos < 0).any():
                raise ValueError(f"bloques fuera de la ventana {key}")
            combo, corte = claves[key]
            unidades[(*key, combo, corte)] = {
                "y": piv_y.to_numpy(dtype=float),
                "yhat": piv_p.to_numpy(dtype=float),
                "x_t": xt_all[pos],
                "mask": gec.zone_mask(ts),
                "umbral": np.asarray(vent.umbrales, dtype=float),
                "ts": ts,
            }
    return unidades


def _variantes_koopman(carpeta, frame, vents, comunes):
    unidades = _unidades_koopman(carpeta, frame, vents)
    params_v = {}
    for key, u in unidades.items():
        params_v[key] = _ajustar_unidad(
            u["y"],
            u["yhat"],
            u["x_t"],
            u["umbral"],
            u["mask"],
            u["ts"],
            alpha=ALPHA,
        )
    hp = pd.read_parquet(
        carpeta / "zona" / "hp_predicciones.parquet",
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
    hp = hp[
        (hp["tramo"].astype(str) == "valid")
        & (hp["variante"].astype(str) == "sin_calibrar")
        & (pd.to_numeric(hp["semilla"], errors="coerce").isin(SEMILLAS))
    ].copy()
    hp["ventana"] = hp["ventana"].astype(str)
    hp["combo"] = hp["combo"].astype(str)
    hp["semilla"] = pd.to_numeric(hp["semilla"], errors="coerce").astype(int)
    hp["corte"] = pd.to_numeric(hp["corte"], errors="coerce").astype(int)

    medidas = {v: [] for v in VARIANTES}
    for nombre, vent in vents.items():
        ini, fin = vent.tramos["valid"]
        idx = vent.index[ini : fin + 1]
        x_t = _xt_all(vent)[ini : fin + 1]
        mask_v = gec.zone_mask(idx)
        por_v = {v: [] for v in VARIANTES}
        claves_usadas = [
            k for k in unidades if k[0] == str(nombre)
        ]
        if not claves_usadas:
            continue
        for key in claves_usadas:
            _vent, semilla, combo, corte = key
            sub = hp[
                (hp["ventana"] == str(nombre))
                & (hp["semilla"] == int(semilla))
                & (hp["combo"] == str(combo))
                & (hp["corte"] == int(corte))
            ].set_index("timestamp")
            if sub.empty:
                raise FileNotFoundError(f"hp_predicciones sin {key}")
            yh = sub.reindex(idx)[list(SERIES)].to_numpy(dtype=float)
            for v in VARIANTES:
                por_v[v].append(
                    _aplicar_variante(
                        v, params_v[key], yh, x_t, vent.umbrales, mask_v
                    )
                )
        for v in VARIANTES:
            stack = np.stack(por_v[v], axis=0)
            fin = np.isfinite(stack)
            cnt = fin.sum(axis=0)
            suma = np.where(fin, stack, 0.0).sum(axis=0)
            ens = np.where(cnt > 0, suma / np.maximum(cnt, 1), np.nan)
            medidas[v].append(
                ha.metricas_tramo(
                    vent, ens, filas=comunes[str(nombre)], tramo="valid"
                )
            )
    return {v: ha.agregar_metricas(medidas[v]) for v in VARIANTES}


# --- Guardado de V2+V4+V1 como variante `@v241` (P1, P2) ----------------------
V241_COLUMNAS = ("ventana", "tramo", "timestamp", "y_true", "y_pred")
TRAMOS_V241 = ("valid", "test")


def _n_ajuste(y, yhat) -> list[int]:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return [
        int(np.sum(np.isfinite(y[:, s]) & np.isfinite(yhat[:, s])))
        for s in range(y.shape[1])
    ]


def _filas_parametros_v241(
    nombre, ajuste, n: list[int], *, semilla=None, combo=None, corte=None
) -> list[dict]:
    filas: list[dict] = []
    for s, slug in enumerate(SERIES):
        a, b, c = ajuste[s]
        fila: dict = {"ventana": str(nombre)}
        if semilla is not None:
            fila["semilla"] = int(semilla)
        if combo is not None:
            fila["combo"] = str(combo)
        if corte is not None:
            fila["corte"] = int(corte)
        fila.update(
            {
                "serie": slug,
                "a": float(a),
                "b": float(b),
                "c": float(c),
                "n": int(n[s]),
            }
        )
        filas.append(fila)
    return filas


def _componer_predicciones(
    base: pd.DataFrame, calc: pd.DataFrame, etiqueta: str = ""
) -> pd.DataFrame:
    """Alinea `calc` (ventana, tramo, timestamp, y_pred) a las filas de `base`."""
    salida = base[["ventana", "tramo", "timestamp", "y_true"]].copy()
    salida["ventana"] = salida["ventana"].astype(str)
    salida["tramo"] = salida["tramo"].astype(str)
    tramos = set(salida["tramo"].unique().tolist())
    fuera = tramos - set(TRAMOS_V241)
    if fuera:
        raise ValueError(
            f"{etiqueta}: tramo fuera de valid/test: {', '.join(sorted(fuera))}"
        )
    calculadas = calc[["ventana", "tramo", "timestamp", "y_pred"]].copy()
    calculadas["ventana"] = calculadas["ventana"].astype(str)
    calculadas["tramo"] = calculadas["tramo"].astype(str)
    calculadas["timestamp"] = pd.to_datetime(calculadas["timestamp"])
    if calculadas.duplicated(["ventana", "tramo", "timestamp"]).any():
        raise ValueError(f"{etiqueta}: claves repetidas en las predicciones calculadas")
    salida["timestamp"] = pd.to_datetime(salida["timestamp"])
    salida["_orden"] = np.arange(len(salida))
    unido = salida.merge(
        calculadas,
        on=["ventana", "tramo", "timestamp"],
        how="left",
        sort=False,
        indicator=True,
    )
    faltan = unido["_merge"] != "both"
    if faltan.any():
        primera = (
            unido.loc[faltan, ["ventana", "tramo", "timestamp"]]
            .iloc[0]
            .to_dict()
        )
        raise ValueError(
            f"{etiqueta}: {int(faltan.sum())} filas sin prediccion V241; "
            f"p.ej. {primera}"
        )
    out = unido.sort_values("_orden")[list(V241_COLUMNAS)].reset_index(drop=True)
    return out


def _predicciones_archivo(base: pd.DataFrame, preds: dict, slug: str) -> pd.DataFrame:
    s = SERIES.index(slug)
    partes: list[pd.DataFrame] = []
    for (ventana, tramo), (index, arr) in preds.items():
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < len(SERIES):
            raise ValueError(
                f"prediccion con forma invalida en {ventana}/{tramo}: {arr.shape}"
            )
        partes.append(
            pd.DataFrame(
                {
                    "ventana": str(ventana),
                    "tramo": str(tramo),
                    "timestamp": pd.DatetimeIndex(index),
                    "y_pred": arr[:, s],
                }
            )
        )
    calc = (
        pd.concat(partes, ignore_index=True)
        if partes
        else pd.DataFrame(columns=["ventana", "tramo", "timestamp", "y_pred"])
    )
    return _componer_predicciones(base, calc, slug)


def _guardar_campana(
    carpeta: Path, preds: dict, filas: list[dict], ajuste: str
) -> None:
    carpeta = Path(carpeta)
    for slug in SERIES:
        base = pd.read_parquet(carpeta / slug / "predictions.parquet")
        out = _predicciones_archivo(base, preds, slug)
        out.to_parquet(carpeta / slug / "predictions_v241.parquet", index=False)
    doc = {
        "modo": "v241",
        "alpha": float(ALPHA),
        "ajuste": str(ajuste),
        "filas": filas,
    }
    zona = carpeta / "zona"
    zona.mkdir(parents=True, exist_ok=True)
    (zona / "calibracion_v241.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _guardar_dmdc(carpeta: Path, frame, vents: dict) -> tuple[dict, list[dict]]:
    params = _json(carpeta / "zona" / "params.json")
    cfg = params["elegida"]
    ops = np.load(carpeta / "zona" / "operadores.npz")
    preds: dict = {}
    filas: list[dict] = []
    for nombre, vent in vents.items():
        ini_tr, fin_tr = vent.tramos["train"]
        y_tr = np.asarray(vent.target[ini_tr : fin_tr + 1], dtype=float)
        x_tr = _pred_operadores(vent, ops, cfg, "train")
        idx_tr = vent.index[ini_tr : fin_tr + 1]
        xt_all = _xt_all(vent)
        x_t_tr = xt_all[ini_tr : fin_tr + 1]
        mask_tr = gec.zone_mask(idx_tr)
        ajuste = _ajustar_unidad(
            y_tr, x_tr, x_t_tr, vent.umbrales, mask_tr, idx_tr, alpha=ALPHA
        )["V2+V4+V1"]
        n = _n_ajuste(y_tr, x_tr)
        filas.extend(_filas_parametros_v241(nombre, ajuste, n))
        for tramo in TRAMOS_V241:
            if tramo not in vent.tramos:
                continue
            ini, fin = vent.tramos[tramo]
            yh = _pred_operadores(vent, ops, cfg, tramo)
            arr = _aplicar_variante(
                "V2+V4+V1",
                {"V2+V4+V1": ajuste},
                yh,
                xt_all[ini : fin + 1],
                vent.umbrales,
                gec.zone_mask(vent.index[ini : fin + 1]),
            )
            preds[(str(nombre), tramo)] = (vent.index[ini : fin + 1], arr)
    return preds, filas


def _guardar_ae(
    carpeta: Path, frame, vents: dict, alt_wide: pd.DataFrame
) -> tuple[dict, list[dict]]:
    bloques = _bloques_ae(carpeta, frame, vents)
    preds: dict = {}
    filas: list[dict] = []
    for nombre, vent in vents.items():
        b = bloques[str(nombre)]
        ajuste = _ajustar_unidad(
            b["y"],
            b["yhat"],
            b["x_t"],
            b["umbral"],
            b["mask"],
            b["ts"],
            alpha=ALPHA,
        )["V2+V4+V1"]
        n = _n_ajuste(b["y"], b["yhat"])
        filas.extend(_filas_parametros_v241(nombre, ajuste, n))
        xt_all = _xt_all(vent)
        for tramo in TRAMOS_V241:
            if tramo not in vent.tramos:
                continue
            arr_alt = _por_ventana(alt_wide, {str(nombre): vent}, tramo).get(
                str(nombre)
            )
            if arr_alt is None:
                raise FileNotFoundError(
                    f"{nombre}: falta la alternativa en {tramo}"
                )
            ini, fin = vent.tramos[tramo]
            arr = _aplicar_variante(
                "V2+V4+V1",
                {"V2+V4+V1": ajuste},
                arr_alt,
                xt_all[ini : fin + 1],
                vent.umbrales,
                gec.zone_mask(vent.index[ini : fin + 1]),
            )
            preds[(str(nombre), tramo)] = (vent.index[ini : fin + 1], arr)
    return preds, filas


def _leer_hp_predicciones(carpeta: Path) -> pd.DataFrame:
    path = carpeta / "zona" / "hp_predicciones.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"falta {path}")
    return pd.read_parquet(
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


def _guardar_koopman(carpeta: Path, frame, vents: dict) -> tuple[dict, list[dict]]:
    unidades = _unidades_koopman(carpeta, frame, vents)
    params_v: dict = {}
    filas: list[dict] = []
    for key, u in unidades.items():
        nombre, semilla, combo, corte = key
        ajuste = _ajustar_unidad(
            u["y"],
            u["yhat"],
            u["x_t"],
            u["umbral"],
            u["mask"],
            u["ts"],
            alpha=ALPHA,
        )["V2+V4+V1"]
        n = _n_ajuste(u["y"], u["yhat"])
        filas.extend(
            _filas_parametros_v241(
                nombre, ajuste, n, semilla=semilla, combo=combo, corte=corte
            )
        )
        params_v[key] = ajuste
    hp = _leer_hp_predicciones(carpeta)
    hp = hp[hp["variante"].astype(str) == "sin_calibrar"].copy()
    hp["ventana"] = hp["ventana"].astype(str)
    hp["tramo"] = hp["tramo"].astype(str)
    hp["combo"] = hp["combo"].astype(str)
    hp["semilla"] = pd.to_numeric(hp["semilla"], errors="coerce")
    hp["corte"] = pd.to_numeric(hp["corte"], errors="coerce")
    hp = hp[hp["semilla"].isin(SEMILLAS)]
    hp["semilla"] = hp["semilla"].astype(int)
    hp["corte"] = hp["corte"].astype(int)
    preds: dict = {}
    for nombre, vent in vents.items():
        xt_all = _xt_all(vent)
        claves = [k for k in unidades if k[0] == str(nombre)]
        for tramo in TRAMOS_V241:
            if tramo not in vent.tramos:
                continue
            if not claves:
                raise FileNotFoundError(
                    f"{nombre}: sin unidades de calibracion para {tramo}"
                )
            ini, fin = vent.tramos[tramo]
            idx = vent.index[ini : fin + 1]
            x_t = xt_all[ini : fin + 1]
            mask_v = gec.zone_mask(idx)
            por_semilla = []
            for key in claves:
                _v, semilla, combo, corte = key
                sub = hp[
                    (hp["ventana"] == str(nombre))
                    & (hp["tramo"] == tramo)
                    & (hp["semilla"] == int(semilla))
                    & (hp["combo"] == str(combo))
                    & (hp["corte"] == int(corte))
                ].set_index("timestamp")
                if sub.empty:
                    raise FileNotFoundError(
                        f"hp_predicciones sin {key} en {tramo}"
                    )
                yh = sub.reindex(idx)[list(SERIES)].to_numpy(dtype=float)
                por_semilla.append(
                    _aplicar_variante(
                        "V2+V4+V1",
                        {"V2+V4+V1": params_v[key]},
                        yh,
                        x_t,
                        vent.umbrales,
                        mask_v,
                    )
                )
            stack = np.stack(por_semilla, axis=0)
            fin_mask = np.isfinite(stack)
            cnt = fin_mask.sum(axis=0)
            suma = np.where(fin_mask, stack, 0.0).sum(axis=0)
            ens = np.where(cnt > 0, suma / np.maximum(cnt, 1), np.nan)
            preds[(str(nombre), tramo)] = (idx, ens)
    return preds, filas


def _guardar_bc_koopman(carpeta: Path) -> list[Path]:
    """Escribe `predictions_bc.parquet` de Koopman si falta (P3)."""
    faltan = [
        slug
        for slug in SERIES
        if not (carpeta / slug / "predictions_bc.parquet").is_file()
    ]
    if not faltan:
        return []
    combo, corte = _elegida_koopman(carpeta)
    hp = _leer_hp_predicciones(carpeta)
    hp = hp[
        (hp["variante"].astype(str) == "sin_calibrar")
        & (pd.to_numeric(hp["semilla"], errors="coerce") == -1)
        & (hp["combo"].astype(str) == str(combo))
        & (pd.to_numeric(hp["corte"], errors="coerce") == int(corte))
    ].copy()
    if hp.empty:
        raise FileNotFoundError(
            f"{carpeta.name}: hp_predicciones sin sin_calibrar semilla -1"
        )
    hp["ventana"] = hp["ventana"].astype(str)
    hp["tramo"] = hp["tramo"].astype(str)
    escritas: list[Path] = []
    for slug in faltan:
        base = pd.read_parquet(carpeta / slug / "predictions.parquet")
        calc = hp[["ventana", "tramo", "timestamp", slug]].rename(
            columns={slug: "y_pred"}
        )
        out = _componer_predicciones(base, calc, slug)
        path = carpeta / slug / "predictions_bc.parquet"
        out.to_parquet(path, index=False)
        escritas.append(path)
    return escritas


def _guardar_todas(data_dir: Path, frame, ventana_fn) -> int:
    for nombre in CAMPANAS:
        carpeta = _encontrar_campana(data_dir, nombre)
        actual = _cargar_modelo(carpeta)
        if actual["alternativa"] is None:
            raise FileNotFoundError(f"{nombre}: falta la alternativa")
        ventanas = sorted(
            {
                str(v)
                for df in (actual["calibrada"], actual["alternativa"])
                if df is not None
                for v in df["ventana"].dropna().unique()
            }
        )
        vents = {v: ventana_fn(v) for v in ventanas}
        if nombre == "cal-dmdc":
            preds, filas = _guardar_dmdc(carpeta, frame, vents)
            ajuste = "dmdc"
        elif nombre == "cal-ae-b0":
            preds, filas = _guardar_ae(
                carpeta, frame, vents, actual["alternativa"]
            )
            ajuste = "ae_ensamble"
        else:
            preds, filas = _guardar_koopman(carpeta, frame, vents)
            ajuste = "koopman_semilla"
        _guardar_campana(carpeta, preds, filas, ajuste)
        if nombre not in ("cal-dmdc", "cal-ae-b0"):
            _guardar_bc_koopman(carpeta)
        print(
            f"{nombre}: {len(ventanas)} ventanas, {len(filas)} filas; "
            f"predictions_v241 y calibracion_v241 guardados"
        )
    return 0


# --- Salida -------------------------------------------------------------------
def _fmt_celda(valores) -> str:
    if not valores:
        return ""
    return (
        f"{valores['rmse_pond']:.2f} / {valores['f1']:.4f} / "
        f"{int(valores['fn'])} / {int(valores['fp'])}"
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    guardar = "--guardar" in args
    args = [a for a in args if a != "--guardar"]
    data_dir = Path(args[0]) if args else DATA_DIR
    out_dir = Path(args[1]) if len(args) > 1 else OUT_DIR
    frame = zona_frame.load(
        Store(str(data_dir.parent)), entradas=("meteo", "calendario")
    )
    cache = {}

    def ventana(nombre: str):
        if nombre not in cache:
            cache[nombre] = zona_frame.ventana_data(frame, nombre)
        return cache[nombre]

    if guardar:
        return _guardar_todas(data_dir, frame, ventana)

    resultados: dict[str, dict] = {}
    controles: dict[str, tuple] = {}
    for nombre in CAMPANAS:
        carpeta = _encontrar_campana(data_dir, nombre)
        original = _cargar_modelo(_encontrar_campana(data_dir, ORIGINALES[nombre]))
        actual = _cargar_modelo(carpeta)
        if actual["alternativa"] is None:
            raise FileNotFoundError(f"{nombre}: falta la alternativa")
        orig_wide = original["calibrada"]
        cal_wide = actual["calibrada"]
        alt_wide = actual["alternativa"]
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
        preds_base = {
            "original": _por_ventana(orig_wide, vents, "valid"),
            "alternativa": _por_ventana(alt_wide, vents, "valid"),
            "calibrada": _por_ventana(cal_wide, vents, "valid"),
        }
        comunes = {}
        for v in ventanas_validas:
            arrays = [
                preds_base[k].get(v)
                for k in ("original", "alternativa", "calibrada")
            ]
            if any(a is None for a in arrays):
                continue
            comunes[v] = ca.filas_comunes(arrays)
        if nombre == "cal-dmdc":
            res = _variantes_dmdc(carpeta, frame, vents, comunes)
        elif nombre == "cal-ae-b0":
            res = _variantes_ae(
                carpeta, frame, vents, comunes, preds_base["alternativa"]
            )
        else:
            res = _variantes_koopman(carpeta, frame, vents, comunes)
        resultados[nombre] = res
        cal_agg = _agg_metricas(vents, preds_base["calibrada"], comunes)
        controles[nombre] = (res["V0"], cal_agg)
        print(
            f"{nombre}: ventanas={len(vents)} V0={res['V0']['rmse_pond']:.4f} "
            f"calibrada={cal_agg['rmse_pond']:.4f} "
            f"f1 V0={res['V0']['f1']:.4f} cal={cal_agg['f1']:.4f}"
        )

    # Control AE beta0 fuera de 19,09 +-1 %: se anota (operador, 5.6).
    v0_ae = resultados["cal-ae-b0"]["V0"]["rmse_pond"]
    ae_control_ok = AE_CONTROL[0] <= float(v0_ae) <= AE_CONTROL[1]
    print(
        f"control AE V0 rmse_pond={v0_ae:.4f} "
        f"{'dentro de' if ae_control_ok else 'fuera de'} "
        f"[{AE_CONTROL[0]}, {AE_CONTROL[1]}]"
    )

    lineas = [
        "# calibracion-salida: variantes de calibracion (tarea 5.5b)",
        "",
        "Filas = calibracion (V0-V7 y V2+V4+V1); columnas = campana. "
        "Celdas en valid, mismas filas comunes de 5.4: "
        "`rmse_pond / F1 / fn / fp`. AE β0 se evalua sobre el promedio de "
        "semillas (bloques y valid).",
        "",
        "| calibracion | "
        + " | ".join(COLUMNAS[c] for c in CAMPANAS)
        + " |",
        "|---|" + "|".join("---" for _ in CAMPANAS) + "|",
    ]
    for v in VARIANTES:
        celdas = [_fmt_celda(resultados[c].get(v)) for c in CAMPANAS]
        lineas.append(f"| {v} | " + " | ".join(celdas) + " |")
    lineas.extend(
        [
            "",
            "## Controles",
            "",
            "- V0 vs fila calibrada de 5.4 (rmse_pond en valid): "
            + "; ".join(
                f"{COLUMNAS[c]} V0={resultados[c]['V0']['rmse_pond']:.4f} "
                f"vs {CONTROLES_54[c]:.2f} "
                f"(calibrada recalculada {controles[c][1]['rmse_pond']:.4f})"
                for c in CAMPANAS
            )
            + ".",
            "- AE β0 a nivel de ensamble (promedio de semillas en bloques y "
            "valid): la variante se ajusta y aplica sobre el promedio de "
            f"semillas. V0 = {v0_ae:.4f} vs rango 18,90-19,28 "
            f"({'cumple' if ae_control_ok else 'fuera de rango, se anota'}). "
            "La fila calibrada de 5.4 calibra cada semilla y luego promedia; "
            "el ensamble calibrado no es igual a calibrar el promedio.",
            "- V2+V4+V1: V4 (tramo sobre media movil 24 h de `raw`) y afin "
            "acotada (a <= 0, b >= 1) ajustados y aplicados solo en filas GEC.",
            "",
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibracion-variantes.md"
    path.write_text("\n".join(lineas), encoding="utf-8")
    print(f"escrito: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
