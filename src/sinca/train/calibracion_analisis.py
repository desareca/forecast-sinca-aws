"""Funciones puras del analisis de `calibracion-salida` (D65, design 11).

Reutiliza la lectura de D64 (`hp_rid_analisis`: filas comunes y regla (i)/(ii))
y agrega la evaluacion del Grupo 1 ((a1), (a2), (b)) y el bootstrap de semanas
con semilla fija para el intervalo de la diferencia calibrada - referencia.

- `filas_comunes`, `evaluar_regla`, `cumple_i`, `cumple_ii`, `veredicto`.
- `criterio_a1`, `criterio_b`, `baja_rmse` (a2).
- `evaluar_grupo2` (regla de D65 contra el control) y
  `resumen_parametros` (`a`, `b`, `c` por serie y epoca).
- `estadisticas_semanas`, `metricas_desde_estadisticas`,
  `indices_bootstrap`, `bootstrap_diferencia`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ingest.icap import icap_array
from . import aggregate, config, dmd, hp_rid_analisis as hr, metrics, partition

SEMANA_DIAS = 7
N_BOOT = 1000
SEED_BOOT = 0
ALPHA_IC = 0.05

# Criterios de D65 para seguir al Grupo 2 (design 11).
A1_REFERENCIA = 17.3
A1_TOLERANCIA = 0.01
B_TOLERANCIA_RMSE = 0.02
B_TOLERANCIA_F1 = 0.03

# Regla D65: misma lectura que D64.
TOLERANCIA_F1 = hr.TOLERANCIA_F1
TOLERANCIA_RMSE = hr.TOLERANCIA_RMSE


def filas_comunes(predicciones) -> np.ndarray:
    """Filas con prediccion finita en las 6 series de todas las predicciones."""
    return dmd.common_rows(list(predicciones))


def cumple_i(
    rmse,
    f1,
    ref_rmse,
    ref_f1,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> bool:
    """(i) de D65: `rmse < (1 - 2 %) * ref` y `F1 >= ref - 0,03`."""
    return hr.cumple_i(rmse, f1, ref_rmse, ref_f1, tol_f1, tol_rmse)


def cumple_ii(
    rmse,
    f1,
    ref_rmse,
    ref_f1,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> bool:
    """(ii) de D65: `F1 >= ref + 0,03` y `rmse <= 1,02 * ref`."""
    return hr.cumple_ii(rmse, f1, ref_rmse, ref_f1, tol_f1, tol_rmse)


def evaluar_regla(
    rmse,
    f1,
    ref_rmse,
    ref_f1,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> dict:
    """Regla D65: (i) o (ii) cuentan como mejora."""
    return hr.evaluar_regla(rmse, f1, ref_rmse, ref_f1, tol_f1, tol_rmse)


def veredicto(regla: dict) -> str:
    """Texto corto del veredicto de `evaluar_regla`."""
    return hr.veredicto(regla)


def _fin(*valores) -> bool:
    return all(
        valor is not None and np.isfinite(float(valor)) for valor in valores
    )


def criterio_a1(
    rmse_calibrado,
    referencia: float = A1_REFERENCIA,
    tolerancia: float = A1_TOLERANCIA,
) -> bool:
    """(a1): `rmse_pond` calibrado dentro de ±1 % de la referencia local."""
    if not _fin(rmse_calibrado, referencia):
        return False
    if float(referencia) == 0:
        return False
    ratio = float(rmse_calibrado) / float(referencia)
    return bool(abs(ratio - 1.0) <= float(tolerancia) + 1e-12)


def criterio_b(
    rmse_alt,
    f1_alt,
    rmse_original,
    f1_original,
    tol_rmse: float = B_TOLERANCIA_RMSE,
    tol_f1: float = B_TOLERANCIA_F1,
) -> bool:
    """(b): la `alternativa` no degrada la original (> 1,02 rmse o -0,03 F1)."""
    if not _fin(rmse_alt, f1_alt, rmse_original, f1_original):
        return False
    rmse_max = (1.0 + float(tol_rmse)) * float(rmse_original)
    f1_min = float(f1_original) - float(tol_f1)
    return bool(
        float(rmse_alt) <= rmse_max + 1e-12
        and float(f1_alt) >= f1_min - 1e-12
    )


def baja_rmse(rmse_cal, rmse_alt) -> bool:
    """(a2): la calibrada baja `rmse_pond` frente a la `alternativa`."""
    if not _fin(rmse_cal, rmse_alt):
        return False
    return bool(float(rmse_cal) < float(rmse_alt))


def evaluar_grupo2(
    calibrada: dict,
    control: dict,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> dict:
    """Regla D65 del Grupo 2: la calibrada se compara contra su control.

    Misma regla (i) / (ii) que D64 con el control como referencia. Los
    valores faltantes o no finitos dejan la regla en no.
    """
    calibrada = calibrada or {}
    control = control or {}
    regla = evaluar_regla(
        calibrada.get("rmse_pond"),
        calibrada.get("f1"),
        control.get("rmse_pond"),
        control.get("f1"),
        tol_f1,
        tol_rmse,
    )
    return {**regla, "veredicto": veredicto(regla)}


def resumen_parametros(
    filas,
    series,
    campos=("a", "b", "c"),
    por_epoca: bool = True,
) -> list[dict]:
    """Mediana, minimo y maximo de `campos` por serie y epoca.

    Ignora los valores faltantes o no finitos. Si `por_epoca`, agrupa por
    `(serie, epoca)`; si no, solo por serie. `n` cuenta las filas del grupo
    con al menos un valor finito.
    """
    grupos: dict[tuple[str, int | None], dict] = {}
    for fila in filas or []:
        serie = str(fila.get("serie"))
        if serie not in series:
            continue
        epoca = fila.get("epoca")
        clave = (
            serie,
            int(epoca) if (por_epoca and epoca is not None) else None,
        )
        grupo = grupos.setdefault(clave, {"n": 0, "valores": {c: [] for c in campos}})
        aporta = False
        for campo in campos:
            valor = fila.get(campo)
            if valor is None:
                continue
            try:
                numero = float(valor)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numero):
                grupo["valores"][campo].append(numero)
                aporta = True
        if aporta:
            grupo["n"] += 1

    salida: list[dict] = []
    for serie in series:
        claves = sorted(
            (k for k in grupos if k[0] == serie),
            key=lambda k: -1 if k[1] is None else k[1],
        )
        for clave in claves:
            grupo = grupos[clave]
            item: dict = {"serie": serie}
            if por_epoca:
                item["epoca"] = clave[1]
            item["n"] = int(grupo["n"])
            for campo in campos:
                arr = np.asarray(grupo["valores"][campo], dtype=float)
                if arr.size == 0:
                    item[f"{campo}_med"] = np.nan
                    item[f"{campo}_min"] = np.nan
                    item[f"{campo}_max"] = np.nan
                else:
                    item[f"{campo}_med"] = float(np.median(arr))
                    item[f"{campo}_min"] = float(np.min(arr))
                    item[f"{campo}_max"] = float(np.max(arr))
            salida.append(item)
    return salida


# --- Bootstrap de semanas (design 11) ---------------------------------------
def _semanas_locales(timestamps) -> np.ndarray:
    """Bloque de 7 dias por fecha local (`int64`, semana 0 desde el epoch)."""
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is None:
        idx = idx.tz_localize(partition.TZ)
    local = idx.tz_convert(partition.TZ).tz_localize(None)
    dias = local.normalize().asi8 // (24 * 3600 * 10**9)
    return np.asarray(dias // SEMANA_DIAS, dtype=np.int64)


def _hora_local(timestamps) -> np.ndarray:
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is None:
        idx = idx.tz_localize(partition.TZ)
    return np.asarray(idx.tz_convert(partition.TZ).hour, dtype=int)


def estadisticas_semanas(
    ventanas: dict,
    predicciones: dict,
    filas: dict | None = None,
    tramo: str = "valid",
) -> dict:
    """Suficientes por semana para recomputar `rmse_pond` y F1 con bootstrap.

    `ventanas` y `predicciones` mapean ventana -> `Ventana` y -> arreglo del
    tramo (horas x 6 series). `filas` (opcional) mapea ventana -> mascara de
    filas comunes. Devuelve `semanas` (claves ordenadas), `num` y `den` de
    `rmse_pond` con forma (semanas, ventanas, series) y `conteos` de episodios
    con forma (semanas, 4) en orden `(tp, fp, fn, tn)`.
    """
    nombres = list(ventanas)
    if not nombres:
        return {
            "semanas": np.zeros(0, dtype=np.int64),
            "num": np.zeros((0, 0, len(config.ALL_SERIES))),
            "den": np.zeros((0, 0, len(config.ALL_SERIES))),
            "conteos": np.zeros((0, 4)),
        }

    preparados = []
    claves: set[int] = set()
    for nombre in nombres:
        ventana = ventanas[nombre]
        ini, fin = ventana.tramos[tramo]
        target = np.asarray(ventana.target[ini : fin + 1], dtype=float)
        pred = np.asarray(predicciones[nombre], dtype=float)
        stamp = ventana.index[ini : fin + 1]
        semana = _semanas_locales(stamp)
        claves.update(int(v) for v in np.unique(semana))
        if filas is not None and filas.get(nombre) is not None:
            mascara = np.asarray(filas[nombre], dtype=bool)
        else:
            mascara = np.ones(len(target), dtype=bool)
        preparados.append((nombre, ventana, target, pred, stamp, semana, mascara))

    semanas = np.array(sorted(claves), dtype=np.int64)
    pos = {int(v): i for i, v in enumerate(semanas)}
    n_semanas = len(semanas)
    n_ventanas = len(nombres)
    n_series = len(config.ALL_SERIES)
    num = np.zeros((n_semanas, n_ventanas, n_series), dtype=float)
    den = np.zeros((n_semanas, n_ventanas, n_series), dtype=float)
    conteos = np.zeros((n_semanas, 4), dtype=float)

    for j, (_nombre, ventana, target, pred, stamp, semana, mascara) in enumerate(
        preparados
    ):
        wi = np.array([pos[int(v)] for v in semana], dtype=int)
        umbrales = np.asarray(ventana.umbrales, dtype=float)
        for s in range(min(n_series, target.shape[1])):
            y = target[:, s]
            p = pred[:, s]
            ok = mascara & ~np.isnan(y) & ~np.isnan(p)
            if not ok.any():
                continue
            w = metrics.weights(y[ok], umbrales[s])
            err = p[ok] - y[ok]
            np.add.at(num[:, j, s], wi[ok], w * err * err)
            np.add.at(den[:, j, s], wi[ok], w)

        # Episodios ICAP_zona por dia (hora local 23) y semana.
        ok_row = mascara & (~np.isnan(target)).all(axis=1) & (~np.isnan(pred)).all(
            axis=1
        )
        hora = _hora_local(stamp)
        dia = ok_row & (hora == aggregate.EPISODE_HOUR)
        if not dia.any():
            continue
        true_icap = np.zeros((len(target), n_series))
        pred_icap = np.zeros((len(target), n_series))
        for s in range(min(n_series, target.shape[1])):
            slug = config.ALL_SERIES[s]
            pollutant = config.SERIES[slug][1]
            true_icap[:, s] = icap_array(
                pd.Series(target[:, s]), pollutant
            ).to_numpy(dtype=float)
            pred_icap[:, s] = icap_array(
                pd.Series(pred[:, s]), pollutant
            ).to_numpy(dtype=float)
        fin_true = np.isfinite(true_icap)
        fin_pred = np.isfinite(pred_icap)
        zona_true = np.full(len(target), np.nan)
        zona_pred = np.full(len(target), np.nan)
        hay_true = fin_true.any(axis=1)
        hay_pred = fin_pred.any(axis=1)
        if hay_true.any():
            zona_true[hay_true] = np.max(
                np.where(fin_true, true_icap, -np.inf)[hay_true], axis=1
            )
        if hay_pred.any():
            zona_pred[hay_pred] = np.max(
                np.where(fin_pred, pred_icap, -np.inf)[hay_pred], axis=1
            )
        real = dia & (zona_true > aggregate.EPISODE_THRESHOLD)
        predicho = dia & (zona_pred > aggregate.EPISODE_THRESHOLD)
        wi_dia = wi[dia]
        np.add.at(conteos[:, 0], wi_dia, (real & predicho)[dia].astype(float))
        np.add.at(conteos[:, 1], wi_dia, (~real & predicho)[dia].astype(float))
        np.add.at(conteos[:, 2], wi_dia, (real & ~predicho)[dia].astype(float))
        np.add.at(conteos[:, 3], wi_dia, (~real & ~predicho)[dia].astype(float))

    return {
        "semanas": semanas,
        "num": num,
        "den": den,
        "conteos": conteos,
        "n_ventanas": n_ventanas,
        "n_series": n_series,
    }


def metricas_desde_estadisticas(est: dict, multiplicidades=None) -> dict:
    """`rmse_pond` y F1 agregados de los suficientes (con multiplicidades)."""
    num = np.asarray(est["num"], dtype=float)
    den = np.asarray(est["den"], dtype=float)
    conteos = np.asarray(est["conteos"], dtype=float)
    if multiplicidades is None:
        mult = np.ones(num.shape[0], dtype=float)
    else:
        mult = np.asarray(multiplicidades, dtype=float)
    num_w = np.tensordot(mult, num, axes=(0, 0))
    den_w = np.tensordot(mult, den, axes=(0, 0))
    conteos_w = mult @ conteos

    por_ventana: list[float] = []
    if den_w.ndim == 2:
        n_ventanas = den_w.shape[0]
        for j in range(n_ventanas):
            valores = []
            for s in range(den_w.shape[1]):
                if den_w[j, s] > 0 and np.isfinite(num_w[j, s]):
                    valores.append(float(np.sqrt(num_w[j, s] / den_w[j, s])))
            if valores:
                por_ventana.append(float(np.mean(valores)))
    rmse = float(np.mean(por_ventana)) if por_ventana else float("nan")

    tp, fp, fn = float(conteos_w[0]), float(conteos_w[1]), float(conteos_w[2])
    denom = 2.0 * tp + fp + fn
    f1 = float(2.0 * tp / denom) if denom > 0 else float("nan")
    return {"rmse_pond": rmse, "f1": f1}


def indices_bootstrap(
    n_semanas: int,
    n_boot: int = N_BOOT,
    seed: int = SEED_BOOT,
) -> np.ndarray:
    """Multiplicidad de cada semana en cada replica (semilla fija)."""
    n_semanas = int(n_semanas)
    n_boot = int(n_boot)
    if n_semanas <= 0 or n_boot <= 0:
        return np.zeros((max(n_boot, 0), max(n_semanas, 0)), dtype=float)
    rng = np.random.default_rng(int(seed))
    mult = np.zeros((n_boot, n_semanas), dtype=float)
    for i in range(n_boot):
        elegidos = rng.integers(0, n_semanas, size=n_semanas)
        mult[i] = np.bincount(elegidos, minlength=n_semanas)
    return mult


def bootstrap_diferencia(
    est_a: dict,
    est_b: dict,
    n_boot: int = N_BOOT,
    seed: int = SEED_BOOT,
    alpha: float = ALPHA_IC,
) -> dict:
    """Diferencia `a - b` de `rmse_pond` y F1 con intervalo por semanas."""
    base_a = metricas_desde_estadisticas(est_a)
    base_b = metricas_desde_estadisticas(est_b)
    n_semanas = int(est_a["num"].shape[0])
    mult = indices_bootstrap(n_semanas, n_boot=n_boot, seed=seed)
    difs_rmse: list[float] = []
    difs_f1: list[float] = []
    for fila in mult:
        ma = metricas_desde_estadisticas(est_a, fila)
        mb = metricas_desde_estadisticas(est_b, fila)
        difs_rmse.append(ma["rmse_pond"] - mb["rmse_pond"])
        difs_f1.append(ma["f1"] - mb["f1"])
    arr_rmse = np.asarray(difs_rmse, dtype=float)
    arr_f1 = np.asarray(difs_f1, dtype=float)
    q = [100.0 * float(alpha) / 2.0, 100.0 * (1.0 - float(alpha) / 2.0)]

    def _resumen(dif_base, arr):
        if not np.isfinite(arr).any():
            return {"dif": float(dif_base), "lo": float("nan"), "hi": float("nan")}
        lo, hi = np.nanpercentile(arr, q)
        return {"dif": float(dif_base), "lo": float(lo), "hi": float(hi)}

    return {
        "rmse_pond": _resumen(
            base_a["rmse_pond"] - base_b["rmse_pond"], arr_rmse
        ),
        "f1": _resumen(base_a["f1"] - base_b["f1"], arr_f1),
        "n_semanas": n_semanas,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
