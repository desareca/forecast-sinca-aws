"""Funciones puras del analisis local de `koopman_hp` (design 17).

Las tablas de entrada son las salidas de `zona/` de las campanas de busqueda y
reajuste (`hp_linealidad`, `hp_error`, `hp_curvas`, `configs`). Cada campana
puede traer columnas extra (`campana`, `aumentado`, `decoder`, `fase`) que las
funciones respetan como claves de agrupacion.

Definiciones (spec "Salidas y diagnosticos"):
- `rho² = sum(num_lin) / sum(quieto)`; `rho = sqrt(...)`.
- `quieto / den_lin` es el movimiento relativo del latente.
- `lin = num_lin / den_lin`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Hiperparametros del diseno factorial (proposal, D58): `corte` es una
# eleccion del modelo y no entra aca.
HIPERPARAMETROS: tuple[str, ...] = (
    "w_lin_factor",
    "param_r",
    "decoder",
    "aumentado",
)
METRICAS_VALID: tuple[str, ...] = ("puntaje", "f1")
METRICAS_TEST: tuple[str, ...] = ("test_rmse_pond", "test_f1")
CORTES: tuple[int, ...] = (15, 30, 45, 60)
CAMPOS_LIN: tuple[str, ...] = ("lin", "num_lin", "den_lin")


def _rho(num_lin: float, quieto: float) -> float:
    if not np.isfinite(num_lin) or not np.isfinite(quieto) or quieto <= 0:
        return float("nan")
    return float(np.sqrt(max(num_lin, 0.0) / quieto))


def _razon(num: float, den: float) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or den == 0:
        return float("nan")
    return float(num / den)


def agregar_linealidad(df: pd.DataFrame, claves: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """Suma `num_lin`, `den_lin`, `quieto` y `n` por claves y deriva `rho` y
    `quieto_den` (`sum(quieto) / sum(den_lin)`).

    Las claves que no esten en `df` se ignoran; si no queda ninguna, agrupa
    todo en una sola fila. Devuelve siempre las columnas de salida, aunque `df`
    este vacio.
    """
    claves = [c for c in claves if c in df.columns]
    columnas = [
        *claves,
        "num_lin",
        "den_lin",
        "quieto",
        "n",
        "rho",
        "quieto_den",
    ]
    if df.empty:
        return pd.DataFrame(columns=columnas)
    if claves:
        sums = (
            df.groupby(claves, dropna=False, sort=True)[["num_lin", "den_lin", "quieto", "n"]]
            .sum()
            .reset_index()
        )
    else:
        sums = pd.DataFrame(
            [
                {
                    "num_lin": float(df["num_lin"].sum()),
                    "den_lin": float(df["den_lin"].sum()),
                    "quieto": float(df["quieto"].sum()),
                    "n": int(df["n"].sum()),
                }
            ]
        )
    sums["rho"] = [_rho(a, b) for a, b in zip(sums["num_lin"], sums["quieto"])]
    sums["quieto_den"] = [
        _razon(a, b) for a, b in zip(sums["quieto"], sums["den_lin"])
    ]
    return sums[columnas]


def movimiento_por_k(
    linealidad: pd.DataFrame,
    claves: tuple[str, ...] | list[str] = (
        "campana",
        "combo",
        "corte",
        "tramo",
        "variante",
        "zona",
        "k",
    ),
) -> pd.DataFrame:
    """Pregunta 1: `quieto / den_lin` frente a `rho` por k, combo y corte."""
    return agregar_linealidad(linealidad, claves)


def rho_por_ventana(
    linealidad: pd.DataFrame,
    claves: tuple[str, ...] | list[str] = ("campana", "ventana", "zona"),
) -> pd.DataFrame:
    """Pregunta 4: `rho` por ventana (mes) y zona (sumando sobre el resto)."""
    return agregar_linealidad(linealidad, claves)


def error_red_dinamica(
    error: pd.DataFrame,
    linealidad: pd.DataFrame | None = None,
    claves: tuple[str, ...] | list[str] = (
        "campana",
        "combo",
        "corte",
        "tramo",
        "variante",
        "zona",
        "k",
    ),
) -> pd.DataFrame:
    """Pregunta 2: error de red y de dinamica en ug/m3 frente a `rho`.

    `error` trae `sse_red` y `sse_din` por serie; el RMSE se calcula sobre la
    suma de SSE de todas las series dividida por `n * n_series`, donde `n` sale
    de `linealidad` para la misma clave (sin `serie`). Si falta la fila de
    `linealidad`, el `n` de esa clave queda nulo y el RMSE es NaN.
    """
    claves = [c for c in claves if c in error.columns]
    columnas = [
        *claves,
        "n_series",
        "n",
        "sse_red",
        "sse_din",
        "rmse_red",
        "rmse_din",
        "rho",
    ]
    if error.empty:
        return pd.DataFrame(columns=columnas)
    agrupador = [c for c in claves if c in error.columns]
    if agrupador:
        sums = (
            error.groupby(agrupador, dropna=False, sort=True)
            .agg(
                sse_red=("sse_red", "sum"),
                sse_din=("sse_din", "sum"),
                n_series=("serie", "nunique"),
            )
            .reset_index()
        )
    else:
        sums = pd.DataFrame(
            [
                {
                    "sse_red": float(error["sse_red"].sum()),
                    "sse_din": float(error["sse_din"].sum()),
                    "n_series": int(error["serie"].nunique()),
                }
            ]
        )
    if linealidad is not None and not linealidad.empty:
        lin_cols = [c for c in agrupador if c in linealidad.columns]
        lin = (
            linealidad.groupby(lin_cols, dropna=False, sort=True)[["n", "num_lin", "quieto"]]
            .sum()
            .reset_index()
        )
        if lin_cols:
            sums = sums.merge(lin, on=lin_cols, how="left")
        else:
            sums["n"] = float(lin["n"].iloc[0])
            sums["num_lin"] = float(lin["num_lin"].iloc[0])
            sums["quieto"] = float(lin["quieto"].iloc[0])
    else:
        sums["n"] = np.nan
        sums["num_lin"] = np.nan
        sums["quieto"] = np.nan
    observaciones = sums["n"] * sums["n_series"]
    sums["rmse_red"] = np.sqrt(
        np.where(observaciones > 0, sums["sse_red"] / observaciones, np.nan)
    )
    sums["rmse_din"] = np.sqrt(
        np.where(observaciones > 0, sums["sse_din"] / observaciones, np.nan)
    )
    sums["rho"] = [_rho(a, b) for a, b in zip(sums["num_lin"], sums["quieto"])]
    return sums[columnas]


def resumen_curvas(curvas) -> pd.DataFrame:
    """Pregunta 3: inicio, final y razon de `lin`, `num_lin` y `den_lin`.

    `curvas` es la lista de `hp_curvas.json` (o un DataFrame con `historial`),
    ya con las columnas de campana si se quieren distinguir. Devuelve una fila
    por curva y campo, con `epocas`.
    """
    columnas = [
        "ventana",
        "semilla",
        "combo",
        "campana",
        "epocas",
        "campo",
        "inicio",
        "final",
        "razon",
    ]
    if isinstance(curvas, pd.DataFrame):
        filas = curvas.to_dict("records")
    else:
        filas = list(curvas or [])
    out: list[dict] = []
    for curva in filas:
        historial = curva.get("historial") or []
        if not historial:
            continue
        base = {
            "ventana": curva.get("ventana"),
            "semilla": curva.get("semilla"),
            "combo": curva.get("combo"),
            "campana": curva.get("campana"),
            "epocas": len(historial),
        }
        for campo in CAMPOS_LIN:
            if campo not in historial[0]:
                continue
            inicio = float(historial[0][campo])
            final = float(historial[-1][campo])
            out.append(
                {
                    **base,
                    "campo": campo,
                    "inicio": inicio,
                    "final": final,
                    "razon": _razon(final, inicio),
                }
            )
    if not out:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(out)[columnas]


def pendiente_ultimas(historial, campo: str = "lin", n: int = 15) -> float:
    """Pendiente de `campo` contra `epoca` en las ultimas `n` epocas.

    Usa minimos cuadrados sobre las `min(n, len)` ultimas filas; `nan` si hay
    menos de 2 valores finitos o `n < 2`.
    """
    n = int(n)
    if n < 2 or not historial:
        return float("nan")
    ultimas = list(historial)[-n:]
    epocas = []
    valores = []
    for i, fila in enumerate(ultimas):
        if campo not in fila:
            continue
        valor = float(fila[campo])
        if not np.isfinite(valor):
            continue
        epoca = fila.get("epoca", i + 1)
        epocas.append(float(epoca))
        valores.append(valor)
    if len(valores) < 2:
        return float("nan")
    x = np.asarray(epocas, dtype=float)
    y = np.asarray(valores, dtype=float)
    var = float(np.sum((x - x.mean()) ** 2))
    if var == 0:
        return float("nan")
    cov = float(np.sum((x - x.mean()) * (y - y.mean())))
    return float(cov / var)


def valores_cortes(
    historial, campo: str = "lin", cortes: tuple[int, ...] | list[int] = CORTES
) -> dict[int, float]:
    """Valor de `campo` en cada corte presente en `historial`."""
    por_epoca = {
        int(fila.get("epoca", i + 1)): float(fila[campo])
        for i, fila in enumerate(historial or [])
        if campo in fila
    }
    return {int(c): por_epoca[int(c)] for c in cortes if int(c) in por_epoca}


def cambios_entre_cortes(
    historial, campo: str = "lin", cortes: tuple[int, ...] | list[int] = CORTES
) -> dict[int, float]:
    """Diferencia de `campo` entre cortes consecutivos (`c2 - c1`)."""
    valores = valores_cortes(historial, campo=campo, cortes=cortes)
    presentes = sorted(valores)
    return {
        presente: valores[presente] - valores[anterior]
        for anterior, presente in zip(presentes, presentes[1:])
    }


def resumen_pendientes(
    curvas,
    campo: str = "lin",
    n: int = 15,
    cortes: tuple[int, ...] | list[int] = CORTES,
) -> pd.DataFrame:
    """Pregunta 5: pendiente de las ultimas `n` epocas y valor por corte."""
    if isinstance(curvas, pd.DataFrame):
        filas = curvas.to_dict("records")
    else:
        filas = list(curvas or [])
    out: list[dict] = []
    for curva in filas:
        historial = curva.get("historial") or []
        if not historial:
            continue
        valores = valores_cortes(historial, campo=campo, cortes=cortes)
        row = {
            "campana": curva.get("campana"),
            "ventana": curva.get("ventana"),
            "semilla": curva.get("semilla"),
            "combo": curva.get("combo"),
            "epocas": len(historial),
            "pendiente": pendiente_ultimas(historial, campo=campo, n=n),
        }
        for corte in cortes:
            row[f"{campo}_{int(corte)}"] = valores.get(int(corte), float("nan"))
        out.append(row)
    if not out:
        return pd.DataFrame(
            columns=[
                "campana",
                "ventana",
                "semilla",
                "combo",
                "epocas",
                "pendiente",
                *[f"{campo}_{int(c)}" for c in cortes],
            ]
        )
    return pd.DataFrame(out)


def marginales(
    configs: pd.DataFrame,
    hiperparametros: tuple[str, ...] | list[str] = HIPERPARAMETROS,
) -> pd.DataFrame:
    """Efecto marginal de cada hiperparametro en valid y test.

    `configs` trae una fila por candidato de busqueda con `w_lin_factor`,
    `param_r`, `decoder`, `aumentado` (y las columnas extra que se quieran),
    mas `puntaje`/`f1` (valid, 12 ventanas) y `test_rmse_pond`/`test_f1`.
    Devuelve, por hiperparametro y nivel, el promedio de esas 4 metricas.
    """
    columnas = [
        "hiperparametro",
        "nivel",
        "n",
        "valid_rmse_pond",
        "valid_f1",
        "test_rmse_pond",
        "test_f1",
    ]
    if configs.empty:
        return pd.DataFrame(columns=columnas)
    out: list[dict] = []
    for hiper in hiperparametros:
        if hiper not in configs.columns:
            continue
        for nivel, grupo in configs.groupby(hiper, dropna=False, sort=True):
            fila = {
                "hiperparametro": hiper,
                "nivel": nivel.item() if hasattr(nivel, "item") else nivel,
                "n": int(len(grupo)),
            }
            for nombre, columna in (
                ("valid_rmse_pond", "puntaje"),
                ("valid_f1", "f1"),
                ("test_rmse_pond", "test_rmse_pond"),
                ("test_f1", "test_f1"),
            ):
                if columna not in grupo.columns:
                    fila[nombre] = float("nan")
                    continue
                valores = pd.to_numeric(grupo[columna], errors="coerce")
                fila[nombre] = (
                    float(valores.mean()) if valores.notna().any() else float("nan")
                )
            out.append(fila)
    if not out:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(out)[columnas]


def dif_maxima(a, b) -> float:
    """Diferencia maxima absoluta en celdas finitas de ambas tablas/arreglos."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"formas distintas: {arr_a.shape} vs {arr_b.shape}")
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    if not mask.any():
        return float("nan")
    return float(np.max(np.abs(arr_a[mask] - arr_b[mask])))
