"""Sesgo por nivel de concentración (design 5).

Puro y sin streamlit: recibe las predicciones por campaña de
`dashboard/models.py` (`serie, ventana, tramo, timestamp, y_true, y_pred`) y
reparte cada hora en 5 niveles según `100 × y_true / umbral`, con el umbral de
`metrics.icap_threshold` (MP2.5 50, MP10 150):

    `[0, 25)`, `[25, 50)`, `[50, 100)`, `[100, 150)` y `[150, ∞)`.

Por serie, campaña, tramo (`valid` con sus ventanas juntas, `test` y `ref`) y
nivel calcula `n` horas, `sesgo` = media(ŷ − y) en µg/m³ y
`sesgo_pct` = Σ(ŷ − y) / Σy × 100. El valor de la tabla es la media de las
series con valor; `series` es esa cantidad (`x (k/6)` de D25). Un nivel sin
horas queda con `valor` vacío y `n = 0`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...train import config, metrics, partition as partitions

TRAMOS: tuple[str, ...] = ("valid", "test", "ref")
NIVELES: tuple[str, ...] = ("0–25", "25–50", "50–100", "100–150", "≥150")
# Límites inferiores del porcentaje del umbral; el primero es el 0.
LIMITES: tuple[float, ...] = (0.0, 25.0, 50.0, 100.0, 150.0)
METRICAS: tuple[str, ...] = ("sesgo", "sesgo_pct")
COLUMNS: tuple[str, ...] = (
    "campana",
    "tramo",
    "nivel",
    "metrica",
    "valor",
    "n",
    "series",
)


def nivel(valor, pollutant: str) -> int:
    """Índice del nivel de una concentración (0 a 4); −1 si no es finita.

    `nivel = 100 × valor / umbral`; los bordes abren el nivel siguiente.
    """
    valor = float(valor)
    if not np.isfinite(valor):
        return -1
    porcentaje = 100.0 * valor / metrics.icap_threshold(pollutant)
    return int(np.searchsorted(LIMITES, porcentaje, side="right") - 1)


def niveles(valores, pollutant: str) -> np.ndarray:
    """Índice de nivel de cada concentración (vector de enteros)."""
    return np.array([nivel(valor, pollutant) for valor in valores], dtype=int)


def _ref_block(block: pd.DataFrame) -> pd.DataFrame:
    if block.empty:
        return block
    stamps = pd.DatetimeIndex(block["timestamp"])
    if stamps.tz is None:
        stamps = stamps.tz_localize(partitions.TZ)
    ini = pd.Timestamp(partitions.REF_INI, tz=partitions.TZ)
    fin = pd.Timestamp(partitions.REF_FIN, tz=partitions.TZ)
    return block[(stamps >= ini) & (stamps <= fin)]


def _tramo_block(frame: pd.DataFrame, tramo: str) -> pd.DataFrame:
    if tramo == "valid":
        return frame[frame["tramo"] == "valid"]
    block = frame[frame["tramo"] == "test"]
    return block if tramo == "test" else _ref_block(block)


def _serie_metricas(block: pd.DataFrame, serie: str) -> dict[int, tuple[int, float, float]]:
    """Por nivel: `(n, sesgo, sesgo_pct)` de una serie en el tramo."""
    pollutant = config.SERIES[serie][1]
    y = pd.to_numeric(block["y_true"], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(block["y_pred"], errors="coerce").to_numpy(dtype=float)
    keep = ~(np.isnan(y) | np.isnan(pred))
    y, pred = y[keep], pred[keep]
    if y.size == 0:
        return {}
    indices = niveles(y, pollutant)
    out: dict[int, tuple[int, float, float]] = {}
    for index in range(len(NIVELES)):
        mask = indices == index
        n = int(mask.sum())
        if not n:
            continue
        suma = float(np.sum(pred[mask] - y[mask]))
        total = float(np.sum(y[mask]))
        out[index] = (n, suma / n, suma / total * 100.0 if total else float("nan"))
    return out


def tabla(por_campana: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Filas `campana, tramo, nivel, metrica, valor, n, series` de la selección."""
    rows: list[dict] = []
    for campana, frame in por_campana.items():
        for tramo in TRAMOS:
            block = _tramo_block(frame, tramo)
            acumulado = {
                (index, metrica): {"valores": [], "n": 0}
                for index in range(len(NIVELES))
                for metrica in METRICAS
            }
            for serie in config.ALL_SERIES:
                sub = block[block["serie"] == serie]
                if sub.empty:
                    continue
                for index, (n, sesgo, sesgo_pct) in _serie_metricas(sub, serie).items():
                    acumulado[(index, "sesgo")]["valores"].append(sesgo)
                    acumulado[(index, "sesgo")]["n"] += n
                    if not pd.isna(sesgo_pct):
                        acumulado[(index, "sesgo_pct")]["valores"].append(sesgo_pct)
                        acumulado[(index, "sesgo_pct")]["n"] += n
            for index, nombre in enumerate(NIVELES):
                for metrica in METRICAS:
                    item = acumulado[(index, metrica)]
                    valores = item["valores"]
                    rows.append(
                        {
                            "campana": str(campana),
                            "tramo": tramo,
                            "nivel": nombre,
                            "metrica": metrica,
                            "valor": float(np.mean(valores)) if valores else float("nan"),
                            "n": int(item["n"]),
                            "series": len(valores),
                        }
                    )
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    if frame.empty:
        frame = frame.astype({"valor": float, "n": int, "series": int})
    return frame
