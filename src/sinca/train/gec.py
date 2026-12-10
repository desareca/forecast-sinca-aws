"""Reparto GEC / fuera de GEC de campanas importadas (design 9, D23).

Sobre las horas comunes de las campanas comparadas (`compare.common_keys`),
cada fila se asigna a GEC (`GEC_START` a `GEC_END` por hora local del
`timestamp`) o fuera de GEC. Por campana, zona y tramo (`valid` con las 36
ventanas juntas, `test` y `ref`) entrega `rmse_pond`, `rmse`, `sesgo`,
`rmse_picos` y `sesgo_picos` (media de las series con valor; `n` = series) y la
clasificacion del `ICAP_zona` por dia: `tp`, `fp`, `fn`, `tn`, `dias` y `f1`.
Las campanas se pueden pedir como `<campana>@bc`, `<campana>@ridge` o
`<campana>@pre` (salida alterna).

No toca `metricas.parquet`; la salida es `data/comparacion/<nombre>-gec.md` y
`.parquet`.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..features.build import GEC_END, GEC_START
from . import aggregate, compare, config, metrics, partition as partitions

ZONA_GEC = "gec"
ZONA_FUERA = "fuera"
ZONAS: tuple[str, ...] = (ZONA_GEC, ZONA_FUERA)
TRAMOS: tuple[str, ...] = compare.TRAMOS
METRICAS_SERIE: tuple[str, ...] = (
    "rmse_pond",
    "rmse",
    "sesgo",
    "rmse_picos",
    "sesgo_picos",
)
METRICAS_EPISODIO: tuple[str, ...] = ("tp", "fp", "fn", "tn", "dias", "f1")
COLUMNS: tuple[str, ...] = ("campana", "zona", "tramo", "metrica", "valor", "n")

_ZONA_ORDER = {zona: index for index, zona in enumerate(ZONAS)}
_TRAMO_ORDER = {tramo: index for index, tramo in enumerate(TRAMOS)}
_METRICA_ORDER = {
    metrica: index
    for index, metrica in enumerate((*METRICAS_SERIE, *METRICAS_EPISODIO))
}


class Split(NamedTuple):
    nombre: str
    tabla: pd.DataFrame
    comunes: int
    campanas: tuple[str, ...]
    avisos: tuple[str, ...] = ()


# --- Zona --------------------------------------------------------------------
def zone_mask(timestamps) -> np.ndarray:
    """Mascara GEC: mes y dia local dentro de `GEC_START`/`GEC_END`."""
    index = pd.DatetimeIndex(timestamps)
    if index.tz is None:
        index = index.tz_localize(partitions.TZ)
    local = index.tz_convert(partitions.TZ)
    month_day = local.month * 100 + local.day
    ini = GEC_START[0] * 100 + GEC_START[1]
    fin = GEC_END[0] * 100 + GEC_END[1]
    return np.asarray((month_day >= ini) & (month_day <= fin))


def _ref_block(block: pd.DataFrame) -> pd.DataFrame:
    if block.empty:
        return block
    stamps = pd.DatetimeIndex(block["timestamp"])
    if stamps.tz is None:
        stamps = stamps.tz_localize(partitions.TZ)
    ini = pd.Timestamp(partitions.REF_INI, tz=partitions.TZ)
    fin = pd.Timestamp(partitions.REF_FIN, tz=partitions.TZ)
    return block[(stamps >= ini) & (stamps <= fin)]


def _tramo_block(work: pd.DataFrame, tramo: str) -> pd.DataFrame:
    if tramo == "valid":
        return work[work["tramo"] == "valid"]
    if tramo == "test":
        return work[work["tramo"] == "test"]
    return _ref_block(work[work["tramo"] == "test"])


# --- Filas -------------------------------------------------------------------
def _row(campana, zona, tramo, metrica, valor, n) -> dict:
    if valor is None or pd.isna(valor):
        valor = float("nan")
    else:
        valor = float(valor)
    return {
        "campana": campana,
        "zona": zona,
        "tramo": tramo,
        "metrica": metrica,
        "valor": valor,
        "n": int(n or 0),
    }


def _serie_rows(campana, zona, tramo, block, pollutants) -> list[dict]:
    """`rmse_pond` y `rmse`: media de las series con valor en la zona y tramo."""
    values: dict[str, list[float]] = {metrica: [] for metrica in METRICAS_SERIE}
    for serie, group in block.groupby("serie", sort=False):
        pollutant = pollutants.get(serie)
        if pollutant is None:
            continue
        result = metrics.evaluate(group["y_true"], group["y_pred"], pollutant)
        for metrica in METRICAS_SERIE:
            value, _ = result[metrica]
            if not pd.isna(value):
                values[metrica].append(float(value))
    return [
        _row(campana, zona, tramo, metrica, float(np.mean(items)), len(items))
        for metrica, items in values.items()
        if items
    ]


def _episode_rows(campana, zona, tramo, block, pollutants) -> list[dict]:
    """Clasificacion por dia del `ICAP_zona` con las horas de la zona y tramo."""
    per_serie = {
        serie: (
            block[block["serie"] == serie][
                ["ventana", "tramo", "timestamp", "y_true", "y_pred"]
            ],
            pollutants[serie],
        )
        for serie in config.ALL_SERIES
        if serie in pollutants
    }
    zonas = aggregate.zone_frame(per_serie) if len(per_serie) == len(config.ALL_SERIES) else pd.DataFrame()
    tp, fp, fn, tn = aggregate.episode_counts(zonas)
    total = tp + fp + fn + tn
    rows = [
        _row(campana, zona, tramo, metrica, value, total)
        for metrica, value in (
            ("tp", tp),
            ("fp", fp),
            ("fn", fn),
            ("tn", tn),
            ("dias", total),
        )
    ]
    denominator = 2 * tp + fp + fn
    rows.append(
        _row(
            campana,
            zona,
            tramo,
            "f1",
            2 * tp / denominator if denominator else float("nan"),
            denominator,
        )
    )
    return rows


def campaign_rows(campana: str, predictions: pd.DataFrame, pollutants: dict[str, str]) -> list[dict]:
    """Filas de una campana: por zona y tramo (`valid` junto, `test`, `ref`)."""
    work = predictions.copy()
    work["zona"] = np.where(zone_mask(work["timestamp"]), ZONA_GEC, ZONA_FUERA)
    rows: list[dict] = []
    for zona in ZONAS:
        zblock = work[work["zona"] == zona]
        for tramo in TRAMOS:
            block = _tramo_block(zblock, tramo)
            rows.extend(_serie_rows(campana, zona, tramo, block, pollutants))
            rows.extend(_episode_rows(campana, zona, tramo, block, pollutants))
    return rows


# --- Construccion ------------------------------------------------------------
def build(
    campanas, data_dir: str | Path, nombre: str, incluir_descartes: bool = False
) -> Split:
    """Parte 1 o mas campanas importadas en GEC y fuera de GEC."""
    campanas = [str(name) for name in campanas]
    if not campanas:
        raise compare.CompareError("se necesita al menos una campana")

    avisos: list[str] = []
    seleccion: list[tuple[str, str, str | None, dict]] = []
    for name in campanas:
        base, alterna = compare.split_alterna(name)
        doc_descartes, existe = compare.load_descartes(data_dir, base)
        if not existe and not incluir_descartes:
            avisos.append(
                f"{base}: falta descartes.json en la copia local; "
                f"corre scripts/import_run.py {base}"
            )
        if not incluir_descartes and compare.descartes.campana_descartada(doc_descartes):
            avisos.append(f"{name} descartada: queda fuera del reparto")
            continue
        seleccion.append((name, base, alterna, doc_descartes))

    if not seleccion:
        raise compare.CompareError("no quedan campanas sin descartar; usa --incluir-descartes")

    campaigns = [
        compare.load_campaign(
            data_dir, base, doc_descartes, incluir_descartes, alterna=alterna,
            nombre=name,
        )
        for name, base, alterna, doc_descartes in seleccion
    ]
    keys = compare.common_keys(campaigns)
    compare.check_target(campaigns, keys)

    rows: list[dict] = []
    for campaign in campaigns:
        rows.extend(
            campaign_rows(
                campaign.campana,
                compare.common_predictions(campaign, keys),
                campaign.pollutants,
            )
        )

    table = pd.DataFrame(rows, columns=list(COLUMNS))
    if table.empty:
        table = table.astype({"valor": float, "n": int})
    return Split(
        nombre=str(nombre),
        tabla=_sorted(table, [name for name, _, _, _ in seleccion]),
        comunes=int(len(keys)),
        campanas=tuple(name for name, _, _, _ in seleccion),
        avisos=tuple(avisos),
    )


def _sorted(table: pd.DataFrame, campanas: list[str]) -> pd.DataFrame:
    if table.empty:
        return table.reset_index(drop=True)[list(COLUMNS)]
    order = {name: index for index, name in enumerate(campanas)}
    work = table.assign(
        _campana=table["campana"].map(lambda value: order.get(value, 99)),
        _zona=table["zona"].map(lambda value: _ZONA_ORDER.get(value, 9)),
        _tramo=table["tramo"].map(lambda value: _TRAMO_ORDER.get(value, 9)),
        _metrica=table["metrica"].map(lambda value: _METRICA_ORDER.get(value, 99)),
    )
    work = work.sort_values(["_campana", "_zona", "_tramo", "_metrica"])
    return work.drop(columns=["_campana", "_zona", "_tramo", "_metrica"]).reset_index(drop=True)[
        list(COLUMNS)
    ]


# --- Tabla resumen -----------------------------------------------------------
def _fmt(value, n: int = 0) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.2f}"


def _table(headers: list[str], rows: list[tuple[str, list[str]]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for label, cells in rows:
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return lines


def _index(table: pd.DataFrame) -> dict[tuple, tuple[float, int]]:
    return {
        (row.campana, row.zona, row.tramo, row.metrica): (row.valor, int(row.n))
        for row in table.itertuples(index=False)
    }


def _serie_block(
    index: dict[tuple, tuple[float, int]], campanas: tuple[str, ...], metrica: str, zona: str
) -> list[str]:
    headers = ["tramo"] + list(campanas)
    rows = [
        (
            tramo,
            [_fmt(*index.get((name, zona, tramo, metrica), (float("nan"), 0))) for name in campanas],
        )
        for tramo in TRAMOS
    ]
    return [f"**{'GEC' if zona == ZONA_GEC else 'Fuera de GEC'}**", "", *_table(headers, rows), ""]


def _episode_block(
    index: dict[tuple, tuple[float, int]], campanas: tuple[str, ...], zona: str
) -> list[str]:
    headers = ["campana", "tramo", *METRICAS_EPISODIO]
    rows: list[tuple[str, list[str]]] = []
    for name in campanas:
        for tramo in TRAMOS:
            cells = [
                _fmt(*index.get((name, zona, tramo, metrica), (float("nan"), 0)))
                for metrica in METRICAS_EPISODIO
            ]
            rows.append((f"{name} {tramo}", cells))
    return [f"**{'GEC' if zona == ZONA_GEC else 'Fuera de GEC'}**", "", *_table(headers, rows), ""]


def render(split: Split) -> str:
    """Markdown con las metricas por serie y la clasificacion por zona."""
    index = _index(split.tabla)
    lines = [
        f"# Reparto GEC {split.nombre}",
        "",
        f"- Campanas: {', '.join(split.campanas)}",
        f"- Horas comunes: {split.comunes} filas (serie, ventana, tramo y timestamp)",
        "- GEC: 1 abr a 15 sep por la hora local del `timestamp`; fuera: el resto.",
        "- `valid`: las 36 ventanas juntas; `test` y `ref`: todas sus filas.",
        "- Metricas por serie: media de las series con valor; una zona sin picos no escribe valor.",
        "- `dias`: dias con hora 23:00 local en la zona.",
        "",
    ]
    for metrica in METRICAS_SERIE:
        lines.append(f"## {metrica}")
        lines.append("")
        for zona in ZONAS:
            lines.extend(_serie_block(index, split.campanas, metrica, zona))
    lines.append("## ICAP_zona")
    lines.append("")
    lines.append(
        "Clasificacion por dia con `ICAP_zona > 100`: `tp`, `fn`, `fp`, `tn` y "
        "`dias` cuentan el total de dias. `f1` sin denominador queda nulo."
    )
    lines.append("")
    for zona in ZONAS:
        lines.extend(_episode_block(index, split.campanas, zona))
    return "\n".join(lines).rstrip() + "\n"


def save(split: Split, out_dir: str | Path) -> dict[str, Path]:
    """Escribe `<nombre>-gec.md` y `<nombre>-gec.parquet` en `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / f"{split.nombre}-gec.md"
    parquet_path = out / f"{split.nombre}-gec.parquet"
    md_path.write_text(render(split), encoding="utf-8")
    split.tabla.to_parquet(parquet_path, index=False)
    return {"md": md_path, "parquet": parquet_path}
