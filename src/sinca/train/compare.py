"""Comparacion entre campanas importadas (D23, design 6).

Lee `data/training/<campana>/` ya importado (`campaign.json`, por run
`params.json` y `predictions.parquet`, y `metricas.parquet`) y calcula, por
campana, serie y base:

- `todas`: todas las predicciones de la campana;
- `comunes`: las horas (serie, ventana, tramo y `timestamp`) presentes en
  todas las campanas comparadas.

En las comunes se exige el mismo `y_true`; si difiere, falla. Las metricas son
las 6 de D17+D21 (`valid` = media de las ventanas con filas, `test` y `ref`
sobre todas sus filas), mas el promedio de las 6 series y el `ICAP_zona`, que
se reusan de `aggregate`. Las metricas de `todas` se verifican contra
`metricas.parquet`.

D24: por defecto se excluyen las campanas descartadas (con aviso) y los runs
descartados, segun el `descartes.json` local de cada campana. Con
`incluir_descartes=True` no se filtra nada. Si falta `descartes.json` en la
copia local, se avisa sin excluir nada.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import aggregate, config, descartes, metrics, partition as partitions

TODAS = "todas"
COMUNES = "comunes"
BASES: tuple[str, ...] = (TODAS, COMUNES)

KEYS: tuple[str, ...] = ("serie", "ventana", "tramo", "timestamp")
VALUE_COLUMNS: tuple[str, ...] = ("y_true", "y_pred")
COLUMNS: tuple[str, ...] = (
    "campana",
    "base",
    "serie",
    "ventana",
    "tramo",
    "metrica",
    "valor",
    "n",
)
TRAMOS: tuple[str, ...] = ("valid", "test", "ref")
TOLERANCIA = 1e-6

# Metricas que se tabulan en el `.md`, en orden.
METRICAS_MD: tuple[str, ...] = (
    "rmse_pond",
    "rmse",
    "mae",
    "sesgo",
    "rmse_picos",
    "sesgo_picos",
)
SERIE_LABEL = {aggregate.CAMPANA_SERIES: "promedio"}
EPISODE_METRICS: tuple[str, ...] = (
    "tp",
    "fn",
    "fp",
    "tn",
    "accuracy",
    "recall",
    "precision",
    "f1",
)


class CompareError(RuntimeError):
    """Campana incompleta, menos de dos campanas o `y_true`/metricas distintas."""


ALTERNAS: dict[str, str] = {
    "bc": "predictions_bc.parquet",
    "ridge": "predictions_ridge.parquet",
    "pre": "predictions_pre.parquet",
    "v241": "predictions_v241.parquet",
    "x5": "predictions_x5.parquet",
    "v0": "predictions_v0.parquet",
    "x5v0": "predictions_x5_v0.parquet",
    "x5v241": "predictions_x5_v241.parquet",
}
ALTERNA_SUFFIX = "bc"
ALTERNA_FILE = ALTERNAS[ALTERNA_SUFFIX]


def split_alterna(name: str) -> tuple[str, str | None]:
    """`<campana>@<sufijo>` -> (base, sufijo); sin `@`, (nombre, None).

    Los sufijos validos son los de `ALTERNAS`; otro falla (design 9).
    """
    base, sep, suffix = str(name).partition("@")
    if not sep:
        return str(name), None
    if suffix not in ALTERNAS:
        lista = ", ".join(f"'@{item}'" for item in ALTERNAS)
        raise CompareError(
            f"campana {name}: sufijo '@{suffix}' no valido; se admiten {lista}"
        )
    return base, suffix


class Campaign(NamedTuple):
    campana: str
    predictions: pd.DataFrame
    pollutants: dict[str, str]
    metricas: pd.DataFrame | None
    alterna: bool = False


class Comparison(NamedTuple):
    nombre: str
    tabla: pd.DataFrame
    comunes: int
    campanas: tuple[str, ...]
    avisos: tuple[str, ...] = ()


# --- Carga -------------------------------------------------------------------
def load_descartes(data_dir: str | Path, campana: str) -> tuple[dict, bool]:
    """`descartes.json` local de una campana y si existia el archivo."""
    folder = Path(data_dir) / campana
    if not (folder / descartes.FILE).is_file():
        return descartes.empty(), False
    return descartes.load(folder), True


def load_campaign(
    data_dir: str | Path,
    campana: str,
    doc_descartes: dict | None = None,
    incluir_descartes: bool = False,
    alterna: bool | str | None = False,
    nombre: str | None = None,
) -> Campaign:
    """Predicciones y `metricas.parquet` de una campana importada.

    Sin el flag, los runs descartados no entran en las predicciones. Con
    `alterna` (sufijo de `ALTERNAS` —`bc`, `ridge`, `pre` o `v241`—, o
    `True` = `bc`) lee el archivo de esa salida, no trae `metricas` y la
    campana se llama `nombre`.
    """
    folder = Path(data_dir) / campana
    nombre = str(nombre or campana)
    sufijo = "bc" if alterna is True else (str(alterna) if alterna else None)
    if sufijo is not None and sufijo not in ALTERNAS:
        raise CompareError(f"{nombre}: alterna '{sufijo}' no valida")
    campaign_path = folder / "campaign.json"
    if not campaign_path.is_file():
        raise CompareError(f"falta {campaign_path}: importa la campana primero")
    doc = json.loads(campaign_path.read_text(encoding="utf-8"))
    descartados = (
        set()
        if incluir_descartes or doc_descartes is None
        else descartes.runs_descartados(doc_descartes)
    )

    filename = ALTERNAS[sufijo] if sufijo is not None else "predictions.parquet"
    es_alterna = sufijo is not None
    frames: list[pd.DataFrame] = []
    pollutants: dict[str, str] = {}
    for item in config.series_runs(doc):
        run = str(item.get("run"))
        if run in descartados:
            continue
        path = folder / run / filename
        if not path.is_file():
            if es_alterna:
                raise CompareError(f"{nombre}: falta {filename} en {path}")
            continue
        frame = pd.read_parquet(path)
        frame["serie"] = run
        frames.append(frame)
        params_path = folder / run / "params.json"
        params = (
            json.loads(params_path.read_text(encoding="utf-8"))
            if params_path.is_file()
            else {}
        )
        pollutant = params.get("pollutant") or config.SERIES.get(run, (None, None))[1]
        if pollutant:
            pollutants[run] = str(pollutant)

    if not frames:
        raise CompareError(f"sin {filename} en {folder}")
    predictions = pd.concat(frames, ignore_index=True)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])

    metricas = None
    if not es_alterna:
        metricas_path = folder / "metricas.parquet"
        metricas = pd.read_parquet(metricas_path) if metricas_path.is_file() else None
    return Campaign(
        campana=nombre,
        predictions=predictions[list(KEYS) + list(VALUE_COLUMNS)].reset_index(drop=True),
        pollutants=pollutants,
        metricas=metricas,
        alterna=es_alterna,
    )


# --- Horas comunes -----------------------------------------------------------
def _key_index(predictions: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(predictions[list(KEYS)])


def common_keys(campaigns: list[Campaign]) -> pd.MultiIndex:
    """Interseccion de claves (serie, ventana, tramo y `timestamp`)."""
    index: pd.MultiIndex | None = None
    for campaign in campaigns:
        current = _key_index(campaign.predictions)
        index = current if index is None else index.intersection(current)
    return index if index is not None else pd.MultiIndex.from_tuples([], names=list(KEYS))


def common_predictions(campaign: Campaign, keys: pd.MultiIndex) -> pd.DataFrame:
    """Predicciones de la campana restringidas a las horas comunes."""
    mask = _key_index(campaign.predictions).isin(keys)
    return campaign.predictions[mask].reset_index(drop=True)


def check_target(campaigns: list[Campaign], keys: pd.MultiIndex) -> None:
    """Falla si el `y_true` difiere en una hora comun."""
    if not campaigns:
        return
    base = common_predictions(campaigns[0], keys).set_index(list(KEYS))["y_true"]
    for campaign in campaigns[1:]:
        other = common_predictions(campaign, keys).set_index(list(KEYS))["y_true"]
        shared = base.index.intersection(other.index)
        left = base.loc[shared].to_numpy(dtype=float)
        right = other.loc[shared].to_numpy(dtype=float)
        differing = ~np.isclose(left, right, rtol=0.0, atol=TOLERANCIA, equal_nan=True)
        if differing.any():
            key = shared[int(np.flatnonzero(differing)[0])]
            raise CompareError(
                f"y_true distinto en {campaign.campana} frente a {campaigns[0].campana}: {key}"
            )


# --- Metricas por campana y base ---------------------------------------------
def _row(campana, base, serie, ventana, tramo, metrica, valor, n) -> dict:
    if valor is None or pd.isna(valor):
        valor = float("nan")
    else:
        valor = float(valor)
    return {
        "campana": campana,
        "base": base,
        "serie": serie,
        "ventana": ventana,
        "tramo": tramo,
        "metrica": metrica,
        "valor": valor,
        "n": int(n or 0),
    }


def _ref_block(test: pd.DataFrame) -> pd.DataFrame:
    if test.empty:
        return test
    stamps = pd.DatetimeIndex(test["timestamp"])
    if stamps.tz is None:
        stamps = stamps.tz_localize(partitions.TZ)
    ini = pd.Timestamp(partitions.REF_INI, tz=partitions.TZ)
    fin = pd.Timestamp(partitions.REF_FIN, tz=partitions.TZ)
    return test[(stamps >= ini) & (stamps <= fin)]


def serie_rows(
    campana: str, base: str, predictions: pd.DataFrame, serie: str, pollutant: str
) -> list[dict]:
    """Filas de una serie: cada ventana valid, su `media`, `test` y `ref`."""
    work = predictions[predictions["serie"] == serie]
    rows: list[dict] = []

    media: dict[str, list[float]] = {}
    for ventana, block in work[work["tramo"] == "valid"].groupby("ventana", sort=False):
        values = metrics.evaluate(block["y_true"], block["y_pred"], pollutant)
        for name, (value, n) in values.items():
            rows.append(_row(campana, base, serie, ventana, "valid", name, value, n))
            if not pd.isna(value):
                media.setdefault(name, []).append(float(value))
    for name, values in media.items():
        rows.append(
            _row(
                campana,
                base,
                serie,
                aggregate.MEDIA,
                "valid",
                name,
                float(np.mean(values)),
                len(values),
            )
        )

    test = work[work["tramo"] == "test"]
    for tramo, block in (("test", test), ("ref", _ref_block(test))):
        values = metrics.evaluate(block["y_true"], block["y_pred"], pollutant)
        for name, (value, n) in values.items():
            rows.append(
                _row(
                    campana,
                    base,
                    serie,
                    aggregate.TEST_WINDOW,
                    tramo,
                    name,
                    value,
                    n,
                )
            )
    return rows


def campaign_rows(
    campana: str, base: str, predictions: pd.DataFrame, pollutants: dict[str, str]
) -> list[dict]:
    """Tabla larga de una campana y base (metricas, promedio e `ICAP_zona`)."""
    rows: list[dict] = []
    per_serie: dict[str, list[dict]] = {}
    for serie in config.ALL_SERIES:
        pollutant = pollutants.get(serie)
        if pollutant is None:
            continue
        item = serie_rows(campana, base, predictions, serie, pollutant)
        per_serie[serie] = item
        rows.extend(item)

    average, _ = aggregate.campaign_rows(campana, per_serie)
    rows.extend(average)

    per = {
        serie: (
            predictions[predictions["serie"] == serie][
                ["ventana", "tramo", "timestamp", *VALUE_COLUMNS]
            ],
            pollutant,
        )
        for serie, pollutant in pollutants.items()
    }
    rows.extend(aggregate.icap_rows(campana, per))
    return [{**row, "base": base} for row in rows]


# --- Chequeo contra metricas.parquet -----------------------------------------
def _same_value(left, right) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    return abs(float(left) - float(right)) <= TOLERANCIA * max(1.0, abs(float(right)))


def check_metricas(campaign: Campaign, rows: list[dict]) -> None:
    """Las filas de `todas` deben coincidir con `metricas.parquet`."""
    if campaign.metricas is None:
        raise CompareError(f"falta metricas.parquet en {campaign.campana}: importala primero")
    stored = campaign.metricas.assign(
        serie=campaign.metricas["serie"].astype(str),
        ventana=campaign.metricas["ventana"].astype(str),
        tramo=campaign.metricas["tramo"].astype(str),
        metrica=campaign.metricas["metrica"].astype(str),
    ).set_index(["serie", "ventana", "tramo", "metrica"])

    for row in rows:
        if row["ventana"] not in (aggregate.MEDIA, aggregate.TEST_WINDOW):
            continue
        key = (row["serie"], row["ventana"], row["tramo"], row["metrica"])
        if key not in stored.index:
            continue
        item = stored.loc[key]
        if isinstance(item, pd.DataFrame):
            item = item.iloc[0]
        if not _same_value(item["valor"], row["valor"]) or int(item["n"]) != int(row["n"]):
            raise CompareError(
                f"{campaign.campana}: {row['serie']} {row['metrica']} "
                f"{row['ventana']}/{row['tramo']} no coincide con metricas.parquet "
                f"(guardado {item['valor']} n={int(item['n'])}, "
                f"recalculado {row['valor']} n={row['n']})"
            )


# --- Construccion ------------------------------------------------------------
def build(
    campanas, data_dir: str | Path, nombre: str, incluir_descartes: bool = False
) -> Comparison:
    """Compara 2 o mas campanas importadas; devuelve la tabla larga.

    Sin `incluir_descartes`, excluye las campanas descartadas (con aviso) y los
    runs descartados. Si falta `descartes.json` local, avisa y no excluye.
    """
    campanas = [str(name) for name in campanas]
    if len(set(campanas)) < 2:
        raise CompareError("se necesitan 2 o mas campanas distintas")

    avisos: list[str] = []
    seleccion: list[tuple[str, str, str | None, dict]] = []
    for name in campanas:
        base, alterna = split_alterna(name)
        doc_descartes, existe = load_descartes(data_dir, base)
        if not existe and not incluir_descartes:
            avisos.append(
                f"{base}: falta {descartes.FILE} en la copia local; "
                f"corre scripts/import_run.py {base}"
            )
        if not incluir_descartes and descartes.campana_descartada(doc_descartes):
            avisos.append(f"{name} descartada: queda fuera de la comparacion")
            continue
        seleccion.append((name, base, alterna, doc_descartes))

    if len(seleccion) < 2:
        raise CompareError(
            "se necesitan 2 o mas campanas sin descartar; usa --incluir-descartes"
        )

    campaigns = [
        load_campaign(
            data_dir, base, doc_descartes, incluir_descartes, alterna=alterna,
            nombre=name,
        )
        for name, base, alterna, doc_descartes in seleccion
    ]
    keys = common_keys(campaigns)
    check_target(campaigns, keys)

    rows: list[dict] = []
    for campaign in campaigns:
        todas = campaign_rows(campaign.campana, TODAS, campaign.predictions, campaign.pollutants)
        if not campaign.alterna:
            check_metricas(campaign, todas)
        rows.extend(todas)
        rows.extend(
            campaign_rows(
                campaign.campana,
                COMUNES,
                common_predictions(campaign, keys),
                campaign.pollutants,
            )
        )

    table = pd.DataFrame(rows, columns=list(COLUMNS))
    if table.empty:
        table = table.astype({"valor": float, "n": int})
    return Comparison(
        nombre=str(nombre),
        tabla=table,
        comunes=int(len(keys)),
        campanas=tuple(name for name, _, _, _ in seleccion),
        avisos=tuple(avisos),
    )


# --- Tabla resumen -----------------------------------------------------------
def _index(table: pd.DataFrame) -> dict[tuple, tuple[float, int]]:
    values: dict[tuple, tuple[float, int]] = {}
    for row in table.itertuples(index=False):
        key = (row.campana, row.base, row.serie, row.ventana, row.tramo, row.metrica)
        values[key] = (row.valor, int(row.n))
    return values


def _fmt(value, n: int, show_n: bool = False) -> str:
    if value is None or pd.isna(value):
        return "-"
    text = f"{float(value):.2f}"
    if show_n:
        text += f" ({n})"
    return text


def _table(headers: list[str], rows: list[tuple[str, list[str]]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for label, cells in rows:
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return lines


def _ventana(serie: str, tramo: str) -> str:
    """Ventana de la fila en la tabla: el promedio usa `media` en los tres tramos."""
    if serie == aggregate.CAMPANA_SERIES:
        return aggregate.MEDIA
    return aggregate.MEDIA if tramo == "valid" else aggregate.TEST_WINDOW


def _metric_block(
    index: dict[tuple, tuple[float, int]],
    campanas: tuple[str, ...],
    metrica: str,
    base: str,
) -> list[str]:
    headers = ["serie"] + [f"{name} {tramo}" for name in campanas for tramo in TRAMOS]
    show_n = metrica in metrics.PEAK_METRICS
    rows: list[tuple[str, list[str]]] = []
    for serie in [*config.ALL_SERIES, aggregate.CAMPANA_SERIES]:
        cells: list[str] = []
        for name in campanas:
            for tramo in TRAMOS:
                ventana = _ventana(serie, tramo)
                value, n = index.get((name, base, serie, ventana, tramo, metrica), (float("nan"), 0))
                cells.append(_fmt(value, n, show_n))
        rows.append((SERIE_LABEL.get(serie, serie), cells))
    return [f"**{base.capitalize()}**", "", *_table(headers, rows), ""]


def _icap_block(
    index: dict[tuple, tuple[float, int]],
    campanas: tuple[str, ...],
    base: str,
    metrica: str,
) -> list[str]:
    headers = ["tramo"] + list(campanas)
    rows: list[tuple[str, list[str]]] = []
    for tramo in TRAMOS:
        ventana = aggregate.MEDIA if tramo == "valid" else aggregate.TEST_WINDOW
        cells = [
            _fmt(
                *index.get(
                    (name, base, aggregate.ICAP_SERIES, ventana, tramo, metrica),
                    (float("nan"), 0),
                )
            )
            for name in campanas
        ]
        rows.append((tramo, cells))
    return [f"**{base.capitalize()}**", "", *_table(headers, rows), ""]


def _episode_block(
    index: dict[tuple, tuple[float, int]],
    campanas: tuple[str, ...],
    base: str,
) -> list[str]:
    """Matriz de confusion y metricas de episodios por dia, por campana y tramo."""
    headers = ["tramo"] + [
        "tp",
        "fn",
        "fp",
        "tn",
        "accuracy",
        "recall",
        "precision",
        "f1",
    ]
    rows: list[tuple[str, list[str]]] = []
    for name in campanas:
        for tramo in TRAMOS:
            ventana = aggregate.TOTAL if tramo == "valid" else aggregate.TEST_WINDOW
            cells = [
                _fmt(
                    *index.get(
                        (name, base, aggregate.ICAP_SERIES, ventana, tramo, metrica),
                        (float("nan"), 0),
                    )
                )
                for metrica in EPISODE_METRICS
            ]
            rows.append((f"{name} {tramo}", cells))
    return [f"**{base.capitalize()}**", "", *_table(headers, rows), ""]


def render(comparison: Comparison) -> str:
    """Markdown con una tabla por metrica y otra de `ICAP_zona`."""
    index = _index(comparison.tabla)
    lines = [
        f"# Comparacion {comparison.nombre}",
        "",
        f"- Campanas: {', '.join(comparison.campanas)}",
        f"- Horas comunes: {comparison.comunes} filas (serie, ventana, tramo y timestamp)",
        "- `todas`: todas las filas de cada campana. `comunes`: la interseccion de todas.",
        "- `valid`: media de las 36 ventanas con filas; `test` y `ref`: sobre todas sus filas.",
        "- En las metricas de picos, el parentesis es el `n` (horas con pico en `valid`, filas en `test`/`ref`).",
        "- Las metricas de `todas` se verificaron contra `metricas.parquet`.",
        "",
    ]
    for metrica in METRICAS_MD:
        lines.append(f"## {metrica}")
        lines.append("")
        for base in BASES:
            lines.extend(_metric_block(index, comparison.campanas, metrica, base))

    lines.append("## ICAP_zona")
    lines.append("")
    lines.append("### rmse horario")
    lines.append("")
    for base in BASES:
        lines.extend(_icap_block(index, comparison.campanas, base, "rmse"))
    lines.append("### clasificación por día")
    lines.append("")
    lines.append(
        "Matriz de confusión de días con `ICAP_zona > 100`: "
        "`tp`, `fn`, `fp`, `tn` y `accuracy` cuentan el total de días."
    )
    lines.append("")
    for base in BASES:
        lines.extend(_episode_block(index, comparison.campanas, base))

    return "\n".join(lines).rstrip() + "\n"


def save(comparison: Comparison, out_dir: str | Path) -> dict[str, Path]:
    """Escribe `<nombre>.md` y `<nombre>.parquet` en `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / f"{comparison.nombre}.md"
    parquet_path = out / f"{comparison.nombre}.parquet"
    md_path.write_text(render(comparison), encoding="utf-8")
    comparison.tabla.to_parquet(parquet_path, index=False)
    return {"md": md_path, "parquet": parquet_path}
