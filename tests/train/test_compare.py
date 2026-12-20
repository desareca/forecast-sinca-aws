"""Tests de `sinca.train.compare` y del script de comparacion (design 6)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import aggregate, compare, config, metrics, partition as partitions
from sinca.train.config import ALL_SERIES

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"

# (ventana, tramo, timestamp, y_true, y_pred)
BASE_ROWS: list[tuple[str, str, str, float, float]] = [
    ("2023-01", "valid", "2023-01-10 00:00", 10.0, 12.0),
    ("2023-01", "valid", "2023-01-10 01:00", 10.0, 8.0),
    ("2023-02", "valid", "2023-02-10 00:00", 10.0, 10.0),
    ("2023-02", "valid", "2023-02-10 01:00", 10.0, 10.0),
    ("test", "test", "2026-02-10 00:00", 20.0, 25.0),
    ("test", "test", "2026-08-10 00:00", 40.0, 30.0),
]
HOUR = 2  # indice de la columna timestamp en BASE_ROWS


def _frame(rows=BASE_ROWS) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["ventana", "tramo", "timestamp", "y_true", "y_pred"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).dt.tz_localize(TZ)
    return frame


def _metrics_doc(nombre: str, serie: str, frame: pd.DataFrame, pollutant: str) -> dict:
    """`metrics.json` como lo escribe el runner: una fila por tramo de la tabla."""
    rows: list[dict] = []
    for item in partitions.partition_table().itertuples(index=False):
        mask = (frame["timestamp"] >= item.ini) & (frame["timestamp"] <= item.fin)
        values = metrics.evaluate(
            frame.loc[mask, "y_true"], frame.loc[mask, "y_pred"], pollutant
        )
        for name, (value, n) in values.items():
            rows.append(
                {
                    "ventana": item.ventana,
                    "tramo": item.tramo,
                    "metrica": name,
                    "valor": None if pd.isna(value) else float(value),
                    "n": int(n),
                }
            )
    return {"campana": nombre, "serie": serie, "modelo": "persistencia", "metricas": rows}


def _write_campaign(
    root: Path,
    nombre: str,
    frames: dict[str, pd.DataFrame],
    series=None,
    alterna: float | None = None,
) -> Path:
    """Campana importada: campaign.json, por run params/predictions y metricas.parquet.

    Con `alterna`, escribe tambien `predictions_bc.parquet` con `y_pred` sumado
    `alterna` (la salida con correccion).
    """
    folder = Path(root) / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "modelo": "persistencia",
                "params": {},
                "series": "todas" if series is None else series,
            }
        ),
        encoding="utf-8",
    )
    runs: dict[str, aggregate.RunData] = {}
    for serie, frame in frames.items():
        pollutant = "pm25" if serie.startswith("pm25") else "pm10"
        run = folder / serie
        run.mkdir()
        frame[["ventana", "tramo", "timestamp", "y_true", "y_pred"]].to_parquet(
            run / "predictions.parquet", index=False
        )
        if alterna is not None:
            bc = frame[["ventana", "tramo", "timestamp", "y_true", "y_pred"]].copy()
            bc["y_pred"] = bc["y_pred"] + alterna
            bc.to_parquet(run / "predictions_bc.parquet", index=False)
        (run / "params.json").write_text(
            json.dumps(
                {
                    "campana": nombre,
                    "serie": serie,
                    "pollutant": pollutant,
                    "modelo": "persistencia",
                    "params": {},
                }
            ),
            encoding="utf-8",
        )
        runs[serie] = aggregate.RunData(
            metricas=_metrics_doc(nombre, serie, frame, pollutant),
            pollutant=pollutant,
            predictions=frame,
        )
    aggregate.build(nombre, runs).tabla.to_parquet(folder / "metricas.parquet", index=False)
    return folder


def _frames(drop=()) -> dict[str, pd.DataFrame]:
    rows = [row for row in BASE_ROWS if row[HOUR] not in drop]
    return {serie: _frame(rows) for serie in ALL_SERIES}


def _write_alterna(folder: Path, sufijo: str, delta: float) -> None:
    """Escribe `predictions_<sufijo>.parquet` con `y_pred` sumado `delta`."""
    for item in config.series_runs(json.loads((folder / "campaign.json").read_text("utf-8"))):
        run = folder / str(item.get("run"))
        frame = pd.read_parquet(run / "predictions.parquet")
        frame["y_pred"] = frame["y_pred"] + delta
        frame.to_parquet(run / compare.ALTERNAS[sufijo], index=False)


def _write_descartes(folder: Path, campana: bool = False, runs=()) -> Path:
    fecha = "2026-11-28T12:00:00"
    (folder / "descartes.json").write_text(
        json.dumps(
            {
                "campana": {"motivo": "timeout", "fecha": fecha} if campana else None,
                "runs": {run: {"motivo": "timeout", "fecha": fecha} for run in runs},
            }
        ),
        encoding="utf-8",
    )
    return folder


def _get(table: pd.DataFrame, serie, ventana, tramo, metrica, base=compare.TODAS):
    rows = table[
        (table["base"] == base)
        & (table["serie"] == serie)
        & (table["ventana"] == ventana)
        & (table["tramo"] == tramo)
        & (table["metrica"] == metrica)
    ]
    return rows.iloc[0] if len(rows) else None


def _load_script():
    path = ROOT / "scripts" / "compare.py"
    spec = importlib.util.spec_from_file_location("compare_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- Horas comunes -----------------------------------------------------------
def test_hora_que_falta_en_una_campana_queda_fuera_de_las_comunes(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(tmp_path, "cmp-b", _frames(drop=("2023-01-10 01:00",)))

    comparison = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")
    table = comparison.tabla

    todas = _get(table, "pm25-plc2", "2023-01", "valid", "rmse")
    comunes = _get(table, "pm25-plc2", "2023-01", "valid", "rmse", base=compare.COMUNES)
    assert todas["n"] == 2
    assert comunes["n"] == 1
    assert comunes["valor"] == pytest.approx(2.0)
    # 6 series x 5 filas: la hora que pierde la campana b no es comun.
    assert comparison.comunes == 30


def test_y_true_distinto_en_hora_comun_falla(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    changed = list(BASE_ROWS)
    changed[0] = (*changed[0][:3], 11.0, changed[0][4])
    _write_campaign(tmp_path, "cmp-b", {serie: _frame(changed) for serie in ALL_SERIES})

    with pytest.raises(compare.CompareError, match="y_true"):
        compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")


def test_icap_zona_usa_solo_las_horas_comunes(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(tmp_path, "cmp-b", _frames(drop=("2026-02-10 00:00",)))

    table = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba").tabla

    todas = _get(table, aggregate.ICAP_SERIES, "test", "test", "rmse")
    comunes = _get(
        table, aggregate.ICAP_SERIES, "test", "test", "rmse", base=compare.COMUNES
    )
    assert todas["n"] == 2
    assert comunes["n"] == 1


# --- Metricas ----------------------------------------------------------------
def test_metricas_por_serie_y_base(tmp_path):
    for nombre in ("cmp-a", "cmp-b"):
        _write_campaign(tmp_path, nombre, _frames())

    table = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba").tabla

    media = _get(table, "pm25-plc2", "media", "valid", "rmse")
    assert media["valor"] == pytest.approx(1.0) and media["n"] == 2
    assert _get(table, "pm25-plc2", "media", "valid", "mae")["valor"] == pytest.approx(1.0)
    assert _get(table, "pm25-plc2", "media", "valid", "sesgo")["valor"] == pytest.approx(0.0)
    # Sin picos: no hay media de picos.
    assert _get(table, "pm25-plc2", "media", "valid", "rmse_picos") is None

    test = _get(table, "pm25-plc2", "test", "test", "rmse")
    assert test["valor"] == pytest.approx(np.sqrt(62.5))
    assert _get(table, "pm25-plc2", "test", "test", "sesgo")["valor"] == pytest.approx(-2.5)
    ref = _get(table, "pm25-plc2", "test", "ref", "rmse")
    assert ref["valor"] == pytest.approx(10.0) and ref["n"] == 1
    assert _get(table, "pm25-plc2", "test", "ref", "sesgo")["valor"] == pytest.approx(-10.0)

    promedio = _get(table, aggregate.CAMPANA_SERIES, "media", "valid", "rmse")
    assert promedio["valor"] == pytest.approx(1.0) and promedio["n"] == 2
    promedio_test = _get(table, aggregate.CAMPANA_SERIES, "media", "test", "rmse")
    assert promedio_test["valor"] == pytest.approx(np.sqrt(62.5))
    assert promedio_test["n"] == 6


def test_valid_ignora_ventanas_sin_filas_comunes(tmp_path):
    """Una ventana sin filas comunes no entra en la media de `valid`."""
    _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(
        tmp_path,
        "cmp-b",
        _frames(drop=("2023-02-10 00:00", "2023-02-10 01:00")),
    )

    table = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba").tabla

    media = _get(table, "pm25-plc2", "media", "valid", "rmse", base=compare.COMUNES)
    assert media["valor"] == pytest.approx(2.0) and media["n"] == 1


# --- Consistencia con metricas.parquet ---------------------------------------
def test_chequeo_contra_metricas_parquet_pasa(tmp_path):
    for nombre in ("cmp-a", "cmp-b"):
        _write_campaign(tmp_path, nombre, _frames())

    comparison = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")
    assert not comparison.tabla.empty


def test_chequeo_que_difiere_nombra_campana_serie_y_metrica(tmp_path):
    for nombre in ("cmp-a", "cmp-b"):
        _write_campaign(tmp_path, nombre, _frames())

    path = tmp_path / "cmp-a" / "metricas.parquet"
    table = pd.read_parquet(path)
    mask = (
        (table["serie"] == "pm25-plc2")
        & (table["ventana"] == "media")
        & (table["tramo"] == "valid")
        & (table["metrica"] == "rmse_pond")
    )
    table.loc[mask, "valor"] = 99.0
    table.to_parquet(path, index=False)

    with pytest.raises(compare.CompareError, match="cmp-a.*pm25-plc2.*rmse_pond"):
        compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")


# --- Script ------------------------------------------------------------------
def test_script_escribe_md_y_parquet(tmp_path):
    for nombre, offset in (("cmp-a", 0.0), ("cmp-b", 1.0), ("cmp-c", -1.0)):
        rows = [(*row[:4], row[4] + offset) for row in BASE_ROWS]
        _write_campaign(tmp_path, nombre, {serie: _frame(rows) for serie in ALL_SERIES})

    out = tmp_path / "comparacion"
    code = _load_script().main(
        [
            "cmp-a",
            "cmp-b",
            "cmp-c",
            "--nombre",
            "prueba",
            "--data",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )
    assert code == 0

    markdown = (out / "prueba.md").read_text(encoding="utf-8")
    assert "## rmse_pond" in markdown
    assert "## ICAP_zona" in markdown
    assert "| cmp-a valid | cmp-a test | cmp-a ref |" in markdown
    for serie in ALL_SERIES:
        assert f"| {serie} |" in markdown
    assert "| promedio |" in markdown

    table = pd.read_parquet(out / "prueba.parquet")
    assert list(table.columns) == list(compare.COLUMNS)
    assert set(table["campana"]) == {"cmp-a", "cmp-b", "cmp-c"}
    assert set(table["base"]) == {compare.TODAS, compare.COMUNES}
    assert set(table["serie"]) >= {*ALL_SERIES, aggregate.CAMPANA_SERIES, aggregate.ICAP_SERIES}


def test_script_falla_con_una_sola_campana(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())

    code = _load_script().main(
        ["cmp-a", "--nombre", "prueba", "--data", str(tmp_path), "--out", str(tmp_path)]
    )
    assert code == 1


# --- Descartes (D24) ---------------------------------------------------------
def test_campana_descartada_se_excluye_con_aviso(tmp_path):
    for nombre in ("cmp-a", "cmp-b", "cmp-c"):
        folder = _write_campaign(tmp_path, nombre, _frames())
    _write_descartes(folder, campana=True)

    comparison = compare.build(
        ["cmp-a", "cmp-b", "cmp-c"], data_dir=tmp_path, nombre="prueba"
    )

    assert comparison.campanas == ("cmp-a", "cmp-b")
    assert set(comparison.tabla["campana"]) == {"cmp-a", "cmp-b"}
    assert any("cmp-c" in aviso and "descartada" in aviso for aviso in comparison.avisos)

    completo = compare.build(
        ["cmp-a", "cmp-b", "cmp-c"],
        data_dir=tmp_path,
        nombre="prueba",
        incluir_descartes=True,
    )
    assert set(completo.campanas) == {"cmp-a", "cmp-b", "cmp-c"}
    assert set(completo.tabla["campana"]) == {"cmp-a", "cmp-b", "cmp-c"}


def test_menos_de_dos_campanas_tras_excluir_falla(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    folder = _write_campaign(tmp_path, "cmp-b", _frames())
    _write_descartes(folder, campana=True)

    with pytest.raises(compare.CompareError, match="descart"):
        compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")


def test_run_descartado_sale_de_las_predicciones_y_de_las_comunes(tmp_path):
    a = _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(tmp_path, "cmp-b", _frames())
    _write_descartes(a, runs=["pm25-enc"])

    comparison = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")
    table = comparison.tabla
    solo_a = table[table["campana"] == "cmp-a"]
    solo_b = table[table["campana"] == "cmp-b"]

    assert _get(solo_a, "pm25-enc", "media", "valid", "rmse") is None
    assert _get(solo_a, "pm25-enc", "test", "test", "rmse") is None
    assert _get(solo_a, aggregate.CAMPANA_SERIES, "media", "valid", "rmse") is None
    assert _get(solo_a, aggregate.ICAP_SERIES, "test", "test", "rmse") is None
    # La serie descartada sale de las horas comunes de todas las campanas.
    comun = _get(solo_b, "pm25-enc", "test", "test", "rmse", base=compare.COMUNES)
    assert comun is None or (pd.isna(comun["valor"]) and comun["n"] == 0)
    assert _get(solo_b, "pm25-enc", "test", "test", "rmse") is not None
    assert comparison.comunes == 30

    completo = compare.build(
        ["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba", incluir_descartes=True
    )
    assert _get(completo.tabla, "pm25-enc", "media", "valid", "rmse") is not None
    assert completo.comunes > comparison.comunes


def test_copia_local_de_descartes_ausente_avisa_sin_excluir(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(tmp_path, "cmp-b", _frames())

    comparison = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")

    assert comparison.campanas == ("cmp-a", "cmp-b")
    assert any(
        "cmp-a" in aviso and "import_run.py cmp-a" in aviso
        for aviso in comparison.avisos
    )
    assert any("cmp-b" in aviso and "import_run.py cmp-b" in aviso for aviso in comparison.avisos)


def test_copia_local_de_descartes_vacia_no_avisa(tmp_path):
    for nombre in ("cmp-a", "cmp-b"):
        _write_descartes(_write_campaign(tmp_path, nombre, _frames()))

    comparison = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba")

    assert comparison.avisos == ()
    assert comparison.campanas == ("cmp-a", "cmp-b")


# --- Multiserie (Tramo 5) ----------------------------------------------------
def test_campana_zona_lee_las_seis_carpetas(tmp_path):
    _write_campaign(tmp_path, "cmp-zona", _frames(), series=config.ZONA)
    _write_campaign(tmp_path, "cmp-pers", _frames())

    comparison = compare.build(["cmp-zona", "cmp-pers"], data_dir=tmp_path, nombre="zona")

    assert comparison.comunes == len(BASE_ROWS) * len(ALL_SERIES)
    zona = comparison.tabla[comparison.tabla["campana"] == "cmp-zona"]
    assert set(zona["serie"]) >= {
        *ALL_SERIES,
        aggregate.CAMPANA_SERIES,
        aggregate.ICAP_SERIES,
    }
    assert _get(zona, "pm25-plc2", "test", "test", "rmse") is not None


def test_zona_sin_estado_queda_fuera_de_las_comunes(tmp_path):
    _write_campaign(
        tmp_path, "cmp-zona", _frames(drop=("2026-02-10 00:00",)), series=config.ZONA
    )
    _write_campaign(tmp_path, "cmp-pers", _frames())

    comparison = compare.build(["cmp-zona", "cmp-pers"], data_dir=tmp_path, nombre="zona")
    table = comparison.tabla

    todas = _get(table, "pm25-plc2", "test", "test", "rmse")
    comunes = _get(table, "pm25-plc2", "test", "test", "rmse", base=compare.COMUNES)
    assert todas["n"] == 1
    assert comunes["n"] == 1
    # La hora que el DMD no predice no es comun para ninguna campana.
    assert comparison.comunes == (len(BASE_ROWS) - 1) * len(ALL_SERIES)


def test_compare_con_nueve_campanas_dmd_entradas(tmp_path):
    """9 campanas: 3 del baseline y 6 `dmd_entradas`; comunes de las 9 y chequeo."""
    nombres = [
        "persistencia-20261127-2352",
        "lightgbm-b-20261128-1128",
        "dmd-sin-pesos-20261129-0125",
        "dmd-base-sin-pesos",
        "dmd-meteo-sin-pesos",
        "dmd-meteo-con-pesos",
        "dmd-cal-sin-pesos",
        "dmd-cal-con-pesos",
        "dmd-meteo-cal-sin-pesos",
    ]
    for nombre in nombres:
        if nombre == "dmd-cal-sin-pesos":
            # Una campana nueva sin una hora: las comunes de las 9 la pierden.
            _write_campaign(
                tmp_path,
                nombre,
                _frames(drop=("2023-01-10 01:00",)),
                series=config.ZONA,
            )
            continue
        _write_campaign(tmp_path, nombre, _frames())

    comparison = compare.build(nombres, data_dir=tmp_path, nombre="nueve")

    assert comparison.campanas == tuple(nombres)
    assert comparison.comunes == (len(BASE_ROWS) - 1) * len(ALL_SERIES)
    zona = comparison.tabla[comparison.tabla["campana"] == "dmd-meteo-cal-sin-pesos"]
    assert _get(zona, "pm25-plc2", "test", "test", "rmse", base=compare.COMUNES) is not None


# --- Clasificacion (Tramo 6) -------------------------------------------------
def _episode_rows(drop_days=()) -> list[tuple[str, str, str, float, float]]:
    """10 dias a las 23:00: 3 tp, 1 fn, 2 fp y 4 tn (ICAP > 100 con 200)."""
    dias = pd.date_range("2026-02-10 23:00", periods=10, freq="D")
    real = [200.0] * 4 + [10.0] * 6
    pred = [200.0] * 3 + [10.0, 200.0, 200.0] + [10.0] * 4
    return [
        ("test", "test", str(dia), y, p)
        for dia, y, p in zip(dias, real, pred)
        if dia.strftime("%Y-%m-%d %H:%M") not in drop_days
    ]


def _episode_frames(drop_days=()) -> dict[str, pd.DataFrame]:
    frame = _frame(_episode_rows(drop_days))
    return {serie: frame.copy() for serie in ALL_SERIES}


def _clasif(table, serie, tramo, metrica, base=compare.TODAS):
    ventana = aggregate.TOTAL if tramo == "valid" else aggregate.TEST_WINDOW
    return _get(table, serie, ventana, tramo, metrica, base=base)


def test_icap_clasificacion_en_la_tabla(tmp_path):
    for nombre in ("cmp-a", "cmp-b"):
        _write_campaign(tmp_path, nombre, _episode_frames())

    table = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba").tabla

    assert _clasif(table, aggregate.ICAP_SERIES, "test", "tp")["valor"] == 3
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "fn")["valor"] == 1
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "fp")["valor"] == 2
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "tn")["valor"] == 4
    accuracy = _clasif(table, aggregate.ICAP_SERIES, "test", "accuracy")
    assert accuracy["valor"] == pytest.approx(0.7) and accuracy["n"] == 10
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "recall")["valor"] == pytest.approx(0.75)
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "precision")["valor"] == pytest.approx(0.6)
    f1 = _clasif(table, aggregate.ICAP_SERIES, "test", "f1")
    assert f1["valor"] == pytest.approx(2 * 3 / (2 * 3 + 2 + 1), abs=1e-3)
    assert f1["n"] == 9


def test_icap_clasificacion_en_comunes_usa_las_horas_comunes(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _episode_frames())
    _write_campaign(tmp_path, "cmp-b", _episode_frames(drop_days=("2026-02-10 23:00",)))

    table = compare.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="prueba").tabla

    # Sin el dia tp, quedan 2 tp, 1 fn, 2 fp y 4 tn.
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "tp", base=compare.COMUNES)["valor"] == 2
    assert (
        _clasif(table, aggregate.ICAP_SERIES, "test", "accuracy", base=compare.COMUNES)["n"] == 9
    )
    assert _clasif(table, aggregate.ICAP_SERIES, "test", "tp", base=compare.TODAS)["valor"] == 3


def test_md_trae_el_bloque_de_clasificacion_con_5_campanas(tmp_path):
    campanas = [f"cmp-{index}" for index in range(5)]
    for nombre in campanas:
        _write_campaign(tmp_path, nombre, _episode_frames())

    comparison = compare.build(campanas, data_dir=tmp_path, nombre="cinco")
    markdown = compare.render(comparison)

    assert "### clasificación por día" in markdown
    header = "| tramo | tp | fn | fp | tn | accuracy | recall | precision | f1 |"
    assert markdown.count(header) == len(compare.BASES)
    for base in compare.BASES:
        block = markdown.split(f"**{base.capitalize()}**")[-1]
        for nombre in campanas:
            for tramo in compare.TRAMOS:
                assert f"| {nombre} {tramo} |" in block
    assert "| cmp-0 test | 3.00 | 1.00 | 2.00 | 4.00 | 0.70 | 0.75 | 0.60 | 0.67 |" in markdown


# --- Distintas series --------------------------------------------------------
def test_campanas_con_distintas_series_comparan_la_comun(tmp_path):
    _write_campaign(tmp_path, "cmp-seis", _frames())
    _write_campaign(tmp_path, "cmp-una", {"pm25-plc2": _frame()}, series=["pm25-plc2"])

    comparison = compare.build(["cmp-seis", "cmp-una"], data_dir=tmp_path, nombre="series")
    table = comparison.tabla
    seis = table[table["campana"] == "cmp-seis"]
    una = table[table["campana"] == "cmp-una"]

    assert comparison.comunes == len(BASE_ROWS)
    assert _get(table, "pm25-plc2", "test", "test", "rmse") is not None
    assert _get(table, "pm25-plc2", "test", "test", "rmse", base=compare.COMUNES) is not None

    # `todas` de la de 6 series si trae promedio e `icap_zona`.
    assert _get(seis, aggregate.CAMPANA_SERIES, "media", "valid", "rmse") is not None
    assert _get(seis, aggregate.ICAP_SERIES, "test", "test", "rmse") is not None
    # En las comunes (falta la serie en la de 1) no hay promedio ni `icap_zona`.
    assert _get(seis, aggregate.CAMPANA_SERIES, "media", "valid", "rmse", base=compare.COMUNES) is None
    assert _get(seis, aggregate.ICAP_SERIES, "test", "test", "rmse", base=compare.COMUNES) is None
    # La de 1 serie nunca tiene promedio ni `icap_zona`.
    for base in (compare.TODAS, compare.COMUNES):
        assert _get(una, aggregate.CAMPANA_SERIES, "media", "valid", "rmse", base=base) is None
        assert _get(una, aggregate.ICAP_SERIES, "test", "test", "rmse", base=base) is None

    markdown = compare.render(comparison)
    assert "| promedio | - | - | - | - | - | - |" in markdown

    paths = compare.save(comparison, tmp_path / "out")
    assert paths["md"].is_file() and paths["parquet"].is_file()
    assert set(pd.read_parquet(paths["parquet"])["campana"]) == {"cmp-seis", "cmp-una"}

# --- Salida alterna `@bc` (design 8, 4.2) ------------------------------------
def test_alterna_bc_lee_predictions_bc_y_comparte_las_comunes(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames(), alterna=2.0)
    _write_campaign(tmp_path, "cmp-b", _frames())

    comparison = compare.build(
        ["cmp-a", "cmp-a@bc", "cmp-b"], data_dir=tmp_path, nombre="prueba"
    )
    table = comparison.tabla

    assert comparison.campanas == ("cmp-a", "cmp-a@bc", "cmp-b")
    assert comparison.comunes == len(BASE_ROWS) * len(ALL_SERIES)
    principal = _get(table, "pm25-plc2", "2023-01", "valid", "rmse")
    alterna = table[
        (table["campana"] == "cmp-a@bc")
        & (table["base"] == compare.TODAS)
        & (table["serie"] == "pm25-plc2")
        & (table["ventana"] == "2023-01")
        & (table["tramo"] == "valid")
        & (table["metrica"] == "rmse")
    ].iloc[0]
    assert principal["valor"] == pytest.approx(2.0)
    # `y_pred` + 2 en la alterna: (4^2 + 0^2) / 2 -> rmse 2*sqrt(2).
    assert alterna["valor"] == pytest.approx(2 * np.sqrt(2))


def test_alterna_ridge_y_pre_leen_su_archivo(tmp_path):
    folder = _write_campaign(tmp_path, "cmp-a", _frames())
    _write_alterna(folder, "ridge", 2.0)
    _write_alterna(folder, "pre", 1.0)
    _write_campaign(tmp_path, "cmp-b", _frames())

    comparison = compare.build(
        ["cmp-a", "cmp-a@ridge", "cmp-a@pre", "cmp-b"],
        data_dir=tmp_path,
        nombre="variantes",
    )
    table = comparison.tabla

    assert comparison.campanas == ("cmp-a", "cmp-a@ridge", "cmp-a@pre", "cmp-b")
    assert comparison.comunes == len(BASE_ROWS) * len(ALL_SERIES)

    def valor(nombre: str) -> float:
        row = table[
            (table["campana"] == nombre)
            & (table["base"] == compare.TODAS)
            & (table["serie"] == "pm25-plc2")
            & (table["ventana"] == "2023-01")
            & (table["tramo"] == "valid")
            & (table["metrica"] == "rmse")
        ].iloc[0]
        return float(row["valor"])

    assert valor("cmp-a") == pytest.approx(2.0)
    assert valor("cmp-a@ridge") == pytest.approx(2 * np.sqrt(2))
    assert valor("cmp-a@pre") == pytest.approx(np.sqrt(5.0))


def test_alterna_v241_lee_predictions_v241(tmp_path):
    folder = _write_campaign(tmp_path, "cmp-a", _frames())
    _write_alterna(folder, "v241", 2.0)
    _write_campaign(tmp_path, "cmp-b", _frames())

    comparison = compare.build(
        ["cmp-a", "cmp-a@v241", "cmp-b"], data_dir=tmp_path, nombre="v241"
    )

    assert comparison.campanas == ("cmp-a", "cmp-a@v241", "cmp-b")
    assert compare.split_alterna("cmp-a@v241") == ("cmp-a", "v241")
    assert comparison.comunes == len(BASE_ROWS) * len(ALL_SERIES)


def test_alterna_bc_no_usa_metricas_parquet(tmp_path):
    """`@bc` no corre `check_metricas`: sin `metricas.parquet` no falla."""
    folder = _write_campaign(tmp_path, "cmp-a", _frames(), alterna=0.0)
    (folder / "metricas.parquet").unlink()
    _write_campaign(tmp_path, "cmp-b", _frames())

    comparison = compare.build(
        ["cmp-a@bc", "cmp-b"], data_dir=tmp_path, nombre="prueba"
    )

    assert comparison.campanas == ("cmp-a@bc", "cmp-b")


def test_alterna_bc_sufijo_invalido_falla(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames(), alterna=0.0)
    _write_campaign(tmp_path, "cmp-b", _frames())

    with pytest.raises(compare.CompareError, match="zz"):
        compare.build(["cmp-a@zz", "cmp-b"], data_dir=tmp_path, nombre="prueba")


def test_alterna_bc_sin_archivo_falla(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(tmp_path, "cmp-b", _frames())

    with pytest.raises(compare.CompareError, match="predictions_bc"):
        compare.build(["cmp-a@bc", "cmp-b"], data_dir=tmp_path, nombre="prueba")


def test_alterna_pre_sin_archivo_falla(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frames())
    _write_campaign(tmp_path, "cmp-b", _frames())

    with pytest.raises(compare.CompareError, match="predictions_pre"):
        compare.build(["cmp-a@pre", "cmp-b"], data_dir=tmp_path, nombre="prueba")


def test_alterna_ridge_descarta_por_nombre_base(tmp_path):
    folder = _write_campaign(tmp_path, "cmp-a", _frames())
    _write_alterna(folder, "ridge", 0.0)
    _write_descartes(folder, campana=True)
    _write_campaign(tmp_path, "cmp-b", _frames())
    _write_campaign(tmp_path, "cmp-c", _frames())

    comparison = compare.build(
        ["cmp-a@ridge", "cmp-b", "cmp-c"], data_dir=tmp_path, nombre="prueba"
    )

    assert "cmp-a@ridge" not in comparison.campanas
    assert any(
        "cmp-a@ridge" in aviso and "descartada" in aviso
        for aviso in comparison.avisos
    )
    assert comparison.campanas == ("cmp-b", "cmp-c")


def test_alterna_bc_descarta_por_nombre_base(tmp_path):
    folder = _write_campaign(tmp_path, "cmp-a", _frames(), alterna=0.0)
    _write_descartes(folder, campana=True)
    _write_campaign(tmp_path, "cmp-b", _frames())
    _write_campaign(tmp_path, "cmp-c", _frames())

    comparison = compare.build(
        ["cmp-a@bc", "cmp-b", "cmp-c"], data_dir=tmp_path, nombre="prueba"
    )

    assert "cmp-a@bc" not in comparison.campanas
    assert any("cmp-a@bc" in aviso and "descartada" in aviso for aviso in comparison.avisos)
    assert comparison.campanas == ("cmp-b", "cmp-c")


def test_alterna_x5_lee_predictions_x5(tmp_path):
    folder = _write_campaign(tmp_path, "cmp-a", _frames())
    _write_alterna(folder, "x5", 2.0)
    _write_campaign(tmp_path, "cmp-b", _frames())

    comparison = compare.build(
        ["cmp-a", "cmp-a@x5", "cmp-b"], data_dir=tmp_path, nombre="x5"
    )
    table = comparison.tabla

    assert comparison.campanas == ("cmp-a", "cmp-a@x5", "cmp-b")
    assert compare.split_alterna("cmp-a@x5") == ("cmp-a", "x5")
    assert comparison.comunes == len(BASE_ROWS) * len(ALL_SERIES)
    row = table[
        (table["campana"] == "cmp-a@x5")
        & (table["base"] == compare.TODAS)
        & (table["serie"] == "pm25-plc2")
        & (table["ventana"] == "2023-01")
        & (table["tramo"] == "valid")
        & (table["metrica"] == "rmse")
    ].iloc[0]
    assert float(row["valor"]) == pytest.approx(2 * np.sqrt(2))


def test_alterna_v0_y_x5v241_cargan_con_metricas_al_vuelo(tmp_path):
    folder = _write_campaign(tmp_path, "cmp-a", _frames())
    for sufijo in ("v0", "x5v0", "x5v241"):
        _write_alterna(folder, sufijo, 2.0)
    _write_campaign(tmp_path, "cmp-b", _frames())

    assert compare.ALTERNAS["v0"] == "predictions_v0.parquet"
    assert compare.ALTERNAS["x5v0"] == "predictions_x5_v0.parquet"
    assert compare.ALTERNAS["x5v241"] == "predictions_x5_v241.parquet"
    assert compare.split_alterna("cmp-a@v0") == ("cmp-a", "v0")
    assert compare.split_alterna("cmp-a@x5v0") == ("cmp-a", "x5v0")
    assert compare.split_alterna("cmp-a@x5v241") == ("cmp-a", "x5v241")

    cargada = compare.load_campaign(tmp_path, "cmp-a", alterna="v0", nombre="cmp-a@v0")
    assert cargada.alterna
    assert cargada.metricas is None
    assert len(cargada.predictions) > 0

    comparison = compare.build(
        ["cmp-a@v0", "cmp-a@x5v241", "cmp-b"], data_dir=tmp_path, nombre="offline"
    )
    table = comparison.tabla
    filas = table[
        (table["campana"] == "cmp-a@x5v241")
        & (table["base"] == compare.TODAS)
        & (table["serie"] == "pm25-plc2")
        & (table["ventana"] == "2023-01")
        & (table["tramo"] == "valid")
        & (table["metrica"] == "rmse")
    ]
    assert len(filas) == 1
    assert float(filas.iloc[0]["valor"]) == pytest.approx(2 * np.sqrt(2))


def test_alternas_anteriores_y_split_sin_cambio():
    for sufijo, archivo in (
        ("bc", "predictions_bc.parquet"),
        ("ridge", "predictions_ridge.parquet"),
        ("pre", "predictions_pre.parquet"),
        ("v241", "predictions_v241.parquet"),
        ("x5", "predictions_x5.parquet"),
    ):
        assert compare.ALTERNAS[sufijo] == archivo
        assert compare.split_alterna(f"cmp-a@{sufijo}") == ("cmp-a", sufijo)
    assert compare.split_alterna("cmp-a") == ("cmp-a", None)
    with pytest.raises(compare.CompareError, match="zz"):
        compare.split_alterna("cmp-a@zz")
