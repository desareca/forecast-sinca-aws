"""Tests de `sinca.train.gec` y de `scripts/split_gec.py` (design 9)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import aggregate, gec
from sinca.train.config import ALL_SERIES

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"


def _frame(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["ventana", "tramo", "timestamp", "y_true", "y_pred"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).dt.tz_localize(TZ)
    return frame


def _write_campaign(
    root: Path,
    nombre: str,
    frame: pd.DataFrame,
    alterna: float | None = None,
) -> Path:
    """Campana importada: campaign.json, por serie params/predictions y metricas.

    Con `alterna`, escribe tambien `predictions_bc.parquet` con `y_pred` sumado
    `alterna` (la salida con correccion).
    """
    folder = Path(root) / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps({"campana": nombre, "modelo": "persistencia", "params": {}, "series": "todas"}),
        encoding="utf-8",
    )
    for serie in ALL_SERIES:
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
            json.dumps({"campana": nombre, "serie": serie, "pollutant": pollutant}),
            encoding="utf-8",
        )
    pd.DataFrame(columns=list(aggregate.METRICAS_COLUMNS)).to_parquet(
        folder / "metricas.parquet", index=False
    )
    return folder


def _get(table: pd.DataFrame, campana, zona, tramo, metrica):
    rows = table[
        (table["campana"] == campana)
        & (table["zona"] == zona)
        & (table["tramo"] == tramo)
        & (table["metrica"] == metrica)
    ]
    return rows.iloc[0] if len(rows) else None


def _load_script():
    path = ROOT / "scripts" / "split_gec.py"
    spec = importlib.util.spec_from_file_location("split_gec_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- Corte de GEC ------------------------------------------------------------
def test_zone_mask_corta_el_15_y_16_de_septiembre():
    stamps = pd.to_datetime(
        [
            "2026-03-31 23:00",
            "2026-04-01 00:00",
            "2026-09-15 23:00",
            "2026-09-16 00:00",
        ]
    ).tz_localize(TZ)
    assert list(gec.zone_mask(stamps)) == [False, True, True, False]


def test_corte_por_timestamp_en_la_tabla(tmp_path):
    _write_campaign(
        tmp_path,
        "cmp-a",
        _frame(
            [
                ("test", "test", "2026-09-15 12:00", 10.0, 10.0),
                ("test", "test", "2026-09-16 12:00", 10.0, 13.0),
            ]
        ),
    )

    split = gec.build(["cmp-a"], data_dir=tmp_path, nombre="corte")
    table = split.tabla

    assert split.comunes == 2 * len(ALL_SERIES)
    assert _get(table, "cmp-a", gec.ZONA_GEC, "test", "rmse")["valor"] == pytest.approx(0.0)
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "rmse")["valor"] == pytest.approx(3.0)


# --- Valid con las ventanas juntas -------------------------------------------
def test_valid_junta_las_ventanas_de_la_zona(tmp_path):
    _write_campaign(
        tmp_path,
        "cmp-a",
        _frame(
            [
                ("2025-04", "valid", "2025-04-10 12:00", 10.0, 12.0),
                ("2025-06", "valid", "2025-06-10 12:00", 10.0, 14.0),
            ]
        ),
    )

    table = gec.build(["cmp-a"], data_dir=tmp_path, nombre="valid").tabla
    rmse = _get(table, "cmp-a", gec.ZONA_GEC, "valid", "rmse")

    # Pooled: sqrt((4 + 16) / 2), no la media de los rmse por ventana (3).
    assert rmse["valor"] == pytest.approx(np.sqrt(10.0))
    assert rmse["n"] == len(ALL_SERIES)
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "valid", "rmse") is None


# --- Episodios ---------------------------------------------------------------
def _episode_rows() -> list[tuple[str, str, str, float, float]]:
    """10 dias a las 23:00 (febrero, fuera de GEC): 3 tp, 1 fn, 2 fp y 4 tn."""
    dias = pd.date_range("2026-02-10 23:00", periods=10, freq="D")
    real = [200.0] * 4 + [10.0] * 6
    pred = [200.0] * 3 + [10.0, 200.0, 200.0] + [10.0] * 4
    return [("test", "test", str(dia), y, p) for dia, y, p in zip(dias, real, pred)]


def test_clasificacion_por_dia_en_fuera_de_gec(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frame(_episode_rows()))

    table = gec.build(["cmp-a"], data_dir=tmp_path, nombre="episodios").tabla

    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "tp")["valor"] == 3
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "fn")["valor"] == 1
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "fp")["valor"] == 2
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "tn")["valor"] == 4
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "dias")["valor"] == 10
    f1 = _get(table, "cmp-a", gec.ZONA_FUERA, "test", "f1")
    assert f1["valor"] == pytest.approx(2 * 3 / (2 * 3 + 2 + 1))
    # GEC no tiene filas: cero dias y F1 nulo.
    assert _get(table, "cmp-a", gec.ZONA_GEC, "test", "dias")["valor"] == 0
    assert pd.isna(_get(table, "cmp-a", gec.ZONA_GEC, "test", "f1")["valor"])


def test_f1_nulo_sin_denominador(tmp_path):
    """Dias sin episodios reales ni predichos: tp/fp/fn 0, tn = dias y F1 nulo."""
    dias = pd.date_range("2026-02-10 23:00", periods=3, freq="D")
    rows = [("test", "test", str(dia), 10.0, 12.0) for dia in dias]
    _write_campaign(tmp_path, "cmp-a", _frame(rows))

    table = gec.build(["cmp-a"], data_dir=tmp_path, nombre="sin-episodios").tabla

    for metrica, valor in (("tp", 0), ("fp", 0), ("fn", 0), ("tn", 3), ("dias", 3)):
        assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", metrica)["valor"] == valor
    assert pd.isna(_get(table, "cmp-a", gec.ZONA_FUERA, "test", "f1")["valor"])


# --- Horas comunes -----------------------------------------------------------
def test_horas_comunes_salen_de_la_zona(tmp_path):
    base = [
        ("test", "test", "2026-09-15 12:00", 10.0, 10.0),
        ("test", "test", "2026-09-16 12:00", 10.0, 13.0),
    ]
    _write_campaign(
        tmp_path,
        "cmp-a",
        _frame([*base, ("test", "test", "2026-09-17 12:00", 10.0, 110.0)]),
    )
    _write_campaign(tmp_path, "cmp-b", _frame(base))

    split = gec.build(["cmp-a", "cmp-b"], data_dir=tmp_path, nombre="comunes")
    table = split.tabla

    assert split.comunes == 2 * len(ALL_SERIES)
    # La hora que b no predice queda fuera para las dos campanas.
    for nombre in ("cmp-a", "cmp-b"):
        assert _get(table, nombre, gec.ZONA_FUERA, "test", "rmse")["valor"] == pytest.approx(3.0)


# --- Metricas.parquet intacto y script ---------------------------------------
def test_script_parte_una_campana_y_deja_metricas_intactas(tmp_path):
    folder = _write_campaign(
        tmp_path,
        "cmp-a",
        _frame(
            [
                ("2025-04", "valid", "2025-04-10 23:00", 10.0, 12.0),
                ("test", "test", "2026-09-15 12:00", 10.0, 10.0),
            ]
        ),
    )
    antes = (folder / "metricas.parquet").read_bytes()

    out = tmp_path / "comparacion"
    code = _load_script().main(
        ["cmp-a", "--nombre", "prueba", "--data", str(tmp_path), "--out", str(out)]
    )
    assert code == 0
    assert (folder / "metricas.parquet").read_bytes() == antes

    markdown = (out / "prueba-gec.md").read_text(encoding="utf-8")
    assert "## rmse_pond" in markdown
    assert "## sesgo" in markdown
    assert "## rmse_picos" in markdown
    assert "## sesgo_picos" in markdown
    assert "## ICAP_zona" in markdown
    assert "**GEC**" in markdown and "**Fuera de GEC**" in markdown
    assert "| tramo | cmp-a |" in markdown

    table = pd.read_parquet(out / "prueba-gec.parquet")
    assert list(table.columns) == list(gec.COLUMNS)
    assert set(table["campana"]) == {"cmp-a"}
    assert set(table["zona"]) == {gec.ZONA_GEC, gec.ZONA_FUERA}

# --- Sesgo y picos por zona (design 8, 4.3) ---------------------------------
def test_sesgo_y_picos_solo_en_la_zona_con_picos(tmp_path):
    _write_campaign(
        tmp_path,
        "cmp-a",
        _frame(
            [
                ("test", "test", "2026-09-15 12:00", 200.0, 210.0),
                ("test", "test", "2026-02-10 12:00", 10.0, 12.0),
            ]
        ),
    )

    table = gec.build(["cmp-a"], data_dir=tmp_path, nombre="picos").tabla

    # GEC: sobreestima 10 en un pico; las metricas por serie usan n = series.
    for metrica, valor in (
        ("rmse", 10.0),
        ("rmse_pond", 10.0),
        ("sesgo", 10.0),
        ("rmse_picos", 10.0),
        ("sesgo_picos", 10.0),
    ):
        fila = _get(table, "cmp-a", gec.ZONA_GEC, "test", metrica)
        assert fila["valor"] == pytest.approx(valor), metrica
        assert fila["n"] == len(ALL_SERIES)
    # Fuera de GEC no hay picos: sin valor de picos, pero si sesgo y rmse.
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "rmse_picos") is None
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "sesgo_picos") is None
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "sesgo")["valor"] == pytest.approx(2.0)
    assert _get(table, "cmp-a", gec.ZONA_FUERA, "test", "rmse")["valor"] == pytest.approx(2.0)


def test_alterna_bc_lee_predictions_bc(tmp_path):
    _write_campaign(
        tmp_path,
        "cmp-a",
        _frame([("test", "test", "2026-09-15 12:00", 10.0, 12.0)]),
        alterna=5.0,
    )

    split = gec.build(
        ["cmp-a", "cmp-a@bc"], data_dir=tmp_path, nombre="alterna"
    )
    table = split.tabla

    assert split.campanas == ("cmp-a", "cmp-a@bc")
    assert split.comunes == len(ALL_SERIES)
    assert _get(table, "cmp-a", gec.ZONA_GEC, "test", "sesgo")["valor"] == pytest.approx(2.0)
    assert _get(table, "cmp-a@bc", gec.ZONA_GEC, "test", "sesgo")["valor"] == pytest.approx(7.0)
    assert _get(table, "cmp-a@bc", gec.ZONA_GEC, "test", "rmse")["valor"] == pytest.approx(7.0)


def test_alterna_pre_lee_predictions_pre(tmp_path):
    frame = _frame([("test", "test", "2026-09-15 12:00", 10.0, 12.0)])
    folder = _write_campaign(tmp_path, "cmp-a", frame)
    for serie in ALL_SERIES:
        pre = frame[["ventana", "tramo", "timestamp", "y_true", "y_pred"]].copy()
        pre["y_pred"] = pre["y_pred"] + 5.0
        pre.to_parquet(folder / serie / "predictions_pre.parquet", index=False)

    split = gec.build(["cmp-a@pre"], data_dir=tmp_path, nombre="pre")

    assert split.campanas == ("cmp-a@pre",)
    assert _get(split.tabla, "cmp-a@pre", gec.ZONA_GEC, "test", "sesgo")["valor"] == pytest.approx(7.0)


def test_alterna_bc_sufijo_invalido_falla(tmp_path):
    _write_campaign(tmp_path, "cmp-a", _frame(_episode_rows()), alterna=0.0)

    from sinca.train import compare

    with pytest.raises(compare.CompareError, match="zz"):
        gec.build(["cmp-a@zz"], data_dir=tmp_path, nombre="alterna")
