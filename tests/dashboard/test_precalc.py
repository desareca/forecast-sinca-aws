"""Tests del precálculo DMD: `calc/precalc.py`."""
from __future__ import annotations

from pathlib import Path

import pytest

from sinca.dashboard.calc import precalc

ROOT = Path(__file__).resolve().parents[2]


# --- calc/precalc.py (5.1) ----------------------------------------------------
def test_temporal_escribe_al_final(tmp_path):
    path = tmp_path / "x.json"

    with precalc.temporal(path) as tmp:
        tmp.write_text("hola", encoding="utf-8")
        assert not path.exists()
        assert tmp.exists()

    assert path.read_text(encoding="utf-8") == "hola"
    assert not (tmp_path / ".x.json").exists()


def test_temporal_no_deja_archivo_a_medias(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("viejo", encoding="utf-8")

    with pytest.raises(RuntimeError):
        with precalc.temporal(path) as tmp:
            tmp.write_text("nuevo", encoding="utf-8")
            raise RuntimeError("corte")

    assert path.read_text(encoding="utf-8") == "viejo"
    assert not (tmp_path / ".x.json").exists()


def test_faltantes_y_leer_avisan_el_comando(tmp_path):
    assert precalc.faltantes(tmp_path, "c") == precalc.ARTEFACTOS
    with pytest.raises(precalc.PrecalcFaltante) as exc:
        precalc.leer(tmp_path, "c", precalc.SHAP_FILE)
    assert "precalc_dmd.py c" in str(exc.value)

    path = precalc.ruta(tmp_path, "c", precalc.SHAP_FILE)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")

    assert precalc.leer(tmp_path, "c", precalc.SHAP_FILE) == path
    assert precalc.SHAP_FILE not in precalc.faltantes(tmp_path, "c")


def test_cambiadas_compara_mtime_y_tamano(tmp_path):
    a = tmp_path / "zona" / "operadores.npz"
    b = tmp_path / "zona" / "params.json"
    a.parent.mkdir()
    a.write_bytes(b"uno")
    b.write_text("{}", encoding="utf-8")
    doc = precalc.fuentes(tmp_path, {"a": a, "b": b})

    assert set(doc) == {"zona/operadores.npz", "zona/params.json"}
    precalc.escribir_fuentes(tmp_path, "c", doc)
    assert precalc.cambiadas(tmp_path, "c") == ()

    a.write_bytes(b"dos mas largo")
    assert precalc.cambiadas(tmp_path, "c") == ("zona/operadores.npz",)

    b.unlink()
    assert set(precalc.cambiadas(tmp_path, "c")) == {
        "zona/operadores.npz",
        "zona/params.json",
    }


def test_cambiadas_sin_fuentes_no_avisa(tmp_path):
    assert precalc.cambiadas(tmp_path, "c") == ()
