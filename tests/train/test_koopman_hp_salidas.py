"""Salidas obligatorias de `koopman_hp` (design 11)."""
from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from sinca.train import config, koopman_hp


def _contenido(ruta: str) -> bytes:
    """Contenido valido de una salida, segun su extension."""
    if ruta.endswith(".parquet"):
        buffer = io.BytesIO()
        pd.DataFrame({"valor": [1.0]}).to_parquet(buffer, index=False)
        return buffer.getvalue()
    if ruta.endswith("hp_curvas.json"):
        return json.dumps({"curvas": [{"ventana": "2023-01"}]}).encode()
    return json.dumps({"ok": True}).encode()


def _fuente(
    fase: str = "busqueda", w_lin_base: bool = False, redes: int | None = None
) -> dict[str, bytes]:
    """Salidas de `fase` completas y no vacias."""
    fuente = {
        ruta: _contenido(ruta)
        for ruta in koopman_hp._requeridos(fase, w_lin_base=w_lin_base)
    }
    if fase == "reajuste":
        n_redes = koopman_hp.REDES_ESPERADAS if redes is None else int(redes)
    elif fase == "fija":
        n_redes = koopman_hp.REDES_FIJA if redes is None else int(redes)
    else:
        n_redes = 0 if redes is None else int(redes)
    if n_redes:
        fuente.update(
            {f"zona/redes/{i:03d}.pt": b"red" for i in range(n_redes)}
        )
    return fuente


def test_requeridos_traen_las_seis_carpetas_con_tres_predicciones():
    requeridos = koopman_hp._requeridos("busqueda")

    assert len(config.ALL_SERIES) == 6
    for slug in config.ALL_SERIES:
        for nombre in koopman_hp.SALIDAS_SERIE:
            assert f"{slug}/{nombre}" in requeridos
    for nombre in koopman_hp.SALIDAS_ZONA:
        assert nombre in requeridos


@pytest.mark.parametrize("ruta", koopman_hp._requeridos("busqueda"))
def test_falta_un_archivo(ruta):
    fuente = _fuente()
    del fuente[ruta]

    assert koopman_hp.verificar_salidas(fuente, "busqueda") == {
        "faltan": [ruta],
        "vacios": [],
    }


@pytest.mark.parametrize("ruta", koopman_hp._requeridos("busqueda"))
def test_un_archivo_vacio(ruta):
    fuente = _fuente()
    fuente[ruta] = b""

    doc = koopman_hp.verificar_salidas(fuente, "busqueda")

    assert doc["faltan"] == []
    assert doc["vacios"] == [ruta]


def test_hp_curvas_sin_curvas_es_vacio():
    fuente = _fuente()
    fuente["zona/hp_curvas.json"] = json.dumps({"curvas": []}).encode()

    assert koopman_hp.verificar_salidas(fuente, "busqueda")["vacios"] == [
        "zona/hp_curvas.json"
    ]


def test_parquet_sin_filas_es_vacio():
    fuente = _fuente()
    buffer = io.BytesIO()
    pd.DataFrame({"valor": []}).to_parquet(buffer, index=False)
    fuente["zona/hp_modos.parquet"] = buffer.getvalue()

    assert koopman_hp.verificar_salidas(fuente, "busqueda")["vacios"] == [
        "zona/hp_modos.parquet"
    ]


def test_reajuste_con_120_redes():
    fuente = _fuente("reajuste")

    assert koopman_hp.verificar_salidas(fuente, "reajuste") == {
        "faltan": [],
        "vacios": [],
    }


def test_reajuste_con_119_redes_falta():
    fuente = _fuente("reajuste")
    del fuente["zona/redes/000.pt"]

    doc = koopman_hp.verificar_salidas(fuente, "reajuste")

    assert doc["vacios"] == []
    assert len(doc["faltan"]) == 1
    assert doc["faltan"][0].startswith("zona/redes/")


def test_busqueda_no_pide_redes():
    fuente = _fuente("busqueda")

    assert koopman_hp.verificar_salidas(fuente, "busqueda")["faltan"] == []


def test_busqueda_con_redes_completas():
    fuente = _fuente("busqueda")
    fuente.update({f"zona/redes/{i}.pt": b"red" for i in range(8)})

    assert koopman_hp.verificar_salidas(
        fuente, "busqueda", redes_esperadas=8
    ) == {"faltan": [], "vacios": []}


def test_busqueda_con_redes_faltantes():
    fuente = _fuente("busqueda")
    fuente.update({f"zona/redes/{i}.pt": b"red" for i in range(6)})

    doc = koopman_hp.verificar_salidas(fuente, "busqueda", redes_esperadas=8)

    assert doc["vacios"] == []
    assert doc["faltan"] == ["zona/redes/ (8 archivos .pt; hay 6)"]


def test_verificar_salidas_calibracion_pide_calibracion_json():
    fuente = _fuente()
    assert "zona/calibracion.json" not in koopman_hp.verificar_salidas(
        fuente, "busqueda"
    )["faltan"]
    assert koopman_hp.verificar_salidas(
        fuente, "busqueda", calibracion=True
    )["faltan"] == ["zona/calibracion.json"]
    fuente["zona/calibracion.json"] = _contenido("zona/calibracion.json")
    assert koopman_hp.verificar_salidas(
        fuente, "busqueda", calibracion=True
    ) == {"faltan": [], "vacios": []}
    fuente["zona/calibracion.json"] = b"{}"
    assert koopman_hp.verificar_salidas(
        fuente, "busqueda", calibracion=True
    ) == {"faltan": [], "vacios": ["zona/calibracion.json"]}


def test_verificar_salidas_ridge_pide_hp_corte():
    fuente = _fuente()
    assert "zona/hp_corte.parquet" not in koopman_hp.verificar_salidas(
        fuente, "busqueda"
    )["faltan"]
    fuente["zona/hp_corte.parquet"] = _contenido("zona/hp_corte.parquet")
    assert koopman_hp.verificar_salidas(
        fuente, "busqueda", dinamica="ridge_epoca"
    ) == {"faltan": [], "vacios": []}
    del fuente["zona/hp_corte.parquet"]
    assert koopman_hp.verificar_salidas(
        fuente, "busqueda", dinamica="ridge_epoca"
    )["faltan"] == ["zona/hp_corte.parquet"]


def test_las_16_filas_de_hp_corte_son_lo_esperado():
    assert koopman_hp.PASO_RMSE_TRAIN == 6


def test_requeridos_fija_trae_salidas_del_flujo():
    requeridos = koopman_hp._requeridos("fija")
    for slug in config.ALL_SERIES:
        for nombre in ("predictions.parquet", "predictions_x5.parquet", "metrics.json"):
            assert f"{slug}/{nombre}" in requeridos
    for nombre in (
        "zona/hp_curvas.json",
        "zona/hp_linealidad.parquet",
        "zona/hp_modos.parquet",
        "zona/hp_predicciones.parquet",
        "zona/hp_corte.parquet",
        "zona/hp_reconstruccion.parquet",
        "zona/bloques.json",
        "zona/configs.json",
        "zona/params.json",
    ):
        assert nombre in requeridos
    assert "zona/calibracion.json" not in requeridos
    assert "zona/w_lin_base.json" not in requeridos
    assert "zona/w_lin_base.json" in koopman_hp._requeridos(
        "fija", w_lin_base=True
    )


def test_fija_completa_con_y_sin_w_lin_base():
    fuente = _fuente("fija", w_lin_base=True)
    assert koopman_hp.REDES_FIJA == 222
    assert koopman_hp.verificar_salidas(
        fuente, "fija", w_lin_base=True
    ) == {"faltan": [], "vacios": []}

    del fuente["zona/w_lin_base.json"]
    assert koopman_hp.verificar_salidas(fuente, "fija") == {
        "faltan": [],
        "vacios": [],
    }
    assert koopman_hp.verificar_salidas(
        fuente, "fija", w_lin_base=True
    ) == {"faltan": ["zona/w_lin_base.json"], "vacios": []}


def test_fija_salida_faltante_la_nombra():
    """Spec 'Salida faltante': hp_reconstruccion, una red o predictions_x5."""
    fuente = _fuente("fija")
    del fuente["zona/hp_reconstruccion.parquet"]
    del fuente["zona/redes/000.pt"]
    slug = config.ALL_SERIES[0]
    del fuente[f"{slug}/predictions_x5.parquet"]

    doc = koopman_hp.verificar_salidas(fuente, "fija")

    assert "zona/hp_reconstruccion.parquet" in doc["faltan"]
    assert any(ruta.startswith("zona/redes/") for ruta in doc["faltan"])
    assert f"{slug}/predictions_x5.parquet" in doc["faltan"]
    assert doc["vacios"] == []


def test_fija_parquet_vacio_es_vacio():
    """Spec 'Salida vacia': un parquet obligatorio sin filas."""
    fuente = _fuente("fija")
    buffer = io.BytesIO()
    pd.DataFrame({"valor": []}).to_parquet(buffer, index=False)
    fuente["zona/hp_predicciones.parquet"] = buffer.getvalue()

    doc = koopman_hp.verificar_salidas(fuente, "fija")

    assert doc["faltan"] == []
    assert doc["vacios"] == ["zona/hp_predicciones.parquet"]


def test_fase_desconocida_falla():
    with pytest.raises(ValueError):
        koopman_hp.verificar_salidas({}, "otra")


def _fuente_ae() -> dict[str, bytes]:
    """Salidas completas y no vacias del AE `fija` (design 9)."""
    fuente = {
        ruta: _contenido(ruta)
        for ruta in koopman_hp._requeridos("fija", modelo="ae_dmd")
    }
    fuente.update(
        {
            f"zona/redes/{i:03d}.pt": b"red"
            for i in range(koopman_hp.REDES_FIJA_AE)
        }
    )
    return fuente


def test_requeridos_fija_ae_trae_sus_salidas():
    requeridos = koopman_hp._requeridos("fija", modelo="ae_dmd")
    for slug in config.ALL_SERIES:
        for nombre in ("predictions.parquet", "metrics.json"):
            assert f"{slug}/{nombre}" in requeridos
    for nombre in (
        "zona/operadores.npz",
        "zona/hp_predicciones.parquet",
        "zona/hp_linealidad.parquet",
        "zona/hp_corte.parquet",
        "zona/hp_reconstruccion.parquet",
        "zona/hp_curvas.json",
        "zona/bloques.json",
        "zona/configs.json",
        "zona/params.json",
    ):
        assert nombre in requeridos
    for slug in config.ALL_SERIES:
        assert f"{slug}/predictions_x5.parquet" not in requeridos
    assert "zona/hp_modos.parquet" not in requeridos
    assert "zona/w_lin_base.json" not in requeridos


def test_fija_ae_completa_con_111_redes():
    fuente = _fuente_ae()
    assert koopman_hp.REDES_FIJA_AE == 111
    assert koopman_hp.verificar_salidas(
        fuente, "fija", modelo="ae_dmd"
    ) == {"faltan": [], "vacios": []}


def test_fija_ae_salida_faltante_la_nombra():
    """Spec 'Salida faltante' en AE: hp_reconstruccion, red y predictons."""
    fuente = _fuente_ae()
    del fuente["zona/hp_reconstruccion.parquet"]
    del fuente["zona/redes/000.pt"]
    slug = config.ALL_SERIES[0]
    del fuente[f"{slug}/predictions.parquet"]

    doc = koopman_hp.verificar_salidas(fuente, "fija", modelo="ae_dmd")

    assert "zona/hp_reconstruccion.parquet" in doc["faltan"]
    assert any(ruta.startswith("zona/redes/") for ruta in doc["faltan"])
    assert f"{slug}/predictions.parquet" in doc["faltan"]
    assert doc["vacios"] == []


def test_fija_ae_parquet_vacio_es_vacio():
    """Spec 'Salida vacia' en AE: un parquet obligatorio sin filas."""
    fuente = _fuente_ae()
    buffer = io.BytesIO()
    pd.DataFrame({"valor": []}).to_parquet(buffer, index=False)
    fuente["zona/hp_corte.parquet"] = buffer.getvalue()

    doc = koopman_hp.verificar_salidas(fuente, "fija", modelo="ae_dmd")

    assert doc["faltan"] == []
    assert doc["vacios"] == ["zona/hp_corte.parquet"]


def test_carpeta_y_store_con_prefijo(tmp_path):
    from sinca.ingest.store import Store

    fuente = _fuente()
    for ruta, datos in fuente.items():
        path = tmp_path / ruta
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(datos)
    assert koopman_hp.verificar_salidas(tmp_path, "busqueda") == {
        "faltan": [],
        "vacios": [],
    }

    store = Store(str(tmp_path / "data"))
    for ruta, datos in fuente.items():
        store.put(f"training/x/{ruta}", datos)
    assert koopman_hp.verificar_salidas(store, "busqueda", prefijo="training/x/") == {
        "faltan": [],
        "vacios": [],
    }

