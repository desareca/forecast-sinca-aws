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


def _fuente(fase: str = "busqueda") -> dict[str, bytes]:
    """Salidas de `fase` completas y no vacias."""
    fuente = {ruta: _contenido(ruta) for ruta in koopman_hp._requeridos(fase)}
    if fase == "reajuste":
        fuente.update(
            {f"zona/redes/{i:03d}.pt": b"red" for i in range(koopman_hp.REDES_ESPERADAS)}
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


def test_fase_desconocida_falla():
    with pytest.raises(ValueError):
        koopman_hp.verificar_salidas({}, "otra")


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

