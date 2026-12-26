"""Dinámica › Familias y Energía con el precálculo de redes (tramo 5)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters, models
from sinca.dashboard.calc import cobertura, familias, modes, precalc, visibles
from sinca.train import config, partition

RUNNER = Path(__file__).with_name("_page_runner.py")
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
IDS_REDES = (
    "rl-ae-mlp",
    "rl-ae-mlp-cal",
    "rl-ae-conv",
    "rl-khp-modal",
    "rl-khp-modal@x5",
    "rl-khp-ridge",
    "rl-khp-ridge@x5",
)
CLAVES_REDES = {
    modelo.id: visibles.clave(modelo, visibles.SIN_CALIBRAR)
    for modelo in visibles.cargar(DATA).modelos
    if modelo.id in IDS_REDES
}
HAY_REDES_REALES = len(CLAVES_REDES) == len(IDS_REDES) and all(
    (DATA / "precalc" / clave).is_dir() for clave in CLAVES_REDES.values()
)
KHP = "rl-khp-modal-20260101-0005"
KHP_ID = "rl-khp-modal"
AE_NOMBRE = "rl-ae-mlp-20260101-0100"
AE_ID = "rl-ae-mlp"
VENTANAS = (*partition.windows()[:11], partition.TEST_WINDOW)
H = 2
AVISO_SEMILLA = "Solo semilla 0"


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _energia(clave: str, root: Path, bandas_modos) -> None:
    """`energia.parquet` de una clave: `(banda, modo, k, gec, resto)`."""
    filas = []
    for ventana in VENTANAS:
        for banda, modo, k, gec, resto in bandas_modos:
            total = gec + resto
            filas.append(
                {
                    "banda": banda,
                    "modo": modo,
                    "ventana": ventana,
                    "k": k,
                    "gec": gec,
                    "resto": resto,
                    "total": total,
                    "pct_gec": 100.0 * gec / total if total > 0 else float("nan"),
                }
            )
    tabla = pd.DataFrame(
        filas, columns=["banda", "modo", *modes.ENERGIA_COLUMNS]
    )
    carpeta = precalc.carpeta(root, clave)
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(carpeta / precalc.ENERGIA_FILE, index=False)


def _reparto(clave: str, root: Path, principal: str) -> None:
    filas = [
        {
            "ventana": ventana,
            "banda": banda,
            "pct": 100.0 if banda == principal else 0.0,
        }
        for ventana in VENTANAS
        for banda in modes.BANDAS
    ]
    pd.DataFrame(filas, columns=list(modes.REPARTO_COLUMNS)).to_parquet(
        precalc.carpeta(root, clave) / precalc.REPARTO_FILE, index=False
    )


def _condicion(clave: str, root: Path, valor: float = 1.0) -> None:
    carpeta = precalc.carpeta(root, clave)
    (carpeta / precalc.CONDICION_FILE).write_text(
        json.dumps({ventana: valor for ventana in VENTANAS}), encoding="utf-8"
    )


def _escribir_koopman(root: Path, clave: str, x5: bool) -> None:
    """Precálculo de Koopman en formato DMD; `@x5` con otra banda y modos."""
    carpeta = precalc.carpeta(root, clave)
    carpeta.mkdir(parents=True, exist_ok=True)
    filas: list[dict] = []
    formas: dict[str, np.ndarray] = {}
    angulo = 2.0 * np.pi / 24.0
    pesos = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
    for ventana in VENTANAS:
        lambdas = [
            complex(0.98, 0.0),
            complex(0.95 * np.cos(angulo), 0.95 * np.sin(angulo)),
        ]
        for j, lam in enumerate(lambdas):
            fila = {
                "ventana": ventana,
                "k": 2 * j,
                "lambda_re": lam.real,
                "lambda_im": lam.imag,
            }
            for serie, peso in zip(config.ALL_SERIES, pesos):
                fila[f"peso_{serie}"] = peso
            filas.append(fila)
        phi = np.zeros((H * len(config.ALL_SERIES), 2), dtype=complex)
        phi[0, 0] = 1.0
        phi[1, 0] = 0.5
        phi[0, 1] = 1.0
        phi[2, 1] = 0.3
        formas[ventana] = phi.astype(np.complex64)
    pd.DataFrame(filas, columns=list(familias.columnas_ventanas())).to_parquet(
        carpeta / precalc.VENTANAS_FILE, index=False
    )
    pares = [
        {
            "ventana": ventana,
            "i": j,
            "j": j,
            "similitud": 0.98 if j == 0 else 0.95,
        }
        for ventana in VENTANAS[1:]
        for j in (0, 1)
    ]
    pd.DataFrame(pares, columns=list(familias.PARES_COLUMNS)).to_parquet(
        carpeta / precalc.PARES_FILE, index=False
    )
    np.savez(carpeta / precalc.FORMAS_FILE, **formas)
    if x5:
        _energia(
            clave,
            root,
            [("semidiario", 1, 2, 10.0, 5.0), ("semidiario", 2, 4, 8.0, 2.0)],
        )
        _reparto(clave, root, "semidiario")
        _condicion(clave, root, 2.0)
    else:
        _energia(
            clave,
            root,
            [("diario", 1, 2, 1.0, 3.0), ("lento", 1, 0, 2.0, 2.0)],
        )
        _reparto(clave, root, "diario")
        _condicion(clave, root, 1.0)


def _escribir_ae(root: Path, clave: str) -> None:
    """AE: solo energía, reparto y condición (sin `V_r` ni Φ)."""
    carpeta = precalc.carpeta(root, clave)
    carpeta.mkdir(parents=True, exist_ok=True)
    _energia(
        clave,
        root,
        [("diario", 1, 2, 4.0, 1.0), ("lento", 1, 0, 2.0, 2.0)],
    )
    _reparto(clave, root, "diario")
    _condicion(clave, root, 1.5)


def _datos_redes(datos_sinteticos, tmp_path) -> Path:
    """Copia del fixture con precálculo de redes para KHP, `@x5` y un AE."""
    root = tmp_path / "data"
    shutil.copytree(datos_sinteticos["root"], root)
    zona = root / "training" / KHP / "zona"
    (zona / "params.json").write_text(
        json.dumps(
            {
                "campana": KHP,
                "run": "zona",
                "modelo": "koopman_hp",
                "params": {
                    "h": H,
                    "m": 0,
                    "entradas": [],
                    "meteo": [],
                    "control": [],
                },
                "entradas": [],
                "meteo": [],
                "control": [],
                "retardos_meteo": 24,
            }
        ),
        encoding="utf-8",
    )
    _escribir_koopman(root, KHP, x5=False)
    _escribir_koopman(root, f"{KHP}@x5", x5=True)

    origen = root / "training" / datos_sinteticos["training"]["ae_fija"]
    destino = root / "training" / AE_NOMBRE
    shutil.copytree(origen, destino)
    doc = json.loads((destino / "campaign.json").read_text(encoding="utf-8"))
    doc.update({"campana": AE_NOMBRE, "nombre": AE_ID})
    (destino / "campaign.json").write_text(json.dumps(doc), encoding="utf-8")
    _escribir_ae(root, AE_NOMBRE)

    path = root / "dashboard-modelos.json"
    config_doc = json.loads(path.read_text(encoding="utf-8"))
    if AE_ID not in config_doc["visibles"]:
        config_doc["visibles"].append(AE_ID)
    path.write_text(json.dumps(config_doc), encoding="utf-8")
    return root


def _run() -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    return at


def _labels(at: AppTest) -> list[str]:
    return [item.label for item in at.selectbox]


def test_energia_koopman_sin_semilla_ni_empuje(datos_sinteticos, tmp_path, monkeypatch):
    root = _datos_redes(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = _run()
    at.selectbox(key="dmd_grupo").set_value("Koopman").run()
    at.selectbox(key="dmd_campana").set_value(KHP).run()

    assert not at.exception
    labels = _labels(at)
    assert "Banda" in labels and "Modo de la banda" in labels
    for prohibido in ("Semilla", "Corte", "Momento", "Ventana"):
        assert prohibido not in labels
    assert at.selectbox(key="redes_banda").options == ["diario", "lento"]
    assert at.selectbox(key="redes_modo").options == ["1"]
    assert at.selectbox(key="redes_modo").value == 1
    captions = [item.value for item in at.caption]
    assert any(AVISO_SEMILLA in texto for texto in captions)
    assert any("no se promedian semillas" in texto for texto in captions)
    subheaders = {item.value for item in at.subheader}
    assert {
        "Energía del modo elegido",
        "Condición de la matriz de modos",
        "Reparto por banda",
    } <= subheaders
    assert "Empuje del calendario" not in subheaders


def test_energia_x5_lee_su_carpeta(datos_sinteticos, tmp_path, monkeypatch):
    root = _datos_redes(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = _run()
    at.selectbox(key="dmd_grupo").set_value("Koopman").run()
    at.selectbox(key="dmd_campana").set_value(f"{KHP}@x5").run()

    assert not at.exception
    assert at.selectbox(key="redes_banda").options == ["semidiario"]
    assert at.selectbox(key="redes_modo").options == ["1", "2"]
    at.selectbox(key="redes_modo").set_value(2).run()
    assert not at.exception


def test_energia_ae_en_latente(datos_sinteticos, tmp_path, monkeypatch):
    root = _datos_redes(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = _run()
    at.selectbox(key="dmd_grupo").set_value("AE").run()
    at.selectbox(key="dmd_campana").set_value(AE_NOMBRE).run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any(AVISO_SEMILLA in texto for texto in captions)
    assert any("latente" in texto and "sin Φ por serie" in texto for texto in captions)
    assert any("no comparable con DMD en µg/m³" in texto for texto in captions)
    subheaders = {item.value for item in at.subheader}
    assert "Empuje del calendario" not in subheaders
    assert {"Energía del modo elegido", "Reparto por banda"} <= subheaders
    labels = _labels(at)
    for prohibido in ("Semilla", "Corte", "Momento", "Ventana"):
        assert prohibido not in labels


def test_familias_koopman_mapa_detalle_forma(datos_sinteticos, tmp_path, monkeypatch):
    root = _datos_redes(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()
    at.selectbox(key="dmd_grupo").set_value("Koopman").run()
    at.selectbox(key="dmd_campana").set_value(KHP).run()
    at.selectbox(key="familias_persistencia").set_value(10).run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any(AVISO_SEMILLA in texto for texto in captions)
    subheaders = {item.value for item in at.subheader}
    assert {"Mapa", "Detalle", "Forma"} <= subheaders
    assert len(at.get("plotly_chart")) >= 4
    labels = _labels(at)
    assert "Semilla" not in labels and "Banda" not in labels


def test_familias_ae_fuera_y_aviso_si_se_abre(datos_sinteticos, tmp_path, monkeypatch):
    root = _datos_redes(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()
    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any(
        AE_ID in texto and cobertura.MOTIVO_AE_SIN_PHI in texto
        for texto in captions
    )
    assert "AE" not in at.selectbox(key="dmd_grupo").options

    monkeypatch.setattr(
        filters,
        "dmd_sidebar",
        lambda *args, **kwargs: filters.DmdSeleccion(AE_NOMBRE, "diario", 1),
    )
    abierto = _run()
    assert not abierto.exception
    assert any(
        "Familias no aplica a AE" in item.value for item in abierto.warning
    )
    assert not abierto.get("plotly_chart")


def test_sin_precalculo_de_redes_muestra_el_comando(
    datos_sinteticos, tmp_path, monkeypatch
):
    root = _datos_redes(datos_sinteticos, tmp_path)
    (precalc.carpeta(root, KHP) / precalc.REPARTO_FILE).unlink()
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = _run()
    at.selectbox(key="dmd_grupo").set_value("Koopman").run()
    at.selectbox(key="dmd_campana").set_value(KHP).run()

    assert not at.exception
    assert any(
        "precalc_redes.py" in item.value and KHP in item.value
        for item in at.error
    )
    assert not models.es_redes("dmd-20260101-0000")


@pytest.mark.real
@pytest.mark.skipif(
    not HAY_REDES_REALES, reason="sin el precálculo de redes real en data/"
)
def test_familias_y_energia_smoke_real_los_siete(monkeypatch):
    """Familias carga 4 Koopman y excluye AE; Energía carga 4 + 3 AE."""
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))

    monkeypatch.setenv("DASH_PAGE", "dmd_familias")
    familias_page = AppTest.from_file(str(RUNNER), default_timeout=600)
    familias_page.run()
    assert not familias_page.exception
    assert "AE" not in familias_page.selectbox(key="dmd_grupo").options
    captions = [item.value for item in familias_page.caption]
    assert any(cobertura.MOTIVO_AE_SIN_PHI in texto for texto in captions)
    familias_page.selectbox(key="dmd_grupo").set_value("Koopman").run()
    assert not familias_page.exception
    assert len(familias_page.selectbox(key="dmd_campana").options) == 4
    familias_page.radio(key="familias_umbral").set_value(0.8).run()
    familias_page.selectbox(key="familias_persistencia").set_value(3).run()
    for item in IDS_REDES:
        if not item.startswith("rl-khp-"):
            continue
        familias_page.selectbox(key="dmd_campana").set_value(
            CLAVES_REDES[item]
        ).run()
        assert not familias_page.exception, item
        assert any(
            AVISO_SEMILLA in caption.value
            for caption in familias_page.caption
        ), item
        assert "Mapa" in {entry.value for entry in familias_page.subheader}, item
        assert familias_page.get("plotly_chart"), item

    monkeypatch.setenv("DASH_PAGE", "dmd_energia")
    energia_page = AppTest.from_file(str(RUNNER), default_timeout=600)
    energia_page.run()
    assert not energia_page.exception
    for grupo, prefijo, esperados in (
        ("Koopman", "rl-khp-", 4),
        ("AE", "rl-ae-", 3),
    ):
        energia_page.selectbox(key="dmd_grupo").set_value(grupo).run()
        assert not energia_page.exception
        assert len(energia_page.selectbox(key="dmd_campana").options) == esperados
        for item in IDS_REDES:
            if not item.startswith(prefijo):
                continue
            energia_page.selectbox(key="dmd_campana").set_value(
                CLAVES_REDES[item]
            ).run()
            assert not energia_page.exception, item
            subheaders = {entry.value for entry in energia_page.subheader}
            assert "Empuje del calendario" not in subheaders, item
            textos = [caption.value for caption in energia_page.caption]
            assert any(AVISO_SEMILLA in texto for texto in textos), item
            if prefijo == "rl-ae-":
                assert any("latente" in texto for texto in textos), item
    st.cache_data.clear()
