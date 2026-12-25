"""Tests de `dashboard/calc/campaigns.py` (design 2)."""
from __future__ import annotations

import json

import pandas as pd

from sinca.dashboard.calc import campaigns


def _campana(
    root,
    nombre: str,
    resumen=None,
    *,
    metricas: bool = True,
    descartes: dict | None = None,
):
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    if metricas:
        pd.DataFrame({"campana": [], "serie": []}).to_parquet(
            folder / "metricas.parquet", index=False
        )
    if resumen is not None:
        (folder / "resumen.json").write_text(
            resumen if isinstance(resumen, str) else json.dumps(resumen),
            encoding="utf-8",
        )
    if descartes is not None:
        (folder / "descartes.json").write_text(json.dumps(descartes), encoding="utf-8")
    return folder


def _campaign_json(folder, modelo: str, params: dict | None = None) -> None:
    (folder / "campaign.json").write_text(
        json.dumps({"campana": folder.name, "modelo": modelo, "params": params or {}}),
        encoding="utf-8",
    )


def _zona(folder, archivo: str = campaigns.MODOS_FILE) -> None:
    """Archivo suelto de `zona/` (el fixture no lee su contenido)."""
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    path = zona / archivo
    if archivo.endswith(".parquet"):
        pd.DataFrame({"ventana": [], "k": []}).to_parquet(path, index=False)
    else:
        path.write_bytes(b"")


def _params_zona(
    folder,
    entradas=None,
    *,
    h=None,
    dim_estado=None,
    meteo=None,
    control=None,
    transformacion=None,
) -> None:
    """`zona/params.json` (design 9): sin `entradas` se omite el campo."""
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    doc = {"campana": folder.name, "modelo": "dmd_entradas"}
    if transformacion is not None:
        doc["params"] = {"transformacion": transformacion}
    if entradas is not None:
        doc["entradas"] = entradas
    if h is not None:
        doc["elegida"] = {"h": h, "r": 7, "control": "ridge-1e-4"}
    if dim_estado is not None:
        doc["dim_estado"] = dim_estado
    if meteo is not None:
        doc["meteo"] = meteo
    if control is not None:
        doc["control"] = control
    (zona / "params.json").write_text(json.dumps(doc), encoding="utf-8")


def _operadores(folder, filas: int) -> None:
    """`operadores.npz` con un `test_U` de `filas` filas (para deducir `h`)."""
    import numpy as np

    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    np.savez(zona / campaigns.OPERADORES_FILE, test_U=np.zeros((filas, 1)))


def _resumen(*estados: str, estado: str | None = None) -> dict:
    doc = {
        "campana": "x",
        "corridas": [{"run": f"r{index}", "estado": value} for index, value in enumerate(estados)],
    }
    if estado is not None:
        doc["estado"] = estado
    return doc


def test_sin_training_devuelve_vacio(tmp_path):
    inventario = campaigns.listar(tmp_path)

    assert inventario.campanas == ()
    assert inventario.avisos == ()


def test_lista_completa_y_deriva_estado(tmp_path):
    _campana(tmp_path, "completa", _resumen("SUCCEEDED", "SUCCEEDED"))
    _campana(tmp_path, "parcial", _resumen("SUCCEEDED", "FAILED"))

    inventario = campaigns.listar(tmp_path)

    assert [item.nombre for item in inventario.campanas] == ["completa", "parcial"]
    assert [item.estado for item in inventario.campanas] == [
        campaigns.COMPLETA,
        campaigns.PARCIAL,
    ]


def test_estado_leido_del_resumen(tmp_path):
    _campana(tmp_path, "con-estado", _resumen("FAILED", estado="COMPLETA"))

    inventario = campaigns.listar(tmp_path)

    assert inventario.campanas[0].estado == campaigns.COMPLETA


def test_fallida_no_aparece(tmp_path):
    _campana(tmp_path, "fallida", _resumen("FAILED", "FAILED"))

    assert campaigns.listar(tmp_path).campanas == ()


def test_descartada_no_aparece(tmp_path):
    _campana(
        tmp_path,
        "descartada",
        _resumen("SUCCEEDED"),
        descartes={"campana": {"motivo": "timeout", "fecha": "2026-11-28"}, "runs": {}},
    )
    _campana(
        tmp_path,
        "run-descartado",
        _resumen("SUCCEEDED"),
        descartes={"campana": None, "runs": {"pm25-enc": {"motivo": "x", "fecha": "y"}}},
    )

    assert campaigns.listar(tmp_path).campanas == ()


def test_sin_resumen_no_aparece(tmp_path):
    _campana(tmp_path, "sin-resumen", metricas=True)

    assert campaigns.listar(tmp_path).campanas == ()


def test_sin_metricas_no_aparece(tmp_path):
    _campana(tmp_path, "sin-metricas", _resumen("SUCCEEDED"), metricas=False)

    assert campaigns.listar(tmp_path).campanas == ()


def test_doble_codificado_se_lee(tmp_path):
    doble = json.dumps(json.dumps(_resumen("SUCCEEDED", "SUCCEEDED")))
    _campana(tmp_path, "doble", doble)

    inventario = campaigns.listar(tmp_path)

    assert [item.nombre for item in inventario.campanas] == ["doble"]
    assert inventario.campanas[0].estado == campaigns.COMPLETA


def test_resumen_ilegible_queda_fuera_con_aviso(tmp_path):
    folder = _campana(tmp_path, "rota", _resumen("SUCCEEDED"))
    (folder / "resumen.json").write_text("{ no es json", encoding="utf-8")

    inventario = campaigns.listar(tmp_path)

    assert inventario.campanas == ()
    assert any("rota" in aviso and "ilegible" in aviso for aviso in inventario.avisos)


def test_baseline_existentes_respeta_orden(tmp_path):
    for nombre in reversed(campaigns.BASELINE):
        _campana(tmp_path, nombre, _resumen("SUCCEEDED"))

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert campaigns.baseline_existentes(nombres) == list(campaigns.BASELINE)


def test_baseline_existentes_sin_las_tres(tmp_path):
    _campana(tmp_path, campaigns.BASELINE[1], _resumen("SUCCEEDED"))

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert campaigns.baseline_existentes(nombres) == [campaigns.BASELINE[1]]


def test_grupo_es_la_familia_del_modelo(tmp_path):
    dmd = _campana(tmp_path, "dmd-meteo-cal-20261202-0002")
    _campaign_json(dmd, "dmd_entradas")
    persistencia = _campana(tmp_path, "persistencia-20261127-2352")
    _campaign_json(persistencia, "persistencia")

    assert campaigns.grupo(tmp_path, dmd.name) == "DMDc"
    assert campaigns.grupo(tmp_path, persistencia.name) == "Referencias"


def test_grupos_todos_primero_y_familias_ordenadas(tmp_path):
    nombres = ["dmd-sin-pesos-20260101-0000", "rl-ae-mlp-20260101-0001", "persistencia-20260101-0002"]
    for nombre, modelo in zip(
        nombres, ("dmd", "ae_dmd", "persistencia")
    ):
        _campaign_json(_campana(tmp_path, nombre), modelo)

    assert campaigns.grupos(tmp_path, nombres) == [
        campaigns.TODOS,
        "AE",
        "DMD",
        "Referencias",
    ]


def test_en_grupo_filtra_por_familia_y_todos_no_filtra(tmp_path):
    nombres = ["dmd-sin-pesos-20260101-0000", "rl-ae-mlp-20260101-0001", "persistencia-20260101-0002"]
    for nombre, modelo in zip(
        nombres, ("dmd", "ae_dmd", "persistencia")
    ):
        _campaign_json(_campana(tmp_path, nombre), modelo)

    assert campaigns.en_grupo(tmp_path, nombres, campaigns.TODOS) == nombres
    assert campaigns.en_grupo(tmp_path, nombres, "DMD") == [nombres[0]]
    assert campaigns.en_grupo(tmp_path, nombres, "Referencias") == [nombres[2]]


def test_descriptivo_por_modelo(tmp_path):
    casos = [
        ("persistencia-20261127-2352", "persistencia", {}, "Persistencia"),
        ("lightgbm-a-20261128-1127", "lightgbm_a", {}, "LightGBM A"),
        ("lightgbm-b-20261128-1128", "lightgbm_b", {}, "LightGBM B"),
        (
            "dmd-sin-pesos-20261129-0044",
            "dmd",
            {"pesos": False},
            "DMD · sin entradas · sin pesos",
        ),
        (
            "dmd-meteo-cal-20261202-0002",
            "dmd_entradas",
            {"entradas": ["meteo", "calendario"], "pesos": False},
            "DMDc · meteo + calendario · sin pesos",
        ),
        (
            "dmda-meteo-20261205-1958",
            "dmd_entradas",
            {"entradas": ["meteo"], "pesos": True, "espacio": "ampliado"},
            "DMDc ampliado · meteo · con pesos",
        ),
        (
            "aedmdg-mlp-b05-20261207-0239",
            "ae_dmd",
            {"entradas": ["meteo"], "encoder": "mlp", "beta": 0.5, "busqueda": "gec"},
            "AE MLP · β 0,5 · meteo · búsqueda GEC",
        ),
        (
            "aedmd-log-20261207-1641",
            "ae_dmd",
            {
                "entradas": ["meteo"],
                "encoder": "conv1d",
                "beta": 0,
                "transformacion": "log1p",
            },
            "AE Conv1D · β 0 · meteo · log1p",
        ),
        (
            "koop-gru-cal-20261210-0001",
            "koopman",
            {"entradas": ["meteo", "calendario"], "encoder": "gru"},
            "Koopman · GRU · meteo + calendario",
        ),
        (
            "koop-mlp-20261210-0002",
            "koopman",
            {"entradas": ["meteo"], "encoder": "mlp"},
            "Koopman · MLP · meteo",
        ),
    ]
    for nombre, modelo, params, esperado in casos:
        folder = _campana(tmp_path, nombre, _resumen("SUCCEEDED"))
        _campaign_json(folder, modelo, params)
        assert campaigns.descriptivo(folder) == esperado


def test_descriptivo_sin_campaign_json_y_campo_desconocido(tmp_path):
    sin_doc = _campana(tmp_path, "sin-doc-20260101-0000", _resumen("SUCCEEDED"))
    desconocido = _campana(tmp_path, "raro-20260101-0001", _resumen("SUCCEEDED"))
    _campaign_json(desconocido, "modelo_raro", {"campo": "x"})

    assert campaigns.descriptivo(sin_doc) == ""
    assert campaigns.descriptivo(desconocido) == ""


def test_opcion_usa_nombre_corto_y_descriptivo(tmp_path):
    folder = _campana(
        tmp_path, "persistencia-20261127-2352", _resumen("SUCCEEDED")
    )
    _campaign_json(folder, "persistencia")

    assert campaigns.opcion(folder.name, folder) == "persistencia — Persistencia"
    assert campaigns.nombre_corto("smoke") == "smoke"


def test_etiquetas_tabla_usa_el_nombre_corto(tmp_path):
    nombres = ["dmd-log-20261207-1643", "dmd-log-20261207-1643@bc", "smoke"]

    etiquetas = campaigns.etiquetas_tabla(nombres)

    assert etiquetas["dmd-log-20261207-1643"] == "dmd-log"
    assert etiquetas["dmd-log-20261207-1643@bc"] == "dmd-log@bc"
    assert etiquetas["smoke"] == "smoke"


def test_etiquetas_tabla_repite_el_nombre_completo_si_choca():
    nombres = ["dmd-20261207-0001", "dmd-20261208-0002"]

    etiquetas = campaigns.etiquetas_tabla(nombres)

    assert etiquetas == {nombre: nombre for nombre in nombres}


def test_etiquetas_tabla_con_directorio_usa_la_etiqueta_visible(tmp_path):
    nombre = "rl-khp-modal-20260101-0000"
    folder = _campana(tmp_path, nombre)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": "rl-khp-modal",
                "modelo": "koopman_hp",
                "params": {"entradas": ["meteo", "calendario"], "decoder": "mlp"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": ["rl-khp-modal"], "sin_selector": []}),
        encoding="utf-8",
    )

    etiquetas = campaigns.etiquetas_tabla(
        [nombre, f"{nombre}@v0", f"{nombre}@v241"], tmp_path
    )

    assert etiquetas[nombre] == "rl-khp-modal · sin calibrar"
    assert etiquetas[f"{nombre}@v0"] == "rl-khp-modal · V0"
    assert etiquetas[f"{nombre}@v241"] == "rl-khp-modal · V2+V4+V1"


def test_etiquetas_tabla_sin_selector_usa_solo_el_nombre(tmp_path):
    nombre = "dmd-meteo-20261207-1643"
    folder = _campana(tmp_path, nombre)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": "dmd-meteo",
                "modelo": "dmd",
                "params": {"entradas": ["meteo"], "pesos": False},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": ["dmd-meteo"], "sin_selector": ["dmd-meteo"]}),
        encoding="utf-8",
    )

    etiquetas = campaigns.etiquetas_tabla([nombre], tmp_path)

    assert etiquetas[nombre] == "dmd-meteo"


def test_renombrar_la_columna_campana():
    frame = pd.DataFrame({"campana": ["a-20261207-0001", "otra"], "valor": [1.0, 2.0]})

    out = campaigns.renombrar(frame, {"a-20261207-0001": "a"})

    assert list(out["campana"]) == ["a", "otra"]
    assert list(frame["campana"]) == ["a-20261207-0001", "otra"]


def test_etiqueta_grupo_es_la_familia_sin_fecha(tmp_path):
    nombres = [
        "aedmdg-mlp-b05-20261207-0239",
        "aedmdg-conv-b0-20261207-0240",
        "aedmd-meteo-mlp-b0-log-20261207-1641",
    ]
    for nombre, modelo, params in (
        (nombres[0], "ae_dmd", {"busqueda": "gec"}),
        (nombres[1], "ae_dmd", {"busqueda": "gec"}),
        (nombres[2], "ae_dmd", {"transformacion": "log1p"}),
    ):
        folder = _campana(tmp_path, nombre, _resumen("SUCCEEDED"))
        _campaign_json(folder, modelo, params)

    assert campaigns.etiqueta_grupo(tmp_path, nombres, "AE") == "AE"
    assert "2026-12-07" not in campaigns.etiqueta_grupo(tmp_path, nombres, "AE")
    assert campaigns.etiqueta_grupo(tmp_path, nombres, campaigns.TODOS) == (
        campaigns.TODOS
    )
    assert campaigns.familias(tmp_path, nombres, "AE") == "AE"
    assert campaigns.familias(tmp_path, nombres, campaigns.TODOS) == ""


def test_estado_derivado_sin_corridas_es_fallida():
    assert campaigns.estado({"corridas": []}) == campaigns.FALLIDA


def test_fixture_training_lista_el_baseline(datos_sinteticos):
    from sinca.dashboard.data import data_dir

    inventario = campaigns.listar(data_dir())

    training = datos_sinteticos["training"]
    esperadas = [
        *training["baseline"],
        training["dmd"],
        *campaigns_dmd_fixture(datos_sinteticos),
        training["ae_fija"],
        training["ae_gec"],
        training["ae_log"],
        training["sel_lgbm"],
    ]
    assert sorted(item.nombre for item in inventario.campanas) == sorted(esperadas)
    assert all(item.estado == campaigns.COMPLETA for item in inventario.campanas)


def campaigns_dmd_fixture(datos_sinteticos) -> list[str]:
    """Las campañas del fixture con `zona/modos.parquet` (011 y la log)."""
    training = datos_sinteticos["training"]
    return [
        training["dmd_base96"],
        training["dmd_cal"],
        training["dmd_meteo_cal"],
        training["dmd_log"],
    ]


def test_listar_dmd_sin_modos_no_aparece(tmp_path):
    _campana(tmp_path, "sin-zona", _resumen("SUCCEEDED"))

    assert campaigns.listar_dmd(tmp_path).campanas == ()


def test_listar_dmd_con_modos_aparece(tmp_path):
    _zona(_campana(tmp_path, "con-zona", _resumen("SUCCEEDED")))

    inventario = campaigns.listar_dmd(tmp_path)

    assert [item.nombre for item in inventario.campanas] == ["con-zona"]


def test_listar_dmd_descartada_no_aparece(tmp_path):
    folder = _campana(
        tmp_path,
        "descartada",
        _resumen("SUCCEEDED"),
        descartes={"campana": {"motivo": "timeout", "fecha": "2026-11-28"}, "runs": {}},
    )
    _zona(folder)

    assert campaigns.listar_dmd(tmp_path).campanas == ()


def test_listar_dmd_con_operadores(tmp_path):
    folder = _campana(tmp_path, "con-operadores", _resumen("SUCCEEDED"))
    _zona(folder, campaigns.OPERADORES_FILE)

    assert campaigns.listar_dmd(tmp_path).campanas == ()
    assert [
        item.nombre
        for item in campaigns.listar_dmd(tmp_path, campaigns.OPERADORES_FILE).campanas
    ] == ["con-operadores"]


def test_listar_dmd_incluye_las_campanas_con_meteo(tmp_path):
    meteo = _campana(tmp_path, "dmd-meteo", _resumen("SUCCEEDED"))
    _params_zona(meteo, ["meteo", "calendario"])
    cal = _campana(tmp_path, "dmd-cal", _resumen("SUCCEEDED"))
    _params_zona(cal, ["calendario"])
    control = _campana(tmp_path, "dmd-base", _resumen("SUCCEEDED"))
    _params_zona(control, [])
    vieja = _campana(tmp_path, "dmd-sin-entradas", _resumen("SUCCEEDED"))
    for folder in (meteo, cal, control, vieja):
        for archivo in (campaigns.MODOS_FILE, campaigns.OPERADORES_FILE):
            _zona(folder, archivo)

    for archivo in (campaigns.MODOS_FILE, campaigns.OPERADORES_FILE):
        nombres = [
            item.nombre for item in campaigns.listar_dmd(tmp_path, archivo).campanas
        ]
        assert nombres == ["dmd-base", "dmd-cal", "dmd-meteo", "dmd-sin-entradas"]

    assert [item.nombre for item in campaigns.listar(tmp_path).campanas] == [
        "dmd-base",
        "dmd-cal",
        "dmd-meteo",
        "dmd-sin-entradas",
    ]


def test_zona_info_con_entradas(tmp_path):
    folder = _campana(tmp_path, "dmd-meteo-cal", _resumen("SUCCEEDED"))
    _params_zona(
        folder,
        ["meteo", "calendario"],
        h=96,
        dim_estado=696,
        meteo=["Nielol|pres"],
        control=["fourier_daily_sin", "is_holiday"],
    )

    info = campaigns.zona_info(folder)

    assert info.entradas == ("meteo", "calendario")
    assert info.h == 96
    assert info.dim_estado == 696
    assert info.meteo == ("Nielol|pres",)
    assert info.control == ("fourier_daily_sin", "is_holiday")


def test_zona_info_lee_espacio_y_retardos_meteo(tmp_path):
    folder = _campana(tmp_path, "dmd-ampliado", _resumen("SUCCEEDED"))
    _params_zona(folder, ["meteo"], h=144, dim_estado=1104, meteo=["Nielol|pres"])
    path = folder / "zona" / "params.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["espacio"] = "ampliado"
    doc["retardos_meteo"] = 48
    path.write_text(json.dumps(doc), encoding="utf-8")

    info = campaigns.zona_info(folder)

    assert info.espacio == "ampliado"
    assert info.retardos_meteo == 48


def test_zona_info_sin_espacio_es_base_y_24(tmp_path):
    folder = _campana(tmp_path, "dmd-011", _resumen("SUCCEEDED"))
    _params_zona(folder, ["meteo"], h=96, meteo=["Nielol|pres"])

    info = campaigns.zona_info(folder)

    assert info.espacio == "base"
    assert info.retardos_meteo == 24


def test_zona_info_solo_con_calendario(tmp_path):
    folder = _campana(tmp_path, "dmd-cal", _resumen("SUCCEEDED"))
    _params_zona(folder, ["calendario"], h=6, control=["is_holiday"])

    info = campaigns.zona_info(folder)

    assert info.entradas == ("calendario",)
    assert info.meteo == ()
    assert info.dim_estado == 36


def test_zona_info_sin_entradas_es_la_de_009(tmp_path):
    folder = _campana(tmp_path, "dmd-009", _resumen("SUCCEEDED"))
    _params_zona(folder, h=72)

    info = campaigns.zona_info(folder)

    assert info.entradas == ()
    assert info.h == 72
    assert info.dim_estado == 432


def test_zona_info_lee_params_de_rl(tmp_path):
    folder = _campana(tmp_path, "rl-ae-mlp-cal", _resumen("SUCCEEDED"))
    zona = folder / "zona"
    zona.mkdir()
    doc = {
        "params": {
            "h": 144,
            "m": 48,
            "entradas": ["meteo", "calendario"],
            "meteo": ["Nielol|pres"],
            "control": ["fourier_daily_sin"],
            "retardos_meteo": 48,
        }
    }
    (zona / "params.json").write_text(json.dumps(doc), encoding="utf-8")

    info = campaigns.zona_info(folder)

    assert info.h == 144
    assert info.m == 48
    assert info.entradas == ("meteo", "calendario")
    assert info.meteo == ("Nielol|pres",)
    assert info.control == ("fourier_daily_sin",)
    assert info.retardos_meteo == 48
    assert info.dim_estado == 6 * 144


def test_zona_info_arriba_manda_sobre_params(tmp_path):
    folder = _campana(tmp_path, "rl-ae-mlp", _resumen("SUCCEEDED"))
    zona = folder / "zona"
    zona.mkdir()
    doc = {
        "params": {"h": 144, "m": 24, "entradas": ["meteo"]},
        "entradas": ["meteo", "calendario"],
        "elegida": {"h": 72},
        "retardos_meteo": 24,
        "dim_estado": 500,
    }
    (zona / "params.json").write_text(json.dumps(doc), encoding="utf-8")

    info = campaigns.zona_info(folder)

    assert info.h == 72
    assert info.m == 24
    assert info.entradas == ("meteo", "calendario")
    assert info.dim_estado == 500


def test_zona_info_ilegible_deduce_h_de_operadores(tmp_path):
    folder = _campana(tmp_path, "rota", _resumen("SUCCEEDED"))
    _zona(folder)
    (folder / "zona" / "params.json").write_text("{ no es json", encoding="utf-8")
    _operadores(folder, 6 * 72)

    info = campaigns.zona_info(folder)

    assert info.entradas == ()
    assert info.h == 72
    assert info.dim_estado == 432


def test_zona_info_deduce_h_con_meteo(tmp_path):
    folder = _campana(tmp_path, "sin-h", _resumen("SUCCEEDED"))
    _params_zona(
        folder,
        ["meteo"],
        meteo=["a|pres", "b|temp", "c|wspd"],
    )
    _operadores(folder, 6 * 48 + 24 * 3)

    info = campaigns.zona_info(folder)

    assert info.h == 48
    assert info.dim_estado == 6 * 48


def test_listar_dmd_con_params_ilegibles_mantiene_la_campana(tmp_path):
    folder = _campana(tmp_path, "rota", _resumen("SUCCEEDED"))
    _zona(folder)
    (folder / "zona" / "params.json").write_text("{ no es json", encoding="utf-8")

    assert [item.nombre for item in campaigns.listar_dmd(tmp_path).campanas] == ["rota"]


def test_fixture_dmd_es_la_campana_dmd(datos_sinteticos):
    from sinca.dashboard.data import data_dir

    inventario = campaigns.listar_dmd(data_dir())

    assert [item.nombre for item in inventario.campanas] == [
        datos_sinteticos["training"]["dmd"],
        *campaigns_dmd_fixture(datos_sinteticos),
    ]


def test_ae_dmd_carga_en_modelos_y_queda_fuera_de_dmd(tmp_path):
    """Campana `ae_dmd`: `zona/` sin `modos.parquet` ni `operadores.npz` (6.3)."""
    folder = _campana(tmp_path, "aedmd-meteo-mlp-b1-20261206-0100", _resumen("SUCCEEDED"))
    zona = folder / "zona"
    zona.mkdir()
    (zona / "params.json").write_text(
        json.dumps({"modelo": "ae_dmd", "entradas": ["meteo"]}), encoding="utf-8"
    )
    (zona / "configs.json").write_text(json.dumps({"configs": []}), encoding="utf-8")
    _zona(folder, "reconstruccion.parquet")
    (zona / "entrenamiento.json").write_text(json.dumps({"semillas": []}), encoding="utf-8")

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert folder.name in nombres
    assert campaigns.listar_dmd(tmp_path, campaigns.MODOS_FILE).campanas == ()
    assert campaigns.listar_dmd(tmp_path, campaigns.OPERADORES_FILE).campanas == ()

# --- Campanas con `transformacion = "log1p"` (design 9, 4.4) ----------------
def test_listar_dmd_incluye_la_campana_log(tmp_path):
    """D51: las log1p entran a las páginas DMD; solo quedan fuera del SHAP."""
    folder = _campana(tmp_path, "dmda-meteo-log", _resumen("SUCCEEDED"))
    _params_zona(folder, ["meteo"], transformacion="log1p")
    _zona(folder, campaigns.MODOS_FILE)

    assert [item.nombre for item in campaigns.listar_dmd(tmp_path).campanas] == [
        "dmda-meteo-log"
    ]
    assert [item.nombre for item in campaigns.listar(tmp_path).campanas] == [
        "dmda-meteo-log"
    ]


def test_listar_dmd_incluye_la_campana_sin_transformacion(tmp_path):
    folder = _campana(tmp_path, "dmda-meteo", _resumen("SUCCEEDED"))
    _params_zona(folder, ["meteo"], transformacion="ninguna")
    _zona(folder, campaigns.MODOS_FILE)

    assert [item.nombre for item in campaigns.listar_dmd(tmp_path).campanas] == [
        "dmda-meteo"
    ]


def test_listar_dmd_sin_params_json_no_filtra(tmp_path):
    folder = _campana(tmp_path, "dmda-meteo", _resumen("SUCCEEDED"))
    _zona(folder, campaigns.MODOS_FILE)

    assert [item.nombre for item in campaigns.listar_dmd(tmp_path).campanas] == [
        "dmda-meteo"
    ]


# --- Salida alterna `@bc` como campaña (design 3) ----------------------------
def _bc(folder, *runs: str) -> None:
    """`predictions_bc.parquet` y `metrics_bc.json` en los runs de la campaña."""
    for run in runs:
        path = folder / run
        path.mkdir(exist_ok=True)
        pd.DataFrame({"y_pred": []}).to_parquet(
            path / campaigns.BC_PREDICCIONES, index=False
        )
        (path / campaigns.BC_METRICAS).write_text("{}", encoding="utf-8")


def _series(folder, *runs: str) -> None:
    """`campaign.json` con las corridas indicadas."""
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": folder.name,
                "modelo": "dmd",
                "series": list(runs),
            }
        ),
        encoding="utf-8",
    )


def test_listar_no_suma_la_alterna_bc(tmp_path):
    folder = _campana(tmp_path, "dmd-log-20261207-1643", _resumen("SUCCEEDED"))
    _series(folder, "pm25-enc", "pm10-enc")
    _bc(folder, "pm25-enc", "pm10-enc")

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert nombres == ["dmd-log-20261207-1643"]


def _v241(folder, *runs: str) -> None:
    """`predictions_v241.parquet` en los runs de la campaña (sin métricas)."""
    for run in runs:
        path = folder / run
        path.mkdir(exist_ok=True)
        pd.DataFrame({"y_pred": []}).to_parquet(
            path / campaigns.V241_PREDICCIONES, index=False
        )


def test_listar_no_suma_v241_como_campana(tmp_path):
    folder = _campana(tmp_path, "cal-khp-lc-20261218-0235", _resumen("SUCCEEDED"))
    _series(folder, "pm25-enc", "pm10-enc")
    _v241(folder, "pm25-enc", "pm10-enc")

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert nombres == ["cal-khp-lc-20261218-0235"]


def test_v241_no_aparece_si_falta_un_run(tmp_path):
    folder = _campana(tmp_path, "cal-khp-lc-20261218-0235", _resumen("SUCCEEDED"))
    _series(folder, "pm25-enc", "pm10-enc")
    _v241(folder, "pm25-enc")

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert nombres == ["cal-khp-lc-20261218-0235"]


def test_sufijos_de_alterna_se_generalizan():
    nombre = "cal-khp-rid-c-20261218-0236@v241"
    assert campaigns.es_alterna(nombre)
    assert campaigns.es_alterna("dmd-20260101-0000@ridge")
    assert campaigns.es_alterna("dmd-20260101-0000@pre")
    assert campaigns.sufijo_alterna(nombre) == "v241"
    assert campaigns.base_campana(nombre) == "cal-khp-rid-c-20261218-0236"
    assert campaigns.nombre_corto(nombre) == "cal-khp-rid-c@v241"
    assert not campaigns.es_alterna("dmd-20260101-0000")


def test_descriptivo_de_calibracion(tmp_path):
    v0 = _campana(tmp_path, "cal-dmdc-20261217-2223")
    _campaign_json(
        v0,
        "dmd_entradas",
        {"entradas": ["meteo"], "calibracion": {"modo": "final"}},
    )
    epoca = _campana(tmp_path, "calep-khp-lc-20261218-1501")
    _campaign_json(
        epoca,
        "koopman_hp",
        {"entradas": ["meteo"], "calibracion": {"modo": "epoca"}},
    )
    control = _campana(tmp_path, "calep-khp-lc-ctl-20261218-1502")
    _campaign_json(
        control,
        "koopman_hp",
        {"entradas": ["meteo"], "calibracion": {"modo": "epoca", "control": True}},
    )

    assert campaigns.descriptivo(v0) == "DMDc · meteo · calibrada V0"
    assert campaigns.descriptivo(epoca).endswith("calibrada por época")
    assert campaigns.descriptivo(control).endswith("calibrada por época · control")


def test_opcion_y_etiquetas_de_v241_y_bc_sin_marca_vieja(tmp_path):
    folder = _campana(tmp_path, "cal-khp-rid-c-20261218-0236", _resumen("SUCCEEDED"))
    _campaign_json(
        folder,
        "koopman_hp",
        {
            "entradas": ["meteo"],
            "decoder": "mlp",
            "aumentado": False,
            "calibracion": {"modo": "final"},
        },
    )
    v241 = f"{folder.name}@v241"
    bc = f"{folder.name}@bc"

    assert campaigns.opcion(v241, folder).endswith("calibrada V0 · V2+V4+V1")
    assert "corrección" not in campaigns.opcion(bc, folder)
    etiquetas = campaigns.etiquetas_tabla([folder.name, v241, bc], tmp_path)
    assert etiquetas[v241].endswith("calibrada V0 · V2+V4+V1")
    assert "corrección" not in etiquetas[bc]
    assert "sin calibrar" not in etiquetas[bc]


def test_alterna_sin_salida_no_aparece(tmp_path):
    folder = _campana(tmp_path, "dmd-20261207-1643", _resumen("SUCCEEDED"))
    _series(folder, "pm25-enc", "pm10-enc")
    _bc(folder, "pm25-enc")

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert nombres == ["dmd-20261207-1643"]


def test_alterna_bc_no_se_lista(tmp_path):
    folder = _campana(
        tmp_path, "dmd-20261207-1643", _resumen("SUCCEEDED", "FAILED")
    )
    _series(folder, "pm25-enc")
    _bc(folder, "pm25-enc")

    inventario = campaigns.listar(tmp_path)

    assert [item.nombre for item in inventario.campanas] == ["dmd-20261207-1643"]
    assert inventario.campanas[0].estado == campaigns.PARCIAL


def test_familia_corta_de_la_alterna_bc_no_agrega_marca(tmp_path):
    folder = _campana(tmp_path, "dmd-log-20261207-1643", _resumen("SUCCEEDED"))
    _campaign_json(
        folder,
        "dmd_entradas",
        {"entradas": ["meteo"], "transformacion": "log1p"},
    )

    assert campaigns.familia_corta(folder) == "DMDc · log1p"
    assert campaigns.familia_corta(folder, alterna=True) == "DMDc · log1p"


def test_descriptivo_koopman_hp(tmp_path):
    casos = [
        (
            "khp-lin-aug-20261213-0001",
            {"decoder": "lineal", "aumentado": True},
            "Koopman HP · lineal · aumentado · meteo + calendario",
        ),
        (
            "khp-mlp-20261213-0002",
            {"decoder": "mlp", "aumentado": False},
            "Koopman HP · MLP · sin aumentar · meteo + calendario",
        ),
    ]
    for nombre, params, esperado in casos:
        folder = _campana(tmp_path, nombre)
        _campaign_json(
            folder,
            "koopman_hp",
            {**params, "entradas": ["meteo", "calendario"]},
        )
        assert campaigns.descriptivo(folder) == esperado


def test_koopman_hp_sin_decoder_ni_estado(tmp_path):
    folder = _campana(tmp_path, "khp-20261213-0003")
    _campaign_json(folder, "koopman_hp", {"entradas": ["meteo"]})

    assert campaigns.descriptivo(folder) == "Koopman HP · meteo"
