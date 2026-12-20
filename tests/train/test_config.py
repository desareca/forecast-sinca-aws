"""Tests de la config de una corrida (`sinca.train.config`)."""
from __future__ import annotations

import json

import pytest

from sinca.train import config
from sinca.train.config import (
    ALL_SERIES,
    SERIES,
    ConfigError,
    campaign_id,
    campaign_runs,
    load_campaign,
    run_config,
)


def _doc(**extra) -> dict:
    return {"campana": "persistencia-20261127-1810", "modelo": "persistencia", **extra}


def test_slugs_de_serie():
    assert set(ALL_SERIES) == {
        "pm25-plc2",
        "pm10-plc2",
        "pm25-nie",
        "pm10-nie",
        "pm25-enc",
        "pm10-enc",
    }
    assert SERIES["pm25-plc2"] == ("Padre Las Casas II", "pm25")
    assert SERIES["pm10-nie"] == ("Nielol", "pm10")
    assert SERIES["pm25-enc"] == ("Las Encinas", "pm25")


def test_todas_las_series():
    runs = campaign_runs(_doc())
    assert [item["run"] for item in runs] == list(ALL_SERIES)


def test_series_explicitas_y_corridas():
    assert [c["run"] for c in campaign_runs(_doc(series=["pm25-plc2", "pm10-plc2"]))] == [
        "pm25-plc2",
        "pm10-plc2",
    ]

    doc = _doc(
        series=["pm25-plc2"],
        corridas=[
            "pm25-plc2",
            {"run": "pm10-plc2", "modelo": "inexistente"},
        ],
    )
    runs = campaign_runs(doc)
    assert [c["run"] for c in runs] == ["pm25-plc2", "pm10-plc2"]
    assert runs[0]["modelo"] == "persistencia"
    assert runs[1]["modelo"] == "inexistente"


def test_run_config_completo():
    doc = _doc(image_tag="abc123")
    cfg = run_config(doc, "pm25-plc2")

    assert cfg["campana"] == "persistencia-20261127-1810"
    assert cfg["estacion"] == "Padre Las Casas II"
    assert cfg["pollutant"] == "pm25"
    assert cfg["modelo"] == "persistencia"
    assert cfg["params"] == {}
    assert cfg["image_tag"] == "abc123"


def test_modelo_inexistente_menciona_el_campo():
    with pytest.raises(ConfigError, match="modelo"):
        run_config(_doc(modelo="xyz"), "pm25-plc2")


def test_serie_inexistente_menciona_el_campo():
    with pytest.raises(ConfigError, match="serie"):
        run_config(_doc(series=["pm25-xyz"]), "pm25-xyz")


def test_run_fuera_de_la_campana():
    with pytest.raises(ConfigError, match="run"):
        run_config(_doc(series=["pm25-plc2"]), "pm10-plc2")


def test_campana_sin_id():
    with pytest.raises(ConfigError, match="campana"):
        campaign_id({"modelo": "persistencia"})


def test_load_campaign_desde_archivo(tmp_path):
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(_doc()), encoding="utf-8")

    doc = load_campaign(str(path))
    assert campaign_id(doc) == "persistencia-20261127-1810"
    # Tambien acepta la carpeta de la campana.
    assert load_campaign(str(tmp_path))["modelo"] == "persistencia"


def test_modelos_lightgbm_registrados():
    assert {"lightgbm_a", "lightgbm_b"} <= set(config.MODELS)


def test_lightgbm_a_aplica_defaults():
    cfg = run_config(_doc(modelo="lightgbm_a"), "pm25-plc2")
    assert cfg["params"] == {"n_configs": 20, "seed": 0}


def test_lightgbm_b_aplica_min_cobertura():
    cfg = run_config(_doc(modelo="lightgbm_b"), "pm25-plc2")
    assert cfg["params"] == {"n_configs": 20, "seed": 0, "min_cobertura": 0.5}

    doc = _doc(modelo="lightgbm_b", params={"n_configs": 2, "seed": 7, "min_cobertura": 0.3})
    assert run_config(doc, "pm25-plc2")["params"]["min_cobertura"] == 0.3


def test_min_cobertura_solo_en_b():
    doc = _doc(modelo="lightgbm_a", params={"min_cobertura": 0.5})
    with pytest.raises(ConfigError, match="min_cobertura"):
        run_config(doc, "pm25-plc2")


@pytest.mark.parametrize("valor", [0, -1, "20", 2.5, True])
def test_n_configs_invalido_menciona_el_campo(valor):
    doc = _doc(modelo="lightgbm_a", params={"n_configs": valor})
    with pytest.raises(ConfigError, match="n_configs"):
        run_config(doc, "pm25-plc2")


@pytest.mark.parametrize("valor", [-1, "0", 1.5])
def test_seed_invalida_menciona_el_campo(valor):
    doc = _doc(modelo="lightgbm_b", params={"seed": valor})
    with pytest.raises(ConfigError, match="seed"):
        run_config(doc, "pm25-plc2")


@pytest.mark.parametrize("valor", [-0.1, 1.5, "0.5", None])
def test_min_cobertura_invalida_menciona_el_campo(valor):
    doc = _doc(modelo="lightgbm_b", params={"min_cobertura": valor})
    with pytest.raises(ConfigError, match="min_cobertura"):
        run_config(doc, "pm25-plc2")


# --- Run multiserie `zona` (D30) ---------------------------------------------
def test_zona_rechaza_un_modelo_por_serie():
    doc = _doc(modelo="lightgbm_a", series="zona")
    with pytest.raises(ConfigError, match="modelo"):
        run_config(doc, config.ZONA)


def test_dmd_no_corre_por_serie(monkeypatch):
    monkeypatch.setitem(config.ZONE_MODELS, "dmd", object())
    doc = _doc(modelo="dmd", series=["pm25-enc"])
    with pytest.raises(ConfigError, match="run"):
        run_config(doc, "pm25-enc")


def test_zona_con_dmd_valida_sin_serie(monkeypatch):
    monkeypatch.setitem(config.ZONE_MODELS, "dmd", object())
    doc = _doc(modelo="dmd", series="zona")

    cfg = run_config(doc, config.ZONA)
    assert cfg["modelo"] == "dmd"
    assert cfg["campana"] == "persistencia-20261127-1810"
    assert "serie" not in cfg
    assert cfg["params"] == config.DMD_DEFAULTS


def test_series_runs_expande_zona_en_los_seis_slugs():
    runs = config.series_runs(_doc(modelo="dmd", series="zona"))

    assert [item["run"] for item in runs] == list(ALL_SERIES)
    assert all(item["modelo"] == "dmd" for item in runs)


def test_series_runs_deja_las_demas_corridas_igual():
    doc = _doc(series=["pm25-plc2", "pm10-plc2"])
    assert config.series_runs(doc) == campaign_runs(doc)


def test_dmd_aplica_defaults():
    assert config.validate_params("dmd", {}) == {
        "pesos": False,
        "seed": 0,
        "n_boot": 100,
        "boot_seed": 0,
    }


@pytest.mark.parametrize("valor", [1, "true", None])
def test_pesos_invalido_menciona_el_campo(valor):
    with pytest.raises(ConfigError, match="pesos"):
        config.validate_params("dmd", {"pesos": valor})


@pytest.mark.parametrize(
    "campo,valor", [("seed", -1), ("n_boot", -1), ("boot_seed", 1.5)]
)
def test_params_dmd_invalidos_mencionan_el_campo(campo, valor):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("dmd", {campo: valor})


# --- `dmd_entradas` (3.2, D38) ------------------------------------------------
def test_dmd_entradas_registrado_y_por_defecto_sin_entradas():
    from sinca.train import dmdc

    assert config.ZONE_MODELS["dmd_entradas"] is dmdc.model
    assert config.validate_params("dmd_entradas", {}) == {
        "pesos": False,
        "seed": 0,
        "n_boot": 100,
        "boot_seed": 0,
        "entradas": [],
    }


def test_dmd_entradas_acepta_meteo_y_calendario():
    params = config.validate_params(
        "dmd_entradas", {"entradas": ["meteo", "calendario"], "pesos": True}
    )

    assert params["entradas"] == ["meteo", "calendario"]
    assert params["pesos"] is True


def test_dmd_entradas_acepta_espacio_base_y_ampliado():
    assert (
        config.validate_params("dmd_entradas", {"espacio": "base"})["espacio"]
        == "base"
    )
    assert (
        config.validate_params("dmd_entradas", {"espacio": "ampliado"})["espacio"]
        == "ampliado"
    )


def test_espacio_invalido_nombra_el_campo():
    with pytest.raises(ConfigError, match="espacio"):
        config.validate_params("dmd_entradas", {"espacio": "grande"})


def test_campana_sin_espacio_no_agrega_el_campo():
    assert "espacio" not in config.validate_params("dmd_entradas", {})


@pytest.mark.parametrize(
    "entradas",
    ["meteo", ["blh"], ["meteo", "meteo"], [1], None],
)
def test_entradas_invalidas_nombran_el_campo(entradas):
    with pytest.raises(ConfigError, match="entradas"):
        config.validate_params("dmd_entradas", {"entradas": entradas})


def test_dmd_entradas_no_corre_por_serie():
    doc = _doc(modelo="dmd_entradas", series=["pm25-enc"])
    with pytest.raises(ConfigError, match="run"):
        run_config(doc, "pm25-enc")


def test_zona_con_dmd_entradas_valida_sin_serie():
    doc = _doc(modelo="dmd_entradas", series="zona", params={"entradas": ["meteo"]})

    cfg = run_config(doc, config.ZONA)
    assert cfg["modelo"] == "dmd_entradas"
    assert cfg["params"]["entradas"] == ["meteo"]
    assert "serie" not in cfg


def test_series_runs_expande_dmd_entradas_en_los_seis_slugs():
    runs = config.series_runs(_doc(modelo="dmd_entradas", series="zona"))

    assert [item["run"] for item in runs] == list(ALL_SERIES)
    assert all(item["modelo"] == "dmd_entradas" for item in runs)

# --- `ae_dmd` (D47) -----------------------------------------------------------
AE = {"entradas": ["meteo"], "encoder": "mlp", "beta": 1}


def test_ae_dmd_registrado_y_defaults():
    from sinca.train import aedmd

    assert config.ZONE_MODELS["ae_dmd"] is aedmd.model
    assert config.validate_params("ae_dmd", AE) == {
        "entradas": ["meteo"],
        "encoder": "mlp",
        "beta": 1,
        "h": 144,
        "m": 24,
        "epocas": 20,
        "semillas": 3,
        "seed": 0,
        "paso_ventanas": 3,
        "pasos_entrenamiento": 6,
    }


def test_ae_dmd_beta_intermedio():
    assert config.validate_params("ae_dmd", {**AE, "beta": 0.5})["beta"] == 0.5
    with pytest.raises(ConfigError, match="params.beta"):
        config.validate_params("ae_dmd", {**AE, "beta": 1.5})


# --- `ae_dmd` con busqueda GEC (D49) -----------------------------------------
GEC = {"entradas": ["meteo"], "encoder": "conv1d", "beta": 0.5, "busqueda": "gec"}


def test_ae_gec_agrega_los_defectos_y_quita_epocas():
    assert config.validate_params("ae_dmd", GEC) == {
        "entradas": ["meteo"],
        "encoder": "conv1d",
        "beta": 0.5,
        "h": 144,
        "m": 24,
        "semillas": 3,
        "seed": 0,
        "pasos_entrenamiento": 6,
        "busqueda": "gec",
        "epocas_min": 15,
        "epocas_max": 60,
        "mejora_min": 0.005,
        "paciencia_lr": 3,
        "paciencia_parada": 5,
        "lr": 1e-3,
        "tolerancia": 0.05,
    }


def test_ae_gec_acepta_los_campos_del_espacio():
    params = config.validate_params(
        "ae_dmd",
        {**GEC, "epocas_min": 10, "epocas_max": 40, "paciencia_parada": 4,
         "mejora_min": 0.01, "lr": 5e-4, "tolerancia": 0.1},
    )
    assert params["epocas_min"] == 10
    assert params["epocas_max"] == 40
    assert params["paciencia_parada"] == 4
    assert params["mejora_min"] == 0.01
    assert params["lr"] == 5e-4
    assert params["tolerancia"] == 0.1


@pytest.mark.parametrize("campo", ["epocas", "paso_ventanas"])
def test_ae_gec_rechaza_epocas_fijas(campo):
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("ae_dmd", {**GEC, campo: 20})


def test_ae_gec_rechaza_calendario():
    with pytest.raises(ConfigError, match="params.entradas"):
        config.validate_params(
            "ae_dmd", {**GEC, "entradas": ["meteo", "calendario"]}
        )


def test_ae_gec_invalidos_nombran_el_campo():
    with pytest.raises(ConfigError, match="params.busqueda"):
        config.validate_params("ae_dmd", {**AE, "busqueda": "otra"})
    with pytest.raises(ConfigError, match="params.epocas_max"):
        config.validate_params("ae_dmd", {**GEC, "epocas_max": 10})
    with pytest.raises(ConfigError, match="params.paciencia_parada"):
        config.validate_params("ae_dmd", {**GEC, "paciencia_parada": 2})


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"encoder": "gru"}, "params.encoder"),
        ({"beta": 2}, "params.beta"),
        ({"entradas": ["calendario"]}, "params.entradas"),
        ({"m": 36}, "params.m"),
        ({"pasos_entrenamiento": 25}, "params.pasos_entrenamiento"),
    ],
)
def test_ae_dmd_invalidos_nombran_el_campo(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("ae_dmd", {**AE, **cambio})


@pytest.mark.parametrize("campo", ["entradas", "encoder", "beta"])
def test_ae_dmd_obligatorios(campo):
    params = {k: v for k, v in AE.items() if k != campo}
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("ae_dmd", params)


def test_ae_dmd_no_corre_por_serie():
    doc = _doc(modelo="ae_dmd", series=["pm25-enc"], params=AE)
    with pytest.raises(ConfigError, match="run"):
        run_config(doc, "pm25-enc")


def test_ae_dmd_en_zona_valida_sin_serie():
    doc = _doc(modelo="ae_dmd", series="zona", params={**AE, "entradas": ["meteo", "calendario"], "m": 48})

    cfg = run_config(doc, config.ZONA)
    assert cfg["params"]["m"] == 48
    assert cfg["params"]["h"] == 144
    assert "serie" not in cfg


def test_config_no_importa_torch():
    import subprocess
    import sys

    codigo = (
        "import sys, sinca.train.config; "
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m)"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)


# --- `koopman` (D55) ----------------------------------------------------------
KOOP = {
    "encoder": "gru",
    "entradas": ["meteo"],
    "epocas": 30,
    "epocas_pre": 15,
    "w_lin": {"64": 1.2, "128": 0.9},
}
KOOP_PRUEBA = {"encoder": "mlp", "entradas": ["meteo", "calendario"], "prueba": True}


def test_koopman_registrado_y_defaults():
    from sinca.train import koopman

    assert config.ZONE_MODELS["koopman"] is koopman.model
    assert config.validate_params("koopman", KOOP) == {
        "encoder": "gru",
        "entradas": ["meteo"],
        "epocas": 30,
        "epocas_pre": 15,
        "w_lin": {"64": 1.2, "128": 0.9},
        "h": 144,
        "m": 24,
        "semillas": 3,
        "seed": 0,
        "paso_ventanas": 3,
        "tolerancia": 0.02,
        "dinamica": "modal",
        "inicio": "precalentado",
    }


def test_koopman_acepta_libre_y_neutro_por_separado():
    libre = config.validate_params("koopman", {**KOOP, "dinamica": "libre"})
    assert libre["dinamica"] == "libre"
    neutro = config.validate_params("koopman", {**KOOP, "inicio": "neutro"})
    assert neutro["inicio"] == "neutro"


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"encoder": "conv1d"}, "params.encoder"),
        ({"h": 96}, "params.h"),
        ({"m": 48}, "params.m"),
        ({"entradas": ["calendario"]}, "params.entradas"),
        ({"entradas": ["meteo", "calendario", "otra"]}, "params.entradas"),
        ({"entradas": ["meteo", "meteo"]}, "params.entradas"),
        ({"dinamica": "otra"}, "params.dinamica"),
        ({"inicio": "otro"}, "params.inicio"),
        ({"dinamica": "libre", "inicio": "neutro"}, "params.inicio"),
        ({"w_lin": {"64": 1.0}}, "params.w_lin"),
        ({"w_lin": {"64": 1.0, "128": 0}}, "params.w_lin"),
        ({"w_lin": 1.0}, "params.w_lin"),
        ({"tolerancia": 2}, "params.tolerancia"),
    ],
)
def test_koopman_invalidos_nombran_el_campo(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman", {**KOOP, **cambio})


@pytest.mark.parametrize("campo", ["encoder", "epocas", "epocas_pre", "w_lin"])
def test_koopman_obligatorios(campo):
    params = {k: v for k, v in KOOP.items() if k != campo}
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("koopman", params)


def test_koopman_prueba_no_pide_las_medidas():
    params = config.validate_params("koopman", KOOP_PRUEBA)
    assert params["prueba"] is True
    assert params["encoder"] == "mlp"
    assert params["entradas"] == ["meteo", "calendario"]
    assert "epocas" not in params
    assert "epocas_pre" not in params
    assert "w_lin" not in params


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"epocas": 60}, "params.epocas"),
        ({"epocas_pre": 10}, "params.epocas_pre"),
        ({"w_lin": {"64": 1.0, "128": 1.0}}, "params.w_lin"),
        ({"dinamica": "libre"}, "params.dinamica"),
        ({"inicio": "neutro"}, "params.inicio"),
    ],
)
def test_koopman_prueba_rechaza_las_medidas(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman", {**KOOP_PRUEBA, **cambio})


def test_koopman_prueba_exige_encoder():
    params = {k: v for k, v in KOOP_PRUEBA.items() if k != "encoder"}
    with pytest.raises(ConfigError, match="params.encoder"):
        config.validate_params("koopman", params)


def test_koopman_prueba_exige_calendario():
    with pytest.raises(ConfigError, match="params.entradas"):
        config.validate_params("koopman", {**KOOP_PRUEBA, "entradas": ["meteo"]})


def test_koopman_rechaza_transformacion():
    with pytest.raises(ConfigError, match="params.transformacion"):
        config.validate_params("koopman", {**KOOP, "transformacion": "log1p"})


def test_koopman_solo_corre_en_zona():
    doc = _doc(modelo="koopman", series=["pm25-enc"], params=KOOP)
    with pytest.raises(ConfigError, match="run"):
        run_config(doc, "pm25-enc")


def test_koopman_en_zona_valida_sin_serie():
    doc = _doc(modelo="koopman", series="zona", params=KOOP)
    cfg = run_config(doc, config.ZONA)
    assert cfg["params"]["encoder"] == "gru"
    assert cfg["params"]["w_lin"] == {"64": 1.2, "128": 0.9}
    assert "serie" not in cfg


# --- `koopman_hp` (D58-D60) ---------------------------------------------------
HP = {
    "fase": "busqueda",
    "aumentado": True,
    "decoder": "lineal",
    "w_lin_base": 0.85,
}
HP_REAJUSTE = {
    **HP,
    "fase": "reajuste",
    "elegida": {"w_lin_factor": 5, "param_r": "exp", "corte": 30},
}


def test_koopman_hp_registrado_y_defaults():
    from sinca.train import koopman_hp

    assert config.ZONE_MODELS["koopman_hp"] is koopman_hp.model
    assert "koopman_hp" in config.KOOPMAN_HP_MODELS
    assert config.validate_params("koopman_hp", HP) == {
        **HP,
        "entradas": ["meteo", "calendario"],
        "h": 144,
        "m": 24,
        "seed": 0,
        "paso_ventanas": 3,
        "tolerancia": 0.02,
        "semillas": 1,
        "ponderar": True,
        "factores_w_lin": [1, 5, 20],
        "params_r": ["sigmoide", "exp"],
        "semillas_busqueda": [0],
        "l_lin": "z2",
        "dinamica": "modal",
        "capas": [512, 256],
        "d": 128,
        "dropout": 0.0,
        "weight_decay": 0.0,
        "cortes": [15, 30, 45, 60],
    }


def test_koopman_hp_sin_ponderacion_con_tres_semillas():
    params = config.validate_params(
        "koopman_hp",
        {
            **HP,
            "ponderar": False,
            "factores_w_lin": [0.2, 1, 5],
            "params_r": ["sigmoide"],
            "semillas_busqueda": [0, 1, 2],
        },
    )
    assert params["ponderar"] is False
    assert params["factores_w_lin"] == [0.2, 1, 5]
    assert params["params_r"] == ["sigmoide"]
    assert params["semillas_busqueda"] == [0, 1, 2]


def test_koopman_hp_semillas_busqueda_por_defecto_es_seed():
    params = config.validate_params("koopman_hp", {**HP, "seed": 7})
    assert params["semillas_busqueda"] == [7]


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"factores_w_lin": []}, "params.factores_w_lin"),
        ({"factores_w_lin": [1, 1]}, "params.factores_w_lin"),
        ({"factores_w_lin": ["1"]}, "params.factores_w_lin"),
        ({"factores_w_lin": [0]}, "params.factores_w_lin"),
        ({"factores_w_lin": [True]}, "params.factores_w_lin"),
        ({"factores_w_lin": [1, 2, 3, 4, 5, 6, 7]}, "params.factores_w_lin"),
        ({"params_r": []}, "params.params_r"),
        ({"params_r": ["sigmoide", "sigmoide"]}, "params.params_r"),
        ({"params_r": ["otra"]}, "params.params_r"),
        ({"semillas_busqueda": []}, "params.semillas_busqueda"),
        ({"semillas_busqueda": [0, 0]}, "params.semillas_busqueda"),
        ({"semillas_busqueda": [0.5]}, "params.semillas_busqueda"),
        ({"semillas_busqueda": [-1]}, "params.semillas_busqueda"),
        ({"semillas_busqueda": [True]}, "params.semillas_busqueda"),
    ],
)
def test_koopman_hp_listas_invalidas_nombran_el_campo(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman_hp", {**HP, **cambio})


def test_koopman_hp_semillas_busqueda_rechazada_en_reajuste():
    with pytest.raises(ConfigError, match="params.semillas_busqueda"):
        config.validate_params(
            "koopman_hp", {**HP_REAJUSTE, "semillas_busqueda": [0, 1]}
        )


def test_koopman_hp_l_lin_centrada_y_redes():
    params = config.validate_params(
        "koopman_hp",
        {
            **HP,
            "l_lin": "centrada",
            "semillas_busqueda": [0, 1, 2],
            "redes_busqueda": {"ventanas": ["2023-07", "test"], "semillas": [0]},
        },
    )
    assert params["l_lin"] == "centrada"
    assert params["redes_busqueda"] == {
        "ventanas": ["2023-07", "test"],
        "semillas": [0],
    }


def test_koopman_hp_sin_redes_busqueda():
    params = config.validate_params("koopman_hp", HP)
    assert params["l_lin"] == "z2"
    assert "redes_busqueda" not in params


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"l_lin": "rho2"}, "params.l_lin"),
        ({"redes_busqueda": "no"}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": [], "semillas": [0]}}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": ["w", "w"], "semillas": [0]}}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": [1], "semillas": [0]}}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": ["w"], "semillas": []}}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": ["w"], "semillas": [0, 0]}}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": ["w"], "semillas": [-1]}}, "params.redes_busqueda"),
        ({"redes_busqueda": {"ventanas": ["w"], "semillas": [3]}}, "params.redes_busqueda"),
    ],
)
def test_koopman_hp_l_lin_o_redes_invalidos(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params(
            "koopman_hp",
            {**HP, "semillas_busqueda": [0, 1, 2], **cambio},
        )


def test_koopman_hp_redes_busqueda_rechazada_en_reajuste():
    with pytest.raises(ConfigError, match="params.redes_busqueda"):
        config.validate_params(
            "koopman_hp",
            {
                **HP_REAJUSTE,
                "redes_busqueda": {"ventanas": ["w"], "semillas": [0]},
            },
        )


def test_koopman_hp_elegida_acepta_cualquier_factor_positivo():
    params = config.validate_params(
        "koopman_hp",
        {**HP_REAJUSTE, "elegida": {"w_lin_factor": 0.2, "param_r": "sigmoide", "corte": 15}},
    )
    assert params["elegida"]["w_lin_factor"] == 0.2


def test_koopman_hp_reajuste_tres_semillas_y_elegida():
    params = config.validate_params("koopman_hp", HP_REAJUSTE)
    assert params["semillas"] == 3
    assert params["elegida"] == {"w_lin_factor": 5, "param_r": "exp", "corte": 30}


def test_koopman_hp_reajuste_sin_elegida():
    params = {k: v for k, v in HP_REAJUSTE.items() if k != "elegida"}
    with pytest.raises(ConfigError, match="params.elegida"):
        config.validate_params("koopman_hp", params)


def test_koopman_hp_busqueda_rechaza_elegida():
    with pytest.raises(ConfigError, match="params.elegida"):
        config.validate_params(
            "koopman_hp", {**HP, "elegida": HP_REAJUSTE["elegida"]}
        )


@pytest.mark.parametrize(
    "elegida,campo",
    [
        ({"w_lin_factor": 0, "param_r": "exp", "corte": 30}, "params.elegida.w_lin_factor"),
        ({"w_lin_factor": 5, "param_r": "otra", "corte": 30}, "params.elegida.param_r"),
        ({"w_lin_factor": 5, "param_r": "exp", "corte": 20}, "params.elegida.corte"),
        ([5, "exp", 30], "params.elegida"),
    ],
)
def test_koopman_hp_elegida_invalida_nombra_el_campo(elegida, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman_hp", {**HP_REAJUSTE, "elegida": elegida})


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"fase": "otra"}, "params.fase"),
        ({"aumentado": "si"}, "params.aumentado"),
        ({"decoder": "conv1d"}, "params.decoder"),
        ({"w_lin_base": 0}, "params.w_lin_base"),
        ({"w_lin_base": "0.85"}, "params.w_lin_base"),
        ({"entradas": ["meteo"]}, "params.entradas"),
        ({"entradas": ["meteo", "calendario", "otra"]}, "params.entradas"),
        ({"h": 96}, "params.h"),
        ({"m": 48}, "params.m"),
        ({"tolerancia": 2}, "params.tolerancia"),
    ],
)
def test_koopman_hp_invalidos_nombran_el_campo(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman_hp", {**HP, **cambio})


@pytest.mark.parametrize(
    "campo", ["fase", "aumentado", "decoder", "w_lin_base"]
)
def test_koopman_hp_obligatorios(campo):
    params = {k: v for k, v in HP.items() if k != campo}
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("koopman_hp", params)


def test_koopman_hp_prueba_no_pide_las_medidas():
    params = config.validate_params("koopman_hp", {"prueba": True})
    assert params["prueba"] is True
    assert "fase" not in params
    assert "aumentado" not in params
    assert "decoder" not in params
    assert "w_lin_base" not in params
    assert "elegida" not in params


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"fase": "busqueda"}, "params.fase"),
        ({"aumentado": True}, "params.aumentado"),
        ({"decoder": "mlp"}, "params.decoder"),
        ({"w_lin_base": 0.85}, "params.w_lin_base"),
        ({"elegida": HP_REAJUSTE["elegida"]}, "params.elegida"),
    ],
)
def test_koopman_hp_prueba_rechaza_las_medidas(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman_hp", {**cambio, "prueba": True})


def test_koopman_hp_rechaza_transformacion():
    with pytest.raises(ConfigError, match="params.transformacion"):
        config.validate_params("koopman_hp", {**HP, "transformacion": "log1p"})


def test_koopman_hp_ridge_epoca_y_red_regularizada():
    params = config.validate_params(
        "koopman_hp",
        {
            **HP,
            "aumentado": False,
            "dinamica": "ridge_epoca",
            "capas": [128, 64],
            "d": 64,
            "dropout": 0.1,
            "weight_decay": 0.1,
            "cortes": [5, 10, 15, 30],
        },
    )
    assert params["dinamica"] == "ridge_epoca"
    assert params["capas"] == [128, 64]
    assert params["d"] == 64
    assert params["dropout"] == 0.1
    assert params["weight_decay"] == 0.1
    assert params["cortes"] == [5, 10, 15, 30]


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"dinamica": "libre"}, "params.dinamica"),
        ({"capas": [512, 256, 128]}, "params.capas"),
        ({"capas": [512, 0]}, "params.capas"),
        ({"capas": "512"}, "params.capas"),
        ({"d": 0}, "params.d"),
        ({"dropout": 1}, "params.dropout"),
        ({"dropout": -0.1}, "params.dropout"),
        ({"dropout": True}, "params.dropout"),
        ({"weight_decay": -1}, "params.weight_decay"),
        ({"cortes": [10, 5]}, "params.cortes"),
        ({"cortes": [10, 10]}, "params.cortes"),
        ({"cortes": []}, "params.cortes"),
        ({"cortes": [0, 5]}, "params.cortes"),
    ],
)
def test_koopman_hp_params_nuevos_invalidos(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman_hp", {**HP, **cambio})


def test_koopman_hp_ridge_epoca_acepta_aumentado():
    # Relanzamiento (design 4): se levanta el rechazo de D64.
    params = config.validate_params(
        "koopman_hp",
        {**HP, "aumentado": True, "dinamica": "ridge_epoca", "d": 128},
    )
    assert params["dinamica"] == "ridge_epoca"
    assert params["aumentado"] is True
    with pytest.raises(ConfigError, match="params.d"):
        config.validate_params(
            "koopman_hp",
            {**HP, "aumentado": True, "dinamica": "ridge_epoca", "d": 64},
        )


@pytest.mark.parametrize("campo", ["dinamica", "capas", "d", "dropout", "weight_decay", "cortes"])
def test_koopman_hp_params_nuevos_solo_en_busqueda(campo):
    valor = {
        "dinamica": "ridge_epoca",
        "capas": [128, 64],
        "d": 64,
        "dropout": 0.1,
        "weight_decay": 0.1,
        "cortes": [5, 10, 15, 30],
    }[campo]
    cambio = {campo: valor}
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("koopman_hp", {**HP_REAJUSTE, **cambio})
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("koopman_hp", {**cambio, "prueba": True})


def test_koopman_hp_solo_corre_en_zona():
    doc = _doc(modelo="koopman_hp", series=["pm25-enc"], params=HP)
    with pytest.raises(ConfigError, match="run"):
        run_config(doc, "pm25-enc")


def test_koopman_hp_en_zona_valida_sin_serie():
    doc = _doc(modelo="koopman_hp", series="zona", params=HP)
    cfg = run_config(doc, config.ZONA)
    assert cfg["params"]["decoder"] == "lineal"
    assert cfg["params"]["semillas"] == 1
    assert "serie" not in cfg


# --- `transformacion` (D51) ---------------------------------------------------
LOG_DMD = {
    "transformacion": "log1p",
    "espacio": "ampliado",
    "pesos": False,
    "entradas": ["meteo"],
}


def test_transformacion_ausente_no_agrega_el_campo():
    assert "transformacion" not in config.validate_params("dmd_entradas", {})
    assert "transformacion" not in config.validate_params("ae_dmd", AE)


def test_transformacion_ninguna_es_la_de_antes():
    assert (
        config.validate_params("dmd_entradas", {"transformacion": "ninguna"})[
            "transformacion"
        ]
        == "ninguna"
    )
    assert (
        config.validate_params("ae_dmd", {**AE, "transformacion": "ninguna"})[
            "transformacion"
        ]
        == "ninguna"
    )


def test_dmd_entradas_acepta_log1p():
    params = config.validate_params("dmd_entradas", LOG_DMD)

    assert params["transformacion"] == "log1p"
    assert params["espacio"] == "ampliado"
    assert params["pesos"] is False
    assert params["entradas"] == ["meteo"]


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"pesos": True}, "params.pesos"),
        ({"espacio": "base"}, "params.espacio"),
        ({"entradas": ["meteo", "calendario"]}, "params.entradas"),
        ({"entradas": []}, "params.entradas"),
        ({"entradas": ["calendario"]}, "params.entradas"),
    ],
)
def test_dmd_entradas_log1p_rechaza_combinaciones(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("dmd_entradas", {**LOG_DMD, **cambio})


def test_dmd_entradas_log1p_sin_espacio_falla():
    params = {k: v for k, v in LOG_DMD.items() if k != "espacio"}
    with pytest.raises(ConfigError, match="params.espacio"):
        config.validate_params("dmd_entradas", params)


def test_ae_dmd_acepta_log1p_con_beta_cero():
    params = config.validate_params("ae_dmd", {**AE, "beta": 0, "transformacion": "log1p"})

    assert params["transformacion"] == "log1p"
    assert params["beta"] == 0.0


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"beta": 1}, "params.beta"),
        ({"entradas": ["meteo", "calendario"]}, "params.entradas"),
    ],
)
def test_ae_dmd_log1p_rechaza_combinaciones(cambio, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params(
            "ae_dmd", {**AE, "beta": 0, **cambio, "transformacion": "log1p"}
        )


def test_ae_dmd_log1p_rechaza_busqueda():
    params = {**GEC, "beta": 0, "transformacion": "log1p"}
    with pytest.raises(ConfigError, match="params.busqueda"):
        config.validate_params("ae_dmd", params)


@pytest.mark.parametrize("valor", ["log10", "ninguna2", None, 1])
def test_transformacion_invalida_nombra_el_campo(valor):
    with pytest.raises(ConfigError, match="params.transformacion"):
        config.validate_params("dmd_entradas", {**LOG_DMD, "transformacion": valor})
    with pytest.raises(ConfigError, match="params.transformacion"):
        config.validate_params(
            "ae_dmd", {**AE, "beta": 0, "transformacion": valor}
        )


@pytest.mark.parametrize("modelo", ["persistencia", "dmd", "lightgbm_a", "lightgbm_b"])
def test_otros_modelos_rechazan_transformacion(modelo):
    with pytest.raises(ConfigError, match="params.transformacion"):
        config.validate_params(modelo, {"transformacion": "log1p"})


# --- `calibracion` (D65) ------------------------------------------------------
FINAL = {"modo": "final"}
EPOCA = {"modo": "epoca"}
AE_B05 = {**GEC, "beta": 0.5}


def test_calibracion_ausente_no_agrega_el_campo():
    assert "calibracion" not in config.validate_params("dmd_entradas", {})
    assert "calibracion" not in config.validate_params("ae_dmd", AE)
    assert "calibracion" not in config.validate_params("koopman_hp", HP)


def test_calibracion_defaults_y_final():
    dmd = config.validate_params("dmd_entradas", {"calibracion": FINAL})
    assert dmd["calibracion"] == {"modo": "final", "alpha": 0.02, "control": False}
    ae = config.validate_params("ae_dmd", {**AE, "calibracion": FINAL})
    assert ae["calibracion"]["modo"] == "final"
    hp = config.validate_params("koopman_hp", {**HP, "calibracion": FINAL})
    assert hp["calibracion"]["modo"] == "final"


def test_calibracion_epoca_por_modelo():
    ae = config.validate_params("ae_dmd", {**AE_B05, "calibracion": {**EPOCA, "control": True}})
    assert ae["calibracion"] == {"modo": "epoca", "alpha": 0.02, "control": True}
    hp = config.validate_params(
        "koopman_hp", {**HP, "calibracion": {**EPOCA, "alpha": 0.05}}
    )
    assert hp["calibracion"] == {"modo": "epoca", "alpha": 0.05, "control": False}


def test_dmd_entradas_solo_acepta_modo_final():
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("dmd_entradas", {"calibracion": EPOCA})
    with pytest.raises(ConfigError, match="params.calibracion"):
        run_config(
            _doc(modelo="dmd_entradas", series="zona", params={"calibracion": EPOCA}),
            config.ZONA,
        )


def test_ae_epoca_acepta_beta_cero_y_positivo():
    ok0 = config.validate_params("ae_dmd", {**AE, "beta": 0, "calibracion": EPOCA})
    assert ok0["calibracion"]["modo"] == "epoca"
    ok = config.validate_params("ae_dmd", {**AE_B05, "calibracion": EPOCA})
    assert ok["calibracion"]["modo"] == "epoca"


def test_koopman_hp_epoca_solo_en_busqueda():
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("koopman_hp", {**HP_REAJUSTE, "calibracion": EPOCA})
    ok = config.validate_params("koopman_hp", {**HP, "calibracion": EPOCA})
    assert ok["calibracion"]["modo"] == "epoca"
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params(
            "koopman_hp", {"prueba": True, "calibracion": FINAL}
        )


@pytest.mark.parametrize(
    "valor,campo",
    [
        ("final", "params.calibracion"),
        ({"modo": "otra"}, "params.calibracion"),
        ({}, "params.calibracion"),
        ({"modo": "final", "control": True}, "params.calibracion"),
        ({"modo": "final", "alpha": -0.1}, "params.calibracion"),
        ({"modo": "final", "alpha": "0.02"}, "params.calibracion"),
        ({"modo": "final", "alpha": True}, "params.calibracion"),
        ({"modo": "final", "control": 1}, "params.calibracion"),
        ({"modo": "final", "otra": 1}, "params.calibracion"),
    ],
)
def test_calibracion_invalida_nombra_el_campo(valor, campo):
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("dmd_entradas", {"calibracion": valor})


def test_calibracion_rechaza_log1p():
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("dmd_entradas", {**LOG_DMD, "calibracion": FINAL})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params(
            "ae_dmd",
            {**AE, "beta": 0, "transformacion": "log1p", "calibracion": FINAL},
        )


@pytest.mark.parametrize("modelo", ["persistencia", "dmd", "koopman", "lightgbm_a"])
def test_otros_modelos_rechazan_calibracion(modelo):
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params(modelo, {"calibracion": FINAL})


def test_ae_gec_acepta_config_fija():
    params = config.validate_params(
        "ae_dmd", {**GEC, "config_fija": {"d": 64, "ridge": 1e-3}}
    )
    assert params["config_fija"] == {"d": 64, "ridge": 1e-3}
    assert "config_fija" not in config.validate_params("ae_dmd", GEC)


def test_config_fija_invalida_nombra_el_campo():
    with pytest.raises(ConfigError, match="params.config_fija"):
        config.validate_params("ae_dmd", {**AE, "config_fija": {"d": 64, "ridge": 1e-3}})
    for valor in [
        "64",
        {"d": 64},
        {"d": 0, "ridge": 1e-3},
        {"d": True, "ridge": 1e-3},
        {"d": 64, "ridge": 0},
        {"d": 64, "ridge": "1e-3"},
        {"d": 64, "ridge": 1e-3, "otra": 1},
    ]:
        with pytest.raises(ConfigError, match="params.config_fija"):
            config.validate_params("ae_dmd", {**GEC, "config_fija": valor})
    with pytest.raises(ConfigError, match="params.config_fija"):
        config.validate_params("dmd_entradas", {"config_fija": {"d": 64, "ridge": 1e-3}})


# --- Relanzamiento (design 1 a 3): `apartar`, AE `fija` y Koopman `fija` -------
APARTAR = {"modo": "apartar"}
AE_FIJA = {
    "entradas": ["meteo"],
    "encoder": "mlp",
    "beta": 0,
    "busqueda": "fija",
    "epocas": 30,
    "cortes": [20],
    "config_fija": {"d": 64, "ridge": 1e-3},
    "calibracion": APARTAR,
}
KHP_FIJA = {
    "fase": "fija",
    "aumentado": True,
    "decoder": "mlp",
    "redes": "final",
    "dinamica": "modal",
    "capas": [128, 64],
    "d": 128,
    "dropout": 0.1,
    "weight_decay": 0.1,
    "cortes": [10, 20, 30],
    "factores_w_lin": [1, 5],
    "params_r": ["sigmoide"],
    "semillas_busqueda": [0, 1, 2],
    "ponderar": False,
    "l_lin": "centrada",
    "calibracion": APARTAR,
}


def test_calibracion_apartar_acepta_solo_su_forma():
    ae = config.validate_params("ae_dmd", AE_FIJA)
    assert ae["calibracion"] == {"modo": "apartar"}
    hp = config.validate_params("koopman_hp", KHP_FIJA)
    assert hp["calibracion"] == {"modo": "apartar"}


@pytest.mark.parametrize("extra", [{"alpha": 0.02}, {"control": False}])
def test_calibracion_apartar_rechaza_alpha_y_control(extra):
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("ae_dmd", {**AE_FIJA, "calibracion": {**APARTAR, **extra}})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("koopman_hp", {**KHP_FIJA, "calibracion": {**APARTAR, **extra}})


def test_calibracion_apartar_rechazado_fuera_de_fija():
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("dmd_entradas", {"calibracion": APARTAR})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("ae_dmd", {**AE_B05, "calibracion": APARTAR})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("ae_dmd", {**AE, "beta": 0, "calibracion": APARTAR})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("koopman_hp", {**HP, "calibracion": APARTAR})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params("koopman_hp", {**HP_REAJUSTE, "calibracion": APARTAR})
    with pytest.raises(ConfigError, match="params.calibracion"):
        config.validate_params(
            "ae_dmd",
            {**AE, "beta": 0, "transformacion": "log1p", "calibracion": APARTAR},
        )


def test_ae_fija_acepta_defaults_y_calendario():
    ae = config.validate_params("ae_dmd", AE_FIJA)
    assert ae["busqueda"] == "fija"
    assert ae["epocas"] == 30
    assert ae["cortes"] == [20]
    assert ae["config_fija"] == {"d": 64, "ridge": 1e-3}
    cal = config.validate_params(
        "ae_dmd", {**AE_FIJA, "entradas": ["meteo", "calendario"], "m": 48}
    )
    assert cal["entradas"] == ["meteo", "calendario"]
    assert cal["m"] == 48


@pytest.mark.parametrize("campo", ["paso_ventanas", "epocas_min", "epocas_max"])
def test_ae_fija_rechaza_campos_de_busqueda(campo):
    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params("ae_dmd", {**AE_FIJA, campo: 3})


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"cortes": [30]}, "params.cortes"),
        ({"cortes": [20, 10]}, "params.cortes"),
        ({"cortes": [0]}, "params.cortes"),
        ({"cortes": []}, "params.cortes"),
        ({"beta": 0.5}, "params.beta"),
        ({"calibracion": FINAL}, "params.calibracion"),
        ({"calibracion": None}, "params.calibracion"),
        ({"epocas": None}, "params.epocas"),
        ({"config_fija": None}, "params.config_fija"),
    ],
)
def test_ae_fija_invalidos_nombran_el_campo(cambio, campo):
    params = {k: v for k, v in {**AE_FIJA, **cambio}.items() if v is not None}
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("ae_dmd", params)


def test_ae_fija_rechaza_log1p():
    with pytest.raises(ConfigError, match="params.busqueda"):
        config.validate_params("ae_dmd", {**AE_FIJA, "transformacion": "log1p"})


def test_koopman_fija_acepta_sin_w_lin_base():
    params = config.validate_params("koopman_hp", KHP_FIJA)
    assert params["fase"] == "fija"
    assert params["redes"] == "final"
    assert params["semillas_busqueda"] == [0, 1, 2]
    assert params["cortes"] == [10, 20, 30]
    assert "w_lin_base" not in params
    assert "semillas" not in params
    con = config.validate_params("koopman_hp", {**KHP_FIJA, "w_lin_base": 0.85})
    assert con["w_lin_base"] == 0.85


@pytest.mark.parametrize(
    "cambio,campo",
    [
        ({"elegida": HP_REAJUSTE["elegida"]}, "params.elegida"),
        ({"semillas": 3}, "params.semillas"),
        ({"paso_ventanas": 3}, "params.paso_ventanas"),
        ({"redes_busqueda": {"ventanas": ["w"], "semillas": [0]}}, "params.redes_busqueda"),
        ({"redes": "todas"}, "params.redes"),
        ({"redes": None}, "params.redes"),
        ({"calibracion": None}, "params.calibracion"),
        ({"calibracion": FINAL}, "params.calibracion"),
        ({"calibracion": EPOCA}, "params.calibracion"),
    ],
)
def test_koopman_fija_invalidos_nombran_el_campo(cambio, campo):
    params = {k: v for k, v in {**KHP_FIJA, **cambio}.items() if v is not None}
    with pytest.raises(ConfigError, match=campo):
        config.validate_params("koopman_hp", params)


def test_koopman_redes_solo_en_fija():
    with pytest.raises(ConfigError, match="params.redes"):
        config.validate_params("koopman_hp", {**HP, "redes": "final"})
