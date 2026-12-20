"""Configuracion de una corrida de entrenamiento.

`campaign.json` es la fuente unica: lo escribe `campaign.py start` y lo lee el
job. Trae el id de la campana, el modelo y sus parametros, el tag de la imagen
y las corridas (una por serie, o explicitas para la campana de fallo).

Slugs de serie (D18): `pm25-plc2` -> Padre Las Casas II, `pm10-nie` -> Nielol,
`pm25-enc` -> Las Encinas. El run de un Training Job es el slug.

Cada modelo es una funcion
`(frame, tabla, params, pollutant) -> (predicciones, diagnostico)`, donde
`predicciones[(ventana, tramo)]` es la serie de predicho de ese tramo (y
`diagnostico` un dict o `None`), registrada en `MODELS`; `frame` esta indexado
por timestamp horario con una columna `value` (la concentracion en `t`) y
`target` (el promedio movil de 24 h a `t+24h`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..ingest.store import Store, is_s3
from . import aedmd, dmd, dmdc, koopman, koopman_hp, lgbm, persistence

# --- Series (D18) ------------------------------------------------------------
SERIES: dict[str, tuple[str, str]] = {
    "pm25-plc2": ("Padre Las Casas II", "pm25"),
    "pm10-plc2": ("Padre Las Casas II", "pm10"),
    "pm25-nie": ("Nielol", "pm25"),
    "pm10-nie": ("Nielol", "pm10"),
    "pm25-enc": ("Las Encinas", "pm25"),
    "pm10-enc": ("Las Encinas", "pm10"),
}
ALL_SERIES: tuple[str, ...] = tuple(SERIES)

CAMPANA = "campana"
DEFAULT_MODEL = "persistencia"

# Run multiserie (D30): un solo job para las 6 series. Solo lo aceptan los
# modelos multiserie, y ellos solo corren con este run.
ZONA = "zona"
ZONE_MODELS: dict = {
    "dmd": dmd.model,
    "dmd_entradas": dmdc.model,
    "ae_dmd": aedmd.model,
    "koopman": koopman.model,
    "koopman_hp": koopman_hp.model,
}


class ConfigError(ValueError):
    """Config invalida: el mensaje nombra el campo que fallo."""


# --- Modelos -----------------------------------------------------------------
def _persistencia(
    frame: pd.DataFrame, table: pd.DataFrame, params: dict, pollutant: str
) -> tuple[dict[tuple[str, str], pd.Series], dict | None]:
    """Predice una vez y recorta por `(ventana, tramo)`; sin diagnostico."""
    prediction = persistence.persistence_prediction(frame["value"])
    return persistence.window_predictions(prediction, table), None


MODELS = {
    "persistencia": _persistencia,
    "lightgbm_a": lgbm.model_a,
    "lightgbm_b": lgbm.model_b,
}

# --- Params de los modelos ----------------------------------------------------
LGBM_MODELS: tuple[str, ...] = ("lightgbm_a", "lightgbm_b")
LGBM_DEFAULTS: dict = {"n_configs": 20, "seed": 0, "min_cobertura": 0.5}

DMD_MODELS: tuple[str, ...] = ("dmd",)
DMD_DEFAULTS: dict = {"pesos": False, "seed": 0, "n_boot": 100, "boot_seed": 0}

# `dmd_entradas` (D38): `entradas` ⊂ {meteo, calendario}; la lista vacia es el
# control sin entradas.
ENTRADAS_MODELS: tuple[str, ...] = ("dmd_entradas",)
ENTRADAS: tuple[str, ...] = ("meteo", "calendario")

# Transformacion de las 6 series de MP (D51): ausente = `"ninguna"`. Solo la
# aceptan `dmd_entradas` y `ae_dmd`; `"log1p"` exige espacio ampliado, sin pesos
# y meteo sola (AE: beta 0 y sin busqueda).
TRANSFORMACIONES: tuple[str, ...] = ("ninguna", "log1p")

# Calibracion local de la salida (D65, design 3): ausente = sin calibracion.
# `modo` es `final` (una vez al final) o `epoca` (por epoca); `alpha` 0.02 por
# defecto y `control` solo con `epoca`. `apartar` (relanzamiento, design 1)
# aparta los bloques del train sin calibrar: solo lo acepta el flujo `fija`.
CALIBRACION_MODOS: tuple[str, ...] = ("final", "epoca", "apartar")
CALIBRACION_ALPHA = 0.02

# `ae_dmd` (D47): forma secuencial (beta 0) o conjunta (beta 1) con encoder
# MLP o Conv1D; el resto con estos defectos. `busqueda = "gec"` (D49) activa el
# entrenamiento con parada y trae sus defectos; sin el, `ae-dmd` no cambia.
AE_MODELS: tuple[str, ...] = ("ae_dmd",)
AE_DEFAULTS: dict = {
    "h": 144,
    "m": 24,
    "epocas": 20,
    "semillas": 3,
    "seed": 0,
    "paso_ventanas": 3,
    "pasos_entrenamiento": 6,
}
AE_ENCODERS: tuple[str, ...] = ("mlp", "conv1d")
AE_BUSQUEDAS: tuple[str, ...] = ("gec", "fija")
GEC_DEFAULTS: dict = {
    "epocas_min": 15,
    "epocas_max": 60,
    "mejora_min": 0.005,
    "paciencia_lr": 3,
    "paciencia_parada": 5,
    "lr": 1e-3,
    "tolerancia": 0.05,
}


# `koopman` (D55): A modal entrenable con encoder MLP o GRU y `B` solo para el
# calendario. Con `prueba = true` los casos y sus medidas son fijos en el codigo.
KOOPMAN_MODELS: tuple[str, ...] = ("koopman",)
KOOPMAN_DEFAULTS: dict = {
    "h": 144,
    "m": 24,
    "semillas": 3,
    "seed": 0,
    "paso_ventanas": 3,
    "tolerancia": 0.02,
    "dinamica": "modal",
    "inicio": "precalentado",
}
KOOPMAN_ENCODERS: tuple[str, ...] = ("mlp", "gru")
KOOPMAN_DINAMICAS: tuple[str, ...] = ("modal", "libre")
KOOPMAN_INICIOS: tuple[str, ...] = ("precalentado", "neutro")


# `koopman_hp` (D58-D60): una corrida de 60 epocas con cortes, dos fases y los
# hiperparametros `w_lin`, decoder y estado aumentado. Con `prueba = true` los
# casos y sus medidas son fijos en el codigo.
KOOPMAN_HP_MODELS: tuple[str, ...] = ("koopman_hp",)
KOOPMAN_HP_DEFAULTS: dict = {
    "h": 144,
    "m": 24,
    "seed": 0,
    "paso_ventanas": 3,
    "tolerancia": 0.02,
    "entradas": ["meteo", "calendario"],
    "ponderar": True,
    "factores_w_lin": [1, 5, 20],
    "params_r": ["sigmoide", "exp"],
    "l_lin": "z2",
    "dinamica": "modal",
    "capas": [512, 256],
    "d": 128,
    "dropout": 0.0,
    "weight_decay": 0.0,
    "cortes": [15, 30, 45, 60],
}
KOOPMAN_HP_FASES: tuple[str, ...] = ("busqueda", "reajuste", "fija")
KOOPMAN_HP_DECODERS: tuple[str, ...] = ("mlp", "lineal")
KOOPMAN_HP_LIN: tuple[str, ...] = ("z2", "centrada")
KOOPMAN_HP_DINAMICAS: tuple[str, ...] = ("modal", "ridge_epoca")
# Params nuevos (D64): solo con fase busqueda y sin prueba.
KOOPMAN_HP_NUEVOS: tuple[str, ...] = (
    "dinamica",
    "capas",
    "d",
    "dropout",
    "weight_decay",
    "cortes",
)
KOOPMAN_HP_SEMILLAS: dict = {"busqueda": 1, "reajuste": 3}


def _int_param(params: dict, name: str, minimo: int, default: int) -> int:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimo:
        raise ConfigError(
            f"campo 'params.{name}': debe ser un entero >= {minimo} (vino {value!r})"
        )
    return value


def _num_param(
    params: dict, name: str, minimo: float, default: float, maximo: float | None = None
) -> float:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"campo 'params.{name}': debe ser un numero (vino {value!r})"
        )
    value = float(value)
    if value < minimo or (maximo is not None and value > maximo):
        rango = (
            f">= {minimo}"
            if maximo is None
            else f"entre {minimo} y {maximo}"
        )
        raise ConfigError(
            f"campo 'params.{name}': debe ser un numero {rango} (vino {value!r})"
        )
    return value


def _transformacion(params: dict) -> str:
    """`params.transformacion` validado: ausente equivale a `"ninguna"` (D51)."""
    if "transformacion" not in params:
        return "ninguna"
    valor = params["transformacion"]
    if valor not in TRANSFORMACIONES:
        raise ConfigError(
            "campo 'params.transformacion': debe ser ausente, 'ninguna' o 'log1p' "
            f"(vino {valor!r})"
        )
    return valor


def _calibracion(params: dict) -> dict | None:
    """`params.calibracion` validado o `None` si viene ausente (D65).

    `{modo, alpha, control}`: `modo` en `{'final', 'epoca'}`, `alpha` >= 0
    (0.02 por defecto), `control` booleano (false por defecto, solo con
    `epoca`). Los errores nombran `params.calibracion`.
    """
    if "calibracion" not in params:
        return None
    valor = params["calibracion"]
    if not isinstance(valor, dict):
        raise ConfigError(
            "campo 'params.calibracion': debe ser un objeto {modo, alpha, control} "
            f"(vino {valor!r})"
        )
    extra = sorted(set(valor) - {"modo", "alpha", "control"})
    if extra:
        raise ConfigError(
            f"campo 'params.calibracion': claves no permitidas {extra!r}"
        )
    modo = valor.get("modo")
    if modo not in CALIBRACION_MODOS:
        raise ConfigError(
            "campo 'params.calibracion.modo': debe ser 'final', 'epoca' o "
            f"'apartar' (vino {modo!r})"
        )
    if modo == "apartar":
        # Solo aparta los bloques (design 1): sin ajuste, sin alpha ni control.
        if "alpha" in valor or "control" in valor:
            raise ConfigError(
                "campo 'params.calibracion': con modo 'apartar' no admite "
                "'alpha' ni 'control'"
            )
        return {"modo": "apartar"}
    alpha = valor.get("alpha", CALIBRACION_ALPHA)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or float(alpha) < 0
    ):
        raise ConfigError(
            "campo 'params.calibracion.alpha': debe ser un numero >= 0 "
            f"(vino {alpha!r})"
        )
    control = valor.get("control", False)
    if not isinstance(control, bool):
        raise ConfigError(
            "campo 'params.calibracion.control': debe ser booleano "
            f"(vino {control!r})"
        )
    if control and modo != "epoca":
        raise ConfigError(
            "campo 'params.calibracion.control': solo aplica con modo 'epoca'"
        )
    return {"modo": modo, "alpha": float(alpha), "control": control}


def _ae_cortes(params: dict, epocas: int) -> list[int]:
    """`params.cortes` de `ae_dmd` `fija`: enteros crecientes en [1, epocas)."""
    valor = params.get("cortes")
    if not isinstance(valor, list) or not valor:
        raise ConfigError(
            "campo 'params.cortes': debe ser una lista no vacia de enteros "
            f"crecientes entre 1 y epocas - 1 (vino {valor!r})"
        )
    salida: list[int] = []
    for item in valor:
        if (
            isinstance(item, bool)
            or not isinstance(item, int)
            or item < 1
            or item >= epocas
        ):
            raise ConfigError(
                "campo 'params.cortes': cada corte debe ser un entero entre 1 y "
                f"epocas - 1 (vino {item!r})"
            )
        salida.append(item)
    if any(b <= a for a, b in zip(salida, salida[1:])):
        raise ConfigError(
            "campo 'params.cortes': debe ser creciente y sin repetidos "
            f"(vino {valor!r})"
        )
    return salida


def _config_fija(valor) -> dict:
    """`params.config_fija` de `ae_dmd` (GEC y fija): `{'d': int, 'ridge': numero}`."""
    if not isinstance(valor, dict) or set(valor) != {"d", "ridge"}:
        raise ConfigError(
            "campo 'params.config_fija': debe ser {'d': int, 'ridge': numero} "
            f"(vino {valor!r})"
        )
    d = valor["d"]
    if isinstance(d, bool) or not isinstance(d, int) or d < 1:
        raise ConfigError(
            f"campo 'params.config_fija.d': debe ser un entero >= 1 (vino {d!r})"
        )
    ridge = valor["ridge"]
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or float(ridge) <= 0
    ):
        raise ConfigError(
            "campo 'params.config_fija.ridge': debe ser un numero positivo "
            f"(vino {ridge!r})"
        )
    return {"d": int(d), "ridge": float(ridge)}


def _dmd_params(params: dict) -> dict:
    """Params del DMD: pesos, semilla del modelo y del remuestreo y `n_boot`."""
    validated = dict(params)
    pesos = params.get("pesos", DMD_DEFAULTS["pesos"])
    if not isinstance(pesos, bool):
        raise ConfigError(
            f"campo 'params.pesos': debe ser booleano (vino {pesos!r})"
        )
    validated["pesos"] = pesos
    for name in ("seed", "n_boot", "boot_seed"):
        validated[name] = _int_param(params, name, 0, DMD_DEFAULTS[name])
    return validated


def _entradas_params(params: dict) -> dict:
    """Params de `dmd_entradas`: los del DMD mas `entradas` (lista sin repetidos).

    `espacio` es opcional (`base` por defecto) y solo se valida si viene; el
    valor queda en los params para que el modelo lo lea. Con `transformacion =
    "log1p"` exige espacio ampliado, sin pesos y meteo sola (D51).
    """
    validated = _dmd_params(params)
    espacio = params.get("espacio", "base")
    if espacio not in ("base", "ampliado"):
        raise ConfigError(
            f"campo 'params.espacio': debe ser 'base' o 'ampliado' (vino {espacio!r})"
        )
    entradas = params.get("entradas", [])
    if not isinstance(entradas, list):
        raise ConfigError(
            f"campo 'params.entradas': debe ser una lista (vino {entradas!r})"
        )
    fuera = [e for e in entradas if e not in ENTRADAS]
    if fuera:
        raise ConfigError(
            f"campo 'params.entradas': {fuera!r} no esta en {', '.join(ENTRADAS)}"
        )
    if len(set(entradas)) != len(entradas):
        raise ConfigError("campo 'params.entradas': no admite valores repetidos")
    if _transformacion(params) == "log1p":
        if espacio != "ampliado":
            raise ConfigError(
                "campo 'params.espacio': con transformacion 'log1p' debe ser "
                f"'ampliado' (vino {espacio!r})"
            )
        if validated["pesos"]:
            raise ConfigError(
                "campo 'params.pesos': con transformacion 'log1p' debe ser false"
            )
        if entradas != ["meteo"]:
            raise ConfigError(
                "campo 'params.entradas': con transformacion 'log1p' debe ser "
                f"['meteo'] (vino {entradas!r})"
            )
    calibracion = _calibracion(params)
    if calibracion is not None:
        if calibracion["modo"] != "final":
            raise ConfigError(
                "campo 'params.calibracion.modo': dmd_entradas solo acepta 'final' "
                f"(vino {calibracion['modo']!r})"
            )
        if _transformacion(params) == "log1p":
            raise ConfigError(
                "campo 'params.calibracion': no aplica con transformacion 'log1p'"
            )
        validated["calibracion"] = calibracion
    validated["entradas"] = list(entradas)
    return validated


def _ae_params(params: dict) -> dict:
    """Params de `ae_dmd` (D47, D49): `meteo` obligatoria, encoder, beta y rangos.

    `busqueda = "gec"` rechaza `epocas`, `paso_ventanas` y `entradas` distinto
    de `["meteo"]`, y agrega `epocas_min`, `epocas_max`, `mejora_min`,
    `paciencia_lr`, `paciencia_parada`, `lr` y `tolerancia` con sus defectos.
    """
    validated = dict(params)

    busqueda = params.get("busqueda")
    if busqueda is not None and busqueda not in AE_BUSQUEDAS:
        raise ConfigError(
            f"campo 'params.busqueda': debe ser ausente o 'gec' (vino {busqueda!r})"
        )

    entradas = params.get("entradas")
    if not isinstance(entradas, list):
        raise ConfigError(
            f"campo 'params.entradas': debe ser una lista con 'meteo' (vino {entradas!r})"
        )
    fuera = [e for e in entradas if e not in ENTRADAS]
    if fuera:
        raise ConfigError(
            f"campo 'params.entradas': {fuera!r} no esta en {', '.join(ENTRADAS)}"
        )
    if len(set(entradas)) != len(entradas):
        raise ConfigError("campo 'params.entradas': no admite valores repetidos")
    if "meteo" not in entradas:
        raise ConfigError("campo 'params.entradas': 'meteo' es obligatoria")
    if busqueda == "gec" and entradas != ["meteo"]:
        raise ConfigError(
            "campo 'params.entradas': con busqueda 'gec' debe ser ['meteo'] "
            f"(vino {entradas!r})"
        )
    validated["entradas"] = list(entradas)

    encoder = params.get("encoder")
    if encoder not in AE_ENCODERS:
        raise ConfigError(
            f"campo 'params.encoder': debe ser 'mlp' o 'conv1d' (vino {encoder!r})"
        )
    validated["encoder"] = encoder

    beta = params.get("beta")
    if (
        isinstance(beta, bool)
        or not isinstance(beta, (int, float))
        or not 0.0 <= float(beta) <= 1.0
    ):
        raise ConfigError(
            f"campo 'params.beta': debe ser un numero entre 0 y 1 (vino {beta!r})"
        )
    validated["beta"] = float(beta)
    if busqueda == "fija" and validated["beta"] != 0:
        raise ConfigError(
            f"campo 'params.beta': con busqueda 'fija' debe ser 0 (vino {beta!r})"
        )

    if _transformacion(params) == "log1p":
        if validated["beta"] != 0:
            raise ConfigError(
                "campo 'params.beta': con transformacion 'log1p' debe ser 0 "
                f"(vino {beta!r})"
            )
        if entradas != ["meteo"]:
            raise ConfigError(
                "campo 'params.entradas': con transformacion 'log1p' debe ser "
                f"['meteo'] (vino {entradas!r})"
            )
        if busqueda is not None:
            raise ConfigError(
                "campo 'params.busqueda': no aplica con transformacion 'log1p'"
            )

    calibrated = _calibracion(params)
    if calibrated is not None:
        if _transformacion(params) == "log1p":
            raise ConfigError(
                "campo 'params.calibracion': no aplica con transformacion 'log1p'"
            )
        validated["calibracion"] = calibrated
    if busqueda == "fija":
        if calibrated is None or calibrated["modo"] != "apartar":
            raise ConfigError(
                "campo 'params.calibracion': con busqueda 'fija' debe ser "
                "{modo: 'apartar'}"
            )
    elif calibrated is not None and calibrated["modo"] == "apartar":
        raise ConfigError(
            "campo 'params.calibracion.modo': 'apartar' solo aplica con "
            "busqueda 'fija'"
        )

    if "config_fija" in params:
        if busqueda not in ("gec", "fija"):
            raise ConfigError(
                "campo 'params.config_fija': solo aplica con busqueda 'gec' o 'fija'"
            )
        validated["config_fija"] = _config_fija(params["config_fija"])
    elif busqueda == "fija":
        raise ConfigError("campo 'params.config_fija': es obligatorio con busqueda 'fija'")

    validated["h"] = _int_param(params, "h", 1, AE_DEFAULTS["h"])
    m = _int_param(params, "m", 1, AE_DEFAULTS["m"])
    if m not in (24, 48):
        raise ConfigError(f"campo 'params.m': debe ser 24 o 48 (vino {m!r})")
    validated["m"] = m
    validated["semillas"] = _int_param(params, "semillas", 1, AE_DEFAULTS["semillas"])
    validated["seed"] = _int_param(params, "seed", 0, AE_DEFAULTS["seed"])
    pasos = _int_param(params, "pasos_entrenamiento", 1, AE_DEFAULTS["pasos_entrenamiento"])
    if pasos > 24:
        raise ConfigError(
            f"campo 'params.pasos_entrenamiento': debe estar entre 1 y 24 (vino {pasos!r})"
        )
    validated["pasos_entrenamiento"] = pasos

    if busqueda == "gec":
        for name in ("epocas", "paso_ventanas"):
            if name in params:
                raise ConfigError(
                    f"campo 'params.{name}': no aplica con busqueda 'gec'"
                )
        validated["busqueda"] = "gec"
        validated["epocas_min"] = _int_param(
            params, "epocas_min", 1, GEC_DEFAULTS["epocas_min"]
        )
        validated["epocas_max"] = _int_param(
            params,
            "epocas_max",
            validated["epocas_min"],
            GEC_DEFAULTS["epocas_max"],
        )
        validated["mejora_min"] = _num_param(
            params, "mejora_min", 0.0, GEC_DEFAULTS["mejora_min"], maximo=1.0
        )
        validated["paciencia_lr"] = _int_param(
            params, "paciencia_lr", 1, GEC_DEFAULTS["paciencia_lr"]
        )
        validated["paciencia_parada"] = _int_param(
            params,
            "paciencia_parada",
            validated["paciencia_lr"],
            GEC_DEFAULTS["paciencia_parada"],
        )
        validated["lr"] = _num_param(params, "lr", 0.0, GEC_DEFAULTS["lr"])
        validated["tolerancia"] = _num_param(
            params, "tolerancia", 0.0, GEC_DEFAULTS["tolerancia"]
        )
        return validated

    if busqueda == "fija":
        # Relanzamiento (design 2): epocas fijas y cortes informativos, sin paso
        # de ventanas ni parada.
        for name in ("paso_ventanas", "epocas_min", "epocas_max"):
            if name in params:
                raise ConfigError(
                    f"campo 'params.{name}': no aplica con busqueda 'fija'"
                )
        validated["busqueda"] = "fija"
        validated["epocas"] = _req_int(params, "epocas")
        validated["cortes"] = _ae_cortes(params, validated["epocas"])
        return validated

    validated["epocas"] = _int_param(params, "epocas", 1, AE_DEFAULTS["epocas"])
    validated["paso_ventanas"] = _int_param(
        params, "paso_ventanas", 1, AE_DEFAULTS["paso_ventanas"]
    )
    return validated


def _req_int(params: dict, name: str) -> int:
    """Entero obligatorio (`>= 1`); su ausencia nombra el campo."""
    if name not in params:
        raise ConfigError(f"campo 'params.{name}': es obligatorio")
    return _int_param(params, name, 1, 1)


def _w_lin(params: dict) -> dict:
    """`params.w_lin` obligatorio: `{"64": x, "128": y}` con valores positivos."""
    valor = params.get("w_lin")
    if not isinstance(valor, dict):
        raise ConfigError(
            "campo 'params.w_lin': debe ser {'64': x, '128': y} (vino "
            f"{valor!r})"
        )
    salida: dict[str, float] = {}
    for clave in ("64", "128"):
        if clave not in valor:
            raise ConfigError(
                f"campo 'params.w_lin': falta la clave {clave!r} (vino {valor!r})"
            )
        numero = valor[clave]
        if (
            isinstance(numero, bool)
            or not isinstance(numero, (int, float))
            or float(numero) <= 0
        ):
            raise ConfigError(
                f"campo 'params.w_lin': {clave!r} debe ser un numero positivo "
                f"(vino {numero!r})"
            )
        salida[clave] = float(numero)
    return salida


def _koopman_params(params: dict) -> dict:
    """Params de `koopman` (D55): red, dinamica, inicio y los tres medidos.

    `prueba = true` deja solo `encoder` y `entradas` (con calendario): los casos
    y sus medidas son fijos en el codigo, asi que rechaza `epocas`, `epocas_pre`,
    `w_lin`, `dinamica` e `inicio`. `libre` con `neutro` se rechaza.
    """
    validated = dict(params)

    prueba = params.get("prueba", False)
    if not isinstance(prueba, bool):
        raise ConfigError(
            f"campo 'params.prueba': debe ser booleano (vino {prueba!r})"
        )

    encoder = params.get("encoder")
    if encoder not in KOOPMAN_ENCODERS:
        raise ConfigError(
            f"campo 'params.encoder': debe ser 'mlp' o 'gru' (vino {encoder!r})"
        )
    validated["encoder"] = encoder

    entradas = params.get("entradas", ["meteo"])
    if not isinstance(entradas, list):
        raise ConfigError(
            f"campo 'params.entradas': debe ser una lista (vino {entradas!r})"
        )
    fuera = [e for e in entradas if e not in ENTRADAS]
    if fuera:
        raise ConfigError(
            f"campo 'params.entradas': {fuera!r} no esta en {', '.join(ENTRADAS)}"
        )
    if len(set(entradas)) != len(entradas):
        raise ConfigError("campo 'params.entradas': no admite valores repetidos")
    if "meteo" not in entradas:
        raise ConfigError("campo 'params.entradas': 'meteo' es obligatoria")
    validated["entradas"] = list(entradas)

    validated["h"] = _int_param(params, "h", 1, KOOPMAN_DEFAULTS["h"])
    if validated["h"] != 144:
        raise ConfigError(f"campo 'params.h': debe ser 144 (vino {validated['h']!r})")
    validated["m"] = _int_param(params, "m", 1, KOOPMAN_DEFAULTS["m"])
    if validated["m"] != 24:
        raise ConfigError(f"campo 'params.m': debe ser 24 (vino {validated['m']!r})")
    validated["semillas"] = _int_param(
        params, "semillas", 1, KOOPMAN_DEFAULTS["semillas"]
    )
    validated["seed"] = _int_param(params, "seed", 0, KOOPMAN_DEFAULTS["seed"])
    validated["paso_ventanas"] = _int_param(
        params, "paso_ventanas", 1, KOOPMAN_DEFAULTS["paso_ventanas"]
    )
    validated["tolerancia"] = _num_param(
        params, "tolerancia", 0.0, KOOPMAN_DEFAULTS["tolerancia"], maximo=1.0
    )

    dinamica = params.get("dinamica", KOOPMAN_DEFAULTS["dinamica"])
    if dinamica not in KOOPMAN_DINAMICAS:
        raise ConfigError(
            f"campo 'params.dinamica': debe ser 'modal' o 'libre' (vino {dinamica!r})"
        )
    validated["dinamica"] = dinamica

    inicio = params.get("inicio", KOOPMAN_DEFAULTS["inicio"])
    if inicio not in KOOPMAN_INICIOS:
        raise ConfigError(
            "campo 'params.inicio': debe ser 'precalentado' o 'neutro' "
            f"(vino {inicio!r})"
        )
    validated["inicio"] = inicio
    if dinamica == "libre" and inicio == "neutro":
        raise ConfigError(
            "campos 'params.dinamica' y 'params.inicio': 'libre' no acepta 'neutro'"
        )

    if prueba:
        for name in ("epocas", "epocas_pre", "w_lin", "dinamica", "inicio"):
            if name in params:
                raise ConfigError(
                    f"campo 'params.{name}': no aplica con prueba = true"
                )
        if entradas != ["meteo", "calendario"]:
            raise ConfigError(
                "campo 'params.entradas': con prueba = true debe ser "
                f"['meteo', 'calendario'] (vino {entradas!r})"
            )
        validated["prueba"] = True
        return validated

    validated["epocas"] = _req_int(params, "epocas")
    validated["epocas_pre"] = _req_int(params, "epocas_pre")
    validated["w_lin"] = _w_lin(params)
    return validated


def _koopman_hp_entradas(params: dict) -> list[str]:
    """`params.entradas` de `koopman_hp`: solo `["meteo", "calendario"]`.

    Se acepta ausente (queda ese valor); cualquier otro valor nombra el campo.
    """
    entradas = params.get("entradas", list(KOOPMAN_HP_DEFAULTS["entradas"]))
    if not isinstance(entradas, list):
        raise ConfigError(
            f"campo 'params.entradas': debe ser una lista (vino {entradas!r})"
        )
    if entradas != list(KOOPMAN_HP_DEFAULTS["entradas"]):
        raise ConfigError(
            "campo 'params.entradas': debe ser ['meteo', 'calendario'] "
            f"(vino {entradas!r})"
        )
    return list(entradas)


def _koopman_hp_elegida(elegida) -> dict:
    """`params.elegida` validada: factor de `w_lin`, `param_r` y corte."""
    if not isinstance(elegida, dict):
        raise ConfigError(
            "campo 'params.elegida': debe ser "
            "{'w_lin_factor', 'param_r', 'corte'} "
            f"(vino {elegida!r})"
        )
    factor = elegida.get("w_lin_factor")
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or float(factor) <= 0
    ):
        raise ConfigError(
            "campo 'params.elegida.w_lin_factor': debe ser un numero positivo "
            f"(vino {factor!r})"
        )
    param_r = elegida.get("param_r")
    if param_r not in koopman_hp.PARAMS_R:
        raise ConfigError(
            "campo 'params.elegida.param_r': debe ser 'sigmoide' o 'exp' "
            f"(vino {param_r!r})"
        )
    corte = elegida.get("corte")
    if isinstance(corte, bool) or corte not in koopman_hp.CORTES:
        raise ConfigError(
            "campo 'params.elegida.corte': debe ser uno de "
            f"{koopman_hp.CORTES} (vino {corte!r})"
        )
    return {
        "w_lin_factor": float(factor),
        "param_r": param_r,
        "corte": int(corte),
    }


def _koopman_hp_ponderar(params: dict) -> bool:
    """`params.ponderar` de `koopman_hp`: booleano, true por defecto."""
    valor = params.get("ponderar", KOOPMAN_HP_DEFAULTS["ponderar"])
    if not isinstance(valor, bool):
        raise ConfigError(
            f"campo 'params.ponderar': debe ser booleano (vino {valor!r})"
        )
    return valor


def _koopman_hp_factores(params: dict) -> list[float]:
    """`params.factores_w_lin`: lista no vacia de positivos unicos (max 6)."""
    valor = params.get("factores_w_lin", KOOPMAN_HP_DEFAULTS["factores_w_lin"])
    if not isinstance(valor, list):
        raise ConfigError(
            "campo 'params.factores_w_lin': debe ser una lista de numeros "
            f"positivos (vino {valor!r})"
        )
    if not valor:
        raise ConfigError("campo 'params.factores_w_lin': no puede estar vacia")
    salida: list[float] = []
    for item in valor:
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or float(item) <= 0
        ):
            raise ConfigError(
                "campo 'params.factores_w_lin': cada factor debe ser un numero "
                f"positivo (vino {item!r})"
            )
        salida.append(float(item))
    if len(set(salida)) != len(salida):
        raise ConfigError("campo 'params.factores_w_lin': no admite valores repetidos")
    if len(salida) > 6:
        raise ConfigError(
            f"campo 'params.factores_w_lin': maximo 6 factores (vino {len(salida)})"
        )
    return salida


def _koopman_hp_params_r(params: dict) -> list[str]:
    """`params.params_r`: lista no vacia de `sigmoide`/`exp` sin repetir."""
    valor = params.get("params_r", KOOPMAN_HP_DEFAULTS["params_r"])
    if not isinstance(valor, list):
        raise ConfigError(
            f"campo 'params.params_r': debe ser una lista (vino {valor!r})"
        )
    if not valor:
        raise ConfigError("campo 'params.params_r': no puede estar vacia")
    fuera = [item for item in valor if item not in koopman_hp.PARAMS_R]
    if fuera:
        raise ConfigError(
            f"campo 'params.params_r': {fuera!r} no esta en "
            f"{', '.join(koopman_hp.PARAMS_R)}"
        )
    if len(set(valor)) != len(valor):
        raise ConfigError("campo 'params.params_r': no admite valores repetidos")
    return list(valor)


def _koopman_hp_semillas_busqueda(
    params: dict, fase: str | None, seed: int
) -> list[int] | None:
    """`params.semillas_busqueda`: enteros >= 0 unicos; default `[seed]`.

    Con `fase = 'reajuste'` se rechaza si viene en los params y no se aplica
    default. Con `prueba = true` (`fase` = None) se comporta como busqueda.
    """
    if fase == "reajuste":
        if "semillas_busqueda" in params:
            raise ConfigError(
                "campo 'params.semillas_busqueda': no aplica con fase 'reajuste'"
            )
        return None
    valor = params.get("semillas_busqueda", [seed])
    if not isinstance(valor, list):
        raise ConfigError(
            "campo 'params.semillas_busqueda': debe ser una lista de enteros "
            f">= 0 (vino {valor!r})"
        )
    if not valor:
        raise ConfigError("campo 'params.semillas_busqueda': no puede estar vacia")
    salida: list[int] = []
    for item in valor:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ConfigError(
                "campo 'params.semillas_busqueda': cada semilla debe ser un entero "
                f">= 0 (vino {item!r})"
            )
        salida.append(item)
    if len(set(salida)) != len(salida):
        raise ConfigError(
            "campo 'params.semillas_busqueda': no admite valores repetidos"
        )
    return salida


def _koopman_hp_l_lin(params: dict) -> str:
    """`params.l_lin` de `koopman_hp`: `z2` (por defecto) o `centrada`."""
    valor = params.get("l_lin", KOOPMAN_HP_DEFAULTS["l_lin"])
    if valor not in KOOPMAN_HP_LIN:
        raise ConfigError(
            "campo 'params.l_lin': debe ser 'z2' o 'centrada' "
            f"(vino {valor!r})"
        )
    return valor


def _koopman_hp_redes_busqueda(
    params: dict, semillas_busqueda: list[int] | None
) -> dict | None:
    """`params.redes_busqueda`: `{ventanas, semillas}` validado o ausente."""
    if "redes_busqueda" not in params:
        return None
    valor = params["redes_busqueda"]
    if not isinstance(valor, dict):
        raise ConfigError(
            "campo 'params.redes_busqueda': debe ser "
            "{'ventanas': [...], 'semillas': [...]} "
            f"(vino {valor!r})"
        )
    ventanas = valor.get("ventanas")
    if not isinstance(ventanas, list) or not ventanas:
        raise ConfigError(
            "campo 'params.redes_busqueda': 'ventanas' debe ser una lista no "
            f"vacia de nombres (vino {ventanas!r})"
        )
    if any(not isinstance(v, str) or not v for v in ventanas):
        raise ConfigError(
            "campo 'params.redes_busqueda': cada ventana debe ser un nombre "
            f"(vino {ventanas!r})"
        )
    if len(set(ventanas)) != len(ventanas):
        raise ConfigError(
            "campo 'params.redes_busqueda': 'ventanas' no admite valores repetidos"
        )
    semillas = valor.get("semillas")
    if not isinstance(semillas, list) or not semillas:
        raise ConfigError(
            "campo 'params.redes_busqueda': 'semillas' debe ser una lista no "
            f"vacia de enteros >= 0 (vino {semillas!r})"
        )
    salida: list[int] = []
    for item in semillas:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ConfigError(
                "campo 'params.redes_busqueda': cada semilla debe ser un entero "
                f">= 0 (vino {item!r})"
            )
        salida.append(item)
    if len(set(salida)) != len(salida):
        raise ConfigError(
            "campo 'params.redes_busqueda': 'semillas' no admite valores repetidos"
        )
    if semillas_busqueda is not None:
        fuera = [s for s in salida if s not in semillas_busqueda]
        if fuera:
            raise ConfigError(
                "campo 'params.redes_busqueda': semillas fuera de "
                f"semillas_busqueda: {fuera!r}"
            )
    return {"ventanas": list(ventanas), "semillas": salida}


def _koopman_hp_capas(params: dict) -> list[int]:
    """`params.capas`: lista de 2 enteros >= 1."""
    valor = params.get("capas", KOOPMAN_HP_DEFAULTS["capas"])
    if (
        not isinstance(valor, list)
        or len(valor) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in valor)
    ):
        raise ConfigError(
            "campo 'params.capas': debe ser una lista de 2 enteros >= 1 "
            f"(vino {valor!r})"
        )
    return [int(valor[0]), int(valor[1])]


def _koopman_hp_rango(params: dict, name: str, minimo: float, maximo: float | None) -> float:
    """Parametro numerico en `[minimo, maximo)` (o sin tope superior)."""
    valor = params.get(name, KOOPMAN_HP_DEFAULTS[name])
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ConfigError(
            f"campo 'params.{name}': debe ser un numero (vino {valor!r})"
        )
    numero = float(valor)
    if numero < minimo or (maximo is not None and numero >= maximo):
        rango = f">= {minimo}" if maximo is None else f"en [{minimo}, {maximo})"
        raise ConfigError(
            f"campo 'params.{name}': debe ser un numero {rango} (vino {valor!r})"
        )
    return numero


def _koopman_hp_cortes(params: dict) -> list[int]:
    """`params.cortes`: enteros crecientes >= 1."""
    valor = params.get("cortes", KOOPMAN_HP_DEFAULTS["cortes"])
    if not isinstance(valor, list) or not valor:
        raise ConfigError(
            "campo 'params.cortes': debe ser una lista no vacia de enteros "
            f"crecientes >= 1 (vino {valor!r})"
        )
    salida: list[int] = []
    for item in valor:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ConfigError(
                "campo 'params.cortes': cada corte debe ser un entero >= 1 "
                f"(vino {item!r})"
            )
        salida.append(item)
    if any(b <= a for a, b in zip(salida, salida[1:])):
        raise ConfigError(
            "campo 'params.cortes': debe ser creciente y sin repetidos "
            f"(vino {valor!r})"
        )
    return salida


def _koopman_hp_dinamica(params: dict) -> str:
    """`params.dinamica`: `modal` (por defecto) o `ridge_epoca`."""
    valor = params.get("dinamica", KOOPMAN_HP_DEFAULTS["dinamica"])
    if valor not in KOOPMAN_HP_DINAMICAS:
        raise ConfigError(
            "campo 'params.dinamica': debe ser 'modal' o 'ridge_epoca' "
            f"(vino {valor!r})"
        )
    return valor


def _koopman_hp_params(params: dict) -> dict:
    """Params de `koopman_hp` (D58-D64): fase, hiperparametros y elegida.

    `fase`, `aumentado`, `decoder` y `w_lin_base` son obligatorios salvo con
    `prueba = true`, que los rechaza junto con `elegida`. `elegida` es
    obligatoria con `fase = reajuste` y no aplica en la busqueda. Los params
    nuevos (`dinamica`, `capas`, `d`, `dropout`, `weight_decay`, `cortes`) solo
    se aceptan con `fase = busqueda` y sin `prueba`.
    """
    validated = dict(params)

    prueba = params.get("prueba", False)
    if not isinstance(prueba, bool):
        raise ConfigError(
            f"campo 'params.prueba': debe ser booleano (vino {prueba!r})"
        )
    calibracion = _calibracion(params)
    if prueba and calibracion is not None:
        raise ConfigError(
            "campo 'params.calibracion': no aplica con prueba = true"
        )
    if prueba:
        for name in (*KOOPMAN_HP_NUEVOS, "fase", "aumentado", "decoder", "w_lin_base", "elegida"):
            if name in params:
                raise ConfigError(
                    f"campo 'params.{name}': no aplica con prueba = true"
                )

    validated["entradas"] = _koopman_hp_entradas(params)
    validated["h"] = _int_param(params, "h", 1, KOOPMAN_HP_DEFAULTS["h"])
    if validated["h"] != 144:
        raise ConfigError(f"campo 'params.h': debe ser 144 (vino {validated['h']!r})")
    validated["m"] = _int_param(params, "m", 1, KOOPMAN_HP_DEFAULTS["m"])
    if validated["m"] != 24:
        raise ConfigError(f"campo 'params.m': debe ser 24 (vino {validated['m']!r})")
    validated["seed"] = _int_param(params, "seed", 0, KOOPMAN_HP_DEFAULTS["seed"])
    validated["paso_ventanas"] = _int_param(
        params, "paso_ventanas", 1, KOOPMAN_HP_DEFAULTS["paso_ventanas"]
    )
    validated["tolerancia"] = _num_param(
        params, "tolerancia", 0.0, KOOPMAN_HP_DEFAULTS["tolerancia"], maximo=1.0
    )
    validated["ponderar"] = _koopman_hp_ponderar(params)
    validated["factores_w_lin"] = _koopman_hp_factores(params)
    validated["params_r"] = _koopman_hp_params_r(params)
    validated["l_lin"] = _koopman_hp_l_lin(params)

    if prueba:
        if "redes_busqueda" in params:
            raise ConfigError(
                "campo 'params.redes_busqueda': no aplica con prueba = true"
            )
        validated["semillas_busqueda"] = _koopman_hp_semillas_busqueda(
            params, None, validated["seed"]
        )
        validated["prueba"] = True
        return validated

    if "fase" not in params:
        raise ConfigError("campo 'params.fase': es obligatorio")
    fase = params["fase"]
    if fase not in KOOPMAN_HP_FASES:
        raise ConfigError(
            f"campo 'params.fase': debe ser 'busqueda', 'reajuste' o 'fija' (vino {fase!r})"
        )
    validated["fase"] = fase

    if calibracion is not None:
        if calibracion["modo"] == "epoca" and fase != "busqueda":
            raise ConfigError(
                "campo 'params.calibracion.modo': 'epoca' solo aplica con fase "
                f"'busqueda' (vino {calibracion['modo']!r} con fase {fase!r})"
            )
        if calibracion["modo"] == "apartar" and fase != "fija":
            raise ConfigError(
                "campo 'params.calibracion.modo': 'apartar' solo aplica con fase "
                f"'fija' (vino con fase {fase!r})"
            )
        validated["calibracion"] = calibracion
    if fase == "fija" and (calibracion is None or calibracion["modo"] != "apartar"):
        raise ConfigError(
            "campo 'params.calibracion': con fase 'fija' debe ser {modo: 'apartar'}"
        )

    if "aumentado" not in params:
        raise ConfigError("campo 'params.aumentado': es obligatorio")
    aumentado = params["aumentado"]
    if not isinstance(aumentado, bool):
        raise ConfigError(
            f"campo 'params.aumentado': debe ser booleano (vino {aumentado!r})"
        )
    validated["aumentado"] = aumentado

    if "decoder" not in params:
        raise ConfigError("campo 'params.decoder': es obligatorio")
    decoder = params["decoder"]
    if decoder not in KOOPMAN_HP_DECODERS:
        raise ConfigError(
            f"campo 'params.decoder': debe ser 'mlp' o 'lineal' (vino {decoder!r})"
        )
    validated["decoder"] = decoder

    if fase == "fija":
        # Relanzamiento (design 3): `w_lin_base` es opcional (lo mide el job) y
        # `redes` es siempre `final`.
        if "w_lin_base" in params:
            validated["w_lin_base"] = _num_param(params, "w_lin_base", 1e-12, 1.0)
        if params.get("redes") != "final":
            raise ConfigError(
                "campo 'params.redes': debe ser 'final' con fase 'fija' "
                f"(vino {params.get('redes')!r})"
            )
        validated["redes"] = "final"
        if "paso_ventanas" in params:
            raise ConfigError(
                "campo 'params.paso_ventanas': no aplica con fase 'fija'"
            )
    else:
        if "redes" in params:
            raise ConfigError(
                f"campo 'params.redes': no aplica con fase {fase!r}"
            )
        if "w_lin_base" not in params:
            raise ConfigError("campo 'params.w_lin_base': es obligatorio")
        validated["w_lin_base"] = _num_param(
            params, "w_lin_base", 1e-12, KOOPMAN_HP_DEFAULTS.get("w_lin_base", 1.0)
        )

    if fase in ("busqueda", "fija"):
        validated["dinamica"] = _koopman_hp_dinamica(params)
        validated["capas"] = _koopman_hp_capas(params)
        validated["d"] = _int_param(params, "d", 1, KOOPMAN_HP_DEFAULTS["d"])
        if aumentado and validated["d"] <= 64:
            raise ConfigError(
                "campo 'params.d': con aumentado = true debe ser > 64 "
                f"(vino {validated['d']!r})"
            )
        validated["dropout"] = _koopman_hp_rango(params, "dropout", 0.0, 1.0)
        validated["weight_decay"] = _koopman_hp_rango(params, "weight_decay", 0.0, None)
        validated["cortes"] = _koopman_hp_cortes(params)
    else:
        for name in KOOPMAN_HP_NUEVOS:
            if name in params:
                raise ConfigError(
                    f"campo 'params.{name}': no aplica con fase {fase!r}"
                )

    if fase == "fija":
        if "semillas" in params:
            raise ConfigError(
                "campo 'params.semillas': no aplica con fase 'fija'"
            )
    else:
        validated["semillas"] = _int_param(
            params, "semillas", 1, KOOPMAN_HP_SEMILLAS[fase]
        )
    semillas_busqueda = _koopman_hp_semillas_busqueda(
        params, fase, validated["seed"]
    )
    if semillas_busqueda is not None:
        validated["semillas_busqueda"] = semillas_busqueda

    if fase in ("reajuste", "fija") and "redes_busqueda" in params:
        raise ConfigError(
            f"campo 'params.redes_busqueda': no aplica con fase {fase!r}"
        )
    redes_busqueda = _koopman_hp_redes_busqueda(params, semillas_busqueda)
    if redes_busqueda is not None:
        validated["redes_busqueda"] = redes_busqueda

    elegida = params.get("elegida")
    if fase in ("busqueda", "fija"):
        if elegida is not None:
            raise ConfigError(
                "campo 'params.elegida': no aplica con fase 'busqueda'"
            )
    elif elegida is None:
        raise ConfigError(
            "campo 'params.elegida': es obligatorio con fase 'reajuste'"
        )
    else:
        validated["elegida"] = _koopman_hp_elegida(elegida)
    return validated


def validate_params(modelo: str, params: dict) -> dict:
    """Params validados del modelo, con los defaults aplicados (D22, D29, D38).

    LightGBM acepta `n_configs` y `seed`; `min_cobertura` solo en B. El DMD
    acepta `pesos`, `seed`, `n_boot` y `boot_seed`; `dmd_entradas` suma
    `entradas`. `transformacion` solo en `dmd_entradas` y `ae_dmd` (D51). El
    error nombra el campo que fallo.
    """
    if (
        modelo not in (*ENTRADAS_MODELS, *AE_MODELS)
        and "transformacion" in params
    ):
        raise ConfigError(
            "campo 'params.transformacion': solo lo aceptan dmd_entradas y ae_dmd"
        )
    if (
        modelo not in (*ENTRADAS_MODELS, *AE_MODELS, *KOOPMAN_HP_MODELS)
        and "calibracion" in params
    ):
        raise ConfigError(
            "campo 'params.calibracion': solo lo aceptan dmd_entradas, ae_dmd y koopman_hp"
        )
    if modelo not in AE_MODELS and "config_fija" in params:
        raise ConfigError("campo 'params.config_fija': solo lo acepta ae_dmd")
    if modelo in KOOPMAN_MODELS:
        return _koopman_params(params)
    if modelo in KOOPMAN_HP_MODELS:
        return _koopman_hp_params(params)
    if modelo in ENTRADAS_MODELS:
        return _entradas_params(params)
    if modelo in AE_MODELS:
        return _ae_params(params)
    if modelo in DMD_MODELS:
        return _dmd_params(params)

    if modelo not in LGBM_MODELS:
        return dict(params)

    validated = dict(params)
    validated["n_configs"] = _int_param(
        params, "n_configs", 1, LGBM_DEFAULTS["n_configs"]
    )
    validated["seed"] = _int_param(params, "seed", 0, LGBM_DEFAULTS["seed"])

    if modelo == "lightgbm_a":
        if "min_cobertura" in validated:
            raise ConfigError(
                "campo 'params.min_cobertura': no aplica a lightgbm_a (solo en lightgbm_b)"
            )
        return validated

    cobertura = params.get("min_cobertura", LGBM_DEFAULTS["min_cobertura"])
    if (
        isinstance(cobertura, bool)
        or not isinstance(cobertura, (int, float))
        or not 0.0 <= float(cobertura) <= 1.0
    ):
        raise ConfigError(
            f"campo 'params.min_cobertura': debe ser un numero entre 0 y 1 (vino {cobertura!r})"
        )
    validated["min_cobertura"] = float(cobertura)
    return validated



# --- Carga -------------------------------------------------------------------
def split_s3(uri: str) -> tuple[str, str]:
    """`s3://bucket/clave` -> (`s3://bucket`, `clave`)."""
    bucket_key = uri[len("s3://"):].strip("/")
    bucket, _, key = bucket_key.partition("/")
    return f"s3://{bucket}", key


def campaign_location(location: str) -> str:
    """Ruta del `campaign.json`; acepta la carpeta/prefijo de la campana."""
    if str(location).endswith(".json"):
        return str(location)
    return f"{str(location).rstrip('/')}/campaign.json"


def load_campaign(location: str) -> dict:
    """Lee `campaign.json` desde una ruta local o `s3://`."""
    path = campaign_location(location)
    if is_s3(path):
        target, key = split_s3(path)
        doc = Store(target).read_json(key)
    else:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ConfigError(f"campo 'campaign.json': {path} no tiene un objeto JSON")
    return doc


def campaign_id(doc: dict) -> str:
    """Id de la campana (lo usa el prefijo `training/<campana>/`)."""
    name = doc.get(CAMPANA) or doc.get("nombre")
    if not name:
        raise ConfigError(f"campo '{CAMPANA}': falta el id de la campana")
    return str(name)


def _series_list(doc: dict) -> list[str]:
    series = doc.get("series", "todas")
    if series == "todas":
        return list(ALL_SERIES)
    if isinstance(series, str):
        return [series]
    return list(series)


def campaign_runs(doc: dict) -> list[dict]:
    """Corridas declaradas: `[{run, modelo, params}]`, sin validar."""
    base = {"modelo": doc.get("modelo", DEFAULT_MODEL), "params": doc.get("params") or {}}
    explicit = doc.get("corridas")
    if explicit:
        runs = []
        for item in explicit:
            if isinstance(item, str):
                item = {"run": item}
            runs.append(
                {
                    "run": item.get("run"),
                    "modelo": item.get("modelo", base["modelo"]),
                    "params": item.get("params") or base["params"],
                }
            )
        return runs
    return [{"run": slug, **base} for slug in _series_list(doc)]


def series_runs(doc: dict) -> list[dict]:
    """Como `campaign_runs`, pero el run `zona` se expande en los 6 slugs (D30)."""
    runs: list[dict] = []
    for item in campaign_runs(doc):
        if item["run"] != ZONA:
            runs.append(item)
            continue
        runs.extend(
            {"run": slug, "modelo": item["modelo"], "params": item["params"]}
            for slug in ALL_SERIES
        )
    return runs


def run_config(doc: dict, run: str) -> dict:
    """Config validada de una corrida.

    Rechaza, con el nombre del campo, un run que no esta en la campana, una
    serie desconocida o un modelo que no existe en el registro. El run `zona`
    solo acepta modelos multiserie y esos modelos solo corren con `zona` (D30).
    """
    for item in campaign_runs(doc):
        if item["run"] == run:
            break
    else:
        raise ConfigError(f"campo 'run': {run!r} no esta en la campana")

    slug = item["run"]
    modelo = item["modelo"]
    if modelo not in MODELS and modelo not in ZONE_MODELS:
        validos = [*MODELS, *ZONE_MODELS]
        raise ConfigError(
            f"campo 'modelo': {modelo!r} no existe (validos: {', '.join(validos)})"
        )
    multiserie = modelo in ZONE_MODELS
    if run == ZONA and not multiserie:
        raise ConfigError(
            f"campo 'modelo': {modelo!r} no es multiserie y el run {ZONA!r} "
            f"solo acepta {', '.join(ZONE_MODELS) or 'modelos multiserie'}"
        )
    if run != ZONA and multiserie:
        raise ConfigError(
            f"campo 'run': {modelo!r} es multiserie y solo corre con el run {ZONA!r}"
        )

    cfg = {
        **item,
        "campana": campaign_id(doc),
        "image_tag": doc.get("image_tag") or doc.get("sha"),
        "params": validate_params(modelo, item["params"]),
    }
    if run == ZONA:
        return cfg

    if slug not in SERIES:
        raise ConfigError(
            f"campo 'serie': {slug!r} no existe (validas: {', '.join(SERIES)})"
        )
    estacion, pollutant = SERIES[slug]
    return {**cfg, "serie": slug, "estacion": estacion, "pollutant": pollutant}
