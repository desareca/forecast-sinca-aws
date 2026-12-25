"""Cargas cacheadas de Modelos: tabla y predicciones por base (design 3).

`todas` usa `metricas.parquet` y las predicciones de cada campaña. `comunes`
calcula al vuelo con `sinca.train.compare`; con una sola campaña equivale a
`todas`. Los errores de `compare` viajan como objeto (`error`), no como
excepción, para que la página los muestre con `st.error`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import streamlit as st

from ..train import compare, config, descartes, gec
from .calc import calibracion as calc_calibracion
from .calc import coeficientes as calc_coeficientes
from .calc import series_calibracion as calc_series_calibracion
from .calc import visibles as calc_visibles
from .calc import ae_modos, atribucion, dmd_shap, familias, precalc
from .calc.campaigns import (
    COMPARACION_DIR,
    CONFIGS_FILE,
    HP_CORTE_FILE,
    HP_LINEALIDAD_FILE,
    HP_MODOS_FILE,
    METRICAS_FILE,
    MODOS_FILE,
    OPERADORES_FILE,
    RHO_DMD_FILE,
    TEMPORADA_FILE,
    TRAINING_DIR,
    ZONA_DIR,
    base_campana,
    campaign_doc,
    sufijo_alterna,
)
from .data import data_dir

NOMBRE = "dashboard"
ZONA_FILES = (MODOS_FILE, TEMPORADA_FILE, CONFIGS_FILE, OPERADORES_FILE)
COMANDO_REDES = "docker compose run --rm dev python scripts/precalc_redes.py"


class Tabla(NamedTuple):
    """Tabla larga de una base, o el error de `compare`."""

    base: str
    tabla: pd.DataFrame
    error: str | None = None
    avisos: tuple[str, ...] = ()
    comunes: int = 0


class Predicciones(NamedTuple):
    """Predicciones por campaña en la base elegida, o el error de `compare`."""

    base: str
    por_campana: dict[str, pd.DataFrame]
    error: str | None = None


class Gec(NamedTuple):
    """Reparto GEC / fuera de GEC de la selección, o el error de `gec`."""

    campanas: tuple[str, ...]
    tabla: pd.DataFrame
    comunes: int = 0
    error: str | None = None
    avisos: tuple[str, ...] = ()


def empty_table() -> pd.DataFrame:
    return pd.DataFrame(columns=list(compare.COLUMNS)).astype(
        {"valor": float, "n": int}
    )


def _folder(nombre: str) -> Path:
    """Carpeta de la campaña; en `<c>@<sufijo>`, la de su base."""
    return data_dir() / TRAINING_DIR / base_campana(nombre)


def _training_dir() -> Path:
    """Carpeta de campañas; es lo que espera `sinca.train.compare`."""
    return data_dir() / TRAINING_DIR


def _mtime(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


def _alterna_files(base: str, folder: Path, sufijo: str) -> list[str]:
    """`mtime` del archivo de la alterna de `sufijo` en cada run de la base."""
    filename = compare.ALTERNAS[sufijo]
    try:
        doc = json.loads((folder / "campaign.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [f"{base}/{filename}:0"]
    return [
        f"{base}/{item.get('run')}/{filename}:"
        f"{_mtime(folder / str(item.get('run')) / filename)}"
        for item in config.series_runs(doc)
    ]


def cache_key(campanas) -> str:
    """Clave de caché: campañas ordenadas y `mtime` de sus archivos de origen."""
    names = tuple(sorted(dict.fromkeys(str(name) for name in campanas)))
    parts: list[str] = []
    for name in names:
        folder = _folder(name)
        base = base_campana(name)
        for fname in (METRICAS_FILE, descartes.FILE):
            parts.append(f"{base}/{fname}:{_mtime(folder / fname)}")
        sufijo = sufijo_alterna(name)
        if sufijo is not None:
            parts.extend(_alterna_files(base, folder, sufijo))
    return "|".join(parts)


def _read_metricas(folder: Path) -> pd.DataFrame:
    frame = pd.read_parquet(folder / METRICAS_FILE)
    for column in ("campana", "serie", "ventana", "tramo", "metrica"):
        frame[column] = frame[column].astype(str)
    return frame


@st.cache_data(show_spinner=False)
def _todas(campanas: tuple[str, ...], key: str, base: str) -> Tabla:
    frames: list[pd.DataFrame] = []
    for name in campanas:
        base_name, alterna = compare.split_alterna(name)
        if alterna:
            try:
                campaign = compare.load_campaign(
                    _training_dir(), base_name, alterna=alterna, nombre=name
                )
            except compare.CompareError as exc:
                return Tabla(base, empty_table(), error=str(exc))
            frames.append(
                pd.DataFrame(
                    compare.campaign_rows(
                        name, base, campaign.predictions, campaign.pollutants
                    ),
                    columns=list(compare.COLUMNS),
                )
            )
            continue
        frames.append(_read_metricas(_folder(name)).assign(base=base))
    if not frames:
        return Tabla(base, empty_table())
    tabla = pd.concat(frames, ignore_index=True)
    return Tabla(base, tabla[list(compare.COLUMNS)].reset_index(drop=True))


@st.cache_data(show_spinner="Calculando horas comunes…")
def _comunes(campanas: tuple[str, ...], key: str) -> Tabla:
    try:
        comparison = compare.build(campanas, _training_dir(), NOMBRE)
    except compare.CompareError as exc:
        return Tabla(compare.COMUNES, empty_table(), error=str(exc))
    return Tabla(
        compare.COMUNES,
        comparison.tabla[comparison.tabla["base"] == compare.COMUNES].reset_index(
            drop=True
        ),
        avisos=comparison.avisos,
        comunes=comparison.comunes,
    )


def load_table(campanas, base: str = compare.COMUNES) -> Tabla:
    """Tabla larga de la selección en la base pedida."""
    names = tuple(sorted(dict.fromkeys(str(name) for name in campanas)))
    if not names:
        return Tabla(base, empty_table(), error="sin campañas seleccionadas")
    key = cache_key(names)
    if base == compare.COMUNES and len(names) > 1:
        return _comunes(names, key)
    return _todas(names, key, base)


def _load_campaign(name: str) -> compare.Campaign:
    """Campaña base o su alterna `<c>@<sufijo>` (design 3)."""
    base_name, alterna = compare.split_alterna(name)
    return compare.load_campaign(
        _training_dir(), base_name, alterna=alterna, nombre=name
    )


@st.cache_data(show_spinner="Cargando predicciones…")
def _predictions(campanas: tuple[str, ...], key: str, base: str) -> Predicciones:
    try:
        loaded = [_load_campaign(name) for name in campanas]
    except compare.CompareError as exc:
        return Predicciones(base, {}, error=str(exc))

    if base == compare.COMUNES and len(loaded) > 1:
        keys = compare.common_keys(loaded)
        try:
            compare.check_target(loaded, keys)
        except compare.CompareError as exc:
            return Predicciones(base, {}, error=str(exc))
        return Predicciones(
            base,
            {campaign.campana: compare.common_predictions(campaign, keys) for campaign in loaded},
        )
    return Predicciones(base, {campaign.campana: campaign.predictions for campaign in loaded})


def load_predictions(campanas, base: str = compare.COMUNES) -> Predicciones:
    """Predicciones por campaña en la base pedida."""
    names = tuple(sorted(dict.fromkeys(str(name) for name in campanas)))
    if not names:
        return Predicciones(base, {}, error="sin campañas seleccionadas")
    return _predictions(names, cache_key(names), base)


# --- GEC / fuera de GEC (sección Modelos, design 4) ---------------------------
def empty_gec_table() -> pd.DataFrame:
    return pd.DataFrame(columns=list(gec.COLUMNS)).astype({"valor": float, "n": int})


@st.cache_data(show_spinner="Repartiendo GEC y fuera de GEC…")
def _gec(campanas: tuple[str, ...], key: str, nombre: str) -> Gec:
    try:
        split = gec.build(campanas, _training_dir(), nombre)
    except compare.CompareError as exc:
        return Gec(campanas, empty_gec_table(), error=str(exc))
    return Gec(split.campanas, split.tabla, split.comunes, avisos=split.avisos)


def load_gec(campanas, nombre: str = NOMBRE) -> Gec:
    """GEC / fuera de GEC sobre las horas comunes de la selección.

    Con una sola campaña usa todas sus horas (`gec.build`).
    """
    names = tuple(sorted(dict.fromkeys(str(name) for name in campanas)))
    if not names:
        return Gec((), empty_gec_table(), error="sin campañas seleccionadas")
    return _gec(names, cache_key(names), nombre)


# --- Run `zona` (sección DMD, design 2) ---------------------------------------
def _zona(nombre: str) -> Path:
    return _folder(nombre) / ZONA_DIR


def zona_key(nombre: str) -> str:
    """Clave de caché del run `zona`: campaña y `mtime` de sus archivos."""
    folder = _zona(nombre)
    parts = [f"{nombre}/{ZONA_DIR}/{fname}:{_mtime(folder / fname)}" for fname in ZONA_FILES]
    return "|".join(parts)


@st.cache_data(show_spinner=False)
def _modos(campana: str, key: str) -> pd.DataFrame:
    return pd.read_parquet(_zona(campana) / MODOS_FILE)


def load_modos(campana: str) -> pd.DataFrame:
    """`zona/modos.parquet` de una campaña."""
    return _modos(campana, zona_key(campana))


def usa_hp_modos(campana: str) -> bool:
    """La campaña de Dinámica se lee de `hp_modos.parquet` (no de DMD)."""
    zona = _zona(campana)
    return (zona / HP_MODOS_FILE).is_file() and not (zona / MODOS_FILE).is_file()


def usa_ae_operadores(campana: str) -> bool:
    """La campaña de Dinámica se lee de `operadores.npz` de AE."""
    zona = _zona(campana)
    return (
        (zona / OPERADORES_FILE).is_file()
        and not (zona / MODOS_FILE).is_file()
        and not (zona / HP_MODOS_FILE).is_file()
    )


def _filtrar_combo_hp(frame: pd.DataFrame, campana: str) -> pd.DataFrame:
    """Deja el combo fijo de la entrada (`@x5` o no), si el parquet lo trae."""
    if frame.empty or "combo" not in frame.columns:
        return frame
    sufijo = sufijo_alterna(campana)
    fijo = "x5_sigmoide" if sufijo in calc_visibles.SUFIJOS_X5 else "x1_sigmoide"
    mascara = frame["combo"].astype(str) == fijo
    if not bool(mascara.any()):
        return frame
    return frame[mascara].reset_index(drop=True)


def _hp_key(campana: str) -> str:
    return f"{campana}/{ZONA_DIR}/{HP_MODOS_FILE}:{_mtime(_zona(campana) / HP_MODOS_FILE)}"


@st.cache_data(show_spinner=False)
def _hp_modos(campana: str, key: str) -> pd.DataFrame:
    frame = pd.read_parquet(_zona(campana) / HP_MODOS_FILE)
    return _filtrar_combo_hp(frame, campana)


def load_hp_modos(campana: str) -> pd.DataFrame:
    """`zona/hp_modos.parquet` de una campaña Koopman HP (combo fijo por entrada)."""
    return _hp_modos(campana, _hp_key(campana))


@st.cache_data(show_spinner=False)
def _ae_modos(campana: str, key: str) -> pd.DataFrame:
    with np.load(_zona(campana) / OPERADORES_FILE) as data:
        datos = {clave: data[clave] for clave in data.files if clave.endswith("_A")}
    return ae_modos.preparar(datos)


def load_ae_modos(campana: str) -> pd.DataFrame:
    """Modos de AE (autovalores de `A`) desde `zona/operadores.npz`."""
    return _ae_modos(
        campana, _zona_archivo_key(campana, OPERADORES_FILE)
    )


def _zona_archivo_key(campana: str, filename: str) -> str:
    return (
        f"{campana}/{ZONA_DIR}/{filename}:"
        f"{_mtime(_zona(campana) / filename)}"
    )


@st.cache_data(show_spinner=False)
def _hp_linealidad(campana: str, key: str) -> pd.DataFrame:
    frame = pd.read_parquet(_zona(campana) / HP_LINEALIDAD_FILE)
    return _filtrar_combo_hp(frame, campana)


def load_hp_linealidad(campana: str) -> pd.DataFrame:
    """`zona/hp_linealidad.parquet` de una campaña Koopman HP."""
    return _hp_linealidad(
        campana, _zona_archivo_key(campana, HP_LINEALIDAD_FILE)
    )


def hay_hp_linealidad(campana: str) -> bool:
    """La campaña trae `zona/hp_linealidad.parquet`."""
    return (_zona(campana) / HP_LINEALIDAD_FILE).is_file()


def _rho_dmd_key(campana: str) -> str:
    path = data_dir() / COMPARACION_DIR / RHO_DMD_FILE
    return f"{path}:{_mtime(path)}"


@st.cache_data(show_spinner=False)
def _rho_dmd(campana: str, key: str) -> pd.DataFrame:
    path = data_dir() / COMPARACION_DIR / RHO_DMD_FILE
    frame = pd.read_parquet(path)
    folder = _folder(campana).name
    return frame[frame["campana"].astype(str) == folder].reset_index(drop=True)


def load_rho_dmd(campana: str) -> pd.DataFrame:
    """Filas de `comparacion/rho-dmd-offline.parquet` de la campaña."""
    return _rho_dmd(campana, _rho_dmd_key(campana))


def hay_hp_corte(campana: str) -> bool:
    """La campaña trae `zona/hp_corte.parquet`."""
    return (_zona(campana) / HP_CORTE_FILE).is_file()


@st.cache_data(show_spinner=False)
def _hp_corte(campana: str, key: str) -> pd.DataFrame:
    frame = pd.read_parquet(_zona(campana) / HP_CORTE_FILE)
    return _filtrar_combo_hp(frame, campana)


def load_hp_corte(campana: str) -> pd.DataFrame:
    """`zona/hp_corte.parquet` de una campaña Koopman HP."""
    return _hp_corte(campana, _zona_archivo_key(campana, HP_CORTE_FILE))


@st.cache_data(show_spinner=False)
def _temporada(campana: str, key: str) -> pd.DataFrame:
    return pd.read_parquet(_zona(campana) / TEMPORADA_FILE)


def load_temporada(campana: str) -> pd.DataFrame:
    """`zona/modos_temporada.parquet` de una campaña."""
    return _temporada(campana, zona_key(campana))


@st.cache_data(show_spinner=False)
def _configs(campana: str, key: str) -> dict:
    path = _zona(campana) / CONFIGS_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_configs(campana: str) -> dict:
    """`zona/configs.json` de una campaña."""
    return _configs(campana, zona_key(campana))


# --- Precálculo DMD: solo lectura (sección DMD, design 8) ---------------------
def precalc_key(campana: str, archivo: str) -> str:
    """Clave de caché: campaña y `mtime` del artefacto leído."""
    return f"{campana}/{archivo}:{_mtime(precalc.ruta(data_dir(), campana, archivo))}"


def es_redes(campana: str) -> bool:
    """Campaña visible `rl-*` (Koopman HP o AE con precálculo de redes)."""
    return base_campana(campana).startswith("rl-")


def comando_precalc(campana: str) -> str:
    """Comando del precálculo: `precalc_redes.py` en `rl-*`, si no DMD."""
    clave = str(campana)
    if base_campana(clave).startswith("rl-"):
        return f"{COMANDO_REDES} {clave}"
    return precalc.comando(clave)


def avisar_precalc(campana: str, archivos) -> bool:
    """Avisa en la página si falta el precálculo o si cambió una fuente.

    Falta algo: `st.error` con el comando exacto y `False` (la página no sigue).
    Cambió una fuente: `st.warning` con `--forzar`; se muestra lo guardado.
    """
    faltan = precalc.faltantes(data_dir(), campana, archivos)
    if faltan:
        st.error(
            f"Falta el precálculo de {campana}: {', '.join(faltan)}. "
            f"Corre: `{comando_precalc(campana)}`"
        )
        return False
    cambiadas = precalc.cambiadas(data_dir(), campana)
    if cambiadas:
        st.warning(
            "Cambiaron fuentes desde que se escribió el precálculo: "
            + ", ".join(cambiadas)
            + f". Recalcula con `{comando_precalc(campana)} --forzar`; "
            "se muestra lo guardado."
        )
    return True


@st.cache_data(show_spinner=False)
def _precalc_parquet(campana: str, archivo: str, key: str) -> pd.DataFrame:
    return pd.read_parquet(precalc.leer(data_dir(), campana, archivo))


def load_precalc_parquet(campana: str, archivo: str) -> pd.DataFrame:
    """Artefacto parquet del precálculo; `PrecalcFaltante` si no está."""
    return _precalc_parquet(campana, archivo, precalc_key(campana, archivo))


@st.cache_data(show_spinner=False)
def _precalc_json(campana: str, archivo: str, key: str) -> dict:
    return json.loads(
        precalc.leer(data_dir(), campana, archivo).read_text(encoding="utf-8")
    )


def load_precalc_json(campana: str, archivo: str) -> dict:
    """Artefacto JSON del precálculo; `PrecalcFaltante` si no está."""
    return _precalc_json(campana, archivo, precalc_key(campana, archivo))


def load_resumen(campana: str) -> dict[str, str]:
    """Cifras ya formateadas del Resumen (`resumen.json`)."""
    return load_precalc_json(campana, precalc.RESUMEN_FILE)


def load_espectro(campana: str) -> pd.DataFrame:
    """`modos.parquet` con banda e inestabilidad (`espectro.parquet`)."""
    return load_precalc_parquet(campana, precalc.ESPECTRO_FILE)


def load_estabilidad(campana: str) -> pd.DataFrame:
    """Modo elegido por (banda, modo) y ventana, con similitud (`estabilidad.parquet`)."""
    return load_precalc_parquet(campana, precalc.ESTABILIDAD_FILE)


def load_atribucion(campana: str) -> pd.DataFrame:
    """Atribución de las redes del test (`atribucion.parquet`)."""
    return load_precalc_parquet(campana, atribucion.ATRIBUCION_FILE)


def load_atribucion_meta(campana: str) -> dict:
    """Método y guardias de la atribución (`atribucion.json`)."""
    return load_precalc_json(campana, atribucion.META_FILE)


def load_ventanas(campana: str) -> pd.DataFrame:
    """Ventanas y modos de la dinámica de redes (`ventanas.parquet`)."""
    return load_precalc_parquet(campana, precalc.VENTANAS_FILE)


def load_pares(campana: str) -> pd.DataFrame:
    """Emparejamientos de modos de la dinámica de redes (`pares.parquet`)."""
    return load_precalc_parquet(campana, precalc.PARES_FILE)


def load_energia(campana: str) -> pd.DataFrame:
    """Energía GEC/resto por (banda, modo) y ventana (`energia.parquet`)."""
    return load_precalc_parquet(campana, precalc.ENERGIA_FILE)


def load_reparto(campana: str) -> pd.DataFrame:
    """Reparto por banda y ventana (`reparto.parquet`)."""
    return load_precalc_parquet(campana, precalc.REPARTO_FILE)


def load_condicion(campana: str) -> dict[str, float]:
    """Condición de `W` por ventana (`condicion.json`)."""
    return load_precalc_json(campana, precalc.CONDICION_FILE)


def load_empuje(campana: str) -> pd.DataFrame:
    """Empuje del calendario por ventana (`empuje.parquet`)."""
    return load_precalc_parquet(campana, precalc.EMPUJE_FILE)


@st.cache_data(show_spinner=False)
def _familias(campana: str, base_key: str, pares_key: str) -> familias.Preparado:
    """Ventanas y pares sin Φ; las formas se leen aparte, por ventana."""
    directory = data_dir()
    ventanas = pd.read_parquet(
        precalc.leer(directory, campana, precalc.VENTANAS_FILE)
    )
    pares = pd.read_parquet(precalc.leer(directory, campana, precalc.PARES_FILE))
    return familias.armar(ventanas, pares)


def load_familias(campana: str) -> familias.Preparado:
    """Ventanas y emparejamientos del precálculo (sin Φ)."""
    return _familias(
        campana,
        precalc_key(campana, precalc.VENTANAS_FILE),
        precalc_key(campana, precalc.PARES_FILE),
    )


@st.cache_data(show_spinner="Leyendo la forma del modo…")
def _forma(campana: str, ventana: str, key: str) -> np.ndarray:
    with np.load(precalc.leer(data_dir(), campana, precalc.FORMAS_FILE)) as data:
        return np.asarray(data[ventana])


def load_forma(campana: str, ventana: str) -> np.ndarray:
    """`Phi` de una ventana, desde `formas.npz` (solo al abrir Forma)."""
    return _forma(campana, ventana, precalc_key(campana, precalc.FORMAS_FILE))


@st.cache_data(show_spinner="Leyendo el SHAP del precálculo…")
def _shap(campana: str, key: str) -> dmd_shap.Shap:
    return dmd_shap.leer(precalc.leer(data_dir(), campana, precalc.SHAP_FILE))


def load_shap(campana: str) -> dmd_shap.Shap:
    """SHAP del test de la campaña (`shap.npz`, sin calcular)."""
    return _shap(campana, precalc_key(campana, precalc.SHAP_FILE))


@st.cache_data(show_spinner=False)
def _diagnostics(campanas: tuple[str, ...], key: str) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for name in campanas:
        folder = _folder(name)
        campaign_path = folder / "campaign.json"
        if not campaign_path.is_file():
            continue
        doc = json.loads(campaign_path.read_text(encoding="utf-8"))
        runs: dict[str, dict] = {}
        for item in config.campaign_runs(doc):
            run = str(item.get("run"))
            path = folder / run / "diagnostico.json"
            if path.is_file():
                runs[run] = json.loads(path.read_text(encoding="utf-8"))
        if runs:
            out[name] = runs
    return out


def load_diagnostics(campanas) -> dict[str, dict[str, dict]]:
    """`diagnostico.json` por campaña y run; solo las campañas que lo traen."""
    names = tuple(sorted(dict.fromkeys(str(name) for name in campanas)))
    if not names:
        return {}
    return _diagnostics(names, cache_key(names))


# --- Calibración (sección propia, design P6) ----------------------------------
def _archivo_key(nombre: str, filename: str) -> list[str]:
    """`mtime` de un archivo de predicciones en cada run de la campaña."""
    base = base_campana(nombre)
    folder = _folder(nombre)
    doc = campaign_doc(folder)
    return [
        f"{base}/{item.get('run')}/{filename}:"
        f"{_mtime(folder / str(item.get('run')) / filename)}"
        for item in config.series_runs(doc)
    ]


def calibracion_key(modelo_id: str, directory: str | Path | None = None) -> str:
    """Clave de caché: campañas de las tres versiones y `mtime` de sus predicciones."""
    directory = str(data_dir() if directory is None else directory)
    catalogo = calc_visibles.cargar(directory)
    modelo = next(
        (item for item in catalogo.modelos if item.id == modelo_id), None
    )
    if modelo is None:
        return ""
    parts: list[str] = []
    for version, nombre in calc_calibracion.claves_version(modelo).items():
        parts.append(f"{version}:{nombre}")
        sufijo = sufijo_alterna(nombre)
        filename = (
            compare.ALTERNAS[sufijo] if sufijo is not None else "predictions.parquet"
        )
        parts.extend(_archivo_key(nombre, filename))
    return "|".join(parts)


@st.cache_data(show_spinner="Calculando calibración…")
def _resumen_calibracion(directory: str, modelo_id: str, key: str):
    return calc_calibracion.resumen_modelo(directory, modelo_id)


def load_resumen_calibracion(
    modelo_id: str, directory: str | Path | None = None
) -> calc_calibracion.ModeloResumen:
    """Tres versiones, cifras y diferencias con IC de un modelo de Calibración."""
    directory = str(data_dir() if directory is None else directory)
    return _resumen_calibracion(
        directory, modelo_id, calibracion_key(modelo_id, directory)
    )


def _modelo(directory: str | Path, modelo_id: str) -> calc_visibles.Modelo | None:
    """Modelo visible por id."""
    catalogo = calc_visibles.cargar(directory)
    return next((item for item in catalogo.modelos if item.id == modelo_id), None)


def _zona_key(
    modelo_id: str, directory: str | Path | None, archivos: tuple[str, ...]
) -> str:
    """Clave de caché: `mtime` de los archivos de zona del modelo."""
    directory = str(data_dir() if directory is None else directory)
    modelo = _modelo(directory, modelo_id)
    if modelo is None:
        return ""
    zona = Path(modelo.carpeta) / ZONA_DIR
    parts = [modelo.id]
    for archivo in archivos:
        parts.append(f"{archivo}:{_mtime(zona / archivo)}")
    return "|".join(parts)


def coeficientes_key(modelo_id: str, directory: str | Path | None = None) -> str:
    """Clave de caché: `mtime` de `calibracion_v0.json` y `calibracion_v241.json`."""
    return _zona_key(
        modelo_id,
        directory,
        ("calibracion_v0.json", "calibracion_v241.json"),
    )


@st.cache_data(show_spinner=False)
def _fuentes_coeficientes(directory: str, modelo_id: str, key: str):
    return calc_coeficientes.fuentes_modelo(directory, modelo_id)


def load_coeficientes(
    modelo_id: str, directory: str | Path | None = None
) -> dict[str, calc_coeficientes.Fuente]:
    """Fuentes de coeficientes (`V0`, `V2+V4+V1`) de un modelo."""
    directory = str(data_dir() if directory is None else directory)
    key = coeficientes_key(modelo_id, directory)
    if not key:
        return {}
    return _fuentes_coeficientes(directory, modelo_id, key)


@st.cache_data(show_spinner=False)
def _bloques_calibracion(directory: str, modelo_id: str, key: str):
    return calc_calibracion.bloques_modelo(directory, modelo_id)


def load_bloques_calibracion(
    modelo_id: str, directory: str | Path | None = None
) -> calc_calibracion.BloquesModelo:
    """Bloques apartados por ventana de un modelo de Calibración."""
    directory = str(data_dir() if directory is None else directory)
    key = _zona_key(modelo_id, directory, ("bloques.json",))
    if not key:
        return calc_calibracion.BloquesModelo(modelo_id, modelo_id, None, ())
    return _bloques_calibracion(directory, modelo_id, key)


@st.cache_data(show_spinner="Cargando serie de calibración…")
def _serie_calibracion(
    directory: str, modelo_id: str, ventana: str, serie: str, key: str
):
    return calc_series_calibracion.cargar_serie(
        directory, modelo_id, ventana, serie
    )


def load_serie_calibracion(
    modelo_id: str,
    ventana: str,
    serie: str,
    directory: str | Path | None = None,
) -> calc_series_calibracion.SerieModelo:
    """Serie y tramo elegidos, en las tres versiones de Calibración."""
    directory = str(data_dir() if directory is None else directory)
    key = calibracion_key(modelo_id, directory)
    if not key:
        return calc_series_calibracion.SerieModelo(
            modelo_id,
            modelo_id,
            {},
            pd.DataFrame(columns=list(calc_series_calibracion.COLUMNAS)),
        )
    return _serie_calibracion(directory, modelo_id, ventana, serie, key)
