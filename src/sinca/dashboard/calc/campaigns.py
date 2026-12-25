"""Campañas disponibles para la sección Modelos (design 2).

Puro y sin streamlit: recibe la carpeta de datos y devuelve las campañas que
pueden mostrarse. Entra una carpeta de `training/` si tiene `metricas.parquet`
y `resumen.json`, no está descartada (campaña o algún run, D24) y su estado no
es `FALLIDA`.

El estado se lee de `resumen.json` o, si falta, se deriva de `corridas`.
`resumen.json` está doble codificado en las campañas reales: se decodifica
mientras el resultado sea un string (el origen no se corrige en este change).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ...train import compare, config, descartes

TRAINING_DIR = "training"
METRICAS_FILE = "metricas.parquet"
RESUMEN_FILE = "resumen.json"

# Salida alterna `@bc`: se lista como campaña propia (design 3).
ALTERNA = "@bc"
BC_PREDICCIONES = "predictions_bc.parquet"
BC_METRICAS = "metrics_bc.json"
V241_PREDICCIONES = compare.ALTERNAS["v241"]

# Artefactos del run multiserie `zona` que necesita la sección DMD.
ZONA_DIR = "zona"
PARAMS_FILE = "params.json"
MODOS_FILE = "modos.parquet"
HP_MODOS_FILE = "hp_modos.parquet"
HP_LINEALIDAD_FILE = "hp_linealidad.parquet"
HP_CORTE_FILE = "hp_corte.parquet"
COMPARACION_DIR = "comparacion"
RHO_DMD_FILE = "rho-dmd-offline.parquet"
TEMPORADA_FILE = "modos_temporada.parquet"
CONFIGS_FILE = "configs.json"
OPERADORES_FILE = "operadores.npz"
METEO_TEST_FILE = "meteo_test.parquet"

# Ventana del modelo final; su `U` da la dimensión del estado.
VENTANA_TEST = "test"
# Retardos de la meteo en el estado de 011 (D38).
METEO_RETARDOS = 24

COMPLETA = "COMPLETA"
PARCIAL = "PARCIAL"
FALLIDA = "FALLIDA"
ESTADOS: tuple[str, ...] = (COMPLETA, PARCIAL, FALLIDA)

# Grupos de campañas: la fecha de creación que va en el nombre (`-AAAAMMDD-HHMM`),
# que hoy coincide con el change que las lanzó. `TODOS` es la opción sin filtro.
TODOS = "Todos"
SIN_FECHA = "sin fecha"
_FECHA = re.compile(r"-(\d{8})-\d{4}$")

# Nombre legible del modelo (design 1). Los desconocidos se omiten.
MODELOS: dict[str, str] = {
    "persistencia": "Persistencia",
    "lightgbm_a": "LightGBM A",
    "lightgbm_b": "LightGBM B",
    "dmd": "DMD",
    "dmd_entradas": "DMDc",
    "ae_dmd": "AE",
    "koopman": "Koopman",
    "koopman_hp": "Koopman HP",
}
ENCODERS = {"mlp": "MLP", "conv1d": "Conv1D", "gru": "GRU"}
# Decoder de `koopman_hp` en el descriptivo (design 16).
KOOPMAN_HP_DECODERS = {"mlp": "MLP", "lineal": "lineal"}

# Campañas del baseline (D8), preseleccionadas si existen.
BASELINE: tuple[str, ...] = (
    "persistencia-20261127-2352",
    "lightgbm-a-20261128-1127",
    "lightgbm-b-20261128-1128",
)

SUCCEEDED = "SUCCEEDED"


@dataclass(frozen=True)
class Campana:
    """Campaña que puede aparecer en el selector."""

    nombre: str
    estado: str
    corridas: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Inventario:
    """Campañas disponibles y avisos de las que quedaron fuera."""

    campanas: tuple[Campana, ...] = ()
    avisos: tuple[str, ...] = ()


@dataclass(frozen=True)
class ZonaInfo:
    """Entradas, `h` y dimensión del estado de una campaña DMD.

    Lo que `zona/params.json` dejó de 011; las campañas de 009 no traen
    `entradas` y equivalen a `entradas = ()`. Las de 011 no traen `espacio` ni
    `retardos_meteo` (`base` y 24). En los `rl-*`, `h` y `m` viven en `params`
    (`m = 0` si no está).
    """

    entradas: tuple[str, ...] = ()
    h: int = 0
    dim_estado: int = 0
    meteo: tuple[str, ...] = ()
    control: tuple[str, ...] = ()
    espacio: str = "base"
    retardos_meteo: int = METEO_RETARDOS
    m: int = 0


def resumen_doc(folder: str | Path) -> dict | None:
    """Documento de `resumen.json`, o `None` si falta o no es legible.

    Acepta el doble codificado (un string JSON que contiene el documento).
    """
    path = Path(folder) / RESUMEN_FILE
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        while isinstance(doc, str):
            doc = json.loads(doc)
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def estado(doc: dict) -> str:
    """`estado` del resumen o, si falta, derivado de las corridas."""
    value = str(doc.get("estado") or "").upper()
    if value in ESTADOS:
        return value

    corridas = doc.get("corridas") or []
    states = [
        str(item.get("estado") or "").upper()
        for item in corridas
        if isinstance(item, dict)
    ]
    if states and all(state == SUCCEEDED for state in states):
        return COMPLETA
    if not any(state == SUCCEEDED for state in states):
        return FALLIDA
    return PARCIAL


def _descartada(folder: Path) -> bool:
    """Descartada la campaña o algún run (D24): queda fuera del selector."""
    try:
        doc = descartes.load(folder)
    except (OSError, json.JSONDecodeError):
        return False
    return descartes.campana_descartada(doc) or bool(descartes.runs_descartados(doc))


def sufijo_alterna(nombre: str) -> str | None:
    """Sufijo de alterna de `<campaña>@<sufijo>`, o `None`."""
    nombre = str(nombre)
    for sufijo in compare.ALTERNAS:
        if nombre.endswith(f"@{sufijo}"):
            return sufijo
    return None


def es_alterna(nombre: str) -> bool:
    """`<campaña>@<sufijo>` de cualquier alterna de `compare.ALTERNAS`."""
    return sufijo_alterna(nombre) is not None


def base_campana(nombre: str) -> str:
    """Nombre de la campaña base; `<c>@<sufijo>` sin el sufijo."""
    nombre = str(nombre)
    sufijo = sufijo_alterna(nombre)
    return nombre[: -(len(sufijo) + 1)] if sufijo is not None else nombre


def carpeta(directory: str | Path, nombre: str) -> Path:
    """Carpeta de la campaña; en `<c>@<sufijo>`, la de su base."""
    return Path(directory) / TRAINING_DIR / base_campana(nombre)


def _calibracion(folder: str | Path) -> dict:
    """`params.calibracion` de una campaña base; `{}` si falta."""
    _, params = _datos(folder)
    valor = params.get("calibracion")
    return valor if isinstance(valor, dict) else {}


def tiene_calibracion(folder: str | Path) -> bool:
    """La campaña base trae `params.calibracion`."""
    return bool(_calibracion(folder))


def es_control(folder: str | Path) -> bool:
    """Campaña de control de calibración (`params.calibracion.control` o `*-ctl`)."""
    folder = Path(folder)
    if _calibracion(folder).get("control"):
        return True
    return _FECHA.sub("", folder.name).endswith("-ctl")


def es_calibrada(folder: str | Path) -> bool:
    """Campaña base con `params.calibracion` sin `control`."""
    cal = _calibracion(folder)
    return bool(cal) and not bool(cal.get("control"))


def es_de_calibracion(folder: str | Path) -> bool:
    """Campaña calibrada o de control (`cal-*` / `calep-*` o con calibración)."""
    folder = Path(folder)
    return tiene_calibracion(folder) or folder.name.startswith(("cal-", "calep-"))


def _tiene_v241(folder: Path) -> bool:
    """`predictions_v241.parquet` en todos sus runs."""
    runs = [item.get("run") for item in config.series_runs(campaign_doc(folder))]
    return bool(runs) and all(
        (folder / str(run) / V241_PREDICCIONES).is_file() for run in runs
    )


def _json_doc(path: Path) -> dict:
    """Documento JSON de `path`; `{}` si falta, no es legible o no es dict."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def campaign_doc(folder: str | Path) -> dict:
    """Documento de `campaign.json`; `{}` si falta o no es legible."""
    return _json_doc(Path(folder) / "campaign.json")


def _params_doc(folder: Path) -> dict:
    """Documento de `zona/params.json`; `{}` si falta o no es legible."""
    return _json_doc(Path(folder) / ZONA_DIR / PARAMS_FILE)


def _lista(doc: dict, campo: str) -> tuple[str, ...]:
    """Campo de `params.json` como tupla de strings; vacío si no es lista."""
    valor = doc.get(campo)
    if not isinstance(valor, list):
        return ()
    return tuple(str(item) for item in valor)


def _dimension_u(folder: Path) -> int:
    """Filas de `U` de la ventana `test`; 0 si `operadores.npz` no está."""
    import numpy as np

    path = Path(folder) / ZONA_DIR / OPERADORES_FILE
    try:
        with np.load(path) as data:
            return int(data[f"{VENTANA_TEST}_U"].shape[0])
    except (OSError, KeyError, ValueError):
        return 0


def zona_info(folder: str | Path) -> ZonaInfo:
    """Entradas, `h` y dimensión del estado desde `zona/params.json`.

    Sin `entradas` (009) vale `()`. Sin `h` en `elegida`, toma `params.h` (los
    `rl-*`) o lo deduce de `U`: el bloque de MP es `6·h` y, con meteo, `24`
    retardos por serie. Archivo ausente o ilegible: los valores de 009.
    `dim_estado` ausente, `6·h`.
    """
    folder = Path(folder)
    doc = _params_doc(folder)
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    entradas = _lista(doc, "entradas") or _lista(params, "entradas")
    meteo = _lista(doc, "meteo") or _lista(params, "meteo")
    control = _lista(doc, "control") or _lista(params, "control")
    espacio = str(doc.get("espacio") or params.get("espacio") or "base")
    retardos = doc.get("retardos_meteo")
    if retardos is None:
        retardos = params.get("retardos_meteo")
    retardos = int(retardos) if isinstance(retardos, (int, float)) else METEO_RETARDOS
    elegida = doc.get("elegida") if isinstance(doc.get("elegida"), dict) else {}
    h = elegida.get("h") if isinstance(elegida, dict) else None
    if not isinstance(h, (int, float)):
        h = params.get("h")
    if not isinstance(h, (int, float)):
        h = None
    if h is None:
        dimension = _dimension_u(folder)
        if dimension:
            retardos_h = retardos * len(meteo) if "meteo" in entradas else 0
            h = (dimension - retardos_h) // 6
    h = int(h) if h is not None else 0
    m = params.get("m")
    m = int(m) if isinstance(m, (int, float)) else 0
    dim_estado = doc.get("dim_estado")
    dim_estado = int(dim_estado) if isinstance(dim_estado, (int, float)) else 6 * h
    return ZonaInfo(
        entradas=entradas,
        h=h,
        dim_estado=dim_estado,
        meteo=meteo,
        control=control,
        espacio=espacio,
        retardos_meteo=retardos,
        m=m,
    )


def listar(directory: str | Path) -> Inventario:
    """Campañas de `<directory>/training/` que pueden mostrarse."""
    root = Path(directory) / TRAINING_DIR
    if not root.is_dir():
        return Inventario()

    campanas: list[Campana] = []
    avisos: list[str] = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (folder / METRICAS_FILE).is_file():
            continue
        if not (folder / RESUMEN_FILE).is_file():
            continue
        doc = resumen_doc(folder)
        if doc is None:
            avisos.append(f"{folder.name}: {RESUMEN_FILE} ilegible; queda fuera")
            continue
        if _descartada(folder):
            continue
        state = estado(doc)
        if state == FALLIDA:
            continue
        campanas.append(
            Campana(
                nombre=folder.name,
                estado=state,
                corridas=tuple(doc.get("corridas") or ()),
            )
        )
    return Inventario(tuple(sorted(campanas, key=lambda item: item.nombre)), tuple(avisos))


def _datos(folder: str | Path) -> tuple[str, dict]:
    """Modelo y parámetros de una campaña, de `campaign.json` con relleno de zona.

    `campaign.json` manda; `zona/params.json` completa lo que falte (las
    campañas viejas no siempre repiten todo).
    """
    folder = Path(folder)
    doc = campaign_doc(folder)
    zona = _params_doc(folder)
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    zparams = zona.get("params") if isinstance(zona.get("params"), dict) else {}
    merged = dict(zparams)
    merged.update(params)
    for clave in ("entradas", "espacio", "transformacion", "meteo", "control"):
        if clave not in merged and clave in zona:
            merged[clave] = zona[clave]
    modelo = str(doc.get("modelo") or zona.get("modelo") or "")
    return modelo, merged


def modelo(folder: str | Path) -> str:
    """`modelo` de la campaña (`campaign.json`, si no `zona/params.json`)."""
    return _datos(folder)[0]


def es_log(folder: str | Path) -> bool:
    """`params.transformacion = "log1p"` (design 9 y D51)."""
    return _datos(folder)[1].get("transformacion") == "log1p"


def fase(folder: str | Path) -> str | None:
    """`params.fase` de la campana (`busqueda`, `reajuste` o `None`)."""
    valor = _datos(folder)[1].get("fase")
    return None if valor is None else str(valor)


def _beta(valor) -> str | None:
    """`β 0,5`: el número con coma, sin ceros de más."""
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    return f"{numero:g}".replace(".", ",")


def _parte_modelo(modelo: str, params: dict) -> str | None:
    """Primera parte del descriptivo: modelo y sus rasgos propios."""
    if modelo == "dmd_entradas":
        return "DMDc" + (" ampliado" if params.get("espacio") == "ampliado" else "")
    if modelo == "koopman_hp":
        partes = ["Koopman HP"]
        decoder = KOOPMAN_HP_DECODERS.get(str(params.get("decoder") or "").lower())
        if decoder:
            partes.append(decoder)
        aumentado = params.get("aumentado")
        if aumentado is True:
            partes.append("aumentado")
        elif aumentado is False:
            partes.append("sin aumentar")
        return " · ".join(partes)
    if modelo in ("ae_dmd", "koopman"):
        encoder = ENCODERS.get(str(params.get("encoder") or "").lower())
        if modelo == "koopman":
            partes = ["Koopman"] + ([encoder] if encoder else [])
            return " · ".join(partes)
        partes = ["AE" + (f" {encoder}" if encoder else "")]
        beta = _beta(params.get("beta"))
        if beta is not None:
            partes.append(f"β {beta}")
        return " · ".join(partes)
    return MODELOS.get(modelo)


def _parte_entradas(modelo: str, params: dict) -> str | None:
    """Entradas del estado, solo para DMD, DMDc, AE, Koopman y Koopman HP."""
    if modelo not in ("dmd", "dmd_entradas", "ae_dmd", "koopman", "koopman_hp"):
        return None
    entradas = params.get("entradas")
    if not isinstance(entradas, (list, tuple)) or not entradas:
        return "sin entradas"
    meteo = "meteo" in entradas
    calendario = "calendario" in entradas
    if meteo and calendario:
        return "meteo + calendario"
    if meteo:
        return "meteo"
    if calendario:
        return "calendario"
    return " + ".join(str(item) for item in entradas)


def _parte_variante(modelo: str, params: dict) -> list[str]:
    """Variantes: pesos, búsqueda GEC, log1p y calibración."""
    partes: list[str] = []
    if modelo in ("dmd", "dmd_entradas"):
        pesos = params.get("pesos")
        if pesos is True:
            partes.append("con pesos")
        elif pesos is False:
            partes.append("sin pesos")
    if modelo == "ae_dmd" and params.get("busqueda") == "gec":
        partes.append("búsqueda GEC")
    if params.get("transformacion") == "log1p":
        partes.append("log1p")
    cal = params.get("calibracion")
    if isinstance(cal, dict):
        modo = str(cal.get("modo") or "")
        if modo == "final":
            partes.append("calibrada V0")
        elif modo == "epoca":
            partes.append("calibrada por época")
        if cal.get("control"):
            partes.append("control")
    return partes


def descriptivo(folder: str | Path) -> str:
    """Descriptivo de una campaña: modelo, entradas y variante (design 1).

    Falta un campo o es desconocido: esa parte se omite, nunca falla.
    """
    modelo, params = _datos(folder)
    partes = [
        parte
        for parte in (
            _parte_modelo(modelo, params),
            _parte_entradas(modelo, params),
            *_parte_variante(modelo, params),
        )
        if parte
    ]
    return " · ".join(partes)


def _marca_alterna(sufijo: str, folder: str | Path) -> str | None:
    """Marca del sufijo de alterna en las etiquetas.

    `@v241` agrega `V2+V4+V1`; `@bc`, `@ridge` y `@pre` no agregan marca.
    """
    if sufijo == "v241":
        return "V2+V4+V1"
    return None


def familia_corta(folder: str | Path, alterna: bool | str = False) -> str:
    """Familia para la etiqueta del grupo: modelo y variante gruesa.

    La AE va sin encoder ni β, para que la búsqueda GEC cuente como una sola
    familia. La alterna agrega su marca para no contarse con su base.
    """
    modelo, params = _datos(folder)
    if modelo == "ae_dmd":
        partes = ["AE"]
        if params.get("busqueda") == "gec":
            partes.append("búsqueda GEC")
        if params.get("transformacion") == "log1p":
            partes.append("log1p")
    else:
        partes = [
            parte
            for parte in (
                _parte_modelo(modelo, params),
                *_parte_variante(modelo, params),
            )
            if parte
        ]
    sufijo = "bc" if alterna is True else (str(alterna) if alterna else None)
    if sufijo:
        marca = _marca_alterna(sufijo, folder)
        if marca:
            partes.append(marca)
    return " · ".join(partes) or "otras"


def nombre_corto(nombre: str) -> str:
    """Nombre sin sufijo `-AAAAMMDD-HHMM`; la alterna se conserva al final."""
    nombre = str(nombre)
    sufijo = sufijo_alterna(nombre)
    corto = _FECHA.sub("", base_campana(nombre))
    return f"{corto}@{sufijo}" if sufijo is not None else corto


def _etiqueta_visible(nombre: str, directory: str | Path) -> str | None:
    """Etiqueta de un modelo visible (`<nombre>[@x5] · <calibración>`), o `None`."""
    from . import visibles

    resuelto = visibles.resolver_campana(directory, nombre)
    if resuelto is None:
        return None
    modelo, calibracion = resuelto
    if not modelo.con_selector:
        return modelo.id
    return visibles.etiqueta(modelo, calibracion)


def opcion(nombre: str, folder: str | Path) -> str:
    """Opción del selector: `<nombre> — <descriptivo>` (design 1).

    Con un sufijo de calibración (`@v0`, `@x5v241`, …) el nombre es el del
    modelo visible con su calibración (`rl-ae-mlp · V0`).
    """
    folder = Path(folder)
    sufijo = sufijo_alterna(nombre)
    etiqueta = None
    if sufijo:
        etiqueta = _etiqueta_visible(nombre, folder.parent.parent)
    if etiqueta is None:
        etiqueta = nombre_corto(nombre)
    partes = [etiqueta]
    descripcion = descriptivo(folder)
    if sufijo is not None:
        marca = _marca_alterna(sufijo, folder)
        if marca and marca not in etiqueta:
            descripcion = " · ".join(part for part in (descripcion, marca) if part)
    if descripcion:
        partes.append(descripcion)
    return " — ".join(partes)


def etiquetas_tabla(
    nombres, directory: str | Path | None = None
) -> dict[str, str]:
    """Etiqueta por campaña para tablas y gráficos.

    Con `directory`, los modelos visibles usan `<nombre>[@x5] · <calibración>`
    (o solo el nombre si no tienen selector); los demás caen al descriptivo.
    Sin él, el nombre corto. Los choques caen al nombre corto y, si también
    choca, al completo.
    """
    nombres = [str(nombre) for nombre in nombres]
    cortos = {nombre: nombre_corto(nombre) for nombre in nombres}
    if directory is None:
        etiquetas = dict(cortos)
    else:
        root = Path(directory) / TRAINING_DIR
        etiquetas = {}
        for nombre in nombres:
            visible = _etiqueta_visible(nombre, directory)
            if visible is not None:
                etiquetas[nombre] = visible
                continue
            folder = root / base_campana(nombre)
            etiqueta = descriptivo(folder)
            sufijo = sufijo_alterna(nombre)
            if sufijo is not None:
                marca = _marca_alterna(sufijo, folder)
                if marca:
                    etiqueta = " · ".join(
                        parte for parte in (etiqueta, marca) if parte
                    )
            etiquetas[nombre] = etiqueta or cortos[nombre]
    cuenta = Counter(etiquetas.values())
    cuenta_corta = Counter(cortos.values())
    salida: dict[str, str] = {}
    for nombre, etiqueta in etiquetas.items():
        if cuenta[etiqueta] > 1:
            etiqueta = cortos[nombre]
            if cuenta_corta[etiqueta] > 1:
                etiqueta = nombre
        salida[nombre] = etiqueta
    return salida


def renombrar(frame: pd.DataFrame, cortos: dict[str, str]) -> pd.DataFrame:
    """Copia del frame con la columna `campana` en nombre corto."""
    return frame.assign(
        campana=frame["campana"].map(lambda nombre: cortos.get(str(nombre), str(nombre)))
    )


def listar_dmd(directory: str | Path, archivo: str = MODOS_FILE) -> Inventario:
    """Campañas de `listar` que además traen `zona/<archivo>`.

    Las páginas DMD piden `modos.parquet`; la pestaña DMD de Diagnóstico,
    `operadores.npz`. `listar` (Modelos) no filtra. Las log1p con
    `modos.parquet` entran a las páginas DMD; el filtro de log1p vive en la
    regla de la sección Diagnóstico → DMD (`calc/cobertura.py`).
    """
    inventario = listar(directory)
    root = Path(directory) / TRAINING_DIR
    aptas = tuple(
        campana
        for campana in inventario.campanas
        if not es_alterna(campana.nombre)
        and (root / campana.nombre / ZONA_DIR / archivo).is_file()
    )
    return Inventario(aptas, inventario.avisos)


def baseline_existentes(nombres) -> list[str]:
    """Las campañas del baseline presentes en `nombres`, en su orden."""
    disponibles = set(nombres)
    return [nombre for nombre in BASELINE if nombre in disponibles]


def grupo(directory: str | Path, nombre: str) -> str:
    """Grupo de una campaña: su familia (`AE`, `Koopman`, `DMD`, `DMDc`,
    `Referencias`), según `campaign.json.modelo`."""
    from . import visibles

    return visibles.familia(carpeta(directory, nombre))


def grupos(directory: str | Path, nombres) -> list[str]:
    """`Todos` y las familias presentes, en el orden de `visibles.FAMILIAS_ORDEN`."""
    from . import visibles

    presentes = {grupo(directory, nombre) for nombre in nombres}
    return [
        TODOS,
        *[familia for familia in visibles.FAMILIAS_ORDEN if familia in presentes],
    ]


def en_grupo(directory: str | Path, nombres, seleccion: str) -> list[str]:
    """Campañas de la familia elegida, en su orden; `Todos` no filtra."""
    if seleccion == TODOS:
        return list(nombres)
    return [nombre for nombre in nombres if grupo(directory, nombre) == seleccion]


def familias(directory: str | Path, nombres, seleccion: str) -> str:
    """Familia del grupo, sin fecha ni cuenta: `AE`, `Koopman`, …."""
    if seleccion == TODOS:
        return ""
    return seleccion


def etiqueta_grupo(directory: str | Path, nombres, seleccion: str) -> str:
    """Texto del grupo: `Todos` o la familia, sin fecha ni calibración."""
    return seleccion
