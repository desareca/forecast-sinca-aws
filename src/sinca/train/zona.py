"""Run multiserie `zona`: un job escribe las 6 carpetas `<slug>/` (D30, design 6).

El modelo es el registrado en `config.ZONE_MODELS` (hoy `dmd`) y devuelve las
predicciones de cada serie por `(ventana, tramo)`. La salida imita la de
LightGBM para que `import_run`, `compare` y el dashboard lean las 6 carpetas
sin cambios: `params.json`, `metrics.json` y `predictions.parquet` por serie, y
en `zona/` la configuracion elegida y las probadas, los modos, el peso por
temporada y los operadores.
"""
from __future__ import annotations

import io
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..ingest.store import Store
from . import config, runner, zona_frame

log = logging.getLogger(__name__)

CONFIGS_FILE = "configs.json"
LOG_FILE = "log.json"
PREDICTIONS_BC_FILE = "predictions_bc.parquet"
METRICS_BC_FILE = "metrics_bc.json"
MODOS_FILE = "modos.parquet"
TEMPORADA_FILE = "modos_temporada.parquet"
OPERADORES_FILE = "operadores.npz"
METEO_TEST_FILE = "meteo_test.parquet"
RECONSTRUCCION_FILE = "reconstruccion.parquet"
ENTRENAMIENTO_FILE = "entrenamiento.json"
CURVAS_FILE = "curvas.json"
VERIFICACION_FILE = "verificacion.json"


def run(cfg: dict, data_target: str, out_target: str, location: str) -> dict:
    """Corre el run `zona` y escribe las 6 carpetas y la de `zona`."""
    table, origen = runner.load_partition(location)
    frame = zona_frame.load(
        Store(data_target), entradas=cfg["params"].get("entradas", ())
    )
    out = Store(out_target)
    prefix = f"training/{cfg['campana']}"
    modelo = config.ZONE_MODELS[cfg["modelo"]]
    if cfg["params"].get("prueba"):
        clave_prueba = f"{prefix}/{config.ZONA}/prueba.json"
        predicciones, diagnostic = modelo(
            frame,
            cfg["params"],
            escritor=lambda doc: out.write_json(clave_prueba, doc),
        )
    else:
        predicciones, diagnostic = modelo(frame, cfg["params"])
    sha = runner.git_sha()
    creado = datetime.now(timezone.utc).isoformat(timespec="seconds")
    particion = {"origen": origen, "filas": int(len(table))}

    resumen: dict[str, dict] = {}
    alternativa = diagnostic.get("alternativa")
    variantes = diagnostic.get("variantes") or {}
    for slug in frame.slugs:
        estacion, pollutant = config.SERIES[slug]
        serie_frame = pd.DataFrame(
            {"value": frame.values[slug], "target": frame.targets[slug]}
        )
        metric_rows, count_rows, predictions = runner.evaluate_predictions(
            serie_frame, table, predicciones[slug], pollutant
        )
        params_doc = {
            "campana": cfg["campana"],
            "run": slug,
            "serie": slug,
            "estacion": estacion,
            "pollutant": pollutant,
            "modelo": cfg["modelo"],
            "params": cfg["params"],
            "image_tag": cfg["image_tag"],
            "sha": sha,
            "particion": particion,
            "config": diagnostic["elegida"],
            "creado": creado,
        }
        metrics_doc = {
            "campana": cfg["campana"],
            "serie": slug,
            "modelo": cfg["modelo"],
            "sha": sha,
            "filas": count_rows,
            "metricas": metric_rows,
        }
        out.write_json(f"{prefix}/{slug}/{runner.PARAMS_FILE}", params_doc)
        out.write_json(f"{prefix}/{slug}/{runner.METRICS_FILE}", metrics_doc)
        out.write_parquet(f"{prefix}/{slug}/{runner.PREDICTIONS_FILE}", predictions)
        if alternativa is not None:
            metric_rows_bc, count_rows_bc, predictions_bc = (
                runner.evaluate_predictions(
                    serie_frame, table, alternativa[slug], pollutant
                )
            )
            metrics_bc_doc = {
                "campana": cfg["campana"],
                "serie": slug,
                "modelo": cfg["modelo"],
                "sha": sha,
                "filas": count_rows_bc,
                "metricas": metric_rows_bc,
            }
            out.write_parquet(
                f"{prefix}/{slug}/{PREDICTIONS_BC_FILE}", predictions_bc
            )
            out.write_json(f"{prefix}/{slug}/{METRICS_BC_FILE}", metrics_bc_doc)
        for sufijo, valores in variantes.items():
            metric_rows_v, count_rows_v, predictions_v = runner.evaluate_predictions(
                serie_frame, table, valores[slug], pollutant
            )
            metrics_v_doc = {
                "campana": cfg["campana"],
                "serie": slug,
                "modelo": cfg["modelo"],
                "sha": sha,
                "filas": count_rows_v,
                "metricas": metric_rows_v,
            }
            out.write_parquet(
                f"{prefix}/{slug}/predictions_{sufijo}.parquet", predictions_v
            )
            out.write_json(f"{prefix}/{slug}/metrics_{sufijo}.json", metrics_v_doc)
        resumen[slug] = {"metricas": metric_rows, "filas": count_rows}

    zona_params = {
        "campana": cfg["campana"],
        "run": config.ZONA,
        "modelo": cfg["modelo"],
        "params": cfg["params"],
        "image_tag": cfg["image_tag"],
        "sha": sha,
        "particion": particion,
        "elegida": diagnostic["elegida"],
        "seed": cfg["params"].get("seed", 0),
        "n_boot": cfg["params"].get("n_boot", 0),
        "boot_seed": cfg["params"].get("boot_seed", 0),
        "creado": creado,
        **diagnostic.get("extra", {}),
    }
    out.write_json(f"{prefix}/{config.ZONA}/{runner.PARAMS_FILE}", zona_params)
    configs_doc = {"elegida": diagnostic["elegida"], "configs": diagnostic["configs"]}
    if diagnostic.get("sin_eleccion"):
        configs_doc["sin_eleccion"] = True
    if diagnostic.get("control_test") is not None:
        configs_doc["control_test"] = diagnostic["control_test"]
    out.write_json(f"{prefix}/{config.ZONA}/{CONFIGS_FILE}", configs_doc)
    log_doc = diagnostic.get("log")
    if log_doc is not None:
        out.write_json(f"{prefix}/{config.ZONA}/{LOG_FILE}", log_doc)
    modos_frame = diagnostic.get("modos")
    if modos_frame is not None:
        out.write_parquet(f"{prefix}/{config.ZONA}/{MODOS_FILE}", modos_frame)
        out.write_parquet(
            f"{prefix}/{config.ZONA}/{TEMPORADA_FILE}", diagnostic["temporada"]
        )
    operadores = diagnostic.get("operadores")
    if operadores is not None:
        buffer = io.BytesIO()
        np.savez(buffer, **operadores)
        out.put(f"{prefix}/{config.ZONA}/{OPERADORES_FILE}", buffer.getvalue())
    reconstruccion = diagnostic.get("reconstruccion")
    if reconstruccion is not None:
        out.write_parquet(f"{prefix}/{config.ZONA}/{RECONSTRUCCION_FILE}", reconstruccion)
    entrenamiento = diagnostic.get("entrenamiento")
    if entrenamiento is not None:
        out.write_json(f"{prefix}/{config.ZONA}/{ENTRENAMIENTO_FILE}", entrenamiento)
    curvas = diagnostic.get("curvas")
    if curvas is not None:
        out.write_json(f"{prefix}/{config.ZONA}/{CURVAS_FILE}", curvas)
    for nombre, contenido in (diagnostic.get("archivos") or {}).items():
        clave = f"{prefix}/{config.ZONA}/{nombre}"
        if isinstance(contenido, (bytes, bytearray)):
            out.put(clave, bytes(contenido))
        elif isinstance(contenido, pd.DataFrame):
            out.write_parquet(f"{clave}.parquet", contenido)
        else:
            out.write_json(f"{clave}.json", contenido)
    meteo_test = diagnostic.get("meteo_test")
    if meteo_test is not None:
        buffer = io.BytesIO()
        meteo_test.to_parquet(buffer)
        out.put(f"{prefix}/{config.ZONA}/{METEO_TEST_FILE}", buffer.getvalue())

    fase_salidas = diagnostic.get("verificar")
    if fase_salidas:
        from . import koopman_hp

        calibracion = cfg["params"].get("calibracion") or {}
        verificacion = koopman_hp.verificar_salidas(
            out,
            fase_salidas,
            prefijo=f"{prefix}/",
            redes_esperadas=diagnostic.get("redes_esperadas"),
            dinamica=diagnostic.get("dinamica", "modal"),
            calibracion=bool(calibracion)
            and str(calibracion.get("modo", "final")) != "apartar",
            w_lin_base=bool(diagnostic.get("w_lin_base_medido", False)),
            modelo=cfg["modelo"],
        )
        out.write_json(
            f"{prefix}/{config.ZONA}/{VERIFICACION_FILE}", verificacion
        )

    log.info(
        "zona %s: %s series y %s configuraciones en %s",
        cfg["campana"],
        len(frame.slugs),
        len(diagnostic["configs"]),
        prefix,
    )
    return {"params": zona_params, "configs": diagnostic["configs"], "series": resumen}
