"""Datos sintéticos para los tests del dashboard (sin red, sin RNG).

3 estaciones x 2 contaminantes, más de un año, con un tramo en 2026 para
probar el corte del rango "eda". Se escriben con las funciones del `Store` de
carpeta y se apunta `SINCA_DATA_DIR` ahí.
"""
from __future__ import annotations

import functools
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.config import STATIONS
from sinca.ingest.store import Store, write_feriados, write_open_meteo, write_sinca
from sinca.train import (
    aggregate,
    compare,
    config,
    metrics,
    modos as train_modos,
    partition,
    zona_frame,
)

TZ = "America/Santiago"
START = "2024-12-01 00:00"
END = "2026-01-03 23:00"

# Campañas del fixture de `training/`: las tres del baseline más una
# descartada y una sin `resumen.json`.
PERSISTENCIA = "persistencia-20261127-2352"
LGBM_A = "lightgbm-a-20261128-1127"
LGBM_B = "lightgbm-b-20261128-1128"
DESCARTADA = "descartada-20260101-0000"
SIN_RESUMEN = "sin-resumen-20260101-0000"

VALID_WINDOWS = ("2023-01", "2023-02")
TEST_DAYS = ("2026-02-10", "2026-08-10")
OFFSETS = {"persistencia": 3.0, "lightgbm_a": -1.0, "lightgbm_b": 0.5}


def _nombre_base(nombre: str) -> str:
    """Nombre de campaña sin el sufijo `-AAAAMMDD-HHMM`."""
    import re

    return re.sub(r"-\d{8}-\d{4}$", "", str(nombre))


def _index() -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(START, tz=TZ), pd.Timestamp(END, tz=TZ), freq="h")


def _sinca() -> pd.DataFrame:
    index = _index()
    h = np.arange(len(index), dtype=float)
    frames = []
    for factor, station in enumerate(STATIONS, start=1):
        frames.append(
            pd.DataFrame(
                {
                    "estacion": station,
                    "timestamp": index,
                    "pm25": 10.0 * factor
                    + 6.0 * np.sin(2 * np.pi * h / 24.0)
                    + 4.0 * np.sin(2 * np.pi * h / (24.0 * 365.0)),
                    "pm10": 18.0 * factor
                    + 10.0 * np.sin(2 * np.pi * h / 24.0 + 0.5)
                    + 6.0 * np.sin(2 * np.pi * h / (24.0 * 365.0)),
                    "temp": 11.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
                    "rhum": 70.0 + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
                    "pres": 1005.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
                    "wspd": 2.0 + np.sin(2 * np.pi * h / 24.0 + 0.3),
                    "glob": np.clip(400.0 + 350.0 * np.sin(2 * np.pi * h / 24.0 - 1.0), 0.0, None),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _open_meteo() -> pd.DataFrame:
    index = _index()
    h = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": index,
            "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
        }
    )


def _feriados() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fecha": [
                pd.Timestamp("2025-01-01").date(),
                pd.Timestamp("2025-05-21").date(),
                pd.Timestamp("2026-01-01").date(),
            ],
            "nombre": ["Año Nuevo", "Glorias Navales", "Año Nuevo"],
            "tipo": ["nacional", "nacional", "nacional"],
        }
    )


def _quarantine() -> pd.DataFrame:
    index = pd.date_range("2025-11-10 05:00", periods=3, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": ["Las Encinas"] * 3,
            "timestamp": index,
            "pm10": [2000.0, 2000.0, 2000.0],
            "motivo": ["pm10:fuera_de_rango", "pm10:fuera_de_rango", "timestamp:hora_no_alineada"],
        }
    )


def _training_frame(serie: str, offset: float) -> pd.DataFrame:
    """Predicciones sintéticas de una serie: 2 ventanas valid y 2 días de test."""
    pollutant = "pm25" if serie.startswith("pm25") else "pm10"
    factor = list(config.SERIES).index(serie) // 2
    base = (18.0 if pollutant == "pm25" else 55.0) + 8.0 * factor

    rows: list[dict] = []
    blocks = [(ventana, "valid", f"{ventana}-10") for ventana in VALID_WINDOWS]
    blocks += [("test", "test", day) for day in TEST_DAYS]
    for ventana, tramo, day in blocks:
        index = pd.date_range(pd.Timestamp(day, tz=TZ), periods=24, freq="h")
        hour = np.arange(len(index), dtype=float)
        y_true = base + 6.0 * np.sin(2 * np.pi * hour / 24.0) + (40.0 if factor == 2 else 0.0)
        y_pred = y_true + offset + 1.5 * np.sin(2 * np.pi * hour / 12.0 + 0.4)
        for stamp, real, pred in zip(index, y_true, y_pred):
            rows.append(
                {
                    "ventana": ventana,
                    "tramo": tramo,
                    "timestamp": stamp,
                    "y_true": float(real),
                    "y_pred": float(pred),
                }
            )
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def _metrics_doc(
    nombre: str, serie: str, frame: pd.DataFrame, pollutant: str, modelo: str
) -> dict:
    """`metrics.json` como lo escribe el runner."""
    rows: list[dict] = []
    for item in partition.partition_table().itertuples(index=False):
        mask = (frame["timestamp"] >= item.ini) & (frame["timestamp"] <= item.fin)
        values = metrics.evaluate(
            frame.loc[mask, "y_true"], frame.loc[mask, "y_pred"], pollutant
        )
        for name, (value, n) in values.items():
            rows.append(
                {
                    "ventana": item.ventana,
                    "tramo": item.tramo,
                    "metrica": name,
                    "valor": None if pd.isna(value) else float(value),
                    "n": int(n),
                }
            )
    return {"campana": nombre, "serie": serie, "modelo": modelo, "metricas": rows}


def _diagnostico(serie: str) -> dict:
    """`diagnostico.json` mínimo de LightGBM para una serie."""
    return {
        "features_usadas": ["lag_1h", "lag_24h", "blh"],
        "features_excluidas": ["met_rhum_lag24"],
        "cobertura": {"lag_1h": 0.99, "lag_24h": 0.98, "blh": 0.75, "met_rhum_lag24": 0.0},
        "configs": [
            {"config": {"n_estimators": 200, "num_leaves": 31}, "puntaje": 21.0, "ventanas": 2},
            {"config": {"n_estimators": 500, "num_leaves": 63}, "puntaje": 19.0, "ventanas": 2},
        ],
        "elegida": {"n_estimators": 500, "num_leaves": 63},
        "importancia": {"lag_1h": 50.0, "lag_24h": 30.0, "blh": 20.0, "serie": serie},
    }


def _write_training_campaign(
    root: Path,
    nombre: str,
    modelo: str,
    *,
    resumen,
    diagnostico: bool = False,
) -> Path:
    """Campaña importada: `campaign.json`, runs y `metricas.parquet`."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": _nombre_base(nombre),
                "modelo": modelo,
                "params": {},
                "series": "todas",
            }
        ),
        encoding="utf-8",
    )
    (folder / "resumen.json").write_text(
        resumen if isinstance(resumen, str) else json.dumps(resumen),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )

    runs: dict[str, aggregate.RunData] = {}
    offset = OFFSETS[modelo]
    for serie in config.ALL_SERIES:
        pollutant = config.SERIES[serie][1]
        frame = _training_frame(serie, offset)
        run = folder / serie
        run.mkdir()
        frame[["ventana", "tramo", "timestamp", "y_true", "y_pred"]].to_parquet(
            run / "predictions.parquet", index=False
        )
        (run / "params.json").write_text(
            json.dumps(
                {
                    "campana": nombre,
                    "serie": serie,
                    "pollutant": pollutant,
                    "modelo": modelo,
                    "params": {},
                }
            ),
            encoding="utf-8",
        )
        if diagnostico:
            (run / "diagnostico.json").write_text(
                json.dumps(_diagnostico(serie)), encoding="utf-8"
            )
        runs[serie] = aggregate.RunData(
            metricas=_metrics_doc(nombre, serie, frame, pollutant, modelo),
            pollutant=pollutant,
            predictions=frame,
        )
    aggregate.build(nombre, runs).tabla.to_parquet(folder / "metricas.parquet", index=False)
    return folder


# Artefactos del run `zona` para la sección DMD (design 9). Pocas ventanas:
# tres valid y el test, con `|lambda|` del modo 1 diario 0.90, 0.95, 0.99 y 0.97.
DMD = "dmd-20260101-0000"
DMD_VENTANAS = ("2023-01", "2023-02", "2023-03", "test")
DMD_DIARIO = {"2023-01": 0.90, "2023-02": 0.95, "2023-03": 0.99, "test": 0.97}
DMD_REPLICAS = (0.88, 0.89, 0.90, 0.92, 0.95)
DMD_SIN_DIARIO = 6  # una réplica sin modo diario: el bootstrap la omite
DMD_CONFIG = {"h": 2, "r": 7, "control": "ridge-1e-4"}
DMD_SLUGS = tuple(config.ALL_SERIES)
DMD_H = 2
DMD_R = 7

# Campañas con entradas (011): `operadores.npz` sale del fit del job sobre estos
# datos sintéticos, no inventado (design 2 y Riesgos). `h` chico con entradas;
# `h` = 96 sin entradas para los 5 grupos de retardo.
DMD_CONTROL = "ridge-1e-4"
DMD_ENTRADAS_H = 6
DMD_SIN_ENTRADAS_H = 96
DMD_METEO_CAL = "dmd-meteo-cal-20260101-0000"
DMD_CAL = "dmd-cal-20260101-0000"
DMD_BASE96 = "dmd-base96-20260101-0000"

# Fixtures de AE y Koopman HP y de la campaña DMD log1p (tramo 1, tarea 1.2).
AE_FIJA = "aedmd-meteo-mlp-b1-20260101-0000"
AE_GEC = "aedmdg-mlp-b05-20260101-0001"
AE_LOG = "aedmd-meteo-conv-b0-log-20260101-0002"
AE_KHP = "rl-khp-modal-20260101-0005"
DMD_LOG = "dmda-meteo-log-20260101-0003"
SEL_LGBM = "sel-lgbm-20260101-0004"
DMD_ENTRADAS: dict[str, tuple[tuple[str, ...], int]] = {
    DMD_METEO_CAL: (("meteo", "calendario"), DMD_ENTRADAS_H),
    DMD_CAL: (("calendario",), DMD_ENTRADAS_H),
    DMD_BASE96: ((), DMD_SIN_ENTRADAS_H),
}


def _lambdas(diario: float | None) -> np.ndarray:
    """Autovalores del fixture: diario, semidiario, lento e "otras" inestable."""
    def angulo(periodo: float) -> float:
        return 2.0 * np.pi / periodo

    valores = [
        0.93 * np.exp(1j * angulo(12.0)),
        0.93 * np.exp(-1j * angulo(12.0)),
        1.01 * np.exp(1j * angulo(8.0)),
        1.01 * np.exp(-1j * angulo(8.0)),
        complex(0.98, 0.0),
    ]
    if diario is not None:
        valores += [
            diario * np.exp(1j * angulo(24.0)),
            diario * np.exp(-1j * angulo(24.0)),
        ]
    return np.array(valores)


def _write_modos(zona: Path) -> None:
    """`modos.parquet` y `modos_temporada.parquet` con el contrato del job."""
    filas: list[pd.DataFrame] = []
    temporada: list[pd.DataFrame] = []
    for ventana in DMD_VENTANAS:
        lambdas = _lambdas(DMD_DIARIO[ventana])
        modos = np.ones((len(DMD_SLUGS), len(lambdas)))
        filas.append(
            train_modos.mode_rows(ventana, lambdas, modos, DMD_SLUGS, replica=0)
        )
        temporada.append(
            train_modos.season_rows(
                ventana,
                lambdas,
                np.ones((4, len(lambdas))),
                np.array([True, True, False, False]),
                replica=0,
            )
        )
    for replica, diario in enumerate(DMD_REPLICAS, start=1):
        lambdas = _lambdas(diario)
        filas.append(
            train_modos.mode_rows(
                "2023-01", lambdas, np.ones((len(DMD_SLUGS), len(lambdas))), DMD_SLUGS,
                replica=replica,
            )
        )
    lambdas = _lambdas(None)
    filas.append(
        train_modos.mode_rows(
            "2023-01", lambdas, np.ones((len(DMD_SLUGS), len(lambdas))), DMD_SLUGS,
            replica=DMD_SIN_DIARIO,
        )
    )
    pd.concat(filas, ignore_index=True).to_parquet(zona / "modos.parquet", index=False)
    pd.concat(temporada, ignore_index=True).to_parquet(
        zona / "modos_temporada.parquet", index=False
    )


def _write_operadores(zona: Path, root: Path) -> None:
    """`operadores.npz` chico: `K` diagonal (condición 1), base y normalización.

    `K` y `U` traen `DMD_R` modos, los mismos `k` que `modos.parquet`. La
    media y la desviación del `test` son las de los datos sintéticos (el SHAP y
    `predict_range` comparten la normalización); sin `validated/` quedan los
    valores inventados.
    """
    arrays: dict[str, np.ndarray] = {}
    for ventana in DMD_VENTANAS:
        arrays[f"{ventana}_K"] = np.diag(np.linspace(1.0, 0.90, DMD_R))
        arrays[f"{ventana}_U"] = np.linspace(
            0.01, 0.5, len(DMD_SLUGS) * DMD_H * DMD_R
        ).reshape(len(DMD_SLUGS) * DMD_H, DMD_R)
        arrays[f"{ventana}_media"] = np.arange(10.0, 70.0, 10.0)
        arrays[f"{ventana}_desv"] = np.arange(2.0, 8.0)
    try:
        frame = zona_frame.load(Store(str(root)))
    except (OSError, KeyError, ValueError):
        frame = None
    if frame is not None:
        media, desv = zona_frame.window_stats(frame, partition.TEST_WINDOW)
        arrays[f"{partition.TEST_WINDOW}_media"] = media.to_numpy(dtype=float)
        arrays[f"{partition.TEST_WINDOW}_desv"] = desv.to_numpy(dtype=float)
    np.savez(zona / "operadores.npz", **arrays)


def _write_zona_files(zona: Path, nombre: str, root: Path) -> None:
    """Modos, temporada, configs y operadores del run `zona`."""
    _write_modos(zona)
    _write_operadores(zona, root)
    (zona / "configs.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "elegida": dict(DMD_CONFIG),
                "configs": [
                    {"config": dict(DMD_CONFIG), "puntaje": 20.0, "elegida": True}
                ],
            }
        ),
        encoding="utf-8",
    )


def _fit_entradas(root: Path, entradas: tuple[str, ...], h: int):
    """Frame, ventana `test` y operadores del fit del job sobre el fixture.

    Mismos pasos del `dmdc.model`: `zona_frame.load`, `ventana_data`,
    `fit_ventana`, `operator` y `basis` con `r` = `DMD_R`.
    """
    from sinca.train import dmdc, zona_frame

    frame = zona_frame.load(Store(str(root)), entradas=entradas)
    ventana = zona_frame.ventana_data(frame, "test")
    factor = dmdc.fit_ventana(ventana, h)
    if factor is None:
        raise RuntimeError(f"sin pares para ajustar {entradas} con h={h}")
    A, B = dmdc.operator(factor, DMD_R, DMD_CONTROL)
    V = dmdc.basis(factor, DMD_R)
    arrays: dict[str, np.ndarray] = {
        "_K": A,
        "_U": V,
        "_media": np.asarray(ventana.media),
        "_desv": np.asarray(ventana.desv),
    }
    if B is not None:
        arrays["_B"] = B
        arrays["_cmedia"] = np.asarray(ventana.c_media)
        arrays["_cdesv"] = np.asarray(ventana.c_desv)
    if ventana.meteo is not None:
        arrays["_meteo_media"] = np.asarray(ventana.meteo_media)
        arrays["_meteo_desv"] = np.asarray(ventana.meteo_desv)
    return frame, ventana, arrays


def _write_operadores_reales(zona: Path, arrays: dict[str, np.ndarray]) -> None:
    """`operadores.npz` del fit, copiado a las ventanas del fixture."""
    salida = {
        f"{ventana}{sufijo}": valor
        for ventana in DMD_VENTANAS
        for sufijo, valor in arrays.items()
    }
    np.savez(zona / "operadores.npz", **salida)


def _write_modos_reales(zona: Path, arrays: dict[str, np.ndarray]) -> None:
    """`modos.parquet` del mismo `K`: los `k` calzan con `operadores.npz`."""
    filas: list[pd.DataFrame] = []
    temporada: list[pd.DataFrame] = []
    gec = train_modos.gec_flags(
        pd.date_range("2025-01-01", periods=4, freq="h", tz=TZ)
    )
    for ventana in DMD_VENTANAS:
        K = arrays["_K"]
        lambdas, vectores = np.linalg.eig(K)
        filas.append(
            train_modos.mode_rows(
                ventana, lambdas, arrays["_U"] @ vectores, DMD_SLUGS
            )
        )
        temporada.append(
            train_modos.season_rows(
                ventana, lambdas, np.ones((4, len(lambdas))), gec
            )
        )
    pd.concat(filas, ignore_index=True).to_parquet(
        zona / "modos.parquet", index=False
    )
    pd.concat(temporada, ignore_index=True).to_parquet(
        zona / "modos_temporada.parquet", index=False
    )


def _predictions_job(frame, ventana, arrays, h: int) -> dict[str, pd.DataFrame]:
    """`predictions.parquet` por serie, como el job: target y `y_pred` finitos."""
    from sinca.train import dmdc

    ini, fin = ventana.tramos["test"]
    pred = dmdc.predict_range(
        ventana, arrays["_K"], arrays.get("_B"), arrays["_U"], h, ini, fin
    )
    target = ventana.target[ini : fin + 1]
    index = ventana.index[ini : fin + 1]
    out: dict[str, pd.DataFrame] = {}
    for i, serie in enumerate(frame.slugs):
        keep = np.isfinite(target[:, i]) & np.isfinite(pred[:, i])
        out[serie] = pd.DataFrame(
            {
                "ventana": "test",
                "tramo": "test",
                "timestamp": index[keep],
                "y_true": target[keep, i],
                "y_pred": pred[keep, i],
            }
        )
    return out


def _write_entradas_campaign(
    root: Path, nombre: str, entradas: tuple[str, ...], h: int
) -> Path:
    """Campaña 011 con `operadores.npz` del fit y su `predictions.parquet`."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": _nombre_base(nombre),
                "modelo": "dmd_entradas",
                "params": {"entradas": list(entradas), "pesos": False},
                "series": config.ZONA,
            }
        ),
        encoding="utf-8",
    )
    (folder / "resumen.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "estado": "COMPLETA",
                "corridas": [{"run": config.ZONA, "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )

    frame, ventana, arrays = _fit_entradas(root, entradas, h)
    zona = folder / config.ZONA
    zona.mkdir()
    (zona / "params.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "run": config.ZONA,
                "modelo": "dmd_entradas",
                "entradas": list(entradas),
                "elegida": {"h": h, "r": DMD_R, "control": DMD_CONTROL},
                "dim_estado": int(arrays["_U"].shape[0]),
                "meteo": list(frame.meteo_series),
                "control": (
                    [] if frame.calendario is None else list(frame.calendario.columns)
                ),
            }
        ),
        encoding="utf-8",
    )
    _write_modos_reales(zona, arrays)
    _write_operadores_reales(zona, arrays)
    if ventana.meteo is not None:
        pd.DataFrame(
            ventana.meteo,
            index=ventana.index,
            columns=list(frame.meteo_series),
        ).to_parquet(zona / "meteo_test.parquet")
    (zona / "configs.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "elegida": {"h": h, "r": DMD_R, "control": DMD_CONTROL},
                "configs": [
                    {
                        "config": {"h": h, "r": DMD_R, "control": DMD_CONTROL},
                        "puntaje": 20.0,
                        "elegida": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    predicciones = _predictions_job(frame, ventana, arrays, h)
    runs: dict[str, aggregate.RunData] = {}
    for serie in config.ALL_SERIES:
        pollutant = config.SERIES[serie][1]
        frame_serie = predicciones[serie]
        run = folder / serie
        run.mkdir()
        frame_serie.to_parquet(run / "predictions.parquet", index=False)
        (run / "params.json").write_text(
            json.dumps(
                {
                    "campana": nombre,
                    "serie": serie,
                    "pollutant": pollutant,
                    "modelo": "dmd_entradas",
                    "params": {},
                }
            ),
            encoding="utf-8",
        )
        runs[serie] = aggregate.RunData(
            metricas=_metrics_doc(nombre, serie, frame_serie, pollutant, "dmd"),
            pollutant=pollutant,
            predictions=frame_serie,
        )
    aggregate.build(nombre, runs).tabla.to_parquet(
        folder / "metricas.parquet", index=False
    )
    return folder


def comparar_con_job(shap, carpeta, atol: float = 1e-6) -> None:
    """Compara Σ SHAP + media con el `predictions.parquet` del job.

    Por serie exige el mismo conjunto de horas en ambos sentidos: las horas del
    SHAP con target finito iguales a las filas del job del tramo `test`. Las
    horas sin target (las últimas 24 h) no se comparan (design 2).
    """
    assert shap.target is not None, "el Shap no trae target"
    carpeta = Path(carpeta)
    suma = shap.suma()
    for i, salida in enumerate(shap.salidas):
        job = pd.read_parquet(carpeta / salida / "predictions.parquet")
        job = job[(job["ventana"] == "test") & (job["tramo"] == "test")]
        horas_job = pd.DatetimeIndex(pd.to_datetime(job["timestamp"]))
        propias = shap.horas[np.isfinite(shap.target[:, i])]
        faltan = propias.difference(horas_job)
        sobran = horas_job.difference(propias)
        assert not len(faltan) and not len(sobran), (
            f"{salida}: faltan en el job {list(faltan)[:5]} "
            f"y sobran {list(sobran)[:5]}"
        )
        posiciones = shap.horas.get_indexer(horas_job)
        np.testing.assert_allclose(
            suma[posiciones, i], job["y_pred"].to_numpy(dtype=float), rtol=0, atol=atol
        )


def _write_zona_campaign(root: Path, nombre: str) -> Path:
    """Campaña multiserie `zona`: 6 carpetas de serie y `zona/` con lo suyo."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": _nombre_base(nombre),
                "modelo": "dmd",
                "params": {"pesos": False, "seed": 0, "n_boot": 0, "boot_seed": 0},
                "series": config.ZONA,
            }
        ),
        encoding="utf-8",
    )
    (folder / "resumen.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "estado": "COMPLETA",
                "corridas": [{"run": config.ZONA, "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    zona = folder / config.ZONA
    zona.mkdir()
    (zona / "params.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "run": config.ZONA,
                "modelo": "dmd",
                "elegida": {"h": DMD_H, "r": DMD_R, "control": "exacto"},
                "dim_estado": len(DMD_SLUGS) * DMD_H,
            }
        ),
        encoding="utf-8",
    )
    _write_zona_files(zona, nombre, root)

    runs: dict[str, aggregate.RunData] = {}
    for serie in config.ALL_SERIES:
        pollutant = config.SERIES[serie][1]
        frame = _training_frame(serie, OFFSETS["persistencia"])
        run = folder / serie
        run.mkdir()
        frame[["ventana", "tramo", "timestamp", "y_true", "y_pred"]].to_parquet(
            run / "predictions.parquet", index=False
        )
        (run / "params.json").write_text(
            json.dumps(
                {
                    "campana": nombre,
                    "serie": serie,
                    "pollutant": pollutant,
                    "modelo": "dmd",
                    "params": {},
                }
            ),
            encoding="utf-8",
        )
        runs[serie] = aggregate.RunData(
            metricas=_metrics_doc(nombre, serie, frame, pollutant, "dmd"),
            pollutant=pollutant,
            predictions=frame,
        )
    aggregate.build(nombre, runs).tabla.to_parquet(folder / "metricas.parquet", index=False)
    return folder


def _hp_reconstruccion(combos: tuple[str | None, ...] = (None,)) -> pd.DataFrame:
    """`hp_reconstruccion`: valid y test, cortes 20/30, ensamble y semilla 0.

    El valor de cada serie codifica corte, semilla y combo para probar los
    filtros por defecto: `20 + 5·serie + 100·(corte 30) + (semilla+1) +
    1000·(combo x5)`.
    """
    tramos = (
        ("valid", "2025-12-01", "2025-12"),
        ("test", "2026-01-01", "test"),
    )
    frames: list[pd.DataFrame] = []
    for tramo, inicio, ventana in tramos:
        index = pd.date_range(
            pd.Timestamp(inicio, tz=TZ), periods=48, freq="h"
        )
        for corte in (20, 30):
            for semilla in (-1, 0):
                for combo in combos:
                    extra = (
                        (100.0 if corte == 30 else 0.0)
                        + float(semilla + 1)
                        + (1000.0 if combo == "x5_sigmoide" else 0.0)
                    )
                    frame = pd.DataFrame(
                        {
                            "variante": "aprendida",
                            "corte": corte,
                            "combo": combo,
                            "semilla": semilla,
                            "tramo": tramo,
                            "ventana": ventana,
                            "timestamp": index,
                        }
                    )
                    for factor, serie in enumerate(config.ALL_SERIES):
                        frame[serie] = 20.0 + 5.0 * factor + extra
                    frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _ae_params(encoder: str, beta: float, busqueda: str | None, log: bool) -> dict:
    params: dict = {
        "entradas": ["meteo"],
        "encoder": encoder,
        "beta": beta,
        "h": 144,
        "m": 24,
        "epocas": 30,
        "semillas": 3,
        "seed": 0,
        "paso_ventanas": 3,
        "pasos_entrenamiento": 6,
    }
    if busqueda is not None:
        params["busqueda"] = busqueda
    if log:
        params["transformacion"] = "log1p"
    return params


def _ae_configs(gec: bool) -> dict:
    """`configs.json` de los relanzados: una fila, `elegida` y `sin_eleccion`."""
    elegida = {"d": 64, "ridge": 0.001, "corte": 30}
    item = {
        "config": {"d": 64, "ridge": 0.001},
        "d": 64,
        "ridge": 0.001,
        "corte": 30,
        "elegida": False,
    }
    return {"elegida": elegida, "configs": [item], "sin_eleccion": True}


def _khp_configs() -> dict:
    """`configs.json` de Koopman HP: combos por corte, sin `d` ni `ridge`."""
    elegida = {"w_lin_factor": 1.0, "param_r": "sigmoide", "corte": 30}
    configs = []
    for w_lin in (1.0, 5.0):
        for corte in (10, 30):
            configs.append(
                {
                    "combo": {"w_lin_factor": w_lin, "param_r": "sigmoide"},
                    "w_lin_factor": w_lin,
                    "param_r": "sigmoide",
                    "corte": corte,
                    "puntaje": 20.0 - corte * 0.01 + w_lin * 0.001,
                    "elegida": False,
                }
            )
    return {"elegida": elegida, "configs": configs, "sin_eleccion": True}


def _ae_hp_curvas(log: bool) -> dict:
    """`hp_curvas.json` de AE: historial 1..30 sin época 0, `pred` nulo con β 0."""
    curvas = []
    for semilla in (0, 1):
        historial = [
            {
                "rec": 1.0 - 0.03 * epoca,
                "pred": None if log else 1.1 - 0.03 * epoca,
            }
            for epoca in range(1, 31)
        ]
        curvas.append(
            {
                "ventana": "2025-12",
                "semilla": semilla,
                "combo": None,
                "historial": historial,
            }
        )
    return {"curvas": curvas}


def _khp_hp_curvas() -> dict:
    """`hp_curvas.json` de Koopman HP: época 0, 1..30, `curva_pre` y 2 combos."""
    curvas = []
    for combo in ("x1_sigmoide", "x5_sigmoide"):
        historial = [
            {
                "epoca": epoca,
                "rec": 0.4 - 0.01 * epoca,
                "pred": 0.6 - 0.01 * epoca,
                "lin": 0.1 - 0.001 * epoca,
                "num_lin": 50.0 + epoca,
                "den_lin": 400.0 + epoca,
            }
            for epoca in range(31)
        ]
        curva_pre = [
            {"epoca": epoca, "rec": 0.85 - 0.015 * epoca}
            for epoca in range(1, 31)
        ]
        curvas.append(
            {
                "ventana": "2025-12",
                "semilla": 0,
                "combo": combo,
                "historial": historial,
                "curva_pre": curva_pre,
            }
        )
    return {"curvas": curvas}


def _write_bc(folder: Path) -> None:
    """Copia `predictions.parquet` a la alterna y agrega `metrics_bc.json`."""
    for run in sorted(path for path in folder.iterdir() if path.is_dir()):
        predicciones = run / "predictions.parquet"
        if not predicciones.is_file():
            continue
        pd.read_parquet(predicciones).to_parquet(
            run / "predictions_bc.parquet", index=False
        )
        (run / "metrics_bc.json").write_text(
            json.dumps(
                {"campana": f"{folder.name}@bc", "serie": run.name, "metricas": []}
            ),
            encoding="utf-8",
        )


def _write_alternas(folder: Path, sufijos) -> None:
    """Copia `predictions.parquet` a las salidas de calibración pedidas."""
    for suffix in sufijos:
        filename = compare.ALTERNAS[suffix]
        for run in sorted(path for path in folder.iterdir() if path.is_dir()):
            predicciones = run / "predictions.parquet"
            if not predicciones.is_file():
                continue
            pd.read_parquet(predicciones).to_parquet(run / filename, index=False)


def _write_ae_operadores(zona: Path) -> None:
    """`operadores.npz` sintético de AE: matrices `A` con un modo diario y lento."""
    arrays: dict[str, np.ndarray] = {}
    angulo = 2.0 * np.pi / 24.0
    for ventana in DMD_VENTANAS:
        for semilla in (0, 1):
            r = 0.95 - 0.02 * semilla
            giro = r * np.array(
                [
                    [np.cos(angulo), -np.sin(angulo)],
                    [np.sin(angulo), np.cos(angulo)],
                ]
            )
            matriz = np.zeros((4, 4))
            matriz[:2, :2] = giro
            matriz[2, 2] = 0.80
            matriz[3, 3] = 0.50
            arrays[f"{ventana}_s{semilla}_A"] = matriz
    np.savez(zona / "operadores.npz", **arrays)


def _write_ae_campaign(
    root: Path,
    nombre: str,
    *,
    encoder: str,
    beta: float,
    busqueda: str | None = None,
    log: bool = False,
) -> Path:
    """Campaña AE: runs con predicciones y `zona/` de reconstrucción y curvas."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    params = _ae_params(encoder, beta, busqueda, log)
    corridas = [{"run": serie, "estado": "SUCCEEDED"} for serie in config.ALL_SERIES]
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": _nombre_base(nombre),
                "modelo": "ae_dmd",
                "params": params,
                "series": config.ZONA,
            }
        ),
        encoding="utf-8",
    )
    (folder / "resumen.json").write_text(
        json.dumps({"campana": nombre, "estado": "COMPLETA", "corridas": corridas}),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )

    zona = folder / config.ZONA
    zona.mkdir()
    elegida = {"d": 16, "ridge": 0.001}
    (zona / "params.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "run": config.ZONA,
                "modelo": "ae_dmd",
                "params": params,
                "elegida": elegida,
                "entradas": ["meteo"],
                "dim_estado": 984,
                "meteo": [],
                "control": [],
                "retardos_meteo": 24,
                "ae": {**params, **elegida},
            }
        ),
        encoding="utf-8",
    )
    (zona / "configs.json").write_text(
        json.dumps(_ae_configs(gec=busqueda == "gec")), encoding="utf-8"
    )
    (zona / "hp_curvas.json").write_text(
        json.dumps(_ae_hp_curvas(log)), encoding="utf-8"
    )
    _hp_reconstruccion().to_parquet(
        zona / "hp_reconstruccion.parquet", index=False
    )
    _write_ae_operadores(zona)

    runs: dict[str, aggregate.RunData] = {}
    for serie in config.ALL_SERIES:
        pollutant = config.SERIES[serie][1]
        frame = _training_frame(serie, 0.0)
        run = folder / serie
        run.mkdir()
        frame.to_parquet(run / "predictions.parquet", index=False)
        (run / "params.json").write_text(
            json.dumps(
                {
                    "campana": nombre,
                    "serie": serie,
                    "pollutant": pollutant,
                    "modelo": "ae_dmd",
                    "params": {},
                }
            ),
            encoding="utf-8",
        )
        runs[serie] = aggregate.RunData(
            metricas=_metrics_doc(nombre, serie, frame, pollutant, "ae_dmd"),
            pollutant=pollutant,
            predictions=frame,
        )
    aggregate.build(nombre, runs).tabla.to_parquet(
        folder / "metricas.parquet", index=False
    )
    if log:
        _write_bc(folder)
    return folder


def _write_dmd_log(root: Path, nombre: str) -> Path:
    """Campaña DMDc log1p con `zona/modos.parquet` y operadores."""
    folder = _write_zona_campaign(root, nombre)
    campaign = json.loads((folder / "campaign.json").read_text(encoding="utf-8"))
    params = {
        "entradas": ["meteo"],
        "pesos": False,
        "espacio": "ampliado",
        "transformacion": "log1p",
    }
    campaign.update({"modelo": "dmd_entradas", "params": params})
    (folder / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    path = folder / "zona" / "params.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.update(
        {
            "modelo": "dmd_entradas",
            "params": {**(doc.get("params") or {}), **params},
            "entradas": ["meteo"],
            "espacio": "ampliado",
            "transformacion": "log1p",
        }
    )
    path.write_text(json.dumps(doc), encoding="utf-8")
    _write_bc(folder)
    return folder


def _write_khp_campaign(root: Path, nombre: str) -> Path:
    """Campaña Koopman HP: `hp_curvas`, `hp_reconstruccion` y `configs`."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": _nombre_base(nombre),
                "modelo": "koopman_hp",
                "params": {
                    "decoder": "mlp",
                    "entradas": ["meteo"],
                    "cortes": [10, 20, 30],
                },
                "series": config.ZONA,
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    zona = folder / config.ZONA
    zona.mkdir()
    (zona / "hp_curvas.json").write_text(
        json.dumps(_khp_hp_curvas()), encoding="utf-8"
    )
    (zona / "configs.json").write_text(
        json.dumps(_khp_configs()), encoding="utf-8"
    )
    _hp_reconstruccion(("x1_sigmoide", "x5_sigmoide")).to_parquet(
        zona / "hp_reconstruccion.parquet", index=False
    )
    return folder


def _write_training(root: Path) -> dict:
    """`training/` sintético: baseline, una descartada y una sin resumen."""
    corridas = [{"run": serie, "estado": "SUCCEEDED"} for serie in config.ALL_SERIES]
    doble = json.dumps(json.dumps({"campana": PERSISTENCIA, "corridas": corridas}))
    _write_training_campaign(root, PERSISTENCIA, "persistencia", resumen=doble)
    _write_training_campaign(
        root,
        LGBM_A,
        "lightgbm_a",
        resumen={"campana": LGBM_A, "estado": "COMPLETA", "corridas": corridas},
        diagnostico=True,
    )
    _write_training_campaign(
        root,
        LGBM_B,
        "lightgbm_b",
        resumen={"campana": LGBM_B, "corridas": corridas},
        diagnostico=True,
    )

    descartada = _write_training_campaign(
        root,
        DESCARTADA,
        "persistencia",
        resumen={"campana": DESCARTADA, "corridas": corridas},
    )
    (descartada / "descartes.json").write_text(
        json.dumps(
            {
                "campana": {"motivo": "fixture", "fecha": "2026-11-28"},
                "runs": {},
            }
        ),
        encoding="utf-8",
    )

    sin_resumen = root / "training" / SIN_RESUMEN
    sin_resumen.mkdir(parents=True)
    pd.DataFrame({"campana": [], "serie": []}).to_parquet(
        sin_resumen / "metricas.parquet", index=False
    )

    _write_zona_campaign(root, DMD)

    for nombre, (entradas, h) in DMD_ENTRADAS.items():
        _write_entradas_campaign(root, nombre, entradas, h)

    _write_ae_campaign(root, AE_FIJA, encoder="mlp", beta=1.0)
    _write_ae_campaign(
        root, AE_GEC, encoder="mlp", beta=0.5, busqueda="gec"
    )
    _write_ae_campaign(
        root, AE_LOG, encoder="conv1d", beta=0.0, log=True
    )
    _write_khp_campaign(root, AE_KHP)
    _write_dmd_log(root, DMD_LOG)
    sel_lgbm = _write_training_campaign(
        root,
        SEL_LGBM,
        "lightgbm_a",
        resumen={"campana": SEL_LGBM, "estado": "COMPLETA", "corridas": corridas},
        diagnostico=True,
    )
    _write_alternas(sel_lgbm, ("x5", "v0", "v241", "x5v0", "x5v241"))

    (root / "dashboard-modelos.json").write_text(
        json.dumps(
            {
                "visibles": [
                    _nombre_base(PERSISTENCIA),
                    _nombre_base(LGBM_A),
                    _nombre_base(LGBM_B),
                    _nombre_base(DMD),
                    _nombre_base(DMD_BASE96),
                    _nombre_base(DMD_CAL),
                    _nombre_base(DMD_METEO_CAL),
                    _nombre_base(DMD_LOG),
                    _nombre_base(AE_LOG),
                    _nombre_base(AE_FIJA),
                    _nombre_base(AE_GEC),
                    _nombre_base(AE_KHP),
                    f"{_nombre_base(AE_KHP)}@x5",
                    _nombre_base(SEL_LGBM),
                    f"{_nombre_base(SEL_LGBM)}@x5",
                ],
                "sin_selector": [
                    _nombre_base(PERSISTENCIA),
                    _nombre_base(LGBM_A),
                    _nombre_base(LGBM_B),
                ],
            }
        ),
        encoding="utf-8",
    )

    return {
        "baseline": [PERSISTENCIA, LGBM_A, LGBM_B],
        "descartada": DESCARTADA,
        "sin_resumen": SIN_RESUMEN,
        "dmd": DMD,
        "dmd_meteo_cal": DMD_METEO_CAL,
        "dmd_cal": DMD_CAL,
        "dmd_base96": DMD_BASE96,
        "dmd_log": DMD_LOG,
        "ae_fija": AE_FIJA,
        "ae_gec": AE_GEC,
        "ae_log": AE_LOG,
        "ae_khp": AE_KHP,
        "sel_lgbm": SEL_LGBM,
    }


@pytest.fixture(scope="session")
def sintetico(tmp_path_factory) -> dict:
    """Escribe las capas sintéticas una vez y devuelve la carpeta y los frames."""
    root = tmp_path_factory.mktemp("datos_sinteticos")
    store = Store(str(root))
    sinca, meteo, feriados, quarantine = _sinca(), _open_meteo(), _feriados(), _quarantine()
    write_sinca(store, "validated", sinca)
    write_open_meteo(store, "validated", meteo)
    write_feriados(store, "validated", feriados)
    write_sinca(store, "quarantine", quarantine)
    store.write_json(
        ".pull.json",
        {
            "pulled_at": "2026-01-04T00:00:00-03:00",
            "src": "sintetico",
            "files": len(store.list("validated/")) + len(store.list("quarantine/")),
            "last_validated_date": {station: "2026-01-03" for station in STATIONS},
        },
    )
    return {
        "root": root,
        "sinca": sinca,
        "open_meteo": meteo,
        "feriados": feriados,
        "quarantine": quarantine,
        "training": _write_training(root),
    }


@pytest.fixture(autouse=True)
def datos_sinteticos(monkeypatch, sintetico) -> dict:
    """Apunta `SINCA_DATA_DIR` al fixture en todos los tests del dashboard."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(sintetico["root"]))
    return sintetico


@functools.lru_cache(maxsize=1)
def _precalc_script():
    """`scripts/precalc_dmd.py` como módulo (no es paquete)."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "precalc_dmd.py"
    spec = importlib.util.spec_from_file_location("precalc_dmd_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def precalc_dmd(datos_sinteticos) -> dict:
    """Escribe el precálculo DMD del fixture (idempotente entre tests)."""
    script = _precalc_script()
    root = Path(datos_sinteticos["root"])
    for nombre in script.campanas(root):
        resultado = script.procesar(root, nombre)
        assert not resultado["errores"], resultado["errores"]
    return datos_sinteticos


ZONA = "dmd-20260101-0000"


@pytest.fixture()
def zona_campaign(tmp_path, monkeypatch) -> str:
    """Campaña `zona` aislada: su `SINCA_DATA_DIR` solo trae `training/`."""
    _write_zona_campaign(tmp_path, ZONA)
    (tmp_path / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": [_nombre_base(ZONA)], "sin_selector": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    return ZONA
