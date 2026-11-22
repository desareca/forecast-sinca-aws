"""Validacion por fila con pandera (design 6) y compuertas de la corrida.

Reglas
------
- Cada variable se revisa contra su rango plausible (`VAR_RANGES`) y cada
  `timestamp` debe estar alineado a la hora.
- Cada falla se traduce a un `motivo` = `<variable>:<regla>`.
- Fila con target (`pm25`, `pm10`) fuera de rango o con hora mala: sale de
  `validated/` y va a cuarentena.
- Fila con covariable fuera de rango: queda en `validated/` con NaN en esa
  columna y se copia a cuarentena con su motivo (una copia por motivo).
- Open-Meteo (altura >= 0) y feriados (`tipo` valido) usan el mismo mecanismo.

Compuertas (design 7), todas persistidas: la corrida sale con exit 1.
- Completitud: nulos de un target / filas de la corrida de la estacion > 5 %.
- Oportunidad (solo incremental): ultimo target valido con mas de 48 h.
- Tope: filas distintas en cuarentena / filas de la estacion > 20 %; la
  estacion no escribe `validated/` (si `raw/` y cuarentena).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pandera as pa
from pandera.errors import SchemaErrors

from .config import (
    FRESHNESS_HOURS,
    MAX_NULL_RATE_TARGET,
    MAX_QUARANTINE_RATE_DEFAULT,
    TARGET_VARS,
    TIMEZONE,
    VAR_RANGES,
)

log = logging.getLogger(__name__)

TZ = ZoneInfo(TIMEZONE)

MOTIVO = "motivo"
_HOUR = "timestamp"


@dataclass
class ValidationResult:
    """Resultado de validar un lote."""

    validated: pd.DataFrame
    quarantine: pd.DataFrame
    motivos: dict[str, int] = field(default_factory=dict)


# --- Schemas -----------------------------------------------------------------
def _hour_check() -> pa.Check:
    return pa.Check(
        lambda s: s.dt.minute.eq(0),
        error=f"{_HOUR}:hora_no_alineada",
    )


def sinca_schema() -> pa.DataFrameSchema:
    """Schema por fila de la tabla ancha de SINCA."""
    columns: dict[str, pa.Column] = {
        "estacion": pa.Column(str, nullable=True),
        _HOUR: pa.Column(pd.DatetimeTZDtype(tz=TZ), nullable=True, checks=_hour_check()),
    }
    for var, (low, high) in VAR_RANGES.items():
        columns[var] = pa.Column(
            float,
            nullable=True,
            required=False,
            checks=pa.Check.in_range(low, high, error=f"{var}:fuera_de_rango"),
        )
    return pa.DataFrameSchema(columns, strict=False, coerce=False)


def open_meteo_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            _HOUR: pa.Column(pd.DatetimeTZDtype(tz=TZ), nullable=True, checks=_hour_check()),
            "boundary_layer_height": pa.Column(
                float,
                nullable=True,
                required=False,
                checks=pa.Check.ge(0.0, error="boundary_layer_height:fuera_de_rango"),
            ),
        },
        strict=False,
        coerce=False,
    )


def feriados_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "fecha": pa.Column(object, nullable=True),
            "nombre": pa.Column(str, nullable=True),
            "tipo": pa.Column(
                str,
                nullable=True,
                checks=pa.Check.isin(["nacional", "regional"], error="tipo:valor_invalido"),
            ),
        },
        strict=False,
        coerce=False,
    )


# --- Fallas y separacion -----------------------------------------------------
def _row_failures(df: pd.DataFrame, schema: pa.DataFrameSchema) -> list[tuple[int, str]]:
    """Devuelve `(indice, motivo)` por cada falla de fila, sin repetir."""
    try:
        schema.validate(df, lazy=True)
        return []
    except SchemaErrors as exc:
        failures: list[tuple[int, str]] = []
        for _, case in exc.failure_cases.iterrows():
            index = case.get("index")
            column = case.get("column")
            if index is None or pd.isna(index):
                continue
            motive = str(case.get("check"))
            if column is not None and not motive.startswith(f"{column}:"):
                motive = f"{column}:{motive}"
            failures.append((int(index), motive))
        return sorted(set(failures))


def _empty_quarantine(df: pd.DataFrame) -> pd.DataFrame:
    empty = df.iloc[0:0].copy()
    if MOTIVO not in empty.columns:
        empty[MOTIVO] = pd.Series(dtype=object)
    return empty


def _split(
    df: pd.DataFrame,
    failures: list[tuple[int, str]],
    drop_variables: set[str] | None,
) -> ValidationResult:
    """Separa filas buenas de cuarentena segun la lista de fallas.

    `drop_variables`: variables cuya falla saca la fila de `validated/`. Con
    `None` toda fila con falla se descarta. El resto de las fallas deja la
    columna en NaN en `validated/` y una copia en cuarentena por motivo.
    """
    if df.empty:
        return ValidationResult(df.copy(), _empty_quarantine(df), {})

    work = df.reset_index(drop=True).copy()
    motives_by_row: dict[int, list[str]] = {}
    for index, motive in failures:
        motives_by_row.setdefault(index, []).append(motive)

    frames: list[pd.DataFrame] = []
    dropped: set[int] = set()
    for index, motives in motives_by_row.items():
        for motive in motives:
            copy = work.loc[[index]].copy()
            copy[MOTIVO] = motive
            frames.append(copy)

        variables = {motive.split(":", 1)[0] for motive in motives}
        if drop_variables is None or variables & drop_variables:
            dropped.add(index)
        else:
            for variable in variables:
                if variable in work.columns:
                    work.loc[index, variable] = float("nan")

    validated = work.drop(index=sorted(dropped)).reset_index(drop=True) if dropped else work
    quarantine = pd.concat(frames, ignore_index=True) if frames else _empty_quarantine(work)
    counts = {
        str(k): int(v) for k, v in quarantine[MOTIVO].value_counts().sort_index().items()
    }
    return ValidationResult(validated, quarantine, counts)


def _as_float(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    work = df.copy()
    for column in columns:
        if column in work.columns:
            work[column] = pd.to_numeric(work[column], errors="coerce").astype("float64")
    return work


def validate_sinca(df: pd.DataFrame) -> ValidationResult:
    """Valida la tabla ancha de SINCA y separa `validated`/`quarantine`."""
    if df.empty:
        return ValidationResult(df.copy(), _empty_quarantine(df), {})
    work = _as_float(df, list(VAR_RANGES))
    failures = _row_failures(work, sinca_schema())
    return _split(work, failures, set(TARGET_VARS) | {_HOUR})


def validate_open_meteo(df: pd.DataFrame) -> ValidationResult:
    if df.empty:
        return ValidationResult(df.copy(), _empty_quarantine(df), {})
    work = _as_float(df, ["boundary_layer_height"])
    failures = _row_failures(work, open_meteo_schema())
    return _split(work, failures, {_HOUR})


def validate_feriados(df: pd.DataFrame) -> ValidationResult:
    """Feriados: una fila invalida no se persiste (sin `tipo` no sirve)."""
    if df.empty:
        return ValidationResult(df.copy(), _empty_quarantine(df), {})
    work = df.reset_index(drop=True).copy()
    failures = _row_failures(work, feriados_schema())
    return _split(work, failures, None)


# --- Compuertas (design 7) ---------------------------------------------------
@dataclass
class GateResult:
    """Alertas de la corrida y estaciones sin `validated/`."""

    alerts: list[str] = field(default_factory=list)
    blocked: set[str] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return not self.alerts and not self.blocked


def max_quarantine_rate() -> float:
    raw = os.environ.get("MAX_QUARANTINE_RATE")
    if raw is None or raw.strip() == "":
        return MAX_QUARANTINE_RATE_DEFAULT
    return float(raw)


def completeness_alerts(raw_df: pd.DataFrame, threshold: float = MAX_NULL_RATE_TARGET) -> list[str]:
    """Target con mas de `threshold` de nulos sobre las filas de la corrida."""
    if raw_df.empty:
        return []
    alerts: list[str] = []
    for estacion, part in raw_df.groupby("estacion", sort=True):
        for variable in TARGET_VARS:
            if variable not in part.columns or len(part) == 0:
                continue
            rate = float(part[variable].isna().mean())
            if rate > threshold:
                alerts.append(f"completitud {estacion}: {variable} {rate:.0%} nulos")
    return alerts


def freshness_alerts(
    validated_df: pd.DataFrame,
    now: datetime | None = None,
    hours: int = FRESHNESS_HOURS,
) -> list[str]:
    """Ultimo target valido por estacion a mas de `hours` horas."""
    if validated_df.empty:
        return []
    now = now or datetime.now(TZ)
    deadline = now - timedelta(hours=hours)
    targets = [v for v in TARGET_VARS if v in validated_df.columns]
    if not targets:
        return []
    alerts: list[str] = []
    for estacion, part in validated_df.groupby("estacion", sort=True):
        with_target = part[part[targets].notna().any(axis=1)]
        last = with_target["timestamp"].max() if len(with_target) else pd.NaT
        if pd.isna(last):
            alerts.append(f"oportunidad {estacion}: sin target valido")
        elif last < deadline:
            alerts.append(f"oportunidad {estacion}: ultimo dato {last.isoformat()}")
    return alerts


def quarantine_cap(
    raw_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    rate: float | None = None,
) -> set[str]:
    """Estaciones cuya cuarentena supera `rate` de las filas de la corrida."""
    rate = max_quarantine_rate() if rate is None else rate
    if raw_df.empty or quarantine_df.empty:
        return set()
    distinct = quarantine_df.drop_duplicates(["estacion", "timestamp"])
    blocked: set[str] = set()
    for estacion, part in raw_df.groupby("estacion", sort=True):
        if len(part) == 0:
            continue
        bad = int((distinct["estacion"] == estacion).sum())
        if bad / len(part) > rate:
            blocked.add(estacion)
    return blocked


def evaluate_gates(
    raw_df: pd.DataFrame,
    validated_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    mode: str = "incremental",
    now: datetime | None = None,
    rate: float | None = None,
) -> GateResult:
    """Corre las tres compuertas. `ok` falso implica exit 1."""
    alerts = completeness_alerts(raw_df)
    if mode == "incremental":
        alerts += freshness_alerts(validated_df, now=now)
    blocked = quarantine_cap(raw_df, quarantine_df, rate=rate)
    return GateResult(alerts=alerts, blocked=blocked)
