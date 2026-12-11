"""Utilidades compartidas y estrictamente causales para el Bloque C (external_forcing)."""

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl


def load_project_date_grid(
    db_path: Path,
    cutoff_date: date | None = None,
    start_date_floor: date = date(2000, 1, 1),
) -> pl.DataFrame:
    """Construye la grilla diaria continua del proyecto (2000–hoy) desde DuckDB."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        df_bounds = con.sql(
            """
            SELECT
                MIN(CAST(time_utc AS DATE)) AS min_date,
                MAX(CAST(time_utc AS DATE)) AS max_date
            FROM earthquakes
            WHERE time_utc IS NOT NULL
            """
        ).pl()

    d_min: date = df_bounds["min_date"][0]
    d_max: date = df_bounds["max_date"][0]

    d_min = max(d_min, start_date_floor)
    if cutoff_date is not None and cutoff_date < d_max:
        d_max = cutoff_date

    if d_max < d_min:
        raise ValueError(f"Rango de fechas inválido: min={d_min}, max={d_max}.")

    return pl.DataFrame(
        {"obs_date": pl.date_range(d_min, d_max, interval="1d", eager=True)}
    )


def causal_expanding_zscore(values: np.ndarray, min_history: int) -> np.ndarray:
    """Z-score estrictamente causal para el día t usando únicamente historia <= t - 1."""
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)

    running_sum = 0.0
    running_sq = 0.0
    count = 0

    for t in range(n):
        val = values[t]
        if count >= min_history and np.isfinite(val):
            mean = running_sum / count
            var = max((running_sq / count) - (mean * mean), 0.0)
            std = float(np.sqrt(var))
            if std > 1e-12:
                z[t] = (val - mean) / std

        if np.isfinite(val):
            running_sum += val
            running_sq += val * val
            count += 1

    return z