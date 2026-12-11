"""Utilidades compartidas para el Bloque D (Catálogo Local y b-value continuo)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl


def build_daily_date_grid(
    df_catalog: pl.DataFrame,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Genera grilla diaria continua [min_date, max_date] a partir del catálogo."""
    dates = df_catalog["time_utc"].dt.date()
    d_min: date = dates.min()
    d_max: date = dates.max()
    if cutoff_date is not None and cutoff_date < d_max:
        d_max = cutoff_date

    return pl.DataFrame(
        {"obs_date": pl.date_range(d_min, d_max, interval="1d", eager=True)}
    )


def causal_expanding_zscore(
    values: np.ndarray,
    min_history: int,
    invert: bool = False,
) -> np.ndarray:
    """Z-score estrictamente causal para el día t usando únicamente historia <= t - 1.

    Si `invert=True`, devuelve `-(val - mean) / std` (útil cuando valores bajos
    representan mayor anomalía física, como en el b-value).
    """
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)

    running_sum = 0.0
    running_sq = 0.0
    count = 0
    sign = -1.0 if invert else 1.0

    for t in range(n):
        val = values[t]
        if count >= min_history and np.isfinite(val):
            mean = running_sum / count
            var = max((running_sq / count) - (mean * mean), 0.0)
            std = float(np.sqrt(var))
            if std > 1e-9:
                z[t] = sign * (val - mean) / std

        if np.isfinite(val):
            running_sum += val
            running_sq += val * val
            count += 1

    return z