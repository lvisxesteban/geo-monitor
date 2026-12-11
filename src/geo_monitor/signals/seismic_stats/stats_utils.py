"""Utilidades compartidas para el Bloque B (Sismicidad Estadística Avanzada)."""

from datetime import date

import numpy as np
import polars as pl

EARTH_RADIUS_KM = 6371.0
SECONDS_PER_YEAR = 86400.0 * 365.25


def prepare_complete_catalog(
    df_earthquakes: pl.DataFrame,
    mc: float,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Filtra catálogo por completitud (M >= Mc), coordenadas válidas y cutoff causal."""
    df = (
        df_earthquakes.filter(
            pl.col("time_utc").is_not_null()
            & pl.col("latitude").is_not_null()
            & pl.col("longitude").is_not_null()
            & pl.col("magnitude").is_not_null()
            & (pl.col("magnitude") >= mc)
        )
        .with_columns(pl.col("time_utc").dt.date().alias("obs_date"))
        .sort("time_utc")
    )
    if cutoff_date is not None:
        df = df.filter(pl.col("obs_date") <= cutoff_date)

    if df.is_empty():
        raise ValueError(f"Catálogo vacío tras filtrar M >= {mc} y cutoff_date={cutoff_date}.")

    return df


def build_daily_date_grid(
    df_catalog: pl.DataFrame,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Genera grilla diaria continua [min_date, max_date] a partir del catálogo filtrado."""
    d_min: date = df_catalog["obs_date"].min()
    d_max: date = df_catalog["obs_date"].max()
    if cutoff_date is not None and cutoff_date < d_max:
        d_max = cutoff_date

    return pl.DataFrame(
        {"obs_date": pl.date_range(d_min, d_max, interval="1d", eager=True)}
    )


def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Convierte (lat, lon) en grados a vectores unitarios 3D para distancias esféricas exactas."""
    lat_r = np.radians(lat_deg.astype(np.float64))
    lon_r = np.radians(lon_deg.astype(np.float64))
    cos_lat = np.cos(lat_r)
    return np.column_stack(
        [
            cos_lat * np.cos(lon_r),
            cos_lat * np.sin(lon_r),
            np.sin(lat_r),
        ]
    )


def spherical_distances_from_xyz(xyz_past: np.ndarray, xyz_curr: np.ndarray) -> np.ndarray:
    """Distancia ortodrómica exacta (km) usando cuerda unitaria (estable a distancias cortas)."""
    diff = xyz_past - xyz_curr[None, :]
    chord = np.sqrt(np.sum(diff * diff, axis=1))
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))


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
            if std > 1e-9:
                z[t] = (val - mean) / std

        if np.isfinite(val):
            running_sum += val
            running_sq += val * val
            count += 1

    return z