"""Utilidades compartidas: proyección ENU (WGS84), matrices GNSS, Theil-Sen y z-score causal."""

from datetime import date

import numpy as np
import polars as pl

WGS84_A_KM = 6378.137
WGS84_E2 = 6.69437999014e-3
DAYS_PER_YEAR = 365.25


def project_latlon_to_local_enu_km(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Proyecta lat/lon (grados) a plano métrico local ENU (km) centrado en el baricentro."""
    lat0 = float(np.mean(lat_deg))
    lon0 = float(np.mean(lon_deg))
    phi0 = np.radians(lat0)

    sin_phi = np.sin(phi0)
    cos_phi = np.cos(phi0)
    denom = np.sqrt(1.0 - WGS84_E2 * sin_phi * sin_phi)

    r_n = WGS84_A_KM / denom
    r_m = WGS84_A_KM * (1.0 - WGS84_E2) / (denom**3)

    east_km = np.radians(lon_deg - lon0) * r_n * cos_phi
    north_km = np.radians(lat_deg - lat0) * r_m
    return east_km.astype(np.float64), north_km.astype(np.float64), lat0, lon0


def build_horizontal_matrices(
    df_residuals: pl.DataFrame,
    stations: list[str],
    cutoff_date: date | None = None,
) -> tuple[pl.Series, np.ndarray, np.ndarray]:
    """Construye grilla diaria densa y matrices (T, S) de res_e y res_n sin outliers horizontales."""
    df = df_residuals.filter(
        (~pl.col("is_outlier"))
        & pl.col("res_e").is_not_null()
        & pl.col("res_n").is_not_null()
        & pl.col("station_id").is_in(stations)
    )
    if cutoff_date is not None:
        df = df.filter(pl.col("obs_date") <= cutoff_date)

    if df.is_empty():
        raise ValueError("No hay observaciones horizontales válidas en gnss_residuals.")

    d_min = df["obs_date"].min()
    d_max = df["obs_date"].max()
    date_series = pl.date_range(d_min, d_max, interval="1d", eager=True).alias("obs_date")

    grid_dates = date_series.to_numpy().astype("datetime64[D]")
    n_days = grid_dates.size
    n_sta = len(stations)

    mat_e = np.full((n_days, n_sta), np.nan, dtype=np.float64)
    mat_n = np.full((n_days, n_sta), np.nan, dtype=np.float64)
    sta_to_idx = {sta: i for i, sta in enumerate(stations)}

    obs_dates = df["obs_date"].to_numpy().astype("datetime64[D]")
    day_idx = (obs_dates - grid_dates[0]).astype(np.int64)
    sta_idx = np.fromiter(
        (sta_to_idx[s] for s in df["station_id"].to_list()),
        dtype=np.int64,
        count=df.height,
    )

    mat_e[day_idx, sta_idx] = df["res_e"].to_numpy().astype(np.float64)
    mat_n[day_idx, sta_idx] = df["res_n"].to_numpy().astype(np.float64)

    return date_series, mat_e, mat_n


def theil_sen_slope_per_year(values: np.ndarray, min_valid: int) -> float:
    """Estima pendiente robusta de Theil-Sen (unidades/año) sobre una ventana 1D tolerante a NaNs."""
    idx = np.flatnonzero(~np.isnan(values))
    n = idx.size
    if n < min_valid:
        return np.nan

    t = idx.astype(np.float64)
    y = values[idx]
    iu_i, iu_j = np.triu_indices(n, k=1)
    slopes = (y[iu_j] - y[iu_i]) / (t[iu_j] - t[iu_i])
    return float(np.median(slopes) * DAYS_PER_YEAR)


def causal_expanding_zscore(values: np.ndarray, min_history: int) -> np.ndarray:
    """Calcula z-score estrictamente causal usando únicamente historia <= t - 1."""
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)

    running_sum = 0.0
    running_sq = 0.0
    count = 0

    for t in range(n):
        val = values[t]
        if count >= min_history and not np.isnan(val):
            mean = running_sum / count
            var = max((running_sq / count) - (mean * mean), 0.0)
            std = float(np.sqrt(var))
            if std > 1e-9:
                z[t] = (val - mean) / std

        if not np.isnan(val):
            running_sum += val
            running_sq += val * val
            count += 1

    return z