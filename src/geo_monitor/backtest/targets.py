"""Definición de eventos objetivo, declustering Gardner-Knopoff y horizonte de pronóstico."""

import numpy as np
import polars as pl

from geo_monitor.config import BacktestConfig, BoundingBox

EARTH_RADIUS_KM = 6371.0


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Distancia ortodrómica (km) entre un punto y un vector de coordenadas."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _gardner_knopoff_window(mag: float) -> tuple[float, float]:
    """Ventanas espacio-temporales de Gardner & Knopoff (1974): (distancia_km, tiempo_dias)."""
    dist_km = float(10.0 ** (0.1238 * mag + 0.983))
    if mag >= 6.5:
        time_days = float(10.0 ** (0.032 * mag + 2.7389))
    else:
        time_days = float(10.0 ** (0.5409 * mag - 0.547))
    return dist_km, time_days


def decluster_gardner_knopoff(
    df_events: pl.DataFrame,
    remove_foreshocks: bool = False,
) -> pl.DataFrame:
    """Marca réplicas mediante ventanas espacio-temporales de Gardner-Knopoff.

    Procesa los eventos en orden descendente de magnitud para preservar los sismos
    principales y etiquetar eventos dependientes más pequeños dentro de (D(M), T(M)).
    """
    if df_events.is_empty():
        return df_events.with_columns(pl.lit(True).alias("is_mainshock"))

    df_sorted = df_events.sort("time_utc")
    n = df_sorted.height
    times_sec = (
        df_sorted["time_utc"].dt.epoch(time_unit="s").to_numpy().astype(np.float64)
    )
    lats = df_sorted["latitude"].to_numpy().astype(np.float64)
    lons = df_sorted["longitude"].to_numpy().astype(np.float64)
    mags = df_sorted["magnitude"].to_numpy().astype(np.float64)

    is_mainshock = np.ones(n, dtype=bool)
    order = np.argsort(-mags, kind="mergesort")

    for idx in order:
        if not is_mainshock[idx]:
            continue

        dist_win_km, time_win_days = _gardner_knopoff_window(float(mags[idx]))
        dt_days = (times_sec - times_sec[idx]) / 86400.0
        dists = _haversine_km(lats[idx], lons[idx], lats, lons)

        if remove_foreshocks:
            in_time = np.abs(dt_days) <= time_win_days
        else:
            in_time = (dt_days > 0.0) & (dt_days <= time_win_days)

        # Solo marca eventos de menor o igual magnitud (excluyéndose a sí mismo)
        dep_mask = in_time & (dists <= dist_win_km) & (mags <= mags[idx])
        dep_mask[idx] = False
        is_mainshock[dep_mask] = False

    return df_sorted.with_columns(pl.Series("is_mainshock", is_mainshock))


def extract_target_events(
    df_earthquakes: pl.DataFrame,
    bbox: BoundingBox,
    cfg: BacktestConfig,
    min_magnitude: float | None = None,
) -> pl.DataFrame:
    """Filtra eventos objetivo en el Norte Grande y aplica declustering opcional."""
    mag_cut = min_magnitude if min_magnitude is not None else cfg.target_min_magnitude

    df_filt = (
        df_earthquakes.filter(
            (pl.col("magnitude") >= mag_cut)
            & (pl.col("latitude") >= bbox.min_latitude)
            & (pl.col("latitude") <= bbox.max_latitude)
            & (pl.col("longitude") >= bbox.min_longitude)
            & (pl.col("longitude") <= bbox.max_longitude)
            & (
                pl.col("depth_km").is_null()
                | (pl.col("depth_km") <= cfg.target_max_depth_km)
            )
        )
        .with_columns(pl.col("time_utc").dt.date().alias("event_date"))
        .sort("time_utc")
    )

    if cfg.decluster_enabled:
        df_dec = decluster_gardner_knopoff(
            df_filt, remove_foreshocks=cfg.decluster_remove_foreshocks
        )
        return df_dec.filter(pl.col("is_mainshock")).sort("time_utc")

    return df_filt.with_columns(pl.lit(True).alias("is_mainshock"))


def build_daily_targets(
    date_grid: pl.DataFrame,
    df_targets: pl.DataFrame,
    horizon_days: int,
) -> pl.DataFrame:
    """Construye etiquetas diarias: target_in_horizon = 1 si hay evento objetivo en (t, t + H]."""
    grid_dates = date_grid["obs_date"].to_numpy().astype("datetime64[D]")
    n_days = grid_dates.size

    ev_dates = (
        df_targets["event_date"].to_numpy().astype("datetime64[D]")
        if not df_targets.is_empty()
        else np.array([], dtype="datetime64[D]")
    )

    has_event_today = np.zeros(n_days, dtype=np.int8)
    target_in_h = np.zeros(n_days, dtype=np.int8)
    days_to_next = np.full(n_days, np.nan, dtype=np.float64)

    if ev_dates.size > 0:
        ev_dates_sorted = np.sort(ev_dates)
        for t in range(n_days):
            d = grid_dates[t]
            # Evento exactamente hoy
            lo_eq = int(np.searchsorted(ev_dates_sorted, d, side="left"))
            hi_eq = int(np.searchsorted(ev_dates_sorted, d, side="right"))
            if hi_eq > lo_eq:
                has_event_today[t] = 1

            # Ventana estrictamente futura (t, t + H]
            d_start = d + np.timedelta64(1, "D")
            d_end = d + np.timedelta64(horizon_days, "D")
            lo_h = int(np.searchsorted(ev_dates_sorted, d_start, side="left"))
            hi_h = int(np.searchsorted(ev_dates_sorted, d_end, side="right"))
            if hi_h > lo_h:
                target_in_h[t] = 1

            if lo_h < ev_dates_sorted.size:
                days_to_next[t] = float((ev_dates_sorted[lo_h] - d).astype(np.int64))

    return pl.DataFrame(
        {
            "obs_date": date_grid["obs_date"],
            "is_target_event_day": has_event_today,
            "target_in_horizon": target_in_h,
            "days_to_next_target": days_to_next,
        }
    )