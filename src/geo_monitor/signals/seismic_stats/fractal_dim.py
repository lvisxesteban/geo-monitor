"""Dimensión fractal espacial de hipocentros (Grassberger-Procaccia) en ventana causal."""

import argparse
from datetime import date

import duckdb
import numpy as np
import polars as pl
from scipy.spatial.distance import pdist

from geo_monitor.config import SeismicStatsConfig, load_settings
from geo_monitor.signals.seismic_stats.stats_utils import (
    EARTH_RADIUS_KM,
    build_daily_date_grid,
    causal_expanding_zscore,
    latlon_to_unit_xyz,
    prepare_complete_catalog,
)


def _hypocenters_to_3d_km(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    depth_km: np.ndarray,
) -> np.ndarray:
    """Convierte hipocentros (lat, lon, depth_km) a coordenadas cartesianas 3D en km."""
    unit_xyz = latlon_to_unit_xyz(lat_deg, lon_deg)
    radii = np.maximum(EARTH_RADIUS_KM - depth_km.astype(np.float64), 1.0)
    return unit_xyz * radii[:, None]


def estimate_correlation_dimension(
    coords_3d_km: np.ndarray,
    radii_km: np.ndarray,
    log10_radii: np.ndarray,
    min_valid_radii: int = 5,
) -> tuple[float, float]:
    """Estima la dimensión de correlación Dc y el R² del ajuste log-log de Grassberger-Procaccia."""
    n = coords_3d_km.shape[0]
    if n < 2:
        return np.nan, np.nan

    dists = pdist(coords_3d_km, metric="euclidean")
    n_pairs = float(dists.size)
    if n_pairs <= 0.0:
        return np.nan, np.nan

    # Integral de correlación C(r) = P(d_ij < r)
    sorted_dists = np.sort(dists)
    counts = np.searchsorted(sorted_dists, radii_km, side="left")
    c_r = counts.astype(np.float64) / n_pairs

    # Filtrar radios no degenerados (0 < C(r) < 1) para evitar mesetas de saturación
    valid = (c_r > 0.0) & (c_r < 1.0)
    if int(np.sum(valid)) < min_valid_radii:
        return np.nan, np.nan

    x = log10_radii[valid]
    y = np.log10(c_r[valid])

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-12:
        return np.nan, np.nan

    slope = float(np.dot(dx, dy) / sxx)
    syy = float(np.dot(dy, dy))
    r2 = float((np.dot(dx, dy) ** 2) / (sxx * syy)) if syy > 1e-12 else 0.0
    return slope, r2


def compute_fractal_dim_features(
    df_catalog: pl.DataFrame,
    date_grid: pl.DataFrame,
    cfg: SeismicStatsConfig,
) -> pl.DataFrame:
    """Calcula la dimensión fractal espacial Dc diaria en ventana móvil causal [t - W + 1, t]."""
    df_valid = df_catalog.filter(pl.col("depth_km").is_not_null()).sort("time_utc")

    grid_dates = date_grid["obs_date"].to_numpy().astype("datetime64[D]")
    n_days = grid_dates.size

    ev_dates = df_valid["obs_date"].to_numpy().astype("datetime64[D]")
    coords_3d = _hypocenters_to_3d_km(
        df_valid["latitude"].to_numpy(),
        df_valid["longitude"].to_numpy(),
        df_valid["depth_km"].to_numpy(),
    )

    radii_km = np.geomspace(cfg.fractal_r_min_km, cfg.fractal_r_max_km, cfg.fractal_n_radii)
    log10_radii = np.log10(radii_km)

    w = cfg.fractal_window_days
    min_ev = cfg.fractal_min_events

    n_events_arr = np.zeros(n_days, dtype=np.int32)
    dc_arr = np.full(n_days, np.nan, dtype=np.float64)
    r2_arr = np.full(n_days, np.nan, dtype=np.float64)

    for t in range(n_days):
        d_end = grid_dates[t]
        d_start = d_end - np.timedelta64(w - 1, "D")
        lo = int(np.searchsorted(ev_dates, d_start, side="left"))
        hi = int(np.searchsorted(ev_dates, d_end, side="right"))
        n_ev = hi - lo
        n_events_arr[t] = n_ev

        if n_ev < min_ev:
            continue

        dc_val, r2_val = estimate_correlation_dimension(
            coords_3d[lo:hi],
            radii_km=radii_km,
            log10_radii=log10_radii,
        )
        dc_arr[t] = dc_val
        r2_arr[t] = r2_val

    dc_zscore = causal_expanding_zscore(dc_arr, cfg.zscore_min_history_days)

    return pl.DataFrame(
        {
            "obs_date": date_grid["obs_date"],
            f"fractal_n_events_{w}d": n_events_arr,
            f"fractal_dc_{w}d": dc_arr,
            f"fractal_dc_r2_{w}d": r2_arr,
            f"fractal_dc_zscore_{w}d": dc_zscore,
        }
    )


def _cli_smoke_test() -> None:
    """Prueba rápida en consola para verificar cobertura, rango de Dc y ajuste R²."""
    parser = argparse.ArgumentParser(description="Smoke test Paso 3: Dimensión Fractal Dc.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.seismic_stats
    db_path = settings.storage.duckdb_path

    with duckdb.connect(str(db_path), read_only=True) as con:
        df_eq = con.sql("SELECT * FROM earthquakes").pl()

    df_cat = prepare_complete_catalog(df_eq, cfg.mc_completeness, cutoff_date=args.cutoff_date)
    date_grid = build_daily_date_grid(df_cat, cutoff_date=args.cutoff_date)
    df_frac = compute_fractal_dim_features(df_cat, date_grid, cfg)

    w = cfg.fractal_window_days
    dc = df_frac[f"fractal_dc_{w}d"].to_numpy()
    r2 = df_frac[f"fractal_dc_r2_{w}d"].to_numpy()
    valid_dc = dc[np.isfinite(dc)]
    valid_r2 = r2[np.isfinite(r2)]
    null_pct = 100.0 * (1.0 - valid_dc.size / dc.size)

    p5, p25, p50, p75, p95 = np.percentile(valid_dc, [5, 25, 50, 75, 95])
    print(f"Filas diarias: {df_frac.height} | Nulos Dc ({w}d): {null_pct:.1f}%")
    print(
        f"Dc ({w}d) [p5, p25, p50, p75, p95]: "
        f"{p5:.2f}, {p25:.2f}, {p50:.2f}, {p75:.2f}, {p95:.2f}"
    )
    print(f"R² mediano del ajuste log-log: {np.median(valid_r2):.4f} (p10={np.percentile(valid_r2, 10):.4f})")
    print("\nMuestra diaria (últimas 5 filas):")
    print(df_frac.tail(5))


if __name__ == "__main__":
    _cli_smoke_test()