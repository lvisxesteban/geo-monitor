"""Métricas causales de acortamiento/extensión en líneas base costa–interior (nanostrain)."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import GeodesyStrainConfig
from geo_monitor.signals.geodesy_strain.geo_utils import (
    build_horizontal_matrices,
    causal_expanding_zscore,
    project_latlon_to_local_enu_km,
    theil_sen_slope_per_year,
)


@dataclass(frozen=True)
class BaselinePair:
    """Par geodésico orientado Oeste (costa) -> Este (interior)."""

    pair_id: str
    west_idx: int
    east_idx: int
    west_station: str
    east_station: str
    length_km: float
    unit_e: float
    unit_n: float
    ew_angle_deg: float


def select_coast_inland_pairs(
    df_stations: pl.DataFrame,
    cfg: GeodesyStrainConfig,
) -> tuple[list[str], list[BaselinePair]]:
    """Empareja automáticamente estaciones costeras vs. interiores perpendiculares a la fosa."""
    df_s = df_stations.sort("station_id")
    stations = df_s["station_id"].to_list()
    lats = df_s["latitude"].to_numpy().astype(np.float64)
    lons = df_s["longitude"].to_numpy().astype(np.float64)

    east_km, north_km, _lat0, _lon0 = project_latlon_to_local_enu_km(lats, lons)

    pairs: list[BaselinePair] = []
    n_sta = len(stations)

    for i in range(n_sta):
        for j in range(i + 1, n_sta):
            # Orientar siempre Oeste (w) -> Este (e) para que extensión = +ΔL
            if east_km[j] >= east_km[i]:
                w_idx, e_idx = i, j
            else:
                w_idx, e_idx = j, i

            de = float(east_km[e_idx] - east_km[w_idx])
            dn = float(north_km[e_idx] - north_km[w_idx])
            dist = float(np.hypot(de, dn))

            if dist < cfg.baseline_min_distance_km or dist > cfg.baseline_max_distance_km:
                continue
            if de < cfg.baseline_min_east_sep_km:
                continue

            ew_angle = float(np.degrees(np.abs(np.arctan2(dn, de))))
            if ew_angle > cfg.baseline_max_ew_angle_deg:
                continue

            pairs.append(
                BaselinePair(
                    pair_id=f"{stations[w_idx]}-{stations[e_idx]}",
                    west_idx=w_idx,
                    east_idx=e_idx,
                    west_station=stations[w_idx],
                    east_station=stations[e_idx],
                    length_km=dist,
                    unit_e=de / dist,
                    unit_n=dn / dist,
                    ew_angle_deg=ew_angle,
                )
            )

    return stations, pairs


def compute_baseline_features(
    df_stations: pl.DataFrame,
    df_residuals: pl.DataFrame,
    cfg: GeodesyStrainConfig,
    cutoff_date: date | None = None,
) -> tuple[pl.DataFrame, list[BaselinePair]]:
    """Calcula deformación diaria y tasas causales en líneas base costa–interior."""
    stations, pairs = select_coast_inland_pairs(df_stations, cfg)
    if not pairs:
        raise ValueError(
            "No se encontraron pares costa-interior con los criterios de settings.yaml."
        )

    date_series, mat_e, mat_n = build_horizontal_matrices(
        df_residuals=df_residuals,
        stations=stations,
        cutoff_date=cutoff_date,
    )
    n_days = date_series.len()
    n_pairs = len(pairs)

    # Matriz (T, P) de deformación de línea base en nanostrain: (ΔL [mm] / L0 [km]) * 1000
    eps_mat = np.full((n_days, n_pairs), np.nan, dtype=np.float64)
    for p_idx, pair in enumerate(pairs):
        de_mm = mat_e[:, pair.east_idx] - mat_e[:, pair.west_idx]
        dn_mm = mat_n[:, pair.east_idx] - mat_n[:, pair.west_idx]
        dl_mm = de_mm * pair.unit_e + dn_mm * pair.unit_n
        eps_mat[:, p_idx] = (dl_mm / pair.length_km) * 1000.0

    # Estadísticas instantáneas diarias
    n_active_pairs = np.sum(~np.isnan(eps_mat), axis=1).astype(np.int32)
    strain_med = np.full(n_days, np.nan, dtype=np.float64)
    for t in range(n_days):
        if n_active_pairs[t] >= cfg.baseline_min_active_pairs:
            strain_med[t] = float(np.nanmedian(eps_mat[t]))

    cols: dict[str, np.ndarray | pl.Series] = {
        "obs_date": date_series,
        "base_n_active_pairs": n_active_pairs,
        "base_strain_med_nstrain": strain_med,
        "base_strain_zscore": causal_expanding_zscore(
            strain_med, cfg.baseline_zscore_min_history_days
        ),
    }

    # Métricas causales por ventana móvil hacia atrás [t - W + 1, t]
    for w in cfg.baseline_windows_days:
        min_obs = max(5, int(np.ceil(w * cfg.baseline_min_valid_ratio)))
        n_valid_w = np.zeros(n_days, dtype=np.int32)
        rate_med = np.full(n_days, np.nan, dtype=np.float64)
        rate_p90 = np.full(n_days, np.nan, dtype=np.float64)
        frac_ext = np.full(n_days, np.nan, dtype=np.float64)
        frac_comp = np.full(n_days, np.nan, dtype=np.float64)

        for t in range(w - 1, n_days):
            win_slice = eps_mat[t - w + 1 : t + 1, :]
            slopes = np.array(
                [theil_sen_slope_per_year(win_slice[:, p], min_obs) for p in range(n_pairs)],
                dtype=np.float64,
            )
            valid = slopes[~np.isnan(slopes)]
            n_v = int(valid.size)
            n_valid_w[t] = n_v
            if n_v < cfg.baseline_min_active_pairs:
                continue

            rate_med[t] = float(np.median(valid))
            rate_p90[t] = float(np.percentile(valid, 90))
            frac_ext[t] = float(np.mean(valid > cfg.baseline_ext_rate_threshold_nstrain_yr))
            frac_comp[t] = float(np.mean(valid < -cfg.baseline_ext_rate_threshold_nstrain_yr))

        cols[f"base_n_valid_pairs_{w}d"] = n_valid_w
        cols[f"base_rate_med_{w}d"] = rate_med
        cols[f"base_rate_p90_{w}d"] = rate_p90
        cols[f"base_rate_zscore_{w}d"] = causal_expanding_zscore(
            rate_med, cfg.baseline_zscore_min_history_days
        )
        cols[f"base_frac_ext_{w}d"] = frac_ext
        cols[f"base_frac_comp_{w}d"] = frac_comp

    return pl.DataFrame(cols), pairs