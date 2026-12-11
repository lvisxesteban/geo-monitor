"""Tensor de tasa de deformación 2D causal sobre triangulación de Delaunay filtrada."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from scipy.spatial import Delaunay, QhullError

from geo_monitor.config import GeodesyStrainConfig
from geo_monitor.signals.geodesy_strain.geo_utils import (
    build_horizontal_matrices,
    causal_expanding_zscore,
    project_latlon_to_local_enu_km,
    theil_sen_slope_per_year,
)


@dataclass(frozen=True)
class ValidTriangle:
    """Triángulo de Delaunay bien condicionado con inversa geométrica precalculada."""

    sta_indices: tuple[int, int, int]
    inv_design: np.ndarray  # Matriz 3x3 inversa de [[1, x0, y0], [1, x1, y1], [1, x2, y2]]
    area_km2: float
    min_angle_deg: float


def _triangle_geometry_metrics(pts: np.ndarray) -> tuple[float, float, float]:
    """Calcula área (km²), ángulo mínimo (grados) y arista máxima (km) de un triángulo 2D."""
    p0, p1, p2 = pts[0], pts[1], pts[2]
    e0 = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    e1 = float(np.hypot(p2[0] - p0[0], p2[1] - p0[1]))
    e2 = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    max_edge = max(e0, e1, e2)

    area = 0.5 * abs(
        (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
    )
    if area <= 1e-6 or min(e0, e1, e2) <= 1e-6:
        return 0.0, 0.0, max_edge

    cos_a0 = np.clip((e1 * e1 + e2 * e2 - e0 * e0) / (2.0 * e1 * e2), -1.0, 1.0)
    cos_a1 = np.clip((e0 * e0 + e2 * e2 - e1 * e1) / (2.0 * e0 * e2), -1.0, 1.0)
    cos_a2 = np.clip((e0 * e0 + e1 * e1 - e2 * e2) / (2.0 * e0 * e1), -1.0, 1.0)
    min_angle = float(np.degrees(np.arccos(max(cos_a0, cos_a1, cos_a2))))
    return float(area), min_angle, max_edge


def _build_filtered_triangles(
    active_idx: tuple[int, ...],
    coords_km: np.ndarray,
    cfg: GeodesyStrainConfig,
) -> list[ValidTriangle]:
    """Construye Delaunay sobre estaciones activas y filtra triángulos mal condicionados."""
    if len(active_idx) < 3:
        return []

    sub_pts = coords_km[list(active_idx)]
    try:
        tri = Delaunay(sub_pts)
    except QhullError:
        return []

    valid_tris: list[ValidTriangle] = []
    for simplex in tri.simplices:
        local_pts = sub_pts[simplex]
        area, min_angle, max_edge = _triangle_geometry_metrics(local_pts)

        if min_angle < cfg.strain_min_triangle_angle_deg:
            continue
        if area < cfg.strain_min_triangle_area_km2 or area > cfg.strain_max_triangle_area_km2:
            continue
        if max_edge > cfg.strain_max_edge_km:
            continue

        design = np.column_stack([np.ones(3, dtype=np.float64), local_pts])
        if abs(float(np.linalg.det(design))) < 1e-6:
            continue

        global_idx = (
            active_idx[int(simplex[0])],
            active_idx[int(simplex[1])],
            active_idx[int(simplex[2])],
        )
        valid_tris.append(
            ValidTriangle(
                sta_indices=global_idx,
                inv_design=np.linalg.inv(design),
                area_km2=area,
                min_angle_deg=min_angle,
            )
        )

    return valid_tris


def compute_strain_tensor_features(
    df_stations: pl.DataFrame,
    df_residuals: pl.DataFrame,
    cfg: GeodesyStrainConfig,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Estima el tensor de tasa de deformación 2D causal y sus invariantes físicos diarios."""
    df_s = df_stations.sort("station_id")
    stations = df_s["station_id"].to_list()
    lats = df_s["latitude"].to_numpy().astype(np.float64)
    lons = df_s["longitude"].to_numpy().astype(np.float64)

    east_km, north_km, _lat0, _lon0 = project_latlon_to_local_enu_km(lats, lons)
    coords_km = np.column_stack([east_km, north_km])

    date_series, mat_e, mat_n = build_horizontal_matrices(
        df_residuals=df_residuals,
        stations=stations,
        cutoff_date=cutoff_date,
    )
    n_days = date_series.len()
    n_sta = len(stations)
    win = cfg.strain_window_days
    min_obs = cfg.strain_min_valid_days

    n_triangles = np.zeros(n_days, dtype=np.int32)
    dilat_med = np.full(n_days, np.nan, dtype=np.float64)
    dilat_p90 = np.full(n_days, np.nan, dtype=np.float64)
    shear_med = np.full(n_days, np.nan, dtype=np.float64)
    shear_p90 = np.full(n_days, np.nan, dtype=np.float64)
    rot_med = np.full(n_days, np.nan, dtype=np.float64)
    rot_abs_p90 = np.full(n_days, np.nan, dtype=np.float64)
    i2_med = np.full(n_days, np.nan, dtype=np.float64)
    i2_p90 = np.full(n_days, np.nan, dtype=np.float64)

    tri_cache: dict[tuple[int, ...], list[ValidTriangle]] = {}

    for t in range(win - 1, n_days):
        win_e = mat_e[t - win + 1 : t + 1, :]
        win_n = mat_n[t - win + 1 : t + 1, :]

        vel_e = np.full(n_sta, np.nan, dtype=np.float64)
        vel_n = np.full(n_sta, np.nan, dtype=np.float64)
        active_list: list[int] = []

        for s in range(n_sta):
            # Exigir días válidos simultáneos en East y North
            both_ok = (~np.isnan(win_e[:, s])) & (~np.isnan(win_n[:, s]))
            if int(np.sum(both_ok)) < min_obs:
                continue
            ve_s = theil_sen_slope_per_year(win_e[:, s], min_obs)
            vn_s = theil_sen_slope_per_year(win_n[:, s], min_obs)
            if not (np.isnan(ve_s) or np.isnan(vn_s)):
                vel_e[s] = ve_s
                vel_n[s] = vn_s
                active_list.append(s)

        active_key = tuple(active_list)
        if active_key not in tri_cache:
            tri_cache[active_key] = _build_filtered_triangles(active_key, coords_km, cfg)

        tris = tri_cache[active_key]
        n_tri = len(tris)
        n_triangles[t] = n_tri
        if n_tri < cfg.strain_min_triangles:
            continue

        tri_dilat = np.empty(n_tri, dtype=np.float64)
        tri_shear = np.empty(n_tri, dtype=np.float64)
        tri_rot = np.empty(n_tri, dtype=np.float64)
        tri_i2 = np.empty(n_tri, dtype=np.float64)

        for k, tri_obj in enumerate(tris):
            idx = list(tri_obj.sta_indices)
            # (mm/yr) / km = 1e-6 / yr = 1000 nstrain/yr
            ce = tri_obj.inv_design @ vel_e[idx]
            cn = tri_obj.inv_design @ vel_n[idx]

            l_ee = float(ce[1] * 1000.0)
            l_en = float(ce[2] * 1000.0)
            l_ne = float(cn[1] * 1000.0)
            l_nn = float(cn[2] * 1000.0)

            eps_ee = l_ee
            eps_nn = l_nn
            eps_en = 0.5 * (l_en + l_ne)

            tri_dilat[k] = eps_ee + eps_nn
            tri_shear[k] = float(np.hypot(eps_ee - eps_nn, 2.0 * eps_en))
            tri_rot[k] = 0.5 * (l_ne - l_en)
            tri_i2[k] = float(np.sqrt(eps_ee * eps_ee + eps_nn * eps_nn + 2.0 * eps_en * eps_en))

        dilat_med[t] = float(np.median(tri_dilat))
        dilat_p90[t] = float(np.percentile(tri_dilat, 90))
        shear_med[t] = float(np.median(tri_shear))
        shear_p90[t] = float(np.percentile(tri_shear, 90))
        rot_med[t] = float(np.median(tri_rot))
        rot_abs_p90[t] = float(np.percentile(np.abs(tri_rot), 90))
        i2_med[t] = float(np.median(tri_i2))
        i2_p90[t] = float(np.percentile(tri_i2, 90))

    min_hist = cfg.strain_zscore_min_history_days
    return pl.DataFrame(
        {
            "obs_date": date_series,
            "strain_n_triangles": n_triangles,
            "strain_dilat_med": dilat_med,
            "strain_dilat_p90": dilat_p90,
            "strain_dilat_zscore": causal_expanding_zscore(dilat_med, min_hist),
            "strain_shear_med": shear_med,
            "strain_shear_p90": shear_p90,
            "strain_shear_zscore": causal_expanding_zscore(shear_med, min_hist),
            "strain_rot_med": rot_med,
            "strain_rot_abs_p90": rot_abs_p90,
            "strain_i2_med": i2_med,
            "strain_i2_p90": i2_p90,
            "strain_i2_zscore": causal_expanding_zscore(i2_med, min_hist),
        }
    )