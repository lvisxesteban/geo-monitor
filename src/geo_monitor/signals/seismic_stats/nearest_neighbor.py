"""Descomposición causal Nearest-Neighbor de Zaliapin & Ben-Zion (2013)."""

import argparse
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import polars as pl

from geo_monitor.config import SeismicStatsConfig, load_settings
from geo_monitor.signals.seismic_stats.stats_utils import (
    SECONDS_PER_YEAR,
    build_daily_date_grid,
    causal_expanding_zscore,
    latlon_to_unit_xyz,
    prepare_complete_catalog,
    spherical_distances_from_xyz,
)


@dataclass(frozen=True)
class NearestNeighborResult:
    """Resultado de la descomposición causal a nivel evento y serie diaria."""

    events_nn: pl.DataFrame
    daily_features: pl.DataFrame


def decompose_nearest_neighbor_events(
    df_catalog: pl.DataFrame,
    cfg: SeismicStatsConfig,
) -> pl.DataFrame:
    """Clasifica causalmente cada evento en fondo (background) vs. cascada (clustered).

    Para cada evento j (M_j >= Mc), busca el ancestro i estrictamente en el pasado (t_i < t_j)
    que minimiza:
        log10(eta_ij) = log10(t_j - t_i) + d_f * log10(r_ij) - b * M_i
    con t en años y r en km, guardando además las componentes reescaladas T_ij y R_ij.
    """
    df = df_catalog.sort("time_utc")
    n = df.height

    event_ids = df["event_id"].to_list()
    times_sec = df["time_utc"].dt.epoch(time_unit="s").to_numpy().astype(np.float64)
    times_yr = times_sec / SECONDS_PER_YEAR
    lats = df["latitude"].to_numpy().astype(np.float64)
    lons = df["longitude"].to_numpy().astype(np.float64)
    mags = df["magnitude"].to_numpy().astype(np.float64)

    xyz = latlon_to_unit_xyz(lats, lons)

    b = cfg.nn_b_value
    df_exp = cfg.nn_df
    q = cfg.nn_q
    min_r = cfg.nn_min_distance_km
    eta_thr = cfg.nn_log10_eta_threshold

    mag_scale_eta = -b * mags
    mag_scale_t = -q * b * mags
    mag_scale_r = -(1.0 - q) * b * mags

    parent_ids: list[str | None] = [None] * n
    dt_years = np.full(n, np.nan, dtype=np.float64)
    dist_km = np.full(n, np.nan, dtype=np.float64)
    log10_t = np.full(n, np.nan, dtype=np.float64)
    log10_r = np.full(n, np.nan, dtype=np.float64)
    log10_eta = np.full(n, np.nan, dtype=np.float64)
    is_background = np.ones(n, dtype=bool)
    is_clustered = np.zeros(n, dtype=bool)

    for j in range(1, n):
        # Ancestros estrictamente anteriores (t_i < t_j)
        dt = times_yr[j] - times_yr[:j]
        strict_past = dt > 0.0
        if not np.any(strict_past):
            continue

        r_all = spherical_distances_from_xyz(xyz[:j], xyz[j])
        r_safe = np.maximum(r_all, min_r)

        log_eta_cand = np.full(j, np.inf, dtype=np.float64)
        log_eta_cand[strict_past] = (
            np.log10(dt[strict_past])
            + df_exp * np.log10(r_safe[strict_past])
            + mag_scale_eta[:j][strict_past]
        )

        best_i = int(np.argmin(log_eta_cand))
        best_eta = float(log_eta_cand[best_i])
        if not np.isfinite(best_eta):
            continue

        best_dt = float(dt[best_i])
        best_r = float(r_safe[best_i])

        parent_ids[j] = event_ids[best_i]
        dt_years[j] = best_dt
        dist_km[j] = best_r
        log10_t[j] = float(np.log10(best_dt) + mag_scale_t[best_i])
        log10_r[j] = float(df_exp * np.log10(best_r) + mag_scale_r[best_i])
        log10_eta[j] = best_eta

        if best_eta <= eta_thr:
            is_background[j] = False
            is_clustered[j] = True

    return df.with_columns(
        pl.Series("parent_event_id", parent_ids, dtype=pl.Utf8),
        pl.Series("nn_dt_years", dt_years),
        pl.Series("nn_dist_km", dist_km),
        pl.Series("nn_log10_t", log10_t),
        pl.Series("nn_log10_r", log10_r),
        pl.Series("nn_log10_eta", log10_eta),
        pl.Series("is_background", is_background),
        pl.Series("is_clustered", is_clustered),
    )


def aggregate_daily_nearest_neighbor(
    df_events_nn: pl.DataFrame,
    date_grid: pl.DataFrame,
    cfg: SeismicStatsConfig,
) -> pl.DataFrame:
    """Calcula series diarias causales en ventanas móviles hacia atrás [t - W + 1, t]."""
    grid_dates = date_grid["obs_date"].to_numpy().astype("datetime64[D]")
    n_days = grid_dates.size

    ev_dates = df_events_nn["obs_date"].to_numpy().astype("datetime64[D]")
    ev_bg = df_events_nn["is_background"].to_numpy().astype(bool)
    ev_cl = df_events_nn["is_clustered"].to_numpy().astype(bool)
    ev_eta = df_events_nn["nn_log10_eta"].to_numpy().astype(np.float64)

    # Conteos diarios brutos (1d) para auditoría
    total_1d = np.zeros(n_days, dtype=np.int32)
    bg_1d = np.zeros(n_days, dtype=np.int32)
    for t in range(n_days):
        d = grid_dates[t]
        lo = int(np.searchsorted(ev_dates, d, side="left"))
        hi = int(np.searchsorted(ev_dates, d, side="right"))
        if hi > lo:
            total_1d[t] = hi - lo
            bg_1d[t] = int(np.sum(ev_bg[lo:hi]))

    cols: dict[str, np.ndarray | pl.Series] = {
        "obs_date": date_grid["obs_date"],
        "nn_total_count_1d": total_1d,
        "nn_bg_count_1d": bg_1d,
    }

    for w in cfg.nn_windows_days:
        tot_w = np.zeros(n_days, dtype=np.int32)
        bg_w = np.zeros(n_days, dtype=np.int32)
        bg_rate_w = np.zeros(n_days, dtype=np.float64)
        cl_ratio_w = np.full(n_days, np.nan, dtype=np.float64)
        eta_med_w = np.full(n_days, np.nan, dtype=np.float64)

        for t in range(n_days):
            d_end = grid_dates[t]
            d_start = d_end - np.timedelta64(w - 1, "D")
            lo = int(np.searchsorted(ev_dates, d_start, side="left"))
            hi = int(np.searchsorted(ev_dates, d_end, side="right"))
            n_ev = hi - lo
            if n_ev <= 0:
                continue

            n_bg = int(np.sum(ev_bg[lo:hi]))
            n_cl = int(np.sum(ev_cl[lo:hi]))

            tot_w[t] = n_ev
            bg_w[t] = n_bg
            bg_rate_w[t] = n_bg / float(w)

            if n_ev >= cfg.nn_min_events_for_ratio:
                cl_ratio_w[t] = n_cl / float(n_ev)

            sub_eta = ev_eta[lo:hi]
            valid_eta = sub_eta[np.isfinite(sub_eta)]
            if valid_eta.size > 0:
                eta_med_w[t] = float(np.median(valid_eta))

        cols[f"nn_total_count_{w}d"] = tot_w
        cols[f"nn_bg_count_{w}d"] = bg_w
        cols[f"nn_bg_rate_{w}d"] = bg_rate_w
        cols[f"nn_bg_rate_zscore_{w}d"] = causal_expanding_zscore(
            bg_rate_w, cfg.zscore_min_history_days
        )
        cols[f"nn_cluster_ratio_{w}d"] = cl_ratio_w
        cols[f"nn_log10_eta_med_{w}d"] = eta_med_w

    return pl.DataFrame(cols)


def compute_nearest_neighbor_features(
    df_earthquakes: pl.DataFrame,
    cfg: SeismicStatsConfig,
    cutoff_date: date | None = None,
) -> NearestNeighborResult:
    """Ejecuta el flujo completo de descomposición Nearest-Neighbor y agregación diaria."""
    df_cat = prepare_complete_catalog(
        df_earthquakes=df_earthquakes,
        mc=cfg.mc_completeness,
        cutoff_date=cutoff_date,
    )
    date_grid = build_daily_date_grid(df_cat, cutoff_date=cutoff_date)
    df_events_nn = decompose_nearest_neighbor_events(df_cat, cfg)
    df_daily_nn = aggregate_daily_nearest_neighbor(df_events_nn, date_grid, cfg)
    return NearestNeighborResult(events_nn=df_events_nn, daily_features=df_daily_nn)


def _cli_smoke_test() -> None:
    """Prueba rápida en consola para verificar la distribución bimodal de log10(eta)."""
    parser = argparse.ArgumentParser(description="Smoke test Paso 1: Nearest-Neighbor.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.seismic_stats
    db_path = settings.storage.duckdb_path

    with duckdb.connect(str(db_path), read_only=True) as con:
        df_eq = con.sql("SELECT * FROM earthquakes").pl()

    res = compute_nearest_neighbor_features(df_eq, cfg, cutoff_date=args.cutoff_date)
    ev = res.events_nn
    eta = ev["nn_log10_eta"].drop_nulls().to_numpy()
    eta = eta[np.isfinite(eta)]

    n_tot = ev.height
    n_bg = int(ev["is_background"].sum())
    n_cl = int(ev["is_clustered"].sum())
    qs = np.percentile(eta, [5, 10, 25, 50, 75, 90, 95])

    print(f"Eventos M >= {cfg.mc_completeness}: {n_tot}")
    print(
        f"Umbral log10(eta0) = {cfg.nn_log10_eta_threshold:.2f} | "
        f"Background: {n_bg} ({100.0 * n_bg / n_tot:.1f}%) | "
        f"Clustered: {n_cl} ({100.0 * n_cl / n_tot:.1f}%)"
    )
    print(
        "Cuantiles log10(eta) [p5, p10, p25, p50, p75, p90, p95]: "
        + ", ".join(f"{v:.2f}" for v in qs)
    )
    print("\nMuestra diaria (últimas 5 filas):")
    print(res.daily_features.tail(5))


if __name__ == "__main__":
    _cli_smoke_test()