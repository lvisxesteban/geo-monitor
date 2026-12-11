"""Detección causal de Quietud Sísmica (LTA/STA Z-value de Habermann)."""

import argparse
from datetime import date

import duckdb
import numpy as np
import polars as pl

from geo_monitor.config import SeismicStatsConfig, load_settings
from geo_monitor.signals.seismic_stats.nearest_neighbor import (
    compute_nearest_neighbor_features,
)
from geo_monitor.signals.seismic_stats.stats_utils import build_daily_date_grid


def _daily_counts_on_grid(
    ev_dates: np.ndarray,
    mask: np.ndarray,
    grid_dates: np.ndarray,
) -> np.ndarray:
    """Cuenta eventos diarios que cumplen `mask` alineados sobre `grid_dates`."""
    filtered_dates = ev_dates[mask]
    n_days = grid_dates.size
    counts = np.zeros(n_days, dtype=np.float64)
    if filtered_dates.size == 0:
        return counts

    lo = np.searchsorted(filtered_dates, grid_dates, side="left")
    hi = np.searchsorted(filtered_dates, grid_dates, side="right")
    counts[:] = (hi - lo).astype(np.float64)
    return counts


def _lta_sta_zvalue_series(
    daily_counts: np.ndarray,
    sta_window: int,
    lta_max_window: int,
    lta_min_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula Z-value de Habermann (LTA vs STA sin traslape) y razón STA/LTA en O(N).

    Convención: Z > 0 indica quietud (tasa reciente menor que tasa histórica previa).
    """
    n = daily_counts.size
    z_vals = np.full(n, np.nan, dtype=np.float64)
    rate_ratio = np.full(n, np.nan, dtype=np.float64)

    csum = np.concatenate([[0.0], np.cumsum(daily_counts)])
    csum_sq = np.concatenate([[0.0], np.cumsum(daily_counts * daily_counts)])

    for t in range(sta_window - 1, n):
        # Ventana STA: [t - sta_window + 1, t] -> índices en csum: (t + 1) y (t + 1 - sta_window)
        sta_end = t + 1
        sta_start = sta_end - sta_window

        # Ventana LTA estrictamente anterior a STA: [lta_start, sta_start)
        lta_end = sta_start
        n_lta = min(lta_end, lta_max_window)
        if n_lta < lta_min_window:
            continue
        lta_start = lta_end - n_lta

        sum_sta = csum[sta_end] - csum[sta_start]
        sq_sta = csum_sq[sta_end] - csum_sq[sta_start]
        mean_sta = sum_sta / float(sta_window)
        var_sta = max((sq_sta - (sum_sta * sum_sta) / float(sta_window)) / float(sta_window - 1), 0.0)

        sum_lta = csum[lta_end] - csum[lta_start]
        sq_lta = csum_sq[lta_end] - csum_sq[lta_start]
        mean_lta = sum_lta / float(n_lta)
        var_lta = max((sq_lta - (sum_lta * sum_lta) / float(n_lta)) / float(n_lta - 1), 0.0)

        denom = float(np.sqrt((var_lta / float(n_lta)) + (var_sta / float(sta_window))))
        if denom > 1e-12:
            z_vals[t] = (mean_lta - mean_sta) / denom

        if mean_lta > 1e-12:
            rate_ratio[t] = mean_sta / mean_lta

    return z_vals, rate_ratio


def compute_quiescence_features(
    df_events_nn: pl.DataFrame,
    date_grid: pl.DataFrame,
    cfg: SeismicStatsConfig,
) -> pl.DataFrame:
    """Calcula métricas diarias causales de quietud sísmica (Z-value LTA/STA)."""
    grid_dates = date_grid["obs_date"].to_numpy().astype("datetime64[D]")

    ev_dates = df_events_nn["obs_date"].to_numpy().astype("datetime64[D]")
    ev_bg = df_events_nn["is_background"].to_numpy().astype(bool)
    ev_depth = df_events_nn["depth_km"].fill_null(np.nan).to_numpy().astype(np.float64)
    ev_shallow = np.isfinite(ev_depth) & (ev_depth <= cfg.shallow_max_depth_km)

    counts_bg = _daily_counts_on_grid(ev_dates, ev_bg, grid_dates)
    counts_bg_shallow = _daily_counts_on_grid(ev_dates, ev_bg & ev_shallow, grid_dates)
    counts_shallow = _daily_counts_on_grid(ev_dates, ev_shallow, grid_dates)

    cols: dict[str, np.ndarray | pl.Series] = {"obs_date": date_grid["obs_date"]}

    series_map = {
        "bg": counts_bg,
        "bg_shallow": counts_bg_shallow,
        "shallow": counts_shallow,
    }

    for prefix, counts in series_map.items():
        for w in cfg.quiesc_sta_windows_days:
            z_arr, ratio_arr = _lta_sta_zvalue_series(
                daily_counts=counts,
                sta_window=w,
                lta_max_window=cfg.quiesc_lta_window_days,
                lta_min_window=cfg.quiesc_min_lta_days,
            )
            cols[f"quiesc_{prefix}_z_{w}d"] = z_arr
            cols[f"quiesc_{prefix}_ratio_{w}d"] = ratio_arr

    return pl.DataFrame(cols)


def _cli_smoke_test() -> None:
    """Prueba rápida en consola para verificar rangos y nulos del Z-value de quietud."""
    parser = argparse.ArgumentParser(description="Smoke test Paso 2: Quietud Sísmica.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.seismic_stats
    db_path = settings.storage.duckdb_path

    with duckdb.connect(str(db_path), read_only=True) as con:
        df_eq = con.sql("SELECT * FROM earthquakes").pl()

    nn_res = compute_nearest_neighbor_features(df_eq, cfg, cutoff_date=args.cutoff_date)
    date_grid = build_daily_date_grid(nn_res.events_nn, cutoff_date=args.cutoff_date)
    df_q = compute_quiescence_features(nn_res.events_nn, date_grid, cfg)

    print(f"Filas diarias: {df_q.height} | Columnas: {df_q.width}")
    for col in [c for c in df_q.columns if "_z_" in c]:
        arr = df_q[col].to_numpy()
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / arr.size)
        p10, p50, p90, p95 = np.percentile(valid, [10, 50, 90, 95])
        print(
            f"{col:28s} | null={null_pct:5.1f}% | "
            f"p10={p10:6.2f} p50={p50:6.2f} p90={p90:6.2f} p95={p95:6.2f} max={valid.max():6.2f}"
        )

    print("\nMuestra diaria (últimas 5 filas):")
    print(df_q.tail(5))


if __name__ == "__main__":
    _cli_smoke_test()