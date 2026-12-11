"""Tasa y energía micro-sísmica local causal (total, somera <=60 km e intermedia 70-150 km)."""

from __future__ import annotations

import argparse
import logging
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import LocalCatalogConfig, load_settings
from geo_monitor.signals.local_catalog.bvalue import estimate_mc_maxc
from geo_monitor.signals.local_catalog.ingestion import load_local_catalog
from geo_monitor.signals.local_catalog.utils import (
    build_daily_date_grid,
    causal_expanding_zscore,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _compute_population_metrics(
    df_sub: pl.DataFrame,
    grid_days: np.ndarray,
    prefix: str,
    cfg: LocalCatalogConfig,
) -> dict[str, np.ndarray]:
    """Calcula conteo, z-score causal de tasa y log10(Benioff) para una población."""
    n_days = grid_days.size
    cols: dict[str, np.ndarray] = {}

    if df_sub.is_empty():
        for w in cfg.rate_windows_days:
            cols[f"{prefix}_count_{w}d"] = np.zeros(n_days, dtype=np.int32)
            cols[f"{prefix}_rate_zscore_{w}d"] = np.full(n_days, np.nan, dtype=np.float64)
            cols[f"{prefix}_log10_benioff_{w}d"] = np.zeros(n_days, dtype=np.float64)
        return cols

    ev_days = df_sub["obs_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    mags = df_sub["magnitude"].to_numpy().astype(np.float64)
    sqrt_e = np.power(10.0, 0.5 * (1.5 * mags + 4.8))

    pref_sqrt_e = np.concatenate(([0.0], np.cumsum(sqrt_e)))
    end_idx = np.searchsorted(ev_days, grid_days, side="right")

    for w in cfg.rate_windows_days:
        start_days = grid_days - (w - 1)
        start_idx = np.searchsorted(ev_days, start_days, side="left")

        counts = (end_idx - start_idx).astype(np.int32)
        rates = counts.astype(np.float64) / float(w)
        benioff_sum = np.maximum(pref_sqrt_e[end_idx] - pref_sqrt_e[start_idx], 0.0)
        log10_benioff = np.log10(1.0 + benioff_sum)

        cols[f"{prefix}_count_{w}d"] = counts
        cols[f"{prefix}_rate_zscore_{w}d"] = causal_expanding_zscore(
            rates,
            min_history=cfg.zscore_min_history_days,
            invert=False,
        )
        cols[f"{prefix}_log10_benioff_{w}d"] = log10_benioff

    return cols


def compute_local_rate_features(
    df_catalog: pl.DataFrame,
    date_grid: pl.DataFrame,
    mc_used: float,
    cfg: LocalCatalogConfig,
) -> pl.DataFrame:
    """Calcula tasas y energía de Benioff diarias para total, somera y slab intermedio."""
    df_comp = (
        df_catalog.filter(pl.col("magnitude") >= mc_used)
        .with_columns(pl.col("time_utc").dt.date().alias("obs_date"))
        .sort("time_utc")
    )

    df_shallow = df_comp.filter(
        pl.col("depth_km").is_not_null()
        & (pl.col("depth_km") <= cfg.shallow_max_depth_km)
    )
    df_slab = df_comp.filter(
        pl.col("depth_km").is_not_null()
        & (pl.col("depth_km") >= cfg.slab_min_depth_km)
        & (pl.col("depth_km") <= cfg.slab_max_depth_km)
    )

    logger.info(
        "Poblaciones M >= %.2f | Total=%d | Somera (<=%.0f km)=%d | Slab (%.0f-%.0f km)=%d",
        mc_used,
        df_comp.height,
        cfg.shallow_max_depth_km,
        df_shallow.height,
        cfg.slab_min_depth_km,
        cfg.slab_max_depth_km,
        df_slab.height,
    )

    grid_days = date_grid["obs_date"].to_numpy().astype("datetime64[D]").astype(np.int64)

    all_cols: dict[str, np.ndarray] = {}
    all_cols.update(_compute_population_metrics(df_comp, grid_days, "loc", cfg))
    all_cols.update(_compute_population_metrics(df_shallow, grid_days, "loc_shallow", cfg))
    all_cols.update(_compute_population_metrics(df_slab, grid_days, "loc_slab", cfg))

    return date_grid.with_columns(
        [pl.Series(name=k, values=v) for k, v in all_cols.items()]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paso 3 Bloque D: Tasa y energía micro-sísmica local causal."
    )
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.local_catalog

    ing = load_local_catalog(settings=settings, cutoff_date=args.cutoff_date)
    date_grid = build_daily_date_grid(ing.catalog, cutoff_date=args.cutoff_date)

    _, mc_auto = estimate_mc_maxc(
        ing.catalog["magnitude"].to_numpy(),
        delta_m=cfg.delta_m,
        correction=cfg.mc_maxc_correction,
    )
    mc_used = float(cfg.mc_override) if cfg.mc_override is not None else mc_auto

    df = compute_local_rate_features(ing.catalog, date_grid, mc_used, cfg)

    print("\n=== RESUMEN TASA Y ENERGÍA LOCAL (PASO 3) ===")
    print(f"Filas: {df.height:,} | Columnas: {len(df.columns)} | Mc={mc_used:.2f}")
    for col in (
        "loc_count_30d",
        "loc_rate_zscore_30d",
        "loc_log10_benioff_30d",
        "loc_shallow_count_30d",
        "loc_shallow_rate_zscore_30d",
        "loc_slab_count_30d",
        "loc_slab_rate_zscore_30d",
    ):
        arr = df[col].to_numpy().astype(np.float64)
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / arr.size)
        p = np.percentile(valid, [5, 50, 95])
        print(
            f"  {col:28s} | nulos={null_pct:4.1f}% | "
            f"p5={p[0]:6.2f} p50={p[1]:6.2f} p95={p[2]:6.2f} max={valid.max():7.2f}"
        )

    print("\nÚltimas 5 filas:")
    print(
        df.select(
            "obs_date",
            "loc_count_30d",
            "loc_shallow_count_30d",
            "loc_slab_count_30d",
            "loc_shallow_rate_zscore_30d",
            "loc_slab_rate_zscore_30d",
        ).tail(5)
    )


if __name__ == "__main__":
    main()