"""Pipeline del Bloque B: Sismicidad Estadística Avanzada -> DuckDB (sig_seismic_stats)."""

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import load_settings
from geo_monitor.signals.seismic_stats.fractal_dim import compute_fractal_dim_features
from geo_monitor.signals.seismic_stats.nearest_neighbor import (
    compute_nearest_neighbor_features,
)
from geo_monitor.signals.seismic_stats.quiescence import compute_quiescence_features
from geo_monitor.signals.seismic_stats.stats_utils import build_daily_date_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def run_seismic_stats_pipeline(cutoff_date: date | None = None) -> pl.DataFrame:
    """Ejecuta el Bloque B completo y persiste `sig_seismic_stats` en DuckDB."""
    settings = load_settings()
    cfg = settings.signals.seismic_stats
    db_path = settings.storage.duckdb_path
    #table_name = settings.storage.tables.sig_seismic_stats
    table_name = settings.storage.tables.get("sig_seismic_stats", "sig_seismic_stats")

    logger.info("Leyendo catálogo `earthquakes` desde DuckDB...")
    with duckdb.connect(str(db_path), read_only=True) as con:
        df_eq = con.sql("SELECT * FROM earthquakes").pl()

    logger.info("Paso 1/3: Descomposición Nearest-Neighbor (Zaliapin & Ben-Zion)...")
    nn_res = compute_nearest_neighbor_features(df_eq, cfg, cutoff_date=cutoff_date)
    date_grid = build_daily_date_grid(nn_res.events_nn, cutoff_date=cutoff_date)

    logger.info("Paso 2/3: Quietud Sísmica causal (LTA/STA Z-value)...")
    df_quiesc = compute_quiescence_features(nn_res.events_nn, date_grid, cfg)

    logger.info("Paso 3/3: Dimensión Fractal Espacial (Grassberger-Procaccia)...")
    df_frac = compute_fractal_dim_features(nn_res.events_nn, date_grid, cfg)

    df_all = (
        date_grid.join(nn_res.daily_features, on="obs_date", how="left")
        .join(df_quiesc, on="obs_date", how="left")
        .join(df_frac, on="obs_date", how="left")
        .sort("obs_date")
    )

    logger.info(
        "Persistiendo %d filas x %d columnas en DuckDB (`%s`)...",
        df_all.height,
        df_all.width,
        table_name,
    )
    with duckdb.connect(str(db_path)) as con:
        con.register("_df_sig_seismic_stats", df_all)
        con.sql(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _df_sig_seismic_stats")
        con.unregister("_df_sig_seismic_stats")

    logger.info("[OK] Tabla `%s` actualizada correctamente.", table_name)
    return df_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Bloque B: sig_seismic_stats.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()
    run_seismic_stats_pipeline(cutoff_date=args.cutoff_date)


if __name__ == "__main__":
    main()