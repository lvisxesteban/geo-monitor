"""Pipeline del Bloque D: Catálogo Local y b-value continuo -> DuckDB (sig_local_catalog)."""

from __future__ import annotations

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import load_settings
from geo_monitor.signals.local_catalog.bvalue import compute_bvalue_features
from geo_monitor.signals.local_catalog.ingestion import load_local_catalog
from geo_monitor.signals.local_catalog.local_rate import compute_local_rate_features
from geo_monitor.signals.local_catalog.utils import build_daily_date_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def run_local_catalog_pipeline(
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Ejecuta el Bloque D completo y persiste `sig_local_catalog` en DuckDB."""
    settings = load_settings()
    cfg = settings.signals.local_catalog
    db_path = settings.storage.duckdb_path
    table_name = settings.storage.tables.get("sig_local_catalog", "sig_local_catalog")

    logger.info("Paso 1/3: Cargando catálogo local (ISC FDSN + USGS + filtro tronaduras)...")
    ing = load_local_catalog(
        settings=settings,
        cutoff_date=cutoff_date,
        force_refresh=force_refresh,
    )
    date_grid = build_daily_date_grid(ing.catalog, cutoff_date=cutoff_date)

    logger.info("Paso 2/3: Calculando completitud Mc y b-value continuo causal...")
    bval_res = compute_bvalue_features(ing.catalog, date_grid, cfg)

    logger.info("Paso 3/3: Calculando tasas y energía micro-sísmica local...")
    df_rates = compute_local_rate_features(
        ing.catalog,
        date_grid,
        mc_used=bval_res.mc_used,
        cfg=cfg,
    )

    df_all = (
        date_grid.join(bval_res.daily_features, on="obs_date", how="left")
        .join(df_rates, on="obs_date", how="left")
        .sort("obs_date")
    )

    logger.info(
        "Persistiendo %d filas x %d columnas en DuckDB (`%s`)...",
        df_all.height,
        df_all.width,
        table_name,
    )

    with duckdb.connect(str(db_path)) as con:
        con.register("_df_sig_local_catalog", df_all)
        con.sql(
            f"CREATE OR REPLACE TABLE {table_name} AS "
            "SELECT * FROM _df_sig_local_catalog ORDER BY obs_date"
        )
        con.sql(f"ALTER TABLE {table_name} ADD PRIMARY KEY (obs_date)")
        con.unregister("_df_sig_local_catalog")

    logger.info("[OK] Tabla `%s` actualizada correctamente.", table_name)
    return df_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline Bloque D: sig_local_catalog -> DuckDB."
    )
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()
    run_local_catalog_pipeline(
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()