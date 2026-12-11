"""Entregable 4 (Bloque E): Pipeline e idempotencia en DuckDB para sig_sea_level."""

from __future__ import annotations

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.sea_level.features import compute_sea_level_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _polars_dtype_to_duckdb(dtype: pl.DataType) -> str:
    if dtype == pl.Date:
        return "DATE"
    if dtype.is_integer():
        return "BIGINT"
    if dtype.is_float():
        return "DOUBLE"
    return "VARCHAR"


def persist_sea_level_table(
    cfg: Settings,
    df_features: pl.DataFrame,
) -> str:
    """Crea/reemplaza idempotentemente sig_sea_level con obs_date DATE PRIMARY KEY."""
    table_name = cfg.storage.tables.get("sig_sea_level", "sig_sea_level")
    col_defs: list[str] = []
    for col, dtype in df_features.schema.items():
        if col == "obs_date":
            col_defs.append("obs_date DATE PRIMARY KEY")
        else:
            col_defs.append(f"{col} {_polars_dtype_to_duckdb(dtype)}")

    ddl = f"CREATE OR REPLACE TABLE {table_name} ({', '.join(col_defs)})"

    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        con.execute(ddl)
        con.register("df_sl_stage", df_features)
        con.execute(f"INSERT INTO {table_name} SELECT * FROM df_sl_stage")
        con.unregister("df_sl_stage")

    logger.info(
        "[OK] Tabla %s actualizada (%d filas x %d columnas).",
        table_name,
        df_features.height,
        len(df_features.columns),
    )
    return table_name


def run_sea_level_pipeline(
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Ejecuta el pipeline completo del Bloque E y persiste en DuckDB."""
    cfg = load_settings()
    logger.info("Ejecutando Bloque E (sea_level) | cutoff=%s | force_refresh=%s", cutoff_date, force_refresh)
    df_feat = compute_sea_level_features(
        cfg=cfg,
        cutoff_date=cutoff_date,
        force_refresh=force_refresh,
    )
    persist_sea_level_table(cfg=cfg, df_features=df_feat)
    return df_feat


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Bloque E: Nivel del Mar (sig_sea_level).")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    run_sea_level_pipeline(
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()