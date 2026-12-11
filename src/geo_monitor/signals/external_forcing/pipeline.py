"""Pipeline idempotente del Bloque C: Forzamientos Externos (sig_external_forcing)."""

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import load_settings
from geo_monitor.signals.external_forcing.atmospheric_load import (
    compute_atmospheric_load_features,
)
from geo_monitor.signals.external_forcing.earth_rotation import (
    compute_earth_rotation_features,
)
from geo_monitor.signals.external_forcing.forcing_utils import load_project_date_grid
from geo_monitor.signals.external_forcing.tides import compute_tidal_coulomb_features

logger = logging.getLogger(__name__)


def _persist_to_duckdb(
    df: pl.DataFrame,
    db_path: str,
    table_name: str,
) -> None:
    """Recrea e inserta de forma idempotente la tabla sig_external_forcing con PRIMARY KEY."""
    col_defs: list[str] = ["obs_date DATE PRIMARY KEY"]
    for col_name, dtype in zip(df.columns, df.dtypes, strict=True):
        if col_name == "obs_date":
            continue
        sql_type = "DOUBLE" if dtype.is_float() else "BIGINT"
        col_defs.append(f"{col_name} {sql_type}")

    ddl = f"CREATE TABLE {table_name} (\n    " + ",\n    ".join(col_defs) + "\n)"

    with duckdb.connect(db_path) as con:
        con.execute(f"DROP TABLE IF EXISTS {table_name}")
        con.execute(ddl)
        con.register("df_external_forcing_tmp", df)
        con.execute(
            f"INSERT OR REPLACE INTO {table_name} SELECT * FROM df_external_forcing_tmp"
        )
        con.unregister("df_external_forcing_tmp")


def run_external_forcing_pipeline(
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Ejecuta el pipeline completo del Bloque C y persiste en DuckDB."""
    settings = load_settings()
    cfg = settings.signals.external_forcing
    table_name = settings.storage.tables.get(
        "sig_external_forcing", "sig_external_forcing"
    )

    logger.info("Construyendo grilla diaria del proyecto desde DuckDB...")
    date_grid = load_project_date_grid(
        settings.storage.duckdb_path, cutoff_date=cutoff_date
    )

    logger.info("Paso 1/3: Esfuerzo de Coulomb por Mareas Terrestres Sólidas...")
    df_tides = compute_tidal_coulomb_features(date_grid, cfg)

    logger.info("Paso 2/3: Parámetros de Rotación Terrestre (IERS EOP: LOD y Polo)...")
    df_eop = compute_earth_rotation_features(
        date_grid, cfg, force_refresh=force_refresh
    )

    logger.info("Paso 3/3: Carga Atmosférica / Presión Barométrica (ERA5)...")
    df_atmo = compute_atmospheric_load_features(
        date_grid, cfg, force_refresh=force_refresh
    )

    df_merged = (
        date_grid.join(df_tides, on="obs_date", how="left")
        .join(df_eop, on="obs_date", how="left")
        .join(df_atmo, on="obs_date", how="left")
        .sort("obs_date")
    )

    logger.info(
        "Persistiendo %d filas x %d columnas en DuckDB (%s)...",
        df_merged.height,
        df_merged.width,
        table_name,
    )
    _persist_to_duckdb(
        df=df_merged,
        db_path=str(settings.storage.duckdb_path),
        table_name=table_name,
    )
    logger.info("[OK] Tabla %s actualizada correctamente.", table_name)
    return df_merged


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Pipeline Bloque C: Forzamientos Externos (sig_external_forcing)."
    )
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    run_external_forcing_pipeline(
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()