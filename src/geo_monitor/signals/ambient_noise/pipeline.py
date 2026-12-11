"""Pipeline idempotente del Bloque F (ambient_noise) hacia DuckDB (sig_ambient_noise)."""

from __future__ import annotations

import argparse
import logging
from datetime import date, datetime

import duckdb
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.ambient_noise.interferometry import compute_interferometry_series
from geo_monitor.signals.ambient_noise.tremor_psd import compute_tremor_psd_series
from geo_monitor.signals.ambient_noise.waveform_fetcher import fetch_date_range

logger = logging.getLogger(__name__)


def _persist_to_duckdb(df: pl.DataFrame, settings: Settings) -> str:
    table_name = settings.storage.tables.get("sig_ambient_noise", "sig_ambient_noise")
    db_path = settings.storage.duckdb_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(db_path)) as con:
        con.register("tmp_ambient_noise", df)
        con.sql(f"DROP TABLE IF EXISTS {table_name}")
        con.sql(
            f"""
            CREATE TABLE {table_name} AS
            SELECT * FROM tmp_ambient_noise
            ORDER BY obs_date
            """
        )
        # Enforce PRIMARY KEY on obs_date via recreate with explicit schema
        col_defs: list[str] = []
        for col_name, dtype in df.schema.items():
            if col_name == "obs_date":
                col_defs.append("obs_date DATE PRIMARY KEY")
            elif dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
                col_defs.append(f"{col_name} INTEGER")
            else:
                col_defs.append(f"{col_name} DOUBLE")

        con.sql(f"DROP TABLE IF EXISTS {table_name}")
        con.sql(f"CREATE TABLE {table_name} ({', '.join(col_defs)})")
        con.sql(f"INSERT INTO {table_name} SELECT * FROM tmp_ambient_noise ORDER BY obs_date")
        con.unregister("tmp_ambient_noise")

    return table_name


def run_ambient_noise_pipeline(
    start_date: date | None = None,
    end_date: date | None = None,
    cutoff_date: date | None = None,
    skip_fetch: bool = False,
    force_refresh: bool = False,
    settings: Settings | None = None,
) -> pl.DataFrame:
    """Ejecuta descarga (opcional), interferometría dv/v, NVT nocturno y persiste en DuckDB."""
    cfg = settings or load_settings()
    an_cfg = cfg.signals.ambient_noise

    d_start = start_date or date.fromisoformat(an_cfg.pilot_start_date)
    d_end = end_date or date.fromisoformat(an_cfg.pilot_end_date)
    if cutoff_date is not None and cutoff_date < d_end:
        d_end = cutoff_date

    if not skip_fetch:
        logger.info("Paso 1/3: Descarga y extracción diaria en memoria (%s -> %s)...", d_start, d_end)
        fetch_date_range(d_start, d_end, settings=cfg, force_refresh=force_refresh)
    else:
        logger.info("Paso 1/3: Omitiendo descarga (--skip-fetch); usando cachés .npz existentes.")

    logger.info("Paso 2/3: Calculando interferometría causal (dv/v y decorrelación de coda)...")
    df_dvv = compute_interferometry_series(settings=cfg, start_date=start_date, end_date=d_end)

    logger.info("Paso 3/3: Calculando Tremor No Volcánico (NVT) nocturno y coherencia multi-estación...")
    df_nvt = compute_tremor_psd_series(settings=cfg, start_date=start_date, end_date=d_end)

    df_out = (
        df_dvv.join(df_nvt, on="obs_date", how="full", coalesce=True)
        .sort("obs_date")
    )
    if cutoff_date is not None:
        df_out = df_out.filter(pl.col("obs_date") <= cutoff_date)

    table_name = _persist_to_duckdb(df_out, cfg)
    logger.info(
        "[OK] Tabla '%s' persistida en DuckDB: %d filas x %d columnas (%s -> %s).",
        table_name,
        df_out.height,
        df_out.width,
        df_out["obs_date"].min(),
        df_out["obs_date"].max(),
    )
    return df_out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Pipeline Bloque F: Ruido Sísmico Ambiental y NVT.")
    parser.add_argument("--start-date", type=str, default=None, help="Fecha inicio YYYY-MM-DD (default: piloto).")
    parser.add_argument("--end-date", type=str, default=None, help="Fecha fin YYYY-MM-DD (default: piloto).")
    parser.add_argument("--cutoff-date", type=str, default=None, help="Fecha límite causal YYYY-MM-DD.")
    parser.add_argument("--skip-fetch", action="store_true", help="No consulta FDSN; usa cachés .npz locales.")
    parser.add_argument("--force-refresh", action="store_true", help="Reprocesa días ya cacheados.")
    args = parser.parse_args()

    d_start = datetime.strptime(args.start_date, "%Y-%m-%d").date() if args.start_date else None
    d_end = datetime.strptime(args.end_date, "%Y-%m-%d").date() if args.end_date else None
    d_cut = datetime.strptime(args.cutoff_date, "%Y-%m-%d").date() if args.cutoff_date else None

    run_ambient_noise_pipeline(
        start_date=d_start,
        end_date=d_end,
        cutoff_date=d_cut,
        skip_fetch=args.skip_fetch,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()