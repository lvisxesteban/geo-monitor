"""Pipeline Bloque A (Geodesia Avanzada): baselines + strain_tensor -> sig_geodesy_strain."""

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.geodesy_strain.baselines import compute_baseline_features
from geo_monitor.signals.geodesy_strain.strain_tensor import compute_strain_tensor_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_geodesy_strain_df(
    con: duckdb.DuckDBPyConnection,
    cfg: Settings,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Construye la tabla diaria 100% causal sig_geodesy_strain."""
    df_stations = con.sql(
        f"""
        SELECT station_id, latitude, longitude, altitude_m, network
        FROM {cfg.storage.tables['stations_meta']}
        ORDER BY station_id
        """
    ).pl()

    df_res = con.sql(
        f"""
        SELECT station_id, obs_date, res_e, res_n, is_outlier
        FROM {cfg.storage.tables['gnss_residuals']}
        ORDER BY obs_date, station_id
        """
    ).pl()

    gs_cfg = cfg.signals.geodesy_strain
    logger.info(
        "Calculando líneas base costa–interior sobre %d estaciones...",
        df_stations.height,
    )
    df_base, pairs = compute_baseline_features(
        df_stations=df_stations,
        df_residuals=df_res,
        cfg=gs_cfg,
        cutoff_date=cutoff_date,
    )
    logger.info("Líneas base costa–interior seleccionadas: %d pares.", len(pairs))
    for p in pairs:
        logger.debug(
            "  Par %s: L0=%.1f km | ángulo E-W=%.1f°",
            p.pair_id,
            p.length_km,
            p.ew_angle_deg,
        )

    logger.info(
        "Calculando tensor de tasa de deformación 2D (Delaunay, W=%dd)...",
        gs_cfg.strain_window_days,
    )
    df_strain = compute_strain_tensor_features(
        df_stations=df_stations,
        df_residuals=df_res,
        cfg=gs_cfg,
        cutoff_date=cutoff_date,
    )

    return df_base.join(df_strain, on="obs_date", how="full", coalesce=True).sort("obs_date")


def save_geodesy_strain(
    con: duckdb.DuckDBPyConnection,
    df_signal: pl.DataFrame,
    table_name: str,
    rebuild: bool = False,
) -> None:
    """Persiste sig_geodesy_strain en DuckDB de forma idempotente (obs_date PRIMARY KEY)."""
    if rebuild:
        con.execute(f"DROP TABLE IF EXISTS {table_name};")

    col_defs: list[str] = []
    for name, dtype in zip(df_signal.columns, df_signal.dtypes, strict=True):
        if name == "obs_date":
            col_defs.append("obs_date DATE PRIMARY KEY")
        elif dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
            col_defs.append(f"{name} INTEGER")
        else:
            col_defs.append(f"{name} DOUBLE")
    col_defs.append("processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")

    con.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(col_defs)});")
    con.register("df_sig_geodesy", df_signal)

    cols_sql = ", ".join(df_signal.columns)
    con.execute(
        f"""
        INSERT OR REPLACE INTO {table_name} ({cols_sql})
        SELECT {cols_sql} FROM df_sig_geodesy
        """
    )


def run_geodesy_strain_pipeline(
    cutoff_date: date | None = None,
    rebuild: bool = False,
) -> pl.DataFrame:
    """Ejecuta el pipeline completo del Bloque A y guarda en DuckDB."""
    cfg = load_settings()
    table_name = cfg.storage.tables.get("sig_geodesy_strain", "sig_geodesy_strain")

    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        df_signal = build_geodesy_strain_df(con=con, cfg=cfg, cutoff_date=cutoff_date)
        save_geodesy_strain(
            con=con,
            df_signal=df_signal,
            table_name=table_name,
            rebuild=rebuild,
        )

    logger.info(
        "[OK] Bloque A completado: %d días y %d columnas en '%s' (%s -> %s).",
        df_signal.height,
        df_signal.width,
        table_name,
        df_signal["obs_date"].min(),
        df_signal["obs_date"].max(),
    )
    return df_signal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline Bloque A (Geodesia Avanzada -> sig_geodesy_strain)."
    )
    parser.add_argument(
        "--cutoff-date",
        type=date.fromisoformat,
        default=None,
        help="Fecha límite opcional YYYY-MM-DD (modo walk-forward).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recrea la tabla sig_geodesy_strain desde cero.",
    )
    args = parser.parse_args()
    run_geodesy_strain_pipeline(cutoff_date=args.cutoff_date, rebuild=args.rebuild)