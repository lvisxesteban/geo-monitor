"""Pipeline de Fase 3: Motor de anomalías, features sísmicas y tabla daily_features."""

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.features.anomaly_detectors import compute_geodetic_anomalies
from geo_monitor.features.seismic_features import compute_seismic_features
from geo_monitor.features.spatial_pca import compute_spatial_pca_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_daily_features_df(
    con: duckdb.DuckDBPyConnection,
    cfg: Settings,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Construye el DataFrame diario 100% causal uniendo features geodésicas y sísmicas."""
    stations = (
        con.sql(
            f"SELECT station_id FROM {cfg.storage.tables['stations_meta']} ORDER BY station_id"
        )
        .pl()["station_id"]
        .to_list()
    )

    df_res = con.sql(
        f"""
        SELECT station_id, obs_date, res_e, res_n, res_u,
               is_outlier, is_outlier_e, is_outlier_n, is_outlier_u
        FROM {cfg.storage.tables['gnss_residuals']}
        ORDER BY obs_date, station_id
        """
    ).pl()

    df_eq = con.sql(
        f"""
        SELECT event_id, time_utc, latitude, longitude, depth_km, magnitude
        FROM {cfg.storage.tables['earthquakes']}
        ORDER BY time_utc
        """
    ).pl()

    logger.info("Ejecutando PCA causal (CME) y coherencia espacial sobre %d estaciones...", len(stations))
    pca_res = compute_spatial_pca_features(
        df_residuals=df_res,
        stations=stations,
        cfg=cfg.features,
        cutoff_date=cutoff_date,
    )

    logger.info("Ejecutando detectores causales (Hamed & Rao, Theil-Sen, PELT)...")
    df_geo = compute_geodetic_anomalies(pca_res=pca_res, cfg=cfg.features)

    logger.info(
        "Calculando features de micro-sismicidad (ventanas %s días, Mc=%s)...",
        cfg.features.seismic_windows_days,
        cfg.features.mc_mode,
    )
    date_grid = df_geo.select("obs_date")
    df_seis = compute_seismic_features(
        df_earthquakes=df_eq,
        date_grid=date_grid,
        cfg=cfg.features,
        cutoff_date=cutoff_date,
    )

    return df_geo.join(df_seis, on="obs_date", how="left").sort("obs_date")


def save_daily_features(
    con: duckdb.DuckDBPyConnection,
    df_features: pl.DataFrame,
    table_name: str,
) -> None:
    """Crea/actualiza la tabla daily_features de forma idempotente (obs_date PRIMARY KEY)."""
    con.register("df_daily_feat", df_features)
    # Crea tabla vacía con el esquema exacto si no existe, garantizando PRIMARY KEY en obs_date
    col_defs = []
    for name, dtype in zip(df_features.columns, df_features.dtypes, strict=False):
        if name == "obs_date":
            col_defs.append("obs_date DATE PRIMARY KEY")
        elif dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
            col_defs.append(f"{name} INTEGER")
        else:
            col_defs.append(f"{name} DOUBLE")
    col_defs.append("processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")

    con.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(col_defs)});")

    cols_sql = ", ".join(df_features.columns)
    con.execute(
        f"""
        INSERT OR REPLACE INTO {table_name} ({cols_sql})
        SELECT {cols_sql} FROM df_daily_feat
        """
    )


def run_features_pipeline(cutoff_date: date | None = None) -> pl.DataFrame:
    cfg = load_settings()
    table_name = cfg.storage.tables.get("daily_features", "daily_features")

    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        df_features = build_daily_features_df(con=con, cfg=cfg, cutoff_date=cutoff_date)
        save_daily_features(con=con, df_features=df_features, table_name=table_name)

    logger.info(
        "[OK] Fase 3 completada: %d días y %d columnas guardadas en '%s' (%s -> %s).",
        df_features.height,
        df_features.width,
        table_name,
        df_features["obs_date"].min(),
        df_features["obs_date"].max(),
    )
    return df_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Fase 3: Motor de anomalías y features.")
    parser.add_argument(
        "--cutoff-date",
        type=date.fromisoformat,
        default=None,
        help="Fecha límite opcional YYYY-MM-DD (modo walk-forward).",
    )
    args = parser.parse_args()
    run_features_pipeline(cutoff_date=args.cutoff_date)