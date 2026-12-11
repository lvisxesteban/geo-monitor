"""Pipeline de Fase 2: Limpieza geodésica y persistencia en DuckDB (gnss_residuals)."""

import argparse
import logging
from datetime import date

import duckdb
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.preprocessing.outliers import flag_station_outliers
from geo_monitor.preprocessing.trajectory import StandardTrajectoryModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RESIDUALS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS gnss_residuals (
    station_id      VARCHAR NOT NULL,
    obs_date        DATE NOT NULL,
    decimal_year    DOUBLE NOT NULL,
    east_mm         DOUBLE NOT NULL,
    north_mm        DOUBLE NOT NULL,
    up_mm           DOUBLE NOT NULL,
    model_e_mm      DOUBLE NOT NULL,
    model_n_mm      DOUBLE NOT NULL,
    model_u_mm      DOUBLE NOT NULL,
    res_e           DOUBLE NOT NULL,
    res_n           DOUBLE NOT NULL,
    res_u           DOUBLE NOT NULL,
    is_outlier      BOOLEAN NOT NULL,
    is_outlier_e    BOOLEAN NOT NULL,
    is_outlier_n    BOOLEAN NOT NULL,
    is_outlier_u    BOOLEAN NOT NULL,
    outlier_reason  VARCHAR NOT NULL,
    processed_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (station_id, obs_date)
);
"""


def init_residuals_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(RESIDUALS_SCHEMA_SQL)


def process_station(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    cfg: Settings,
    cutoff_date: date | None = None,
) -> tuple[pl.DataFrame, StandardTrajectoryModel]:
    """Ejecuta filtro de outliers y Modelo de Trayectoria Estándar para una estación."""
    df_raw = con.sql(
        f"""
        SELECT station_id, obs_date, decimal_year,
               east_m, north_m, up_m, sigma_e_m, sigma_n_m, sigma_u_m
        FROM {cfg.storage.tables['gnss_raw']}
        WHERE station_id = '{station_id}'
        ORDER BY obs_date
        """
    ).pl()

    df_steps = con.sql(
        f"""
        SELECT station_id, step_date, step_type, event_code, magnitude, distance_km
        FROM {cfg.storage.tables['gnss_steps']}
        WHERE station_id = '{station_id}'
        ORDER BY step_date
        """
    ).pl()

    step_dates = df_steps["step_date"].to_list() if not df_steps.is_empty() else []
    df_flagged = flag_station_outliers(
        df_station=df_raw,
        step_dates=step_dates,
        cfg=cfg.preprocessing,
        cutoff_date=cutoff_date,
    )

    model = StandardTrajectoryModel(cfg=cfg.preprocessing)
    model.fit(df_flagged=df_flagged, df_steps=df_steps, cutoff_date=cutoff_date)
    df_res = model.predict(df_flagged)

    return df_res, model


def run_preprocessing_pipeline(cutoff_date: date | None = None) -> None:
    cfg = load_settings()

    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        init_residuals_table(con)
        stations = (
            con.sql(f"SELECT DISTINCT station_id FROM {cfg.storage.tables['gnss_raw']} ORDER BY station_id")
            .pl()["station_id"]
            .to_list()
        )

        logger.info("Iniciando limpieza geodésica para %d estaciones...", len(stations))
        for sta in stations:
            try:
                df_res, model = process_station(con, sta, cfg, cutoff_date=cutoff_date)

                df_out = df_res.select(
                    "station_id",
                    "obs_date",
                    "decimal_year",
                    "east_mm",
                    "north_mm",
                    "up_mm",
                    "model_e_mm",
                    "model_n_mm",
                    "model_u_mm",
                    "res_e",
                    "res_n",
                    "res_u",
                    "is_outlier",
                    "is_outlier_e",
                    "is_outlier_n",
                    "is_outlier_u",
                    "outlier_reason",
                )

                con.register("df_res_sta", df_out)
                con.execute(
                    f"""
                    INSERT OR REPLACE INTO {cfg.storage.tables['gnss_residuals']} (
                        station_id, obs_date, decimal_year,
                        east_mm, north_mm, up_mm,
                        model_e_mm, model_n_mm, model_u_mm,
                        res_e, res_n, res_u,
                        is_outlier, is_outlier_e, is_outlier_n, is_outlier_u, outlier_reason
                    )
                    SELECT
                        station_id, obs_date, decimal_year,
                        east_mm, north_mm, up_mm,
                        model_e_mm, model_n_mm, model_u_mm,
                        res_e, res_n, res_u,
                        is_outlier, is_outlier_e, is_outlier_n, is_outlier_u, outlier_reason
                    FROM df_res_sta
                    """
                )

                fit_e, fit_n = model.fits["e"], model.fits["n"]
                n_out = int(df_out["is_outlier"].sum())
                logger.info(
                    "[OK] %s: %d días | outliers_H=%d (%.2f%%) | steps=%d | post_eq=%d | RMS_E: %.1f->%.2f mm | RMS_N: %.1f->%.2f mm",
                    sta,
                    df_out.height,
                    n_out,
                    100.0 * n_out / max(df_out.height, 1),
                    len(fit_e.active_steps),
                    len(fit_e.active_postseismic),
                    fit_e.rms_raw_mm,
                    fit_e.rms_res_mm,
                    fit_n.rms_raw_mm,
                    fit_n.rms_res_mm,
                )
            except Exception as exc:
                logger.exception("[ERROR] Fallo procesando estación %s: %s", sta, exc)

    logger.info("Fase 2 finalizada: tabla gnss_residuals actualizada.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Fase 2: limpieza geodésica.")
    parser.add_argument(
        "--cutoff-date",
        type=date.fromisoformat,
        default=None,
        help="Fecha límite opcional YYYY-MM-DD (modo walk-forward).",
    )
    args = parser.parse_args()
    run_preprocessing_pipeline(cutoff_date=args.cutoff_date)