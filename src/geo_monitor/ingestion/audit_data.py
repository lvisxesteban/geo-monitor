"""Auditoría de cobertura, gaps y aptitud para backtesting (Iquique 2014 Mw 8.2)."""

import argparse
from pathlib import Path

import duckdb
import polars as pl

from geo_monitor.config import load_settings

IQUIQUE_2014_DATE = "2014-04-01"


def run_audit(export_csv: Path | None = None) -> pl.DataFrame:
    cfg = load_settings()

    query = f"""
    WITH gnss_stats AS (
        SELECT
            station_id,
            MIN(obs_date) AS start_date,
            MAX(obs_date) AS end_date,
            COUNT(*) AS obs_days,
            DATE_DIFF('day', MIN(obs_date), MAX(obs_date)) + 1 AS span_days,
            SUM(CASE WHEN obs_date BETWEEN DATE '{IQUIQUE_2014_DATE}' - INTERVAL 365 DAY
                                       AND DATE '{IQUIQUE_2014_DATE}' - INTERVAL 1 DAY
                     THEN 1 ELSE 0 END) AS pre_2014_days,
            SUM(CASE WHEN obs_date BETWEEN DATE '{IQUIQUE_2014_DATE}' + INTERVAL 1 DAY
                                       AND DATE '{IQUIQUE_2014_DATE}' + INTERVAL 365 DAY
                     THEN 1 ELSE 0 END) AS post_2014_days
        FROM gnss_raw
        GROUP BY station_id
    ),
    step_counts AS (
        SELECT
            station_id,
            COUNT(*) AS total_steps,
            SUM(CASE WHEN step_type = 'earthquake' THEN 1 ELSE 0 END) AS eq_steps,
            SUM(CASE WHEN step_type = 'equipment' THEN 1 ELSE 0 END) AS equip_steps
        FROM gnss_steps
        GROUP BY station_id
    )
    SELECT
        g.station_id,
        m.network,
        g.start_date,
        g.end_date,
        g.obs_days,
        ROUND(100.0 * (1.0 - (g.obs_days::DOUBLE / g.span_days)), 2) AS gap_pct,
        COALESCE(s.total_steps, 0) AS total_steps,
        COALESCE(s.eq_steps, 0) AS eq_steps,
        COALESCE(s.equip_steps, 0) AS equip_steps,
        -- Apta para backtesting 2014 si tiene >= 80% de cobertura en el año previo y posterior
        (g.pre_2014_days >= 292 AND g.post_2014_days >= 292) AS valid_iq2014_backtest
    FROM gnss_stats g
    LEFT JOIN stations_meta m ON g.station_id = m.station_id
    LEFT JOIN step_counts s ON g.station_id = s.station_id
    ORDER BY valid_iq2014_backtest DESC, gap_pct ASC;
    """

    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df_audit = con.sql(query).pl()
        eq_summary = con.sql("""
            SELECT
                COUNT(*) AS total_events,
                MIN(time_utc) AS first_eq,
                MAX(time_utc) AS last_eq,
                SUM(CASE WHEN magnitude >= 6.0 THEN 1 ELSE 0 END) AS target_m6_plus
            FROM earthquakes
        """).pl()

    pl.Config.set_tbl_rows(30)
    pl.Config.set_tbl_cols(12)
    print("\n=== AUDITORÍA DE RED GNSS (Norte Grande) ===")
    print(df_audit)
    print("\n=== RESUMEN CATÁLOGO SÍSMICO (USGS) ===")
    print(eq_summary)

    if export_csv:
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        df_audit.write_csv(export_csv)
        print(f"\nReporte exportado a: {export_csv}")

    return df_audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría de calidad de datos Fase 1.")
    parser.add_argument("--csv", type=Path, default=None, help="Ruta opcional para exportar CSV.")
    args = parser.parse_args()
    run_audit(export_csv=args.csv)