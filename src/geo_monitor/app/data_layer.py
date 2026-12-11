"""Capa de lectura rápida DuckDB (read_only) -> Polars para el dashboard (Fase 5)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from geo_monitor.app.catalog import SignalsCatalog, get_signal_meta, load_signals_catalog
from geo_monitor.backtest.targets import extract_target_events
from geo_monitor.config import Settings, load_settings

logger = logging.getLogger(__name__)

SHALLOW_MAX_DEPTH_KM = 60.0


@contextmanager
def open_readonly_duckdb(settings: Settings | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Abre DuckDB en modo solo lectura para evitar bloqueos entre procesos/pestañas."""
    cfg = settings or load_settings()
    db_path = Path(cfg.storage.duckdb_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Base DuckDB no encontrada en: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        yield con
    finally:
        con.close()


def _existing_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    df = con.sql("SHOW TABLES").pl()
    return set(df["name"].to_list()) if not df.is_empty() else set()


def _table_columns(con: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    df = con.sql(f"DESCRIBE {table_name}").pl()
    return set(df["column_name"].to_list()) if not df.is_empty() else set()


def load_composite_scores(settings: Settings | None = None) -> pl.DataFrame:
    """Lee la serie diaria completa de composite_daily_scores ordenada por obs_date."""
    cfg = settings or load_settings()
    table = cfg.storage.tables.get("composite_daily_scores", "composite_daily_scores")
    with open_readonly_duckdb(cfg) as con:
        return con.sql(f"SELECT * FROM {table} ORDER BY obs_date").pl()


def load_horizon_calibration(settings: Settings | None = None) -> pl.DataFrame:
    """Lee la matriz multi-horizonte composite_horizon_cal."""
    cfg = settings or load_settings()
    table = cfg.storage.tables.get("composite_horizon_cal", "composite_horizon_cal")
    with open_readonly_duckdb(cfg) as con:
        return con.sql(
            f"""
            SELECT * FROM {table}
            ORDER BY index_name, target_min_mag, horizon_days, alert_pct_threshold
            """
        ).pl()


def load_composite_molchan(settings: Settings | None = None) -> pl.DataFrame:
    """Lee el resumen Molchan + IAAFT de composite_molchan."""
    cfg = settings or load_settings()
    table = cfg.storage.tables.get("composite_molchan", "composite_molchan")
    with open_readonly_duckdb(cfg) as con:
        return con.sql(
            f"""
            SELECT * FROM {table}
            ORDER BY target_min_mag, horizon_days, index_name
            """
        ).pl()


def load_unified_signals_panel(
    settings: Settings | None = None,
    catalog: SignalsCatalog | None = None,
) -> pl.DataFrame:
    """Une por obs_date (left join) todas las señales del catálogo desde DuckDB.

    - Respeta la grilla diaria completa sin drop_nulls() global.
    - Crea columnas con polaridad unificada cuando invert_polarity=True.
    - Tolera tablas opcionales o con cobertura parcial (ej. sig_ambient_noise).
    """
    cfg = settings or load_settings()
    cat = catalog or load_signals_catalog()
    comp_table = cfg.storage.tables.get("composite_daily_scores", "composite_daily_scores")

    # Agrupar columnas requeridas por tabla real
    by_table: dict[str, list[tuple[str, str, bool]]] = {}
    for sig in cat.signals:
        resolved_table = cfg.storage.tables.get(sig.table_name, sig.table_name)
        by_table.setdefault(resolved_table, []).append(
            (sig.signal_id, sig.column_name, sig.invert_polarity)
        )

    with open_readonly_duckdb(cfg) as con:
        tables_in_db = _existing_tables(con)

        # Grilla base: unión de fechas de composite_daily_scores (o daily_features)
        if comp_table in tables_in_db:
            panel = con.sql(f"SELECT DISTINCT obs_date FROM {comp_table} ORDER BY obs_date").pl()
        else:
            base_tbl = cfg.storage.tables.get("daily_features", "daily_features")
            panel = con.sql(f"SELECT DISTINCT obs_date FROM {base_tbl} ORDER BY obs_date").pl()

        for table_name, specs in by_table.items():
            if table_name not in tables_in_db:
                logger.warning("Tabla opcional '%s' no existe en DuckDB; se rellena con nulos.", table_name)
                panel = panel.with_columns(
                    [pl.lit(None, dtype=pl.Float64).alias(sig_id) for sig_id, _, _ in specs]
                )
                continue

            avail_cols = _table_columns(con, table_name)
            unique_src_cols = sorted({col for _, col, _ in specs if col in avail_cols})
            if not unique_src_cols or "obs_date" not in avail_cols:
                logger.warning("Tabla '%s' sin columnas esperadas; omitiendo.", table_name)
                continue

            col_sql = ", ".join(unique_src_cols)
            df_tbl = con.sql(f"SELECT obs_date, {col_sql} FROM {table_name} ORDER BY obs_date").pl()

            # Construir expresiones finales con polaridad unificada
            select_exprs: list[pl.Expr] = [pl.col("obs_date")]
            for sig_id, col_name, invert in specs:
                if col_name not in avail_cols:
                    logger.warning("Columna '%s.%s' no encontrada en DuckDB.", table_name, col_name)
                    select_exprs.append(pl.lit(None, dtype=pl.Float64).alias(sig_id))
                    continue
                expr = pl.col(col_name).cast(pl.Float64)
                if invert:
                    expr = -expr
                select_exprs.append(expr.alias(sig_id))

            df_tbl = df_tbl.select(select_exprs)
            panel = panel.join(df_tbl, on="obs_date", how="left")

    return panel.sort("obs_date")


def load_stations_and_latest_gnss(
    settings: Settings | None = None,
    recent_window_days: int = 30,
) -> pl.DataFrame:
    """Lee stations_meta y adjunta el estado más reciente de residuos GNSS por estación."""
    cfg = settings or load_settings()
    meta_tbl = cfg.storage.tables.get("stations_meta", "stations_meta")
    res_tbl = cfg.storage.tables.get("gnss_residuals", "gnss_residuals")

    with open_readonly_duckdb(cfg) as con:
        df_meta = con.sql(f"SELECT * FROM {meta_tbl} ORDER BY station_id").pl()
        df_latest = con.sql(
            f"""
            WITH clean AS (
                SELECT
                    station_id,
                    obs_date,
                    res_e,
                    res_n,
                    res_u
                FROM {res_tbl}
                WHERE COALESCE(is_outlier, FALSE) = FALSE
            ),
            per_station_max AS (
                SELECT station_id, MAX(obs_date) AS last_obs_date, COUNT(*) AS n_valid_days
                FROM clean
                GROUP BY station_id
            ),
            recent_stats AS (
                SELECT
                    c.station_id,
                    AVG(c.res_e) AS mean_res_e_30d,
                    AVG(c.res_n) AS mean_res_n_30d,
                    AVG(c.res_u) AS mean_res_u_30d,
                    COUNT(*) AS n_obs_30d
                FROM clean c
                JOIN per_station_max m ON c.station_id = m.station_id
                WHERE c.obs_date > m.last_obs_date - INTERVAL '{int(recent_window_days)} days'
                GROUP BY c.station_id
            ),
            last_row AS (
                SELECT
                    c.station_id,
                    c.res_e AS last_res_e,
                    c.res_n AS last_res_n,
                    c.res_u AS last_res_u
                FROM clean c
                JOIN per_station_max m
                  ON c.station_id = m.station_id AND c.obs_date = m.last_obs_date
            )
            SELECT
                m.station_id,
                m.last_obs_date,
                m.n_valid_days,
                l.last_res_e,
                l.last_res_n,
                l.last_res_u,
                r.mean_res_e_30d,
                r.mean_res_n_30d,
                r.mean_res_u_30d,
                r.n_obs_30d
            FROM per_station_max m
            LEFT JOIN last_row l ON m.station_id = l.station_id
            LEFT JOIN recent_stats r ON m.station_id = r.station_id
            """
        ).pl()

    return df_meta.join(df_latest, on="station_id", how="left").sort("station_id")


def load_earthquake_catalog(
    min_magnitude: float = 5.5,
    settings: Settings | None = None,
) -> pl.DataFrame:
    """Lee earthquakes en el bounding box, clasifica shallow/slab y adjunta flags declustered."""
    cfg = settings or load_settings()
    eq_tbl = cfg.storage.tables.get("earthquakes", "earthquakes")
    bbox = cfg.geography.bounding_box

    with open_readonly_duckdb(cfg) as con:
        df_all = con.sql(f"SELECT * FROM {eq_tbl} ORDER BY time_utc").pl()

    # Flags declustered oficiales (someros <= 60 km) reutilizando extract_target_events
    bt_shallow = cfg.backtest.model_copy(
        update={
            "target_max_depth_km": SHALLOW_MAX_DEPTH_KM,
            "decluster_enabled": True,
        }
    )
    df_t60 = extract_target_events(df_all, bbox=bbox, cfg=bt_shallow, min_magnitude=6.0)
    df_t65 = extract_target_events(df_all, bbox=bbox, cfg=bt_shallow, min_magnitude=6.5)

    ids_m60 = set(df_t60["event_id"].to_list()) if not df_t60.is_empty() else set()
    ids_m65 = set(df_t65["event_id"].to_list()) if not df_t65.is_empty() else set()

    df_box = (
        df_all.filter(
            (pl.col("latitude") >= bbox.min_latitude)
            & (pl.col("latitude") <= bbox.max_latitude)
            & (pl.col("longitude") >= bbox.min_longitude)
            & (pl.col("longitude") <= bbox.max_longitude)
            & (pl.col("magnitude") >= float(min_magnitude))
        )
        .with_columns(
            pl.col("time_utc").dt.date().alias("event_date"),
            pl.when(pl.col("depth_km") <= SHALLOW_MAX_DEPTH_KM)
            .then(pl.lit("shallow"))
            .otherwise(pl.lit("slab"))
            .alias("depth_class"),
            pl.col("event_id").is_in(list(ids_m60)).alias("is_declustered_m60"),
            pl.col("event_id").is_in(list(ids_m65)).alias("is_declustered_m65"),
        )
        .sort("time_utc", descending=True)
    )
    return df_box


def compute_signal_live_stats(
    df_panel: pl.DataFrame,
    signal_id: str,
    catalog: SignalsCatalog | None = None,
) -> dict[str, object]:
    """Calcula estadísticas en vivo de cobertura, cuantiles, valor reciente y tendencia 7d."""
    if signal_id not in df_panel.columns:
        raise KeyError(f"La señal '{signal_id}' no está presente en el panel unificado.")

    meta = get_signal_meta(signal_id, catalog=catalog)
    n_total = df_panel.height
    df_valid = df_panel.select(["obs_date", signal_id]).drop_nulls()
    raw_arr = df_valid[signal_id].to_numpy().astype(np.float64)
    fin_mask = np.isfinite(raw_arr)
    arr = raw_arr[fin_mask]
    valid_dates = df_valid.filter(pl.Series(fin_mask))["obs_date"]
    n_valid = int(arr.size)

    if n_valid == 0:
        return {
            "signal_id": signal_id,
            "display_name": meta.display_name,
            "role": meta.role,
            "n_total": n_total,
            "n_valid": 0,
            "null_pct": 100.0,
            "start_date": None,
            "end_date": None,
            "median": None,
            "p90": None,
            "p95": None,
            "latest_date": None,
            "latest_value": None,
            "latest_zscore": None,
            "trend_7d": None,
        }

    med = float(np.median(arr))
    p90 = float(np.percentile(arr, 90))
    p95 = float(np.percentile(arr, 95))
    mean = float(np.mean(arr))
    std = float(np.std(arr))

    latest_val = float(arr[-1])
    latest_date: date = valid_dates[-1]
    latest_z = (latest_val - mean) / std if std > 1e-9 else 0.0
    trend_7d = float(arr[-1] - arr[-8]) if n_valid >= 8 else float(arr[-1] - arr[0])

    return {
        "signal_id": signal_id,
        "display_name": meta.display_name,
        "role": meta.role,
        "n_total": n_total,
        "n_valid": n_valid,
        "null_pct": round(100.0 * (1.0 - n_valid / max(n_total, 1)), 2),
        "start_date": valid_dates[0],
        "end_date": latest_date,
        "median": round(med, 4),
        "p90": round(p90, 4),
        "p95": round(p95, 4),
        "latest_date": latest_date,
        "latest_value": round(latest_val, 4),
        "latest_zscore": round(latest_z, 3),
        "trend_7d": round(trend_7d, 4),
    }