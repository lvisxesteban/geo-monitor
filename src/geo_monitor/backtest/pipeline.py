"""Pipeline de Fase 4: Backtesting walk-forward, Molchan y persistencia en DuckDB."""

import argparse
import logging
from datetime import UTC, datetime

import duckdb
import numpy as np
import polars as pl

from geo_monitor.backtest.calibration import calibrate_daily_scores
from geo_monitor.backtest.molchan import MolchanResult, evaluate_molchan_with_colored_noise
from geo_monitor.backtest.targets import build_daily_targets, extract_target_events
from geo_monitor.backtest.walk_forward import run_walk_forward
from geo_monitor.config import Settings, load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _compute_false_alarm_rate_per_year(
    df_scores: pl.DataFrame,
    pct_col: str,
    threshold_pct: float,
) -> tuple[float, float]:
    """Calcula fracción de tiempo en alerta y falsas alarmas por año al percentil dado."""
    valid = df_scores.filter(pl.col(pct_col).is_not_null() & ~pl.col(pct_col).is_nan())
    if valid.is_empty():
        return np.nan, np.nan

    in_alert = valid[pct_col].to_numpy() >= threshold_pct
    y_true = valid["target_in_horizon"].to_numpy() == 1
    n_years = max(valid.height / 365.25, 1e-6)

    # Episodios independientes de falsa alarma (transición 0 -> 1 sin evento en horizonte)
    fa_days = in_alert & (~y_true)
    transitions = np.diff(fa_days.astype(np.int8), prepend=0) == 1
    fa_episodes_per_yr = float(np.sum(transitions) / n_years)
    alert_frac = float(np.mean(in_alert))
    return alert_frac, fa_episodes_per_yr


def save_daily_scores(
    con: duckdb.DuckDBPyConnection,
    df_scores: pl.DataFrame,
    table_name: str,
) -> None:
    """Guarda daily_scores de forma idempotente con PRIMARY KEY en obs_date."""
    con.register("df_daily_scores_in", df_scores)
    col_defs = []
    for name, dtype in zip(df_scores.columns, df_scores.dtypes, strict=False):
        if name == "obs_date":
            col_defs.append("obs_date DATE PRIMARY KEY")
        elif dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
            col_defs.append(f"{name} INTEGER")
        else:
            col_defs.append(f"{name} DOUBLE")
    col_defs.append("processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")

    con.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(col_defs)});")
    cols_sql = ", ".join(df_scores.columns)
    con.execute(
        f"""
        INSERT OR REPLACE INTO {table_name} ({cols_sql})
        SELECT {cols_sql} FROM df_daily_scores_in
        """
    )


def save_backtest_summary(
    con: duckdb.DuckDBPyConnection,
    rows: list[dict],
    table_name: str,
) -> None:
    """Guarda el resumen de evaluación Molchan en backtest_summary de forma idempotente."""
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            run_id              VARCHAR,
            model_name          VARCHAR,
            target_min_mag      DOUBLE,
            horizon_days        INTEGER,
            n_eval_days         INTEGER,
            n_target_events     INTEGER,
            molchan_auc         DOUBLE,
            area_skill_score    DOUBLE,
            p_value_colored     DOUBLE,
            surr_ass_mean       DOUBLE,
            surr_ass_p95        DOUBLE,
            alert_pct_threshold DOUBLE,
            alert_time_frac     DOUBLE,
            false_alarms_per_yr DOUBLE,
            created_at          TIMESTAMP,
            PRIMARY KEY (model_name, target_min_mag, horizon_days)
        );
        """
    )
    df_sum = pl.DataFrame(rows)
    con.register("df_bt_summary_in", df_sum)
    cols_sql = ", ".join(df_sum.columns)
    con.execute(
        f"""
        INSERT OR REPLACE INTO {table_name} ({cols_sql})
        SELECT {cols_sql} FROM df_bt_summary_in
        """
    )


def run_backtest_pipeline(
    min_magnitude: float | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, MolchanResult]]:
    cfg: Settings = load_settings()
    mag_cut = min_magnitude if min_magnitude is not None else cfg.backtest.target_min_magnitude

    with duckdb.connect(str(cfg.storage.duckdb_path)) as con:
        df_feat = con.sql(
            f"SELECT * FROM {cfg.storage.tables['daily_features']} ORDER BY obs_date"
        ).pl()
        df_eq = con.sql(
            f"""
            SELECT event_id, time_utc, latitude, longitude, depth_km, magnitude, mag_type, place
            FROM {cfg.storage.tables['earthquakes']}
            ORDER BY time_utc
            """
        ).pl()

        logger.info("Extrayendo eventos objetivo (Mw >= %.1f, decluster=%s)...", mag_cut, cfg.backtest.decluster_enabled)
        df_targets = extract_target_events(
            df_earthquakes=df_eq,
            bbox=cfg.geography.bounding_box,
            cfg=cfg.backtest,
            min_magnitude=mag_cut,
        )
        logger.info("Eventos objetivo declustered encontrados: %d", df_targets.height)

        df_targets_daily = build_daily_targets(
            date_grid=df_feat.select("obs_date"),
            df_targets=df_targets,
            horizon_days=cfg.backtest.forecast_horizon_days,
        )

        logger.info("Ejecutando simulación walk-forward estrictamente causal...")
        df_wf = run_walk_forward(df_feat, df_targets_daily, cfg.backtest)

        logger.info("Calibrando percentiles históricos y factores de ganancia causales...")
        df_scores = calibrate_daily_scores(df_wf, cfg.backtest)

        event_mask = df_scores["is_target_event_day"].to_numpy().astype(bool)
        molchan_results: dict[str, MolchanResult] = {}
        summary_rows: list[dict] = []
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        now_ts = datetime.now(UTC).replace(tzinfo=None)

        for model_name, score_col, pct_col in [
            ("physical_composite", "score_physical", "pct_physical"),
            ("expanding_logreg", "score_logreg", "pct_logreg"),
        ]:
            scores_arr = df_scores[score_col].to_numpy().astype(np.float64)
            if int(np.sum(np.isfinite(scores_arr))) < 100:
                logger.warning("Modelo '%s' sin suficientes días válidos; omitido.", model_name)
                continue

            logger.info(
                "Evaluando Diagrama de Molchan para '%s' (%d surrogates IAAFT)...",
                model_name,
                cfg.backtest.molchan_n_surrogates,
            )
            m_res = evaluate_molchan_with_colored_noise(
                model_name=model_name,
                scores=scores_arr,
                event_day_mask=event_mask,
                horizon_days=cfg.backtest.forecast_horizon_days,
                n_surrogates=cfg.backtest.molchan_n_surrogates,
                iaaft_max_iter=cfg.backtest.molchan_iaaft_max_iter,
                tau_grid_size=cfg.backtest.molchan_tau_grid_size,
                random_seed=cfg.backtest.random_seed,
            )
            molchan_results[model_name] = m_res

            alert_frac, fa_yr = _compute_false_alarm_rate_per_year(
                df_scores, pct_col, cfg.backtest.alert_percentile_threshold
            )
            summary_rows.append(
                {
                    "run_id": run_id,
                    "model_name": model_name,
                    "target_min_mag": float(mag_cut),
                    "horizon_days": int(cfg.backtest.forecast_horizon_days),
                    "n_eval_days": m_res.n_eval_days,
                    "n_target_events": m_res.n_target_events,
                    "molchan_auc": round(m_res.area_under_curve, 4),
                    "area_skill_score": round(m_res.area_skill_score, 4),
                    "p_value_colored": round(m_res.p_value_colored, 4),
                    "surr_ass_mean": round(m_res.surrogate_ass_mean, 4),
                    "surr_ass_p95": round(m_res.surrogate_ass_p95, 4),
                    "alert_pct_threshold": float(cfg.backtest.alert_percentile_threshold),
                    "alert_time_frac": round(alert_frac, 4),
                    "false_alarms_per_yr": round(fa_yr, 2),
                    "created_at": now_ts,
                }
            )

        save_daily_scores(con, df_scores, cfg.storage.tables.get("daily_scores", "daily_scores"))
        if summary_rows:
            save_backtest_summary(
                con, summary_rows, cfg.storage.tables.get("backtest_summary", "backtest_summary")
            )

    logger.info("[OK] Fase 4 persistida en DuckDB (daily_scores y backtest_summary).")
    return df_scores, df_targets, molchan_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Fase 4: Backtesting y Molchan.")
    parser.add_argument(
        "--min-mag",
        type=float,
        default=None,
        help="Sobrescribe target_min_magnitude (ej. 6.0 o 6.5).",
    )
    args = parser.parse_args()
    run_backtest_pipeline(min_magnitude=args.min_mag)