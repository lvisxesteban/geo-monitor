"""Pipeline del Paso 1 de Fase 5: Índices Compuestos v2, Calibración Multi-Horizonte y Molchan."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, date, datetime

import duckdb
import numpy as np
import polars as pl

from geo_monitor.backtest.molchan import evaluate_molchan_with_colored_noise
from geo_monitor.composite.builder import build_composite_indices, load_multiparametric_panel
from geo_monitor.composite.calibration import (
    INDEX_SPECS,
    calibrate_composite_scores,
    compute_alert_metrics,
)
from geo_monitor.config import load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _persist_table_with_pk(
    con: duckdb.DuckDBPyConnection,
    df: pl.DataFrame,
    table_name: str,
    pk_cols: tuple[str, ...],
    order_by: tuple[str, ...],
) -> None:
    """Persiste una tabla de forma idempotente en DuckDB con PRIMARY KEY explícita."""
    tmp_name = f"_tmp_{table_name}"
    con.register(tmp_name, df)
    order_sql = ", ".join(order_by)
    pk_sql = ", ".join(pk_cols)
    con.sql(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM {tmp_name} ORDER BY {order_sql}")
    con.sql(f"ALTER TABLE {table_name} ADD PRIMARY KEY ({pk_sql})")
    con.unregister(tmp_name)


def run_composite_pipeline(
    cutoff_date: date | None = None,
    n_surrogates: int | None = None,
    skip_molchan: bool = False,
    all_horizons: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame | None]:
    """Ejecuta el motor multiparamétrico completo y persiste las 3 tablas en DuckDB."""
    settings = load_settings()
    cfg = settings.composite
    surr_n = n_surrogates if n_surrogates is not None else cfg.molchan_n_surrogates

    tbl_daily = settings.storage.tables.get("composite_daily_scores", "composite_daily_scores")
    tbl_cal = settings.storage.tables.get("composite_horizon_cal", "composite_horizon_cal")
    tbl_molchan = settings.storage.tables.get("composite_molchan", "composite_molchan")
    tbl_eq = settings.storage.tables.get("earthquakes", "earthquakes")

    with duckdb.connect(str(settings.storage.duckdb_path), read_only=True) as con:
        logger.info("Paso 1/4: Cargando panel multiparamétrico (left join causal)...")
        df_panel = load_multiparametric_panel(con, settings, cutoff_date=cutoff_date)
        where_eq = (
            f"WHERE CAST(time_utc AS DATE) <= DATE '{cutoff_date.isoformat()}'"
            if cutoff_date
            else ""
        )
        df_eq = con.sql(
            f"""
            SELECT event_id, time_utc, latitude, longitude, depth_km, magnitude, mag_type, place
            FROM {tbl_eq}
            {where_eq}
            ORDER BY time_utc
            """
        ).pl()

    logger.info("Paso 2/4: Construyendo los 3 índices causales (Estricto v2, Exploratorio, Mixto)...")
    df_comp = build_composite_indices(df_panel, cfg)

    logger.info("Paso 3/4: Calibrando percentiles, ganancias y tabla multi-horizonte...")
    df_daily, df_horizon_cal, targets_map = calibrate_composite_scores(df_comp, df_eq, settings)

    df_molchan: pl.DataFrame | None = None
    if not skip_molchan:
        eval_horizons = (
            list(cfg.calibration_horizons_days) if all_horizons else [cfg.default_horizon_days]
        )
        total_jobs = len(cfg.target_min_magnitudes) * len(eval_horizons) * len(INDEX_SPECS)
        logger.info(
            "Paso 4/4: Evaluando Molchan + IAAFT (%d surrogates | %d combinaciones)...",
            surr_n,
            total_jobs,
        )

        molchan_rows: list[dict[str, object]] = []
        now_ts = datetime.now(UTC).replace(tzinfo=None)
        job_idx = 0

        for min_mag in cfg.target_min_magnitudes:
            for h in eval_horizons:
                df_t_daily = targets_map[(float(min_mag), int(h))]
                ev_mask = df_t_daily["is_target_event_day"].to_numpy().astype(bool)
                y_h = df_t_daily["target_in_horizon"].to_numpy().astype(np.int8)

                for idx_offset, (idx_name, score_col, pct_col) in enumerate(INDEX_SPECS):
                    job_idx += 1
                    logger.info(
                        "  [%d/%d] Evaluando '%s' | Mw >= %.1f | H=%dd...",
                        job_idx,
                        total_jobs,
                        idx_name,
                        min_mag,
                        h,
                    )
                    scores_arr = df_daily[score_col].cast(pl.Float64).to_numpy()
                    pct_arr = df_daily[pct_col].cast(pl.Float64).to_numpy()

                    m_res = evaluate_molchan_with_colored_noise(
                        model_name=idx_name,
                        scores=scores_arr,
                        event_day_mask=ev_mask,
                        horizon_days=h,
                        n_surrogates=surr_n,
                        iaaft_max_iter=cfg.molchan_iaaft_max_iter,
                        tau_grid_size=cfg.molchan_tau_grid_size,
                        random_seed=cfg.random_seed + int(min_mag * 100) + h * 10 + idx_offset,
                    )
                    alert_m = compute_alert_metrics(
                        pct_values=pct_arr,
                        y_in_horizon=y_h,
                        event_day_mask=ev_mask,
                        horizon_days=h,
                        threshold_pct=cfg.default_alert_pct,
                    )
                    logger.info(
                        "  [%d/%d] '%s' -> ASS=%.4f (p95=%.4f) | p=%.4f | FA/año=%.2f",
                        job_idx,
                        total_jobs,
                        idx_name,
                        m_res.area_skill_score,
                        m_res.surrogate_ass_p95,
                        m_res.p_value_colored,
                        float(alert_m["false_alarms_per_yr"]),
                    )
                    molchan_rows.append(
                        {
                            "index_name": idx_name,
                            "target_min_mag": float(min_mag),
                            "horizon_days": int(h),
                            "n_eval_days": int(m_res.n_eval_days),
                            "n_target_events": int(m_res.n_target_events),
                            "molchan_auc": round(float(m_res.area_under_curve), 4),
                            "area_skill_score": round(float(m_res.area_skill_score), 4),
                            "p_value_colored": round(float(m_res.p_value_colored), 4),
                            "surr_ass_mean": round(float(m_res.surrogate_ass_mean), 4),
                            "surr_ass_p95": round(float(m_res.surrogate_ass_p95), 4),
                            "alert_pct_threshold": float(cfg.default_alert_pct),
                            "alert_time_frac": alert_m["alert_time_frac"],
                            "hit_rate_at_thr": alert_m["hit_rate"],
                            "prob_gain_at_thr": alert_m["prob_gain"],
                            "false_alarms_per_yr": alert_m["false_alarms_per_yr"],
                            "n_surrogates": int(surr_n),
                            "created_at": now_ts,
                        }
                    )

        df_molchan = pl.DataFrame(molchan_rows)
    else:
        logger.info("Paso 4/4: Evaluación Molchan omitida (--skip-molchan).")

    logger.info("Persistiendo tablas en DuckDB...")
    with duckdb.connect(str(settings.storage.duckdb_path)) as con:
        _persist_table_with_pk(
            con,
            df_daily,
            tbl_daily,
            pk_cols=("obs_date",),
            order_by=("obs_date",),
        )
        _persist_table_with_pk(
            con,
            df_horizon_cal,
            tbl_cal,
            pk_cols=("index_name", "target_min_mag", "horizon_days", "alert_pct_threshold"),
            order_by=("index_name", "target_min_mag", "horizon_days", "alert_pct_threshold"),
        )
        if df_molchan is not None:
            _persist_table_with_pk(
                con,
                df_molchan,
                tbl_molchan,
                pk_cols=("index_name", "target_min_mag", "horizon_days"),
                order_by=("target_min_mag", "horizon_days", "index_name"),
            )

    logger.info(
        "[OK] Persistencia lista: %s (%d filas), %s (%d filas)%s",
        tbl_daily,
        df_daily.height,
        tbl_cal,
        df_horizon_cal.height,
        f", {tbl_molchan} ({df_molchan.height} filas)" if df_molchan is not None else "",
    )
    return df_daily, df_horizon_cal, df_molchan


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline Fase 5 Paso 1: Motor de Cruce Multiparamétrico e Índice Estricto v2."
    )
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--surrogates", type=int, default=None)
    parser.add_argument("--skip-molchan", action="store_true")
    parser.add_argument("--all-horizons", action="store_true")
    args = parser.parse_args()

    run_composite_pipeline(
        cutoff_date=args.cutoff_date,
        n_surrogates=args.surrogates,
        skip_molchan=args.skip_molchan,
        all_horizons=args.all_horizons,
    )


if __name__ == "__main__":
    main()