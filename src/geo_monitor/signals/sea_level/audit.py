"""Entregable 5 (Bloque E): Auditoría, Zoom Iquique 2014 y Molchan + IAAFT (500 surrogates)."""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.backtest.molchan import evaluate_molchan_with_colored_noise
from geo_monitor.backtest.targets import build_daily_targets, extract_target_events
from geo_monitor.config import Settings, load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IQUIQUE_MAINSHOCK = date(2014, 4, 1)
IQUIQUE_FORESHOCK = date(2014, 3, 16)
SHALLOW_MAX_DEPTH_KM = 60.0


def load_sea_level_and_earthquakes(cfg: Settings) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Lee sig_sea_level y earthquakes desde DuckDB usando con.sql(...).pl()."""
    sl_table = cfg.storage.tables.get("sig_sea_level", "sig_sea_level")
    eq_table = cfg.storage.tables.get("earthquakes", "earthquakes")
    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df_sl = con.sql(f"SELECT * FROM {sl_table} ORDER BY obs_date").pl()
        df_eq = con.sql(f"SELECT * FROM {eq_table} ORDER BY time_utc").pl()
    return df_sl, df_eq


def export_descriptive_audit(df_sl: pl.DataFrame, out_csv: Path) -> pl.DataFrame:
    """Genera resumen de nulos y estadísticos descriptivos en audit_sea_level.csv."""
    rows: list[dict[str, object]] = []
    for col in df_sl.columns:
        if col == "obs_date":
            continue
        arr = df_sl[col].to_numpy().astype(np.float64)
        valid = arr[np.isfinite(arr)]
        null_pct = round(100.0 * (1.0 - valid.size / max(arr.size, 1)), 2)
        if valid.size == 0:
            rows.append(
                {
                    "feature": col,
                    "null_pct": null_pct,
                    "mean": None,
                    "std": None,
                    "p5": None,
                    "p50": None,
                    "p95": None,
                    "max": None,
                }
            )
            continue
        p5, p50, p95 = np.percentile(valid, [5, 50, 95])
        rows.append(
            {
                "feature": col,
                "null_pct": null_pct,
                "mean": round(float(np.mean(valid)), 4),
                "std": round(float(np.std(valid)), 4),
                "p5": round(float(p5), 4),
                "p50": round(float(p50), 4),
                "p95": round(float(p95), 4),
                "max": round(float(np.max(valid)), 4),
            }
        )

    df_audit = pl.DataFrame(rows)
    df_audit.write_csv(out_csv)
    logger.info("[OK] Auditoría descriptiva exportada en: %s", out_csv)
    return df_audit


def build_zoom_iquique_2014_html(df_sl: pl.DataFrame, out_html: Path) -> None:
    """Gráfico Plotly HTML: 180d previos + 30d post Iquique 2014 (salto co-sísmico)."""
    d_start = IQUIQUE_MAINSHOCK - timedelta(days=180)
    d_end = IQUIQUE_MAINSHOCK + timedelta(days=30)
    df_win = df_sl.filter(
        (pl.col("obs_date") >= d_start) & (pl.col("obs_date") <= d_end)
    )
    dates = df_win["obs_date"].to_list()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Nivel del Mar Limpio por Puerto (IB + Estacionalidad/ENSO causal, mm)",
            "Nivel del Mar Diferencial Arica − Antofagasta (Basculamiento Norte–Sur, mm)",
            "Anomalía Causal 30d (|Z-score| cambio 30d y Tasa Theil-Sen Z-score)",
        ),
    )

    if "rsl_arica_clean_mm" in df_win.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df_win["rsl_arica_clean_mm"].to_list(),
                name="Arica limpio (mm)",
                line={"color": "#1f77b4", "width": 1.8},
            ),
            row=1,
            col=1,
        )
    if "rsl_antofagasta_clean_mm" in df_win.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df_win["rsl_antofagasta_clean_mm"].to_list(),
                name="Antofagasta limpio (mm)",
                line={"color": "#ff7f0e", "width": 1.8},
            ),
            row=1,
            col=1,
        )

    if "rsl_diff_ari_ant_mm" in df_win.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df_win["rsl_diff_ari_ant_mm"].to_list(),
                name="Diff Arica − Antofagasta (mm)",
                line={"color": "#2ca02c", "width": 2.0},
            ),
            row=2,
            col=1,
        )

    if "rsl_diff_ari_ant_abs_zscore_30d" in df_win.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df_win["rsl_diff_ari_ant_abs_zscore_30d"].to_list(),
                name="|Z| cambio 30d (Diff Ari-Ant)",
                line={"color": "#d62728", "width": 1.8},
            ),
            row=3,
            col=1,
        )
    if "rsl_arica_rate_30d_zscore" in df_win.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df_win["rsl_arica_rate_30d_zscore"].to_list(),
                name="Z tasa Theil-Sen 30d (Arica)",
                line={"color": "#9467bd", "width": 1.5, "dash": "dot"},
            ),
            row=3,
            col=1,
        )

    for r in (1, 2, 3):
        fig.add_vline(
            x=IQUIQUE_FORESHOCK.isoformat(),
            line_width=1.3,
            line_dash="dash",
            line_color="orange",
            row=r,
            col=1,
        )
        fig.add_vline(
            x=IQUIQUE_MAINSHOCK.isoformat(),
            line_width=2.0,
            line_dash="solid",
            line_color="red",
            row=r,
            col=1,
        )

    fig.update_layout(
        title="Bloque E (sea_level) — Zoom Iquique 2014 (180d previos + 30d post-evento)",
        height=820,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    logger.info("[OK] Zoom Iquique 2014 HTML exportado en: %s", out_html)


def run_molchan_smoke_test(
    cfg: Settings,
    df_sl: pl.DataFrame,
    df_eq: pl.DataFrame,
    n_surrogates: int = 500,
) -> pl.DataFrame:
    """Prueba de humo Molchan + IAAFT contra eventos someros declustered (<= 60 km)."""
    horizon_days = cfg.backtest.forecast_horizon_days
    date_grid = df_sl.select("obs_date")

    candidate_signals: list[tuple[str, pl.Expr]] = [
        ("rsl_diff_ari_ant_abs_zscore_30d", pl.col("rsl_diff_ari_ant_abs_zscore_30d")),
        ("rsl_diff_ari_ant_rate_30d_abs_z", pl.col("rsl_diff_ari_ant_rate_30d_zscore").abs()),
        ("rsl_diff_ari_ant_rate_60d_abs_z", pl.col("rsl_diff_ari_ant_rate_60d_zscore").abs()),
        ("rsl_arica_abs_zscore_30d", pl.col("rsl_arica_abs_zscore_30d")),
        ("rsl_arica_rate_30d_abs_z", pl.col("rsl_arica_rate_30d_zscore").abs()),
        ("rsl_antofagasta_abs_zscore_30d", pl.col("rsl_antofagasta_abs_zscore_30d")),
        ("rsl_antofagasta_rate_30d_abs_z", pl.col("rsl_antofagasta_rate_30d_zscore").abs()),
    ]

    df_eval = df_sl.with_columns(
        [expr.alias(name) for name, expr in candidate_signals if name not in df_sl.columns]
    )

    results: list[dict[str, object]] = []
    for min_mag in (6.0, 6.5):
        bt_cfg_shallow = cfg.backtest.model_copy(
            update={
                "target_max_depth_km": SHALLOW_MAX_DEPTH_KM,
                "decluster_enabled": True,
            }
        )
        df_targets = extract_target_events(
            df_eq,
            bbox=cfg.geography.bounding_box,
            cfg=bt_cfg_shallow,
            min_magnitude=min_mag,
        )
        df_tgt_daily = build_daily_targets(
            date_grid=date_grid,
            df_targets=df_targets,
            horizon_days=horizon_days,
        )
        event_mask = df_tgt_daily["is_target_event_day"].to_numpy().astype(bool)
        n_events_total = int(np.sum(event_mask))

        logger.info(
            "Evaluando Molchan + IAAFT (%d surrogates) | Mw >= %.1f (N=%d) | H=%dd...",
            n_surrogates,
            min_mag,
            n_events_total,
            horizon_days,
        )

        for idx, (sig_name, _) in enumerate(candidate_signals, start=1):
            logger.info(
                "  [%d/%d] Mw >= %.1f | Evaluando '%s'...",
                idx,
                len(candidate_signals),
                min_mag,
                sig_name,
            )
            scores = df_eval[sig_name].cast(pl.Float64).to_numpy()
            res = evaluate_molchan_with_colored_noise(
                model_name=sig_name,
                scores=scores,
                event_day_mask=event_mask,
                horizon_days=horizon_days,
                n_surrogates=n_surrogates,
                random_seed=cfg.backtest.random_seed + int(min_mag * 10) + (idx - 1),
            )
            logger.info(
                "  [%d/%d] '%s' listo -> ASS=%.4f (p95=%.4f) | p-value=%.4f",
                idx,
                len(candidate_signals),
                sig_name,
                res.area_skill_score,
                res.surrogate_ass_p95,
                res.p_value_colored,
            )
            results.append(
                {
                    "min_mag": min_mag,
                    "horizon_d": horizon_days,
                    "signal": sig_name,
                    "n_days": res.n_eval_days,
                    "n_events": res.n_target_events,
                    "ass": round(res.area_skill_score, 4),
                    "surr_p95": round(res.surrogate_ass_p95, 4),
                    "p_value": round(res.p_value_colored, 4),
                }
            )

    return pl.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoría Bloque E: Nivel del Mar (sea_level).")
    parser.add_argument("--n-surrogates", type=int, default=500)
    args = parser.parse_args()

    cfg = load_settings()
    reports_dir = cfg.reports_dir / cfg.signals.sea_level.reports_subdir
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_sl, df_eq = load_sea_level_and_earthquakes(cfg)
    df_audit = export_descriptive_audit(df_sl, reports_dir / "audit_sea_level.csv")
    print("\n=== RESUMEN DESCRIPTIVO (sig_sea_level) ===")
    print(df_audit.head(15))

    build_zoom_iquique_2014_html(df_sl, reports_dir / "zoom_iquique_2014.html")

    df_molchan = run_molchan_smoke_test(
        cfg=cfg,
        df_sl=df_sl,
        df_eq=df_eq,
        n_surrogates=args.n_surrogates,
    )
    molchan_csv = reports_dir / "molchan_sea_level.csv"
    df_molchan.write_csv(molchan_csv)
    logger.info("[OK] Resultados Molchan exportados en: %s", molchan_csv)
    print("\n=== PRUEBA DE HUMO MOLCHAN + IAAFT (Bloque E) ===")
    print(df_molchan)


if __name__ == "__main__":
    main()