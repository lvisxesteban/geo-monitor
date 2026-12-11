"""Auditoría del Bloque D: cobertura, zoom Iquique 2014 y Molchan + IAAFT."""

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
from geo_monitor.config import load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

IQUIQUE_EVENT_DATE = date(2014, 4, 1)
IQUIQUE_FORESHOCK_DATE = date(2014, 3, 16)
SHALLOW_MAX_DEPTH_KM = 60.0
REPORTS_DIR = Path("data/reports/local_catalog")


def _export_audit_summary(df: pl.DataFrame, out_csv: Path) -> pl.DataFrame:
    """Exporta porcentaje de nulos y estadísticas descriptivas de `sig_local_catalog`."""
    rows: list[dict[str, object]] = []
    for col in [c for c in df.columns if c != "obs_date"]:
        arr = df[col].cast(pl.Float64).to_numpy()
        valid = arr[np.isfinite(arr)]
        null_pct = round(100.0 * (1.0 - valid.size / float(arr.size)), 2)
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

    df_summary = pl.DataFrame(rows)
    df_summary.write_csv(out_csv)
    return df_summary


def _export_iquique_zoom_html(df: pl.DataFrame, out_html: Path) -> None:
    """Genera gráfico Plotly HTML de b-value continuo y micro-sismicidad pre-Iquique 2014."""
    start_d = IQUIQUE_EVENT_DATE - timedelta(days=180)
    end_d = IQUIQUE_EVENT_DATE + timedelta(days=30)
    df_z = df.filter((pl.col("obs_date") >= start_d) & (pl.col("obs_date") <= end_d))
    dates = df_z["obs_date"].to_list()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. b-value Continuo (Aki-Utsu MLE): N=100, N=200 y Ventana 60d",
            "2. Anomalía de b-value Bajo (Z-score Causal Invertido <= t-1)",
            "3. Micro-sismicidad Local (30d): Tasa Z-score Somera (<=60 km) vs. Slab (70-150 km)",
        ),
    )

    # Panel 1: b-value crudo
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["bval_n100"].to_list(),
            name="bval_n100",
            line={"color": "#1f77b4", "width": 1.8},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["bval_n200"].to_list(),
            name="bval_n200",
            line={"color": "#2ca02c", "width": 1.6},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["bval_60d"].to_list(),
            name="bval_60d",
            line={"color": "#9467bd", "width": 1.3, "dash": "dot"},
        ),
        row=1,
        col=1,
    )

    # Panel 2: Z-score invertido (positivo = caída anómala de b)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["bval_low_zscore_n100"].to_list(),
            name="bval_low_zscore_n100",
            line={"color": "#d62728", "width": 1.8},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["bval_low_zscore_n200"].to_list(),
            name="bval_low_zscore_n200",
            line={"color": "#ff7f0e", "width": 1.5, "dash": "dash"},
        ),
        row=2,
        col=1,
    )

    # Panel 3: Micro-sismicidad somera vs slab
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["loc_shallow_rate_zscore_30d"].to_list(),
            name="loc_shallow_rate_zscore_30d",
            line={"color": "#e377c2", "width": 1.8},
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["loc_slab_rate_zscore_30d"].to_list(),
            name="loc_slab_rate_zscore_30d",
            line={"color": "#17becf", "width": 1.5},
        ),
        row=3,
        col=1,
    )

    for row_idx in (1, 2, 3):
        fig.add_vline(
            x=IQUIQUE_FORESHOCK_DATE.isoformat(),
            line_width=1.4,
            line_dash="dash",
            line_color="orange",
            row=row_idx,
            col=1,
        )
        fig.add_vline(
            x=IQUIQUE_EVENT_DATE.isoformat(),
            line_width=2.0,
            line_dash="solid",
            line_color="crimson",
            row=row_idx,
            col=1,
        )

    fig.update_layout(
        title=(
            "Bloque D (local_catalog) — Diagnóstico Pre-Iquique 2014 "
            "(Naranja: Foreshock Mw 6.7 16-Mar | Rojo: Mainshock Mw 8.2 01-Abr)"
        ),
        height=880,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.08},
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def run_audit(n_surrogates: int = 500) -> None:
    """Ejecuta auditoría descriptiva, zoom Iquique 2014 y Molchan + IAAFT."""
    settings = load_settings()
    table_name = settings.storage.tables.get("sig_local_catalog", "sig_local_catalog")
    horizon_d = settings.backtest.forecast_horizon_days

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(settings.storage.duckdb_path), read_only=True) as con:
        df_sig = con.sql(f"SELECT * FROM {table_name} ORDER BY obs_date").pl()
        df_eq = con.sql("SELECT * FROM earthquakes ORDER BY time_utc").pl()

    out_csv = REPORTS_DIR / "audit_local_catalog.csv"
    df_summary = _export_audit_summary(df_sig, out_csv)
    logger.info("[OK] Resumen exportado en: %s", out_csv)
    print("\n=== RESUMEN DESCRIPTIVO (sig_local_catalog) ===")
    with pl.Config(tbl_rows=40, tbl_cols=10):
        print(df_summary)

    out_html = REPORTS_DIR / "zoom_iquique_2014.html"
    _export_iquique_zoom_html(df_sig, out_html)
    logger.info("[OK] Zoom Iquique 2014 HTML: %s", out_html)

    signal_cols = [
        "bval_low_zscore_n100",
        "bval_low_zscore_n200",
        "bval_low_zscore_60d",
        "loc_rate_zscore_15d",
        "loc_rate_zscore_30d",
        "loc_log10_benioff_30d",
        "loc_shallow_rate_zscore_15d",
        "loc_shallow_rate_zscore_30d",
        "loc_shallow_log10_benioff_30d",
        "loc_slab_rate_zscore_30d",
    ]

    date_grid = df_sig.select("obs_date")
    molchan_rows: list[dict[str, object]] = []

    for min_mag in (6.0, 6.5):
        bt_cfg_shallow = settings.backtest.model_copy(
            update={
                "target_max_depth_km": SHALLOW_MAX_DEPTH_KM,
                "decluster_enabled": True,
            }
        )
        df_targets = extract_target_events(
            df_eq,
            bbox=settings.geography.bounding_box,
            cfg=bt_cfg_shallow,
            min_magnitude=min_mag,
        )
        df_tgt_daily = build_daily_targets(
            date_grid=date_grid,
            df_targets=df_targets,
            horizon_days=horizon_d,
        )
        event_mask = df_tgt_daily["is_target_event_day"].to_numpy().astype(bool)
        n_ev_total = int(np.sum(event_mask))

        logger.info(
            "Evaluando Molchan + IAAFT (%d surrogates) | Mw >= %.1f (N=%d) | H=%dd...",
            n_surrogates,
            min_mag,
            n_ev_total,
            horizon_d,
        )

        for idx, col in enumerate(signal_cols):
            logger.info(
                "  [%d/%d] Mw >= %.1f | Evaluando '%s'...",
                idx,
                len(signal_cols),
                min_mag,
                col,
            )
            scores_arr = df_sig[col].cast(pl.Float64).to_numpy()
            res = evaluate_molchan_with_colored_noise(
                model_name=col,
                scores=scores_arr,
                event_day_mask=event_mask,
                horizon_days=horizon_d,
                n_surrogates=n_surrogates,
                random_seed=settings.backtest.random_seed + int(min_mag * 10) + idx,
            )
            logger.info(
                "  [%d/%d] '%s' listo -> ASS=%.4f (p95=%.4f) | p-value=%.4f",
                idx,
                len(signal_cols),
                col,
                res.area_skill_score,
                res.surrogate_ass_p95,
                res.p_value_colored,
            )
            molchan_rows.append(
                {
                    "min_mag": min_mag,
                    "horizon_d": horizon_d,
                    "signal": col,
                    "n_days": res.n_eval_days,
                    "n_events": res.n_target_events,
                    "ass": round(res.area_skill_score, 4),
                    "surr_p95": round(res.surrogate_ass_p95, 4),
                    "p_value": round(res.p_value_colored, 4),
                }
            )

    df_molchan = pl.DataFrame(molchan_rows)
    out_molchan = REPORTS_DIR / "molchan_local_catalog.csv"
    df_molchan.write_csv(out_molchan)
    logger.info("[OK] Resultados Molchan exportados en: %s", out_molchan)
    print("\n=== PRUEBA DE HUMO MOLCHAN + IAAFT (Bloque D — local_catalog) ===")
    with pl.Config(tbl_rows=30, tbl_cols=10):
        print(df_molchan)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auditoría y prueba de humo Molchan + IAAFT del Bloque D."
    )
    parser.add_argument("--surrogates", type=int, default=500)
    args = parser.parse_args()
    run_audit(n_surrogates=args.surrogates)


if __name__ == "__main__":
    main()