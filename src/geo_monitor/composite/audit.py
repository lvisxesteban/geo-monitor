"""Auditoría comparativa v2 vs v1, descriptivas, estado actual y zoom Iquique 2014."""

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
from geo_monitor.backtest.targets import build_daily_targets
from geo_monitor.composite.calibration import compute_alert_metrics, extract_shallow_targets
from geo_monitor.config import CompositeConfig, load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _build_descriptive_audit(df_daily: pl.DataFrame) -> pl.DataFrame:
    """Calcula cobertura, nulos, cuantiles y último valor disponible por columna."""
    rows: list[dict[str, object]] = []
    n_total = max(df_daily.height, 1)
    last_row = df_daily.tail(1).to_dicts()[0] if df_daily.height > 0 else {}

    for col in [c for c in df_daily.columns if c != "obs_date"]:
        arr = df_daily[col].cast(pl.Float64).to_numpy()
        fin = arr[np.isfinite(arr)]
        null_pct = round(100.0 * (1.0 - fin.size / n_total), 2)
        last_val = last_row.get(col)
        last_f = (
            round(float(last_val), 4)
            if (last_val is not None and np.isfinite(float(last_val)))
            else None
        )
        if fin.size == 0:
            rows.append(
                {
                    "column": col,
                    "valid_days": 0,
                    "null_pct": null_pct,
                    "mean": None,
                    "std": None,
                    "p5": None,
                    "p50": None,
                    "p95": None,
                    "max": None,
                    "latest_value": last_f,
                }
            )
            continue

        p5, p50, p95 = np.percentile(fin, [5, 50, 95])
        rows.append(
            {
                "column": col,
                "valid_days": int(fin.size),
                "null_pct": null_pct,
                "mean": round(float(np.mean(fin)), 4),
                "std": round(float(np.std(fin)), 4),
                "p5": round(float(p5), 4),
                "p50": round(float(p50), 4),
                "p95": round(float(p95), 4),
                "max": round(float(np.max(fin)), 4),
                "latest_value": last_f,
            }
        )

    return pl.DataFrame(rows)


def _export_iquique_zoom_html(
    df_daily: pl.DataFrame,
    df_v1: pl.DataFrame | None,
    cfg: CompositeConfig,
    out_html: Path,
) -> None:
    """Genera Plotly HTML de los 3 índices + descomposición por dominio pre-Iquique 2014."""
    ev_date = date.fromisoformat(cfg.iquique_event_date)
    fore_date = date.fromisoformat(cfg.iquique_foreshock_date)
    start_d = ev_date - timedelta(days=cfg.iquique_pre_days)
    end_d = ev_date + timedelta(days=cfg.iquique_post_days)

    sub = df_daily.filter(
        (pl.col("obs_date") >= start_d) & (pl.col("obs_date") <= end_d)
    ).sort("obs_date")
    if sub.is_empty():
        logger.warning("Sin datos en ventana Iquique 2014 (%s -> %s).", start_d, end_d)
        return

    if df_v1 is not None and not df_v1.is_empty():
        sub = sub.join(
            df_v1.select("obs_date", "score_physical", "pct_physical"),
            on="obs_date",
            how="left",
        )

    dates = sub["obs_date"].to_list()
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. Índices Compuestos v2 (Estricto, Mixto, Exploratorio) vs. Baseline v1",
            "2. Percentil Histórico Causal (<= t-1) y Coherencia Inter-Dominio",
            "3. Descomposición Causal por Dominio Físico (Z-score winsorizado)",
        ),
    )

    # Panel 1: Scores
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["score_strict"].to_list(),
            name="score_strict (v2)",
            line={"color": "#d62728", "width": 2.4},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["score_mixed"].to_list(),
            name="score_mixed (v2)",
            line={"color": "#1f77b4", "width": 1.8},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["score_exploratory"].to_list(),
            name="score_exploratory (v2)",
            line={"color": "#9467bd", "width": 1.4, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    if "score_physical" in sub.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sub["score_physical"].to_list(),
                name="score_physical (Fase 4 v1)",
                line={"color": "#7f7f7f", "width": 1.4, "dash": "dash"},
            ),
            row=1,
            col=1,
        )

    # Panel 2: Percentiles y coherencia (escalada a 0-100 para lectura conjunta)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["pct_strict"].to_list(),
            name="pct_strict (%)",
            line={"color": "#d62728", "width": 2.2},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["pct_mixed"].to_list(),
            name="pct_mixed (%)",
            line={"color": "#1f77b4", "width": 1.6},
        ),
        row=2,
        col=1,
    )
    coh_pct = (sub["domain_coherence"] * 100.0).to_list()
    fig.add_trace(
        go.Bar(
            x=dates,
            y=coh_pct,
            name="domain_coherence (%)",
            marker={"color": "rgba(255, 127, 14, 0.28)"},
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=cfg.default_alert_pct, line_dash="dash", line_color="crimson", row=2, col=1)

    # Panel 3: Dominios individuales
    domain_traces = [
        ("dom_geodesy_z", "Geodesia & Tensor 2D (40%)", "#2ca02c"),
        ("dom_local_seis_z", "Micro-sismicidad Somera (35%)", "#e377c2"),
        ("dom_nonlinear_z", "Dinámica No Lineal (25%)", "#ff7f0e"),
        ("dom_exploratory_z", "Exploratorio / Contexto", "#17becf"),
    ]
    for col, label, color in domain_traces:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sub[col].to_list(),
                name=label,
                line={"color": color, "width": 1.7},
            ),
            row=3,
            col=1,
        )
    fig.add_hline(
        y=cfg.coherence_sigma_threshold,
        line_dash="dot",
        line_color="gray",
        row=3,
        col=1,
    )

    for row_idx in (1, 2, 3):
        fig.add_vline(
            x=fore_date.isoformat(),
            line_width=1.4,
            line_dash="dash",
            line_color="orange",
            row=row_idx,
            col=1,
        )
        fig.add_vline(
            x=ev_date.isoformat(),
            line_width=2.0,
            line_dash="solid",
            line_color="crimson",
            row=row_idx,
            col=1,
        )

    fig.update_layout(
        title=(
            "Fase 5 — Índice Estricto v2 vs. Baseline v1 | Zoom Pre-Iquique 2014 "
            "(Naranja: Foreshock Mw 6.7 16-Mar | Rojo: Mainshock Mw 8.2 01-Abr)"
        ),
        height=960,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.07},
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def run_audit(n_surrogates: int | None = None) -> None:
    """Ejecuta auditoría comparativa v2 vs v1, descriptivas y zoom Iquique 2014."""
    settings = load_settings()
    cfg = settings.composite
    surr_n = n_surrogates if n_surrogates is not None else cfg.molchan_n_surrogates
    reports_dir = cfg.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    tbl_daily = settings.storage.tables.get("composite_daily_scores", "composite_daily_scores")
    tbl_cal = settings.storage.tables.get("composite_horizon_cal", "composite_horizon_cal")
    tbl_molchan = settings.storage.tables.get("composite_molchan", "composite_molchan")
    tbl_v1 = settings.storage.tables.get("daily_scores", "daily_scores")
    tbl_eq = settings.storage.tables.get("earthquakes", "earthquakes")

    with duckdb.connect(str(settings.storage.duckdb_path), read_only=True) as con:
        existing = set(con.sql("SHOW TABLES").pl()["name"].to_list())
        if tbl_daily not in existing:
            raise RuntimeError(
                f"Tabla '{tbl_daily}' no encontrada. Ejecuta primero geo_monitor.composite.pipeline."
            )

        df_daily = con.sql(f"SELECT * FROM {tbl_daily} ORDER BY obs_date").pl()
        df_cal = (
            con.sql(f"SELECT * FROM {tbl_cal} ORDER BY index_name, target_min_mag, horizon_days").pl()
            if tbl_cal in existing
            else None
        )
        df_mol_v2 = (
            con.sql(f"SELECT * FROM {tbl_molchan} ORDER BY target_min_mag, horizon_days, index_name").pl()
            if tbl_molchan in existing
            else None
        )
        df_v1 = (
            con.sql(
                f"SELECT obs_date, score_physical, pct_physical FROM {tbl_v1} ORDER BY obs_date"
            ).pl()
            if tbl_v1 in existing
            else None
        )
        df_eq = con.sql(
            f"""
            SELECT event_id, time_utc, latitude, longitude, depth_km, magnitude, mag_type, place
            FROM {tbl_eq}
            ORDER BY time_utc
            """
        ).pl()

    # 1. Auditoría descriptiva y estado al último día
    df_desc = _build_descriptive_audit(df_daily)
    audit_csv = reports_dir / "audit_composite.csv"
    df_desc.write_csv(audit_csv)
    logger.info("[OK] Auditoría descriptiva exportada: %s", audit_csv)

    # 2. Zoom interactivo Iquique 2014
    zoom_html = reports_dir / "zoom_iquique_2014.html"
    _export_iquique_zoom_html(df_daily, df_v1, cfg, zoom_html)
    logger.info("[OK] Zoom Iquique 2014 HTML: %s", zoom_html)

    # 3. Tabla comparativa Molchan + IAAFT: v2 (3 índices) vs. Fase 4 v1 (score_physical)
    comp_rows: list[dict[str, object]] = []
    if df_mol_v2 is not None and not df_mol_v2.is_empty():
        for row in df_mol_v2.to_dicts():
            comp_rows.append(
                {
                    "version": "v2",
                    "model_name": row["index_name"],
                    "target_min_mag": row["target_min_mag"],
                    "horizon_days": row["horizon_days"],
                    "n_eval_days": row["n_eval_days"],
                    "n_target_events": row["n_target_events"],
                    "area_skill_score": row["area_skill_score"],
                    "surr_ass_p95": row["surr_ass_p95"],
                    "p_value_colored": row["p_value_colored"],
                    "alert_time_frac": row["alert_time_frac"],
                    "hit_rate_at_thr": row["hit_rate_at_thr"],
                    "prob_gain_at_thr": row["prob_gain_at_thr"],
                    "false_alarms_per_yr": row["false_alarms_per_yr"],
                }
            )

    if df_v1 is not None and not df_v1.is_empty():
        # Alinear v1 exactamente a la grilla de v2 para comparación justa
        df_v1_aligned = df_daily.select("obs_date").join(df_v1, on="obs_date", how="left")
        scores_v1 = df_v1_aligned["score_physical"].cast(pl.Float64).to_numpy()
        pct_v1 = df_v1_aligned["pct_physical"].cast(pl.Float64).to_numpy()
        h = cfg.default_horizon_days

        for min_mag in cfg.target_min_magnitudes:
            df_targets = extract_shallow_targets(df_eq, settings, min_magnitude=min_mag)
            df_t_daily = build_daily_targets(
                date_grid=df_v1_aligned.select("obs_date"),
                df_targets=df_targets,
                horizon_days=h,
            )
            ev_mask = df_t_daily["is_target_event_day"].to_numpy().astype(bool)
            y_h = df_t_daily["target_in_horizon"].to_numpy().astype(np.int8)

            logger.info(
                "Evaluando Baseline Fase 4 v1 ('score_physical') | Mw >= %.1f | H=%dd (%d surrogates)...",
                min_mag,
                h,
                surr_n,
            )
            m_v1 = evaluate_molchan_with_colored_noise(
                model_name="v1_score_physical",
                scores=scores_v1,
                event_day_mask=ev_mask,
                horizon_days=h,
                n_surrogates=surr_n,
                iaaft_max_iter=cfg.molchan_iaaft_max_iter,
                tau_grid_size=cfg.molchan_tau_grid_size,
                random_seed=cfg.random_seed + int(min_mag * 100) + 99,
            )
            alert_v1 = compute_alert_metrics(
                pct_values=pct_v1,
                y_in_horizon=y_h,
                event_day_mask=ev_mask,
                horizon_days=h,
                threshold_pct=cfg.default_alert_pct,
            )
            comp_rows.append(
                {
                    "version": "v1_baseline",
                    "model_name": "score_physical",
                    "target_min_mag": float(min_mag),
                    "horizon_days": int(h),
                    "n_eval_days": int(m_v1.n_eval_days),
                    "n_target_events": int(m_v1.n_target_events),
                    "area_skill_score": round(float(m_v1.area_skill_score), 4),
                    "surr_ass_p95": round(float(m_v1.surrogate_ass_p95), 4),
                    "p_value_colored": round(float(m_v1.p_value_colored), 4),
                    "alert_time_frac": alert_v1["alert_time_frac"],
                    "hit_rate_at_thr": alert_v1["hit_rate"],
                    "prob_gain_at_thr": alert_v1["prob_gain"],
                    "false_alarms_per_yr": alert_v1["false_alarms_per_yr"],
                }
            )

    df_comp_molchan = pl.DataFrame(comp_rows).sort(
        ["target_min_mag", "horizon_days", "area_skill_score"],
        descending=[False, False, True],
    )
    molchan_csv = reports_dir / "molchan_composite.csv"
    df_comp_molchan.write_csv(molchan_csv)
    logger.info("[OK] Comparativa Molchan exportada: %s", molchan_csv)

    # 4. Impresión consolidada en consola
    with pl.Config(tbl_rows=40, tbl_cols=16, tbl_width_chars=160):
        print("\n=== COMPARATIVA MOLCHAN + IAAFT: ÍNDICE ESTRICTO v2 VS. BASELINE v1 ===")
        print(df_comp_molchan)

        if df_cal is not None:
            print(
                f"\n=== CALIBRACIÓN MULTI-HORIZONTE (strict | umbral p>={cfg.default_alert_pct:.0f}%) ==="
            )
            print(
                df_cal.filter(
                    (pl.col("index_name") == "strict")
                    & (pl.col("alert_pct_threshold") == cfg.default_alert_pct)
                ).sort(["target_min_mag", "horizon_days"])
            )

    def _fmt(val: object, spec: str) -> str:
            return format(float(val), spec) if val is not None else "N/A"
            
    last = df_daily.tail(1).to_dicts()[0]
    h_def = cfg.default_horizon_days
    print("\n=== ESTADO ACTUAL AL ÚLTIMO DÍA DISPONIBLE ===")
    print(f"  Fecha última         : {last['obs_date']}")
    print(
        f"  Índice Estricto v2   : score={last['score_strict']:.3f} | "
        f"percentil={last['pct_strict']:.1f}% | señales={last['strict_n_signals']} "
        f"({last['strict_n_domains']}/3 dominios)"
    )
    print(
        f"  Índice Mixto v2      : score={last['score_mixed']:.3f} | "
        f"percentil={last['pct_mixed']:.1f}% | coherencia={last['domain_coherence']:.2f}"
    )
    print(
        f"  Índice Exploratorio  : score={last['score_exploratory']:.3f} | "
        f"percentil={last['pct_exploratory']:.1f}%"
    )
    print(
        f"  Dominios (z causal)  : geodesy={last['dom_geodesy_z']:+.2f} | "
        f"local_seis={last['dom_local_seis_z']:+.2f} | "
        f"nonlinear={last['dom_nonlinear_z']:+.2f} | "
        f"exploratory={last['dom_exploratory_z']:+.2f}"
    )
    g60 = last.get(f"prob_gain_strict_{h_def}d_m60")
    g65 = last.get(f"prob_gain_strict_{h_def}d_m65")
    print(
        f"  Ganancia prob. ({h_def}d) : Mw>=6.0 -> {g60:.2f}x | Mw>=6.5 -> {g65:.2f}x"
        if (g60 is not None and g65 is not None)
        else f"  Ganancia prob. ({h_def}d) : Mw>=6.0 -> {g60} | Mw>=6.5 -> {g65}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoría comparativa Fase 5 Paso 1 (v2 vs v1).")
    parser.add_argument("--surrogates", type=int, default=None)
    args = parser.parse_args()
    run_audit(n_surrogates=args.surrogates)


if __name__ == "__main__":
    main()