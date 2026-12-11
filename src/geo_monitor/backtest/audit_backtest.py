"""Auditoría de cierre de Fase 4: Molchan, falsas alarmas, eventos capturados y zoom histórico."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.backtest.molchan import MolchanResult
from geo_monitor.backtest.pipeline import run_backtest_pipeline
from geo_monitor.config import Settings, load_settings


def evaluate_event_capture_table(
    df_scores: pl.DataFrame,
    df_targets: pl.DataFrame,
    horizon_days: int,
    pct_threshold: float,
) -> pl.DataFrame:
    """Evalúa qué eventos objetivo fueron capturados en los H días previos al sismo."""
    rows: list[dict] = []
    for ev in df_targets.to_dicts():
        ev_date: date = ev["event_date"]
        win_start = ev_date - timedelta(days=horizon_days)
        win_end = ev_date - timedelta(days=1)

        pre = df_scores.filter(
            (pl.col("obs_date") >= win_start) & (pl.col("obs_date") <= win_end)
        )
        if pre.is_empty():
            continue

        pct_vals = pre["pct_physical"].drop_nulls().drop_nans()
        gain_vals = pre["prob_gain_physical"].drop_nulls().drop_nans()
        if pct_vals.is_empty():
            continue

        max_pct = float(pct_vals.max())
        max_gain = float(gain_vals.max()) if not gain_vals.is_empty() else np.nan
        captured = max_pct >= pct_threshold

        rows.append(
            {
                "event_date": ev_date,
                "magnitude": round(float(ev["magnitude"]), 1),
                "depth_km": round(float(ev["depth_km"]), 1) if ev["depth_km"] is not None else None,
                "place": ev["place"],
                "max_pre_pct": round(max_pct, 1),
                "max_pre_gain": round(max_gain, 2) if np.isfinite(max_gain) else None,
                "captured": captured,
            }
        )

    return pl.DataFrame(rows)


def plot_molchan_diagram(
    molchan_results: dict[str, MolchanResult],
    out_dir: Path,
    min_mag: float,
    horizon_days: int,
) -> Path:
    """Genera el Diagrama de Molchan interactivo vs. banda de confianza IAAFT (ruido coloreado)."""
    fig = go.Figure()

    # Diagonal de azar puro
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[1, 0],
            mode="lines",
            name="Azar puro (ASS = 0.50)",
            line={"color": "gray", "dash": "dash", "width": 1.2},
        )
    )

    # Banda de confianza de ruido coloreado del modelo principal
    ref_res = molchan_results.get("physical_composite") or next(iter(molchan_results.values()))
    fig.add_trace(
        go.Scatter(
            x=ref_res.tau_grid.tolist(),
            y=ref_res.surrogate_nu_p95.tolist(),
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ref_res.tau_grid.tolist(),
            y=ref_res.surrogate_nu_p05.tolist(),
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(150, 150, 150, 0.25)",
            name="Banda 5%-95% Ruido Coloreado (IAAFT)",
        )
    )

    colors = {"physical_composite": "#d62728", "expanding_logreg": "#1f77b4"}
    for name, res in molchan_results.items():
        fig.add_trace(
            go.Scatter(
                x=res.tau.tolist(),
                y=res.nu.tolist(),
                mode="lines",
                name=f"{name} (ASS={res.area_skill_score:.3f}, p={res.p_value_colored:.4f})",
                line={"color": colors.get(name, "#2ca02c"), "width": 2.5},
            )
        )

    fig.update_layout(
        title=(
            f"Diagrama de Molchan — Norte Grande (Mw >= {min_mag:.1f}, H={horizon_days}d, "
            f"N={ref_res.n_target_events} eventos declustered)"
        ),
        xaxis_title="τ — Fracción de tiempo en alerta",
        yaxis_title="ν — Fracción de eventos no capturados (Miss Rate)",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
        template="plotly_white",
        height=650,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"molchan_diagram_m{min_mag:.1f}.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def plot_event_zoom(
    df_scores: pl.DataFrame,
    event_date: date,
    zoom_days: int,
    pct_threshold: float,
    out_dir: Path,
    label: str = "iquique_2014",
) -> Path:
    """Genera zoom interactivo de los N días previos a un evento clave."""
    start_d = event_date - timedelta(days=zoom_days)
    end_d = event_date + timedelta(days=15)
    sub = df_scores.filter((pl.col("obs_date") >= start_d) & (pl.col("obs_date") <= end_d))
    dates = sub["obs_date"].to_list()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. Índice Compuesto Físico vs. Sub-scores Causales (Geodésico y Sísmico)",
            f"2. Percentil Histórico Causal (umbral referencia p{pct_threshold:.0f})",
            "3. Factor de Ganancia Probabilística Causal (x tasa base)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["score_physical"].to_list(), name="Score Compuesto Físico",
            line={"color": "#d62728", "width": 2.2},
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["score_geodetic_causal"].to_list(), name="Sub-score Geodésico",
            line={"color": "#1f77b4", "dash": "dot"},
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["score_seismic_causal"].to_list(), name="Sub-score Sísmico",
            line={"color": "#9467bd", "dash": "dot"},
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["pct_physical"].to_list(), name="Percentil Histórico (%)",
            line={"color": "#ff7f0e", "width": 2.0},
        ),
        row=2, col=1,
    )
    fig.add_hline(y=pct_threshold, line_dash="dash", line_color="gray", row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["prob_gain_physical"].to_list(), name="Ganancia Probabilística (x)",
            line={"color": "#2ca02c", "width": 2.0},
        ),
        row=3, col=1,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=3, col=1)

    for r in (1, 2, 3):
        fig.add_vline(x=event_date, line_dash="dash", line_color="crimson", line_width=2.0, row=r, col=1)

    fig.update_layout(
        title=f"Zoom Pre-Sísmico ({zoom_days}d previos) — {label.upper()} ({event_date})",
        height=900,
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"zoom_{label}.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def run_audit(min_magnitude: float | None = None) -> None:
    cfg: Settings = load_settings()
    mag_cut = min_magnitude if min_magnitude is not None else cfg.backtest.target_min_magnitude
    out_dir = cfg.backtest.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df_scores, df_targets, molchan_results = run_backtest_pipeline(min_magnitude=mag_cut)

    print("\n=== RESUMEN DE BACKTESTING WALK-FORWARD Y MOLCHAN (FASE 4) ===")
    for name, res in molchan_results.items():
        print(
            f"- {name:20s} | Eventos={res.n_target_events:2d} | "
            f"ASS={res.area_skill_score:.4f} (Surr IAAFT p95={res.surrogate_ass_p95:.4f}) | "
            f"p-value={res.p_value_colored:.4f}"
        )

    df_capture = evaluate_event_capture_table(
        df_scores=df_scores,
        df_targets=df_targets,
        horizon_days=cfg.backtest.forecast_horizon_days,
        pct_threshold=cfg.backtest.alert_percentile_threshold,
    )
    pl.Config.set_tbl_rows(50)
    pl.Config.set_tbl_cols(10)
    print(f"\n=== EVENTOS OBJETIVO (Mw >= {mag_cut:.1f}) CAPTURADOS AL PERCENTIL {cfg.backtest.alert_percentile_threshold:.0f} ===")
    print(df_capture)

    csv_path = out_dir / f"event_capture_m{mag_cut:.1f}.csv"
    df_capture.write_csv(csv_path)

    molchan_html = plot_molchan_diagram(
        molchan_results=molchan_results,
        out_dir=out_dir,
        min_mag=mag_cut,
        horizon_days=cfg.backtest.forecast_horizon_days,
    )
    iq_html = plot_event_zoom(
        df_scores=df_scores,
        event_date=date.fromisoformat(cfg.backtest.iquique_event_date),
        zoom_days=cfg.backtest.key_events_zoom_days,
        pct_threshold=cfg.backtest.alert_percentile_threshold,
        out_dir=out_dir,
        label="iquique_2014",
    )

    print(f"\n[OK] CSV eventos exportado en: {csv_path}")
    print(f"[OK] Diagrama de Molchan HTML: {molchan_html}")
    print(f"[OK] Zoom Iquique 2014 HTML:   {iq_html}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría de cierre de Fase 4.")
    parser.add_argument("--min-mag", type=float, default=None, help="Magnitud mínima objetivo (ej. 6.0 o 6.5).")
    args = parser.parse_args()
    run_audit(min_magnitude=args.min_mag)