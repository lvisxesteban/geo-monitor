"""Auditoría estadística y visual (Plotly HTML) de Fase 3 (daily_features)."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import duckdb
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.config import Settings, load_settings


def summarize_features(df: pl.DataFrame) -> pl.DataFrame:
    """Genera tabla de nulos y estadísticas descriptivas por feature numérica."""
    rows: list[dict] = []
    n_total = df.height

    for col in df.columns:
        if col in {"obs_date", "processed_at"}:
            continue
        s = df[col]
        n_null = int(s.null_count()) + int(s.is_nan().sum()) if s.dtype.is_float() else int(s.null_count())
        clean = s.drop_nulls()
        if s.dtype.is_float():
            clean = clean.drop_nans()

        if clean.len() == 0:
            rows.append(
                {
                    "feature": col,
                    "null_pct": 100.0,
                    "mean": None,
                    "std": None,
                    "p50": None,
                    "p95": None,
                    "max": None,
                }
            )
            continue

        rows.append(
            {
                "feature": col,
                "null_pct": round(100.0 * n_null / max(n_total, 1), 2),
                "mean": round(float(clean.mean()), 3),
                "std": round(float(clean.std()), 3),
                "p50": round(float(clean.median()), 3),
                "p95": round(float(clean.quantile(0.95)), 3),
                "max": round(float(clean.max()), 3),
            }
        )

    return pl.DataFrame(rows)


def plot_iquique_2014_diagnostic(df: pl.DataFrame, cfg: Settings, out_dir: Path) -> Path:
    """Genera gráfico HTML interactivo de las features alrededor de Iquique 2014 (Mw 8.2)."""
    ev_date = date.fromisoformat(cfg.features.iquique_event_date)
    fore_date = date.fromisoformat(cfg.features.iquique_foreshock_date)
    start_d = ev_date - timedelta(days=cfg.features.iquique_pre_days)
    end_d = ev_date + timedelta(days=cfg.features.iquique_post_days)

    sub = df.filter((pl.col("obs_date") >= start_d) & (pl.col("obs_date") <= end_d)).sort("obs_date")
    dates = sub["obs_date"].to_list()

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}], [{"secondary_y": True}], [{}]],
        subplot_titles=(
            "1. Residuo East limpio de CME (mediana red, mm) y Fracción estaciones al Oeste",
            "2. Mann-Kendall Modificado Hamed & Rao (Z East 30d) y Score de Anomalía Geodésica",
            "3. Micro-sismicidad 15d: Z-score causal de tasa y Energía Benioff (log10)",
            "4. Gutenberg-Richter b-value (30d, Aki-Utsu ± Shi & Bolt)",
        ),
    )

    # Panel 1: East limpio + fracción Oeste
    fig.add_trace(
        go.Scatter(x=dates, y=sub["net_res_e_mm"].to_list(), name="East limpio CME (mm)", line={"color": "#1f77b4"}),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["frac_vel_west_e"].to_list(), name="Frac. vel. Oeste",
            line={"color": "#ff7f0e", "dash": "dot"},
        ),
        row=1, col=1, secondary_y=True,
    )

    # Panel 2: Hamed & Rao Z + Score geodésico
    fig.add_trace(
        go.Scatter(x=dates, y=sub["mk_z_e"].to_list(), name="Hamed-Rao Z (East)", line={"color": "#2ca02c"}),
        row=2, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["geodetic_anomaly_score"].to_list(), name="Score Geodésico",
            line={"color": "#d62728", "width": 2},
        ),
        row=2, col=1, secondary_y=True,
    )
    fig.add_hline(y=-1.96, line_dash="dash", line_color="gray", row=2, col=1, secondary_y=False)

    # Panel 3: Tasa z-score 15d + Benioff 15d
    fig.add_trace(
        go.Scatter(x=dates, y=sub["eq_rate_zscore_15d"].to_list(), name="Z-score tasa 15d", line={"color": "#9467bd"}),
        row=3, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=sub["eq_log10_benioff_15d"].to_list(), name="log10 Benioff 15d",
            line={"color": "#8c564b", "dash": "dot"},
        ),
        row=3, col=1, secondary_y=True,
    )

    # Panel 4: b-value 30d con banda +/- sigma
    b_vals = sub["eq_bvalue_30d"].to_numpy()
    b_errs = sub["eq_bvalue_err_30d"].to_numpy()
    fig.add_trace(
        go.Scatter(x=dates, y=b_vals.tolist(), name="b-value 30d", line={"color": "#17becf", "width": 2}),
        row=4, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=(b_vals + b_errs).tolist(), mode="lines",
            line={"width": 0}, showlegend=False, hoverinfo="skip",
        ),
        row=4, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=(b_vals - b_errs).tolist(), mode="lines",
            line={"width": 0}, fill="tonexty", fillcolor="rgba(23, 190, 207, 0.2)",
            name="±σ (Shi & Bolt)", hoverinfo="skip",
        ),
        row=4, col=1,
    )

    # Marcar precursor Mw 6.7 (16-mar-2014) y sismo principal Mw 8.2 (01-abr-2014)
    for r in (1, 2, 3, 4):
        fig.add_vline(x=fore_date, line_dash="dot", line_color="orange", line_width=1.5, row=r, col=1)
        fig.add_vline(x=ev_date, line_dash="dash", line_color="crimson", line_width=2.0, row=r, col=1)

    fig.update_layout(
        title="Diagnóstico Fase 3 — Ventana Iquique 2014 (Precursor Mw 6.7: 16-Mar | Principal Mw 8.2: 01-Abr)",
        height=1050,
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagnostico_iquique_2014.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def run_audit(export_csv: Path | None = None) -> None:
    cfg = load_settings()
    table_name = cfg.storage.tables.get("daily_features", "daily_features")

    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df = con.sql(f"SELECT * FROM {table_name} ORDER BY obs_date").pl()

    print("\n=== COBERTURA TABLA daily_features (FASE 3) ===")
    print(f"Rango: {df['obs_date'].min()} -> {df['obs_date'].max()} | Total días: {df.height} | Columnas: {df.width}")

    summary = summarize_features(df)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(10)
    print("\n=== ESTADÍSTICAS DESCRIPTIVAS Y NULOS ===")
    print(summary)

    # Tabla rápida de los últimos 20 días previos a Iquique 2014 (12-Mar al 01-Abr-2014)
    ev_date = date.fromisoformat(cfg.features.iquique_event_date)
    pre_df = (
        df.filter(
            (pl.col("obs_date") >= ev_date - timedelta(days=20))
            & (pl.col("obs_date") <= ev_date)
        )
        .select(
            "obs_date",
            "n_active_stations",
            "net_res_e_mm",
            "frac_vel_west_e",
            "mk_z_e",
            "pelt_recent_cp",
            "geodetic_anomaly_score",
            "eq_count_15d",
            "eq_rate_zscore_15d",
            "eq_bvalue_30d",
        )
    )
    print("\n=== VENTANA PRE-SÍSMICA IQUIQUE 2014 (20 DÍAS PREVIOS) ===")
    print(pre_df)

    if export_csv:
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.write_csv(export_csv)
        print(f"\nResumen exportado a: {export_csv}")

    html_path = plot_iquique_2014_diagnostic(df, cfg, cfg.features.reports_dir)
    print(f"\n[OK] Gráfico diagnóstico Iquique 2014 generado en: {html_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría estadística y visual de Fase 3.")
    parser.add_argument("--csv", type=Path, default=None, help="Ruta opcional para exportar resumen CSV.")
    args = parser.parse_args()
    run_audit(export_csv=args.csv)