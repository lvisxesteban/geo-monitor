"""Auditoría estadística y visual (Plotly HTML) de la limpieza geodésica (Fase 2)."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.config import Settings, load_settings


def compute_variance_report(con: duckdb.DuckDBPyConnection, cfg: Settings) -> pl.DataFrame:
    """Calcula RMS antes/después y reducción de varianza (%) por estación y componente."""
    table = cfg.storage.tables["gnss_residuals"]
    df = con.sql(f"SELECT * FROM {table} ORDER BY station_id, obs_date").pl()

    rows: list[dict] = []
    for (sta,), group in df.group_by("station_id", maintain_order=True):
        n_total = group.height
        n_out_h = int(group["is_outlier"].sum())

        stats: dict = {
            "station_id": sta,
            "n_days": n_total,
            "outlier_h_pct": round(100.0 * n_out_h / max(n_total, 1), 2),
        }

        for comp, raw_col, res_col, out_col in [
            ("e", "east_mm", "res_e", "is_outlier_e"),
            ("n", "north_mm", "res_n", "is_outlier_n"),
            ("u", "up_mm", "res_u", "is_outlier_u"),
        ]:
            clean = group.filter(~pl.col(out_col))
            y_raw = clean[raw_col].to_numpy()
            y_res = clean[res_col].to_numpy()

            rms_raw = float(np.sqrt(np.mean((y_raw - np.mean(y_raw)) ** 2)))
            rms_res = float(np.sqrt(np.mean(y_res**2)))
            var_red = 100.0 * (1.0 - (rms_res**2) / max(rms_raw**2, 1e-9))

            stats[f"rms_{comp}_raw"] = round(rms_raw, 1)
            stats[f"rms_{comp}_res"] = round(rms_res, 2)
            stats[f"var_red_{comp}_pct"] = round(var_red, 2)

        rows.append(stats)

    return pl.DataFrame(rows).sort("rms_e_res")


def plot_station_diagnostics(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    cfg: Settings,
    out_dir: Path,
) -> Path:
    """Genera un HTML interactivo con serie cruda vs. modelo, steps y residuos por componente."""
    df = con.sql(
        f"""
        SELECT * FROM {cfg.storage.tables['gnss_residuals']}
        WHERE station_id = '{station_id}'
        ORDER BY obs_date
        """
    ).pl()

    df_steps = con.sql(
        f"""
        SELECT step_date, step_type, magnitude, distance_km
        FROM {cfg.storage.tables['gnss_steps']}
        WHERE station_id = '{station_id}'
        ORDER BY step_date
        """
    ).pl()

    fig = make_subplots(
        rows=3,
        cols=2,
        shared_xaxes=True,
        vertical_spacing=0.07,
        horizontal_spacing=0.06,
        subplot_titles=(
            f"{station_id} — East: Observado vs. Modelo (mm)",
            f"{station_id} — East: Residuo Limpio (mm)",
            f"{station_id} — North: Observado vs. Modelo (mm)",
            f"{station_id} — North: Residuo Limpio (mm)",
            f"{station_id} — Up: Observado vs. Modelo (mm)",
            f"{station_id} — Up: Residuo Limpio (mm)",
        ),
    )

    dates = df["obs_date"].to_list()
    comp_defs = [
        (1, "east_mm", "model_e_mm", "res_e", "is_outlier_e", "#1f77b4"),
        (2, "north_mm", "model_n_mm", "res_n", "is_outlier_n", "#2ca02c"),
        (3, "up_mm", "model_u_mm", "res_u", "is_outlier_u", "#9467bd"),
    ]

    for row_idx, raw_col, mod_col, res_col, out_col, color in comp_defs:
        mask_out = df[out_col].to_numpy()
        mask_ok = ~mask_out

        # Centrar respecto al primer valor para lectura visual limpia en mm
        offset = float(df[raw_col][0])
        y_raw = df[raw_col].to_numpy() - offset
        y_mod = df[mod_col].to_numpy() - offset
        y_res = df[res_col].to_numpy()

        dates_ok = [d for d, m in zip(dates, mask_ok, strict=False) if m]
        dates_out = [d for d, m in zip(dates, mask_out, strict=False) if m]

        # Columna 1: Serie observada vs Modelo
        fig.add_trace(
            go.Scattergl(
                x=dates_ok,
                y=y_raw[mask_ok],
                mode="markers",
                marker={"size": 2.5, "color": color, "opacity": 0.45},
                name="Observado",
                showlegend=(row_idx == 1),
            ),
            row=row_idx,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=dates,
                y=y_mod,
                mode="lines",
                line={"color": "#111111", "width": 1.6},
                name="Modelo Bevis & Brown",
                showlegend=(row_idx == 1),
            ),
            row=row_idx,
            col=1,
        )
        if dates_out:
            fig.add_trace(
                go.Scattergl(
                    x=dates_out,
                    y=y_raw[mask_out],
                    mode="markers",
                    marker={"size": 4, "color": "#d62728", "symbol": "x"},
                    name="Outlier",
                    showlegend=(row_idx == 1),
                ),
                row=row_idx,
                col=1,
            )

        # Columna 2: Residuos limpios
        fig.add_trace(
            go.Scattergl(
                x=dates_ok,
                y=y_res[mask_ok],
                mode="markers",
                marker={"size": 2.5, "color": color, "opacity": 0.65},
                name="Residuo limpio",
                showlegend=False,
            ),
            row=row_idx,
            col=2,
        )
        fig.add_hline(y=0.0, line_dash="dash", line_color="gray", line_width=1, row=row_idx, col=2)

    # Marcar steps relevantes (equipos y sismos >= Mw 6.5 para no saturar visualmente)
    if not df_steps.is_empty():
        d_min, d_max = df["obs_date"].min(), df["obs_date"].max()
        for row in df_steps.to_dicts():
            s_date = row["step_date"]
            if not (d_min <= s_date <= d_max):
                continue
            is_equip = row["step_type"] == "equipment"
            is_big_eq = (row["step_type"] == "earthquake") and (row["magnitude"] or 0.0) >= 6.5
            if not (is_equip or is_big_eq):
                continue

            line_color = "rgba(255, 127, 14, 0.7)" if is_equip else "rgba(214, 39, 40, 0.45)"
            line_dash = "dot" if is_equip else "dash"
            for r in (1, 2, 3):
                fig.add_vline(x=s_date, line_width=1, line_dash=line_dash, line_color=line_color, row=r, col=1)

    fig.update_layout(
        title=f"Diagnóstico Geodésico Fase 2 — Estación {station_id} (Bevis & Brown WLS)",
        height=950,
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"diagnostico_{station_id}.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def run_audit(stations: list[str] | None = None, export_csv: Path | None = None) -> None:
    cfg = load_settings()
    target_plots = stations or cfg.preprocessing.audit_stations

    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df_report = compute_variance_report(con, cfg)

        pl.Config.set_tbl_rows(30)
        pl.Config.set_tbl_cols(15)
        print("\n=== AUDITORÍA DE LIMPIEZA GEODÉSICA (FASE 2 — RMS EN MM) ===")
        print(df_report)

        if export_csv:
            export_csv.parent.mkdir(parents=True, exist_ok=True)
            df_report.write_csv(export_csv)
            print(f"\nReporte estadístico exportado a: {export_csv}")

        print("\nGenerando gráficos interactivos de diagnóstico...")
        for sta in target_plots:
            out_file = plot_station_diagnostics(con, sta, cfg, cfg.preprocessing.reports_dir)
            print(f"  [OK] {sta} -> {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría visual y estadística de Fase 2.")
    parser.add_argument("--stations", nargs="+", default=None, help="Lista de estaciones a graficar.")
    parser.add_argument("--csv", type=Path, default=None, help="Ruta opcional para exportar tabla RMS.")
    args = parser.parse_args()
    run_audit(stations=args.stations, export_csv=args.csv)