"""Auditoría, diagnóstico Iquique 2014 y Molchan + IAAFT del Bloque C (external_forcing)."""

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.backtest import molchan as bt_molchan
from geo_monitor.backtest.targets import build_daily_targets, extract_target_events
from geo_monitor.config import load_settings

logger = logging.getLogger(__name__)

IQUIQUE_EVENT_DATE = date(2014, 4, 1)
IQUIQUE_FORESHOCK_DATE = date(2014, 3, 16)
SHALLOW_MAX_DEPTH_KM = 60.0


def _iaaft_surrogate(x: np.ndarray, rng: np.random.Generator, max_iter: int = 100) -> np.ndarray:
    """Genera un surrogate IAAFT preservando espectro de potencia y distribución marginal."""
    if hasattr(bt_molchan, "generate_iaaft_surrogate"):
        return bt_molchan.generate_iaaft_surrogate(x, rng=rng, max_iter=max_iter)

    n = x.size
    sorted_x = np.sort(x)
    amp_target = np.abs(np.fft.rfft(x))
    surr = rng.permutation(x)

    for _ in range(max_iter):
        fft_surr = np.fft.rfft(surr)
        phases = np.angle(fft_surr)
        spec_matched = np.fft.irfft(amp_target * np.exp(1j * phases), n=n)
        ranks = np.argsort(np.argsort(spec_matched))
        new_surr = sorted_x[ranks]
        if np.allclose(new_surr, surr, rtol=1e-6, atol=1e-8):
            return new_surr
        surr = new_surr
    return surr


def _compute_molchan_ass(scores: np.ndarray, targets: np.ndarray) -> float:
    """Calcula el Area Skill Score (1 - área bajo curva Molchan) sobre scores finitos."""
    n_events = int(np.sum(targets == 1))
    if n_events == 0 or scores.size == 0:
        return np.nan

    q_grid = np.linspace(0.0, 1.0, 201)
    thrs = np.unique(np.quantile(scores, q_grid))
    thrs = np.concatenate([[np.inf], thrs[::-1], [-np.inf]])

    taus = np.empty(thrs.size, dtype=np.float64)
    nus = np.empty(thrs.size, dtype=np.float64)
    ev_mask = targets == 1

    for i, thr in enumerate(thrs):
        alarm = scores >= thr
        taus[i] = float(np.mean(alarm))
        nus[i] = float(1.0 - np.mean(alarm[ev_mask]))

    order = np.argsort(taus)
    area = float(np.trapezoid(nus[order], taus[order]))
    return 1.0 - area


def _evaluate_signal_molchan_iaaft(
    scores: np.ndarray,
    targets: np.ndarray,
    n_surrogates: int = 500,
    seed: int = 42,
) -> tuple[float, float, float, int]:
    """Evalúa ASS observado y p-value contra surrogates IAAFT de ruido coloreado."""
    valid = np.isfinite(scores)
    s_val = scores[valid]
    t_val = targets[valid]
    n_days = int(s_val.size)

    if n_days < 365 or int(np.sum(t_val == 1)) == 0:
        return np.nan, np.nan, np.nan, n_days

    ass_obs = _compute_molchan_ass(s_val, t_val)
    rng = np.random.default_rng(seed)
    surr_ass = np.empty(n_surrogates, dtype=np.float64)

    for k in range(n_surrogates):
        s_surr = _iaaft_surrogate(s_val, rng=rng, max_iter=80)
        surr_ass[k] = _compute_molchan_ass(s_surr, t_val)

    surr_p95 = float(np.percentile(surr_ass, 95))
    p_value = float((1 + np.sum(surr_ass >= ass_obs)) / (n_surrogates + 1))
    return ass_obs, surr_p95, p_value, n_days


def _export_audit_summary(df: pl.DataFrame, out_csv: Path) -> pl.DataFrame:
    """Calcula y exporta estadísticas descriptivas y cobertura de sig_external_forcing."""
    rows: list[dict[str, object]] = []
    for col in [c for c in df.columns if c != "obs_date"]:
        arr = df[col].to_numpy().astype(np.float64)
        valid = arr[np.isfinite(arr)]
        null_pct = round(100.0 * (1.0 - valid.size / arr.size), 2)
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
    """Genera gráfico Plotly HTML de las 3 sub-señales en los 180 días previos a Iquique 2014."""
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
            "1. Mareas Terrestres Sólidas — Amplitud Diaria ΔCFS (kPa) y Z-score Causal",
            "2. Rotación Terrestre (IERS EOP) — ΔLOD 15d/30d Z-score Causal",
            "3. Carga Atmosférica (ERA5) — Caída Barométrica 3d/7d Z-score Causal",
        ),
    )

    # Panel 1: Mareas
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["tide_cfs_range_kpa"].to_list(),
            name="tide_cfs_range_kpa",
            line={"color": "#1f77b4", "width": 1.8},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["tide_cfs_range_zscore"].to_list(),
            name="tide_cfs_range_zscore",
            line={"color": "#ff7f0e", "width": 1.4, "dash": "dot"},
        ),
        row=1,
        col=1,
    )

    # Panel 2: EOP LOD
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["eop_lod_diff_15d_zscore"].to_list(),
            name="eop_lod_diff_15d_zscore",
            line={"color": "#2ca02c", "width": 1.8},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["eop_lod_diff_30d_zscore"].to_list(),
            name="eop_lod_diff_30d_zscore",
            line={"color": "#9467bd", "width": 1.4},
        ),
        row=2,
        col=1,
    )

    # Panel 3: Presión Barométrica
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["atmo_drop_3d_zscore"].to_list(),
            name="atmo_drop_3d_zscore",
            line={"color": "#d62728", "width": 1.6},
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_z["atmo_drop_7d_zscore"].to_list(),
            name="atmo_drop_7d_zscore",
            line={"color": "#8c564b", "width": 1.4, "dash": "dash"},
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
            "Bloque C (external_forcing) — Diagnóstico Pre-Iquique 2014 "
            "(Naranja: Foreshock Mw 6.7 16-Mar | Rojo: Mainshock Mw 8.2 01-Abr)"
        ),
        height=850,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.08},
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def run_audit(n_surrogates: int = 500) -> None:
    """Ejecuta auditoría completa, zoom Iquique 2014 y Molchan + IAAFT."""
    settings = load_settings()
    cfg = settings.signals.external_forcing
    table_name = settings.storage.tables.get(
        "sig_external_forcing", "sig_external_forcing"
    )
    reports_dir = Path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(settings.storage.duckdb_path), read_only=True) as con:
        df_sig = con.sql(f"SELECT * FROM {table_name} ORDER BY obs_date").pl()
        df_eq = con.sql("SELECT * FROM earthquakes ORDER BY time_utc").pl()

    out_csv = reports_dir / "audit_external_forcing.csv"
    df_summary = _export_audit_summary(df_sig, out_csv)
    logger.info("[OK] Resumen exportado en: %s", out_csv)
    print("\n=== RESUMEN DESCRIPTIVO (sig_external_forcing) ===")
    print(df_summary)

    out_html = reports_dir / "zoom_iquique_2014.html"
    _export_iquique_zoom_html(df_sig, out_html)
    logger.info("[OK] Zoom Iquique 2014 HTML: %s", out_html)

    # Configuración de señales por horizonte:
    # H=30d (estándar del proyecto) para las 3 familias; H=3d y H=7d para mareas y presión
    horizon_signals: dict[int, list[str]] = {
        30: [
            "tide_cfs_range_zscore",
            "tide_cfs_max_kpa",
            "eop_lod_diff_15d_zscore",
            "eop_lod_diff_30d_zscore",
            "atmo_drop_7d_zscore",
            "atmo_drop_15d_zscore",
        ],
        7: [
            "tide_cfs_range_zscore",
            "tide_cfs_rate_max_kpa_h",
            "atmo_drop_3d_zscore",
            "atmo_drop_7d_zscore",
        ],
        3: [
            "tide_cfs_range_zscore",
            "tide_cfs_max_kpa",
            "atmo_drop_3d_zscore",
            "atmo_press_range_zscore",
        ],
    }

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
        n_ev_total = df_targets.height

        for horizon_d, sig_cols in horizon_signals.items():
            logger.info(
                "Evaluando Molchan + IAAFT (%d surrogates) | Mw >= %.1f (N=%d) | H=%dd...",
                n_surrogates,
                min_mag,
                n_ev_total,
                horizon_d,
            )
            df_tgt_daily = build_daily_targets(
                date_grid=date_grid,
                df_targets=df_targets,
                horizon_days=horizon_d,
            )
            targets_arr = df_tgt_daily["target_in_horizon"].to_numpy().astype(np.int8)

            for idx, col in enumerate(sig_cols):
                scores_arr = df_sig[col].to_numpy().astype(np.float64)
                ass, surr_p95, p_val, n_days = _evaluate_signal_molchan_iaaft(
                    scores=scores_arr,
                    targets=targets_arr,
                    n_surrogates=n_surrogates,
                    seed=settings.backtest.random_seed + int(min_mag * 10) + horizon_d + idx,
                )
                molchan_rows.append(
                    {
                        "min_mag": min_mag,
                        "horizon_d": horizon_d,
                        "signal": col,
                        "n_days": n_days,
                        "n_events": n_ev_total,
                        "ass": round(ass, 4) if np.isfinite(ass) else None,
                        "surr_p95": round(surr_p95, 4) if np.isfinite(surr_p95) else None,
                        "p_value": round(p_val, 4) if np.isfinite(p_val) else None,
                        "backend": "molchan_horizon_iaaft",
                    }
                )

    df_molchan = pl.DataFrame(molchan_rows)
    out_molchan_csv = reports_dir / "molchan_external_forcing.csv"
    df_molchan.write_csv(out_molchan_csv)
    logger.info("[OK] Resultados Molchan exportados en: %s", out_molchan_csv)
    print("\n=== PRUEBA DE HUMO MOLCHAN + IAAFT (Bloque C) ===")
    with pl.Config(tbl_rows=50, tbl_cols=10):
        print(df_molchan)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Auditoría y prueba de humo Molchan + IAAFT del Bloque C."
    )
    parser.add_argument("--n-surrogates", type=int, default=500)
    args = parser.parse_args()
    run_audit(n_surrogates=args.n_surrogates)


if __name__ == "__main__":
    main()