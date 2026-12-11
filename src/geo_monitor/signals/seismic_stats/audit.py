"""Auditoría del Bloque B: estadísticas, zoom Iquique 2014 y Molchan + IAAFT."""

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.backtest.targets import build_daily_targets, extract_target_events
from geo_monitor.config import load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _iaaft_surrogate(x: np.ndarray, rng: np.random.Generator, n_iter: int = 30) -> np.ndarray:
    """Genera un surrogate IAAFT preservando distribución marginal y espectro de potencia."""
    n = x.size
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))

    surr = rng.permutation(x)
    for _ in range(n_iter):
        fft_s = np.fft.rfft(surr)
        phases = np.angle(fft_s)
        spec_matched = np.fft.irfft(target_amp * np.exp(1j * phases), n=n)
        ranks = np.argsort(np.argsort(spec_matched))
        surr = sorted_x[ranks]
    return surr


def _molchan_ass(signal: np.ndarray, target_in_h: np.ndarray) -> float:
    """Calcula el Area Skill Score (ASS = 1 - área bajo curva Molchan tau vs nu)."""
    n_pos = int(np.sum(target_in_h == 1))
    if n_pos == 0 or signal.size == 0:
        return np.nan

    thrs = np.unique(signal)
    if thrs.size > 250:
        thrs = np.quantile(signal, np.linspace(0.0, 1.0, 250))
    thrs = np.concatenate([[np.inf], thrs[::-1], [-np.inf]])

    taus = np.empty(thrs.size, dtype=np.float64)
    nus = np.empty(thrs.size, dtype=np.float64)

    for i, thr in enumerate(thrs):
        alarm = signal >= thr
        taus[i] = float(np.mean(alarm))
        hits = int(np.sum(alarm & (target_in_h == 1)))
        nus[i] = 1.0 - (hits / float(n_pos))

    order = np.argsort(taus)
    area = float(np.trapezoid(nus[order], taus[order]))
    return 1.0 - area


def evaluate_signal_molchan_iaaft(
    values: np.ndarray,
    target_in_h: np.ndarray,
    n_surrogates: int = 500,
    seed: int = 42,
) -> tuple[float, float, float, int]:
    """Evalúa ASS y p-value contra surrogates IAAFT de ruido coloreado."""
    valid = np.isfinite(values)
    sig = values[valid]
    tgt = target_in_h[valid]
    n_days = int(sig.size)

    obs_ass = _molchan_ass(sig, tgt)
    if not np.isfinite(obs_ass):
        return np.nan, np.nan, np.nan, n_days

    rng = np.random.default_rng(seed)
    surr_scores = np.empty(n_surrogates, dtype=np.float64)
    for k in range(n_surrogates):
        s_k = _iaaft_surrogate(sig, rng)
        surr_scores[k] = _molchan_ass(s_k, tgt)

    surr_p95 = float(np.percentile(surr_scores, 95))
    p_val = float((1 + np.sum(surr_scores >= obs_ass)) / float(n_surrogates + 1))
    return obs_ass, surr_p95, p_val, n_days


def build_summary_table(df: pl.DataFrame) -> pl.DataFrame:
    """Resumen descriptivo (nulos, media, std, cuantiles) de `sig_seismic_stats`."""
    rows = []
    for col in df.columns:
        if col == "obs_date":
            continue
        arr = df[col].cast(pl.Float64).to_numpy()
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / float(arr.size))
        if valid.size == 0:
            rows.append(
                {
                    "feature": col,
                    "null_pct": round(null_pct, 2),
                    "mean": np.nan,
                    "std": np.nan,
                    "p50": np.nan,
                    "p90": np.nan,
                    "p95": np.nan,
                    "max": np.nan,
                }
            )
            continue
        p50, p90, p95 = np.percentile(valid, [50, 90, 95])
        rows.append(
            {
                "feature": col,
                "null_pct": round(null_pct, 2),
                "mean": round(float(np.mean(valid)), 4),
                "std": round(float(np.std(valid)), 4),
                "p50": round(float(p50), 4),
                "p90": round(float(p90), 4),
                "p95": round(float(p95), 4),
                "max": round(float(np.max(valid)), 4),
            }
        )
    return pl.DataFrame(rows)


def export_iquique_zoom_html(df: pl.DataFrame, out_path: Path, frac_w: int) -> None:
    """Genera gráfico Plotly interactivo en la ventana previa al terremoto de Iquique 2014."""
    d_ev = date(2014, 4, 1)
    d_fs = date(2014, 3, 16)
    d_start = d_ev - timedelta(days=180)
    d_end = d_ev + timedelta(days=30)

    sub = df.filter((pl.col("obs_date") >= d_start) & (pl.col("obs_date") <= d_end))
    dates = sub["obs_date"].to_list()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. Nearest-Neighbor: Tasa de Fondo Z-score (30d) & Cluster Ratio (30d)",
            "2. Quietud Sísmica (LTA/STA Z-value, Fondo vs. Somero)",
            f"3. Dimensión Fractal Espacial Dc ({frac_w}d) y Z-score causal",
        ),
    )

    fig.add_trace(
        go.Scatter(x=dates, y=sub["nn_bg_rate_zscore_30d"], name="nn_bg_rate_zscore_30d"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["nn_cluster_ratio_30d"],
            name="nn_cluster_ratio_30d",
            line={"dash": "dot"},
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=dates, y=sub["quiesc_bg_z_30d"], name="quiesc_bg_z_30d"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=sub["quiesc_bg_z_60d"], name="quiesc_bg_z_60d"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["quiesc_shallow_z_30d"],
            name="quiesc_shallow_z_30d",
            line={"dash": "dot"},
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=dates, y=sub[f"fractal_dc_{frac_w}d"], name=f"fractal_dc_{frac_w}d"),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub[f"fractal_dc_zscore_{frac_w}d"],
            name=f"fractal_dc_zscore_{frac_w}d",
            line={"dash": "dot"},
        ),
        row=3,
        col=1,
    )

    for r in (1, 2, 3):
        fig.add_vline(x=d_fs.isoformat(), line_dash="dash", line_color="orange", row=r, col=1)
        fig.add_vline(x=d_ev.isoformat(), line_dash="solid", line_color="red", row=r, col=1)

    fig.update_layout(
        height=850,
        title="Bloque B (seismic_stats) — Ventana Pre-Sísmica Iquique 2014 (Mw 8.2)",
        template="plotly_white",
    )
    fig.write_html(str(out_path))

def export_recent_monitor_html(
    df: pl.DataFrame,
    df_eq: pl.DataFrame,
    out_path: Path,
    frac_w: int,
    lookback_days: int = 180,
) -> None:
    """Genera gráfico Plotly interactivo de los últimos N días hasta hoy."""
    d_max: date = df["obs_date"].max()
    d_start = d_max - timedelta(days=lookback_days)

    sub = df.filter(pl.col("obs_date") >= d_start).sort("obs_date")
    dates = sub["obs_date"].to_list()

    # Sismos destacados (Mw >= 5.5) en la ventana reciente para contexto visual
    eq_recent = (
        df_eq.with_columns(pl.col("time_utc").dt.date().alias("obs_date"))
        .filter((pl.col("obs_date") >= d_start) & (pl.col("magnitude") >= 5.5))
        .sort("time_utc")
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. Nearest-Neighbor: Cluster Ratio (30d) & Tasa de Fondo Z-score (30d)",
            "2. Quietud Sísmica de Fondo (quiesc_bg_z_30d / 60d)",
            f"3. Dimensión Fractal Espacial: -Dc Z-score ({frac_w}d, señal invertida) y Dc crudo",
        ),
    )

    fig.add_trace(
        go.Scatter(x=dates, y=sub["nn_cluster_ratio_30d"], name="nn_cluster_ratio_30d"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["nn_bg_rate_zscore_30d"],
            name="nn_bg_rate_zscore_30d",
            line={"dash": "dot"},
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=dates, y=sub["quiesc_bg_z_30d"], name="quiesc_bg_z_30d"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=sub["quiesc_bg_z_60d"], name="quiesc_bg_z_60d"),
        row=2,
        col=1,
    )

    neg_dc_z = (-sub[f"fractal_dc_zscore_{frac_w}d"]).to_list()
    fig.add_trace(
        go.Scatter(x=dates, y=neg_dc_z, name=f"neg_fractal_dc_zscore_{frac_w}d (↑ = colapso)"),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub[f"fractal_dc_{frac_w}d"],
            name=f"fractal_dc_{frac_w}d",
            line={"dash": "dot"},
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=1.65, line_dash="dash", line_color="gray", row=3, col=1)

    for row_ev in eq_recent.iter_rows(named=True):
        ev_d = row_ev["obs_date"].isoformat()
        mag = row_ev["magnitude"]
        color = "crimson" if mag >= 6.0 else "orange"
        for r in (1, 2, 3):
            fig.add_vline(x=ev_d, line_dash="dot", line_color=color, row=r, col=1)

    fig.update_layout(
        height=850,
        title=(
            f"Bloque B (seismic_stats) — Monitor al día de hoy "
            f"({d_start} a {d_max} | líneas: sismos Mw >= 5.5)"
        ),
        template="plotly_white",
    )
    fig.write_html(str(out_path))

def run_audit(n_surrogates: int = 500, only_plots: bool = False, lookback_days: int = 180) -> None:
    """Ejecuta auditoría completa de `sig_seismic_stats`."""
    settings = load_settings()
    cfg = settings.signals.seismic_stats
    db_path = settings.storage.duckdb_path
    #table_name = settings.storage.tables.sig_seismic_stats
    table_name = settings.storage.tables.get("sig_seismic_stats", "sig_seismic_stats")

    out_dir = Path("data/reports/seismic_stats")
    out_dir.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(db_path), read_only=True) as con:
        df_sig = con.sql(f"SELECT * FROM {table_name} ORDER BY obs_date").pl()
        df_eq = con.sql("SELECT * FROM earthquakes").pl()

    df_summary = build_summary_table(df_sig)
    summary_path = out_dir / "audit_seismic_stats.csv"
    df_summary.write_csv(summary_path)
    logger.info("[OK] Resumen exportado en: %s", summary_path)

    frac_w = cfg.fractal_window_days
    zoom_path = out_dir / "zoom_iquique_2014.html"
    export_iquique_zoom_html(df_sig, zoom_path, frac_w=frac_w)
    logger.info("[OK] Zoom Iquique 2014 HTML: %s", zoom_path)

    recent_path = out_dir / "monitor_hoy_seismic_stats.html"
    export_recent_monitor_html(
        df_sig, df_eq, recent_path, frac_w=frac_w, lookback_days=lookback_days
    )
    logger.info("[OK] Monitor a hoy HTML: %s", recent_path)

    if only_plots:
        return

    # Señales a evaluar en Molchan + IAAFT (con polaridad física orientada hacia arriba)
    signal_specs: list[tuple[str, np.ndarray]] = [
        ("nn_bg_rate_zscore_15d", df_sig["nn_bg_rate_zscore_15d"].to_numpy()),
        ("nn_bg_rate_zscore_30d", df_sig["nn_bg_rate_zscore_30d"].to_numpy()),
        ("nn_cluster_ratio_30d", df_sig["nn_cluster_ratio_30d"].to_numpy()),
        ("quiesc_bg_z_30d", df_sig["quiesc_bg_z_30d"].to_numpy()),
        ("quiesc_bg_z_60d", df_sig["quiesc_bg_z_60d"].to_numpy()),
        ("quiesc_bg_shallow_z_30d", df_sig["quiesc_bg_shallow_z_30d"].to_numpy()),
        ("quiesc_shallow_z_30d", df_sig["quiesc_shallow_z_30d"].to_numpy()),
        (f"neg_fractal_dc_zscore_{frac_w}d", -df_sig[f"fractal_dc_zscore_{frac_w}d"].to_numpy()),
    ]

    date_grid = df_sig.select("obs_date")
    molchan_rows = []

    for min_mag in (6.0, 6.5):
        bt_cfg_shallow = settings.backtest.model_copy(
            update={
                "target_max_depth_km": cfg.shallow_max_depth_km,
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
            horizon_days=settings.backtest.forecast_horizon_days,
        )
        tgt_arr = df_tgt_daily["target_in_horizon"].to_numpy()
        n_ev = int(df_tgt_daily["is_target_event_day"].sum())
        logger.info("Evaluando Molchan + IAAFT (%d surrogates) para Mw >= %.1f (N=%d)...", n_surrogates, min_mag, n_ev)

        for sig_name, sig_arr in signal_specs:
            ass, p95, pval, n_days = evaluate_signal_molchan_iaaft(
                sig_arr, tgt_arr, n_surrogates=n_surrogates
            )
            molchan_rows.append(
                {
                    "min_mag": min_mag,
                    "signal": sig_name,
                    "n_days": n_days,
                    "n_events": n_ev,
                    "ass": round(ass, 4),
                    "surr_p95": round(p95, 4),
                    "p_value": round(pval, 4),
                    "backend": "molchan_horizon_iaaft",
                }
            )

    df_molchan = pl.DataFrame(molchan_rows)
    molchan_path = out_dir / "molchan_seismic_stats.csv"
    df_molchan.write_csv(molchan_path)
    logger.info("[OK] Resultados Molchan exportados en: %s", molchan_path)
    print("\n=== MOLCHAN + IAAFT — BLOQUE B (seismic_stats) ===")
    print(df_molchan)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoría Bloque B: seismic_stats.")
    parser.add_argument("--surrogates", type=int, default=500)
    parser.add_argument("--only-plots", action="store_true")
    parser.add_argument("--lookback-days", type=int, default=180)
    args = parser.parse_args()
    run_audit(  
        n_surrogates=args.surrogates,
        only_plots=args.only_plots,
        lookback_days=args.lookback_days
    )


if __name__ == "__main__":
    main()