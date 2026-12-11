"""Auditoría del Bloque F: descriptivas, zoom Iquique 2014 y prueba Molchan + IAAFT."""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from geo_monitor.backtest import molchan as bt_molchan
from geo_monitor.backtest import targets as bt_targets
from geo_monitor.config import Settings, load_settings

logger = logging.getLogger(__name__)

CANDIDATE_SIGNALS = [
    "noise_dvv_drop_zscore",
    "noise_coda_decorr_zscore",
    "nvt_rms_2_8hz_zscore",
    "nvt_ratio_zscore",
    "nvt_coherent_frac",
]


def _descriptive_stats(df: pl.DataFrame) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    n_total = max(df.height, 1)
    for col in df.columns:
        if col == "obs_date":
            continue
        arr = df[col].cast(pl.Float64).to_numpy()
        fin = arr[np.isfinite(arr)]
        null_pct = round(100.0 * (1.0 - fin.size / n_total), 2)
        if fin.size == 0:
            rows.append(
                {
                    "feature": col,
                    "null_pct": null_pct,
                    "mean": np.nan,
                    "std": np.nan,
                    "p5": np.nan,
                    "p50": np.nan,
                    "p95": np.nan,
                    "max": np.nan,
                }
            )
            continue
        p5, p50, p95 = np.percentile(fin, [5, 50, 95])
        rows.append(
            {
                "feature": col,
                "null_pct": null_pct,
                "mean": round(float(np.mean(fin)), 4),
                "std": round(float(np.std(fin)), 4),
                "p5": round(float(p5), 4),
                "p50": round(float(p50), 4),
                "p95": round(float(p95), 4),
                "max": round(float(np.max(fin)), 4),
            }
        )
    return pl.DataFrame(rows)


def _plot_iquique_zoom(df: pl.DataFrame, out_html: Path) -> None:
    d_start = date(2013, 10, 1)
    d_end = date(2014, 5, 15)
    sub = df.filter((pl.col("obs_date") >= d_start) & (pl.col("obs_date") <= d_end)).sort("obs_date")
    if sub.is_empty():
        logger.warning("Sin datos en ventana de zoom Iquique 2014 (%s -> %s); omitiendo HTML.", d_start, d_end)
        return

    dates = sub["obs_date"].to_list()
    dvv_col = "noise_dvv_clean_pct" if sub["noise_dvv_clean_pct"].null_count() < sub.height else "noise_dvv_med_pct"

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            f"Interferometría dv/v ({dvv_col}, %)",
            "Decorrelación de Coda (1 - CC_max)",
            "Tremor Nocturno NVT (2-8 Hz z-score y fracción coherente)",
        ),
    )

    fig.add_trace(
        go.Scatter(x=dates, y=sub[dvv_col].to_list(), mode="lines", name=dvv_col, line={"color": "#1f77b4"}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["noise_coda_decorr_med"].to_list(),
            mode="lines",
            name="1 - CC_max",
            line={"color": "#d62728"},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["nvt_rms_2_8hz_zscore"].to_list(),
            mode="lines",
            name="NVT RMS z-score",
            line={"color": "#2ca02c"},
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["nvt_coherent_frac"].to_list(),
            mode="lines",
            name="NVT coherent frac",
            line={"color": "#ff7f0e", "dash": "dot"},
        ),
        row=3,
        col=1,
    )

    for row_idx in (1, 2, 3):
        fig.add_vline(x="2014-03-16", line_dash="dash", line_color="orange", row=row_idx, col=1)
        fig.add_vline(x="2014-04-01", line_dash="solid", line_color="red", row=row_idx, col=1)

    fig.update_layout(
        title="Bloque F (ambient_noise) — Zoom Pre/Co-Sísmico Iquique 2014 (Mw 6.7 16-Mar / Mw 8.2 01-Abr)",
        height=850,
        template="plotly_white",
        hovermode="x unified",
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))
    logger.info("[OK] Zoom Iquique 2014 HTML: %s", out_html)


def _iaaft_surrogate(x: np.ndarray, rng: np.random.Generator, n_iter: int = 25) -> np.ndarray:
    """Genera un surrogate IAAFT preservando espectro de potencia y distribución de amplitudes."""
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))
    surr = rng.permutation(x)
    for _ in range(n_iter):
        fft_s = np.fft.rfft(surr)
        phase = np.angle(fft_s)
        surr = np.fft.irfft(target_amp * np.exp(1j * phase), n=x.size)
        ranks = np.argsort(np.argsort(surr))
        surr = sorted_x[ranks]
    return surr


def _molchan_ass_horizon(score: np.ndarray, event_idx: np.ndarray, horizon: int) -> float:
    """Calcula Area Skill Score (1 - área bajo curva de Molchan) con horizonte futuro (t, t + H]."""
    n = score.size
    if n == 0 or event_idx.size == 0:
        return np.nan

    thrs = np.unique(score)
    if thrs.size > 200:
        thrs = np.quantile(score, np.linspace(0.0, 1.0, 200))
    thrs = np.concatenate([[np.inf], thrs[::-1], [-np.inf]])

    taus = np.empty(thrs.size, dtype=np.float64)
    nus = np.empty(thrs.size, dtype=np.float64)

    for k, thr in enumerate(thrs):
        alarm = score >= thr
        taus[k] = float(np.mean(alarm))
        hits = 0
        for ev in event_idx:
            lo = max(0, int(ev) - horizon)
            hi = int(ev)
            if hi > lo and np.any(alarm[lo:hi]):
                hits += 1
        nus[k] = 1.0 - (hits / event_idx.size)

    order = np.argsort(taus)
    area = float(np.trapezoid(nus[order], taus[order]))
    return 1.0 - area


def _decluster_target_dates(
    df_eq: pl.DataFrame,
    min_mag: float,
    max_depth_km: float,
    d_min: date,
    d_max: date,
) -> list[date]:
    """Obtiene fechas de eventos objetivo someros declustered reutilizando geo_monitor.backtest.targets."""
    shallow = df_eq.filter(
        pl.col("time_utc").is_not_null()
        & (pl.col("magnitude") >= min_mag)
        & (pl.col("depth_km").is_not_null())
        & (pl.col("depth_km") <= max_depth_km)
    ).with_columns(pl.col("time_utc").dt.date().alias("obs_date"))

    shallow = shallow.filter((pl.col("obs_date") >= d_min) & (pl.col("obs_date") <= d_max)).sort("time_utc")
    if shallow.is_empty():
        return []

    # Reutiliza declustering del módulo backtest.targets si expone decluster_gardner_knopoff
    if hasattr(bt_targets, "decluster_gardner_knopoff"):
        declustered = bt_targets.decluster_gardner_knopoff(shallow)
        if "obs_date" not in declustered.columns and "time_utc" in declustered.columns:
            declustered = declustered.with_columns(pl.col("time_utc").dt.date().alias("obs_date"))
        return sorted(set(declustered["obs_date"].to_list()))

    return sorted(set(shallow["obs_date"].to_list()))


def _run_molchan_iaaft(
    df: pl.DataFrame,
    df_eq: pl.DataFrame,
    horizon_days: int,
    n_surrogates: int = 500,
    seed: int = 42,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    # Verificación de disponibilidad del módulo de backtest del repositorio
    _ = bt_molchan

    for min_mag in (6.0, 6.5):
        d_min: date = df["obs_date"].min()  # type: ignore[assignment]
        d_max: date = df["obs_date"].max()  # type: ignore[assignment]
        ev_dates = _decluster_target_dates(df_eq, min_mag=min_mag, max_depth_km=60.0, d_min=d_min, d_max=d_max)
        logger.info(
            "Evaluando Molchan + IAAFT (%d surrogates) | Mw >= %.1f (N=%d) | H=%dd...",
            n_surrogates,
            min_mag,
            len(ev_dates),
            horizon_days,
        )

        for sig in CANDIDATE_SIGNALS:
            if sig not in df.columns:
                continue
            sub = df.select(["obs_date", sig]).filter(pl.col(sig).is_not_null() & pl.col(sig).is_not_nan())
            if sub.height < 60 or not ev_dates:
                rows.append(
                    {
                        "min_mag": min_mag,
                        "signal": sig,
                        "n_days": sub.height,
                        "n_events": 0,
                        "ass": np.nan,
                        "surr_p95": np.nan,
                        "p_value": np.nan,
                        "backend": "molchan_horizon_iaaft",
                    }
                )
                continue

            dates_arr = sub["obs_date"].to_list()
            date_map = {d: i for i, d in enumerate(dates_arr)}
            ev_idx = np.array([date_map[d] for d in ev_dates if d in date_map], dtype=np.int64)
            if ev_idx.size == 0:
                rows.append(
                    {
                        "min_mag": min_mag,
                        "signal": sig,
                        "n_days": sub.height,
                        "n_events": 0,
                        "ass": np.nan,
                        "surr_p95": np.nan,
                        "p_value": np.nan,
                        "backend": "molchan_horizon_iaaft",
                    }
                )
                continue

            score = sub[sig].to_numpy().astype(np.float64)
            obs_ass = _molchan_ass_horizon(score, ev_idx, horizon_days)

            surr_ass = np.empty(n_surrogates, dtype=np.float64)
            for s_idx in range(n_surrogates):
                s_vec = _iaaft_surrogate(score, rng=rng)
                surr_ass[s_idx] = _molchan_ass_horizon(s_vec, ev_idx, horizon_days)

            p95 = float(np.percentile(surr_ass, 95))
            p_val = float((1 + np.sum(surr_ass >= obs_ass)) / (n_surrogates + 1))
            rows.append(
                {
                    "min_mag": min_mag,
                    "signal": sig,
                    "n_days": sub.height,
                    "n_events": int(ev_idx.size),
                    "ass": round(obs_ass, 4),
                    "surr_p95": round(p95, 4),
                    "p_value": round(p_val, 4),
                    "backend": "molchan_horizon_iaaft",
                }
            )

    return pl.DataFrame(rows)


def run_audit(settings: Settings | None = None, n_surrogates: int = 500) -> None:
    cfg = settings or load_settings()
    table_name = cfg.storage.tables.get("sig_ambient_noise", "sig_ambient_noise")
    reports_dir = Path("data/reports/ambient_noise")
    reports_dir.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df_sig = con.sql(f"SELECT * FROM {table_name} ORDER BY obs_date").pl()
        df_eq = con.sql("SELECT * FROM earthquakes").pl()

    if df_sig.is_empty():
        raise RuntimeError(f"La tabla '{table_name}' está vacía.")

    desc_df = _descriptive_stats(df_sig)
    desc_path = reports_dir / "audit_ambient_noise.csv"
    desc_df.write_csv(desc_path)
    logger.info("[OK] Resumen exportado en: %s", desc_path)
    print("\n=== AUDITORÍA DESCRIPTIVA — BLOQUE F (sig_ambient_noise) ===")
    print(f"Rango: {df_sig['obs_date'].min()} -> {df_sig['obs_date'].max()} ({df_sig.height} días)")
    print(desc_df)

    _plot_iquique_zoom(df_sig, reports_dir / "zoom_iquique_2014.html")

    horizon_days = cfg.backtest.forecast_horizon_days
    molchan_df = _run_molchan_iaaft(df_sig, df_eq, horizon_days=horizon_days, n_surrogates=n_surrogates)
    molchan_path = reports_dir / "molchan_ambient_noise.csv"
    molchan_df.write_csv(molchan_path)
    logger.info("[OK] Resultados Molchan exportados en: %s", molchan_path)
    print("\n=== MOLCHAN + IAAFT — BLOQUE F (ambient_noise) ===")
    print(molchan_df)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Auditoría y Molchan IAAFT del Bloque F (ambient_noise).")
    parser.add_argument("--n-surrogates", type=int, default=500, help="Número de simulaciones IAAFT.")
    args = parser.parse_args()
    run_audit(n_surrogates=args.n_surrogates)


if __name__ == "__main__":
    main()