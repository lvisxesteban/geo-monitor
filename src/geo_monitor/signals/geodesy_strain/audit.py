"""Auditoría, diagnóstico Iquique 2014 y prueba de humo Molchan + IAAFT para sig_geodesy_strain."""

import argparse
import inspect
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
from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.geodesy_strain.geo_utils import causal_expanding_zscore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_descriptive_stats(df: pl.DataFrame) -> pl.DataFrame:
    """Calcula porcentaje de nulos y estadísticos descriptivos para todas las columnas numéricas."""
    rows: list[dict[str, object]] = []
    n_total = max(df.height, 1)

    for col in df.columns:
        if col in ("obs_date", "processed_at"):
            continue
        series = df[col].cast(pl.Float64)
        vals = series.drop_nulls().drop_nans().to_numpy()
        null_pct = 100.0 * (1.0 - (vals.size / n_total))
        if vals.size == 0:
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

        rows.append(
            {
                "feature": col,
                "null_pct": round(null_pct, 2),
                "mean": round(float(np.mean(vals)), 3),
                "std": round(float(np.std(vals)), 3),
                "p50": round(float(np.percentile(vals, 50)), 3),
                "p90": round(float(np.percentile(vals, 90)), 3),
                "p95": round(float(np.percentile(vals, 95)), 3),
                "max": round(float(np.max(vals)), 3),
            }
        )

    return pl.DataFrame(rows)


def plot_iquique_2014_diagnostics(
    df: pl.DataFrame,
    cfg: Settings,
    out_dir: Path,
) -> Path:
    """Genera gráfico Plotly HTML de líneas base e invariantes en torno a Iquique 2014 (Mw 8.2)."""
    gs_cfg = cfg.signals.geodesy_strain
    ev_date = date.fromisoformat(gs_cfg.iquique_event_date)
    fore_date = date.fromisoformat(gs_cfg.iquique_foreshock_date)
    d_start = ev_date - timedelta(days=gs_cfg.iquique_pre_days)
    d_end = ev_date + timedelta(days=gs_cfg.iquique_post_days)

    sub = df.filter((pl.col("obs_date") >= d_start) & (pl.col("obs_date") <= d_end)).sort(
        "obs_date"
    )
    dates = sub["obs_date"].to_list()

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
        ],
        subplot_titles=(
            "Líneas Base Costa–Interior: Tasa de Extensión 30d (nstrain/yr) y Fracción en Extensión",
            "Tensor 2D (Delaunay): Dilatación Areal (mediana y p90, nstrain/yr)",
            "Tensor 2D (Delaunay): Cizalle Máximo y Segundo Invariante I2 (mediana, nstrain/yr)",
            "Z-scores Causales (<= t-1): Extensión Costa–Interior vs. Invariante I2",
        ),
    )

    # Panel 1: Líneas base
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["base_rate_med_30d"].to_list(),
            name="Tasa base med 30d (nstrain/yr)",
            line={"color": "#1f77b4", "width": 1.8},
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["base_frac_ext_30d"].to_list(),
            name="Frac. pares en extensión (30d)",
            line={"color": "#ff7f0e", "dash": "dot", "width": 1.6},
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    # Panel 2: Dilatación areal
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_dilat_med"].to_list(),
            name="Dilatación med (nstrain/yr)",
            line={"color": "#2ca02c", "width": 1.8},
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_dilat_p90"].to_list(),
            name="Dilatación p90 (nstrain/yr)",
            line={"color": "#98df8a", "dash": "dash", "width": 1.3},
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_n_triangles"].to_list(),
            name="Triángulos válidos",
            line={"color": "#7f7f7f", "dash": "dot", "width": 1.0},
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    # Panel 3: Cizalle máximo e I2
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_shear_med"].to_list(),
            name="Cizalle máx med (nstrain/yr)",
            line={"color": "#9467bd", "width": 1.8},
        ),
        row=3,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_i2_med"].to_list(),
            name="Segundo invariante I2 med (nstrain/yr)",
            line={"color": "#d62728", "width": 1.5, "dash": "dash"},
        ),
        row=3,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_rot_med"].to_list(),
            name="Rotación rígida med (nrad/yr)",
            line={"color": "#8c564b", "width": 1.2, "dash": "dot"},
        ),
        row=3,
        col=1,
        secondary_y=True,
    )

    # Panel 4: Z-scores causales
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["base_rate_zscore_30d"].to_list(),
            name="Z-score tasa base 30d",
            line={"color": "#1f77b4", "width": 1.8},
        ),
        row=4,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sub["strain_i2_zscore"].to_list(),
            name="Z-score invariante I2",
            line={"color": "#d62728", "width": 1.6},
        ),
        row=4,
        col=1,
        secondary_y=False,
    )

    for r in (1, 2, 3, 4):
        fig.add_vline(
            x=fore_date.isoformat(),
            line_width=1.3,
            line_dash="dot",
            line_color="#ff7f0e",
            row=r,
            col=1,
        )
        fig.add_vline(
            x=ev_date.isoformat(),
            line_width=1.8,
            line_dash="dash",
            line_color="#d62728",
            row=r,
            col=1,
        )

    fig.update_layout(
        title=(
            f"Bloque A (Geodesia Avanzada) — Diagnóstico Pre-Iquique 2014 "
            f"({d_start} a {d_end})"
        ),
        height=1150,
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagnostico_iquique_2014_geodesy_strain.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def _build_causal_composite_scores(
    df: pl.DataFrame,
    min_history: int,
) -> dict[str, np.ndarray]:
    """Construye señales candidatas y un compuesto físico 100% causal (estandarizado <= t-1)."""
    z_base_30 = df["base_rate_zscore_30d"].cast(pl.Float64).to_numpy()
    z_frac_ext_30 = causal_expanding_zscore(
        df["base_frac_ext_30d"].cast(pl.Float64).to_numpy(),
        min_history=min_history,
    )
    z_i2 = df["strain_i2_zscore"].cast(pl.Float64).to_numpy()
    z_dilat = df["strain_dilat_zscore"].cast(pl.Float64).to_numpy()
    z_shear = df["strain_shear_zscore"].cast(pl.Float64).to_numpy()

    # Compuesto físico (promedio de z-scores positivos/direccionales sin entrenar en futuros)
    stack = np.vstack([z_base_30, z_frac_ext_30, z_i2, z_dilat])
    valid_cnt = np.sum(~np.isnan(stack), axis=0)
    composite = np.full(df.height, np.nan, dtype=np.float64)
    ok = valid_cnt >= 2
    composite[ok] = np.nanmean(stack[:, ok], axis=0)

    return {
        "geodesy_strain_composite": composite,
        "base_rate_zscore_30d": z_base_30,
        "base_frac_ext_30d_z": z_frac_ext_30,
        "strain_i2_zscore": z_i2,
        "strain_shear_zscore": z_shear,
        "strain_dilat_zscore": z_dilat,
    }


def _iaaft_surrogate_fallback(
    series: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 50,
) -> np.ndarray:
    """Genera un surrogate IAAFT preservando espectro de potencia y distribución marginal."""
    sorted_vals = np.sort(series)
    target_amp = np.abs(np.fft.rfft(series))
    surr = rng.permutation(series)

    for _ in range(max_iter):
        fft_s = np.fft.rfft(surr)
        phases = np.angle(fft_s)
        matched_spec = np.fft.irfft(target_amp * np.exp(1j * phases), n=series.size)
        ranks = np.argsort(np.argsort(matched_spec))
        new_surr = sorted_vals[ranks]
        if np.allclose(new_surr, surr):
            break
        surr = new_surr
    return surr


def _molchan_ass_from_scores(
    scores: np.ndarray,
    target_in_h: np.ndarray,
    event_days: np.ndarray,
) -> tuple[float, int]:
    """Calcula Area Skill Score (1 - área Molchan) barriendo todos los umbrales del score."""
    n_events = int(np.sum(event_days == 1))
    if n_events == 0 or scores.size == 0:
        return np.nan, 0

    # Para cada evento en día e, su captura depende del máximo score en [e - H, e - 1].
    # Aquí usamos la representación diaria equivalente sobre target_in_h / event_days:
    thresholds = np.unique(scores)
    thresholds = np.concatenate([[np.inf], thresholds[::-1], [-np.inf]])

    # Evaluar en qué días ocurrió evento y cuál fue el máximo score en la ventana previa H
    ev_indices = np.flatnonzero(event_days == 1)
    # Inferir H desde target_in_h si no se pasa explícitamente (o usar score directo)
    taus = np.empty(thresholds.size, dtype=np.float64)
    nus = np.empty(thresholds.size, dtype=np.float64)

    n_days = float(scores.size)
    # Máximo score previo para cada evento se precalcula fuera cuando se usa el fallback
    for i, thr in enumerate(thresholds):
        alarm = scores >= thr
        taus[i] = float(np.sum(alarm) / n_days)
        # Fracción de eventos no precedidos por alarma (usando target_in_h)
        # Nota: este fallback solo se invoca si no se detecta la función nativa en backtest.molchan
        missed = int(np.sum(~alarm[ev_indices]))
        nus[i] = missed / float(n_events)

    order = np.argsort(taus)
    area = float(np.trapezoid(nus[order], taus[order]))
    return 1.0 - area, n_events


def _run_molchan_iaaft(
    scores: np.ndarray,
    event_days: np.ndarray,
    horizon_days: int,
    n_surrogates: int,
    seed: int,
) -> dict[str, float | int | str]:
    """Ejecuta Molchan + IAAFT reutilizando geo_monitor.backtest.molchan cuando es compatible."""
    valid_mask = ~np.isnan(scores)
    s_clean = scores[valid_mask]
    ev_clean = event_days[valid_mask]
    n_events = int(np.sum(ev_clean == 1))

    if s_clean.size < 365 or n_events < 2:
        return {
            "n_days": int(s_clean.size),
            "n_events": n_events,
            "ass": np.nan,
            "surr_p95": np.nan,
            "p_value": np.nan,
            "backend": "insufficient_data",
        }

    # Intento 1: reutilizar directamente la API pública de geo_monitor.backtest.molchan
    for fn_name in (
        "evaluate_molchan_with_iaaft",
        "evaluate_molchan_iaaft",
        "evaluate_molchan",
        "run_molchan_test",
    ):
        fn = getattr(bt_molchan, fn_name, None)
        if fn is None or not callable(fn):
            continue
        sig = inspect.signature(fn)
        params = set(sig.parameters.keys())
        kwargs: dict[str, object] = {}
        if "scores" in params:
            kwargs["scores"] = s_clean
        elif "score" in params:
            kwargs["score"] = s_clean
        if "event_days" in params:
            kwargs["event_days"] = ev_clean
        elif "is_target_event_day" in params:
            kwargs["is_target_event_day"] = ev_clean
        elif "events" in params:
            kwargs["events"] = ev_clean
        if "horizon_days" in params:
            kwargs["horizon_days"] = horizon_days
        elif "horizon" in params:
            kwargs["horizon"] = horizon_days
        if "n_surrogates" in params:
            kwargs["n_surrogates"] = n_surrogates
        if "seed" in params:
            kwargs["seed"] = seed
        elif "random_seed" in params:
            kwargs["random_seed"] = seed

        try:
            res = fn(**kwargs)
            ass_val = getattr(res, "area_skill_score", None) or getattr(res, "ass", None)
            pval = getattr(res, "p_value", None)
            p95 = getattr(res, "surrogate_p95", None) or getattr(res, "ass_p95", None)
            if isinstance(res, dict):
                ass_val = res.get("area_skill_score", res.get("ass"))
                pval = res.get("p_value")
                p95 = res.get("surrogate_p95", res.get("ass_p95"))
            if ass_val is not None and pval is not None:
                return {
                    "n_days": int(s_clean.size),
                    "n_events": n_events,
                    "ass": float(ass_val),
                    "surr_p95": float(p95) if p95 is not None else np.nan,
                    "p_value": float(pval),
                    "backend": f"backtest.molchan.{fn_name}",
                }
        except TypeError:
            continue

    # Intento 2: Molchan exacto con ventana de alarma H días + IAAFT (ruido coloreado)
    # Un evento en índice e es capturado si existe una alarma en [e - H, e - 1]
    ev_idx = np.flatnonzero(ev_clean == 1)
    # Excluir eventos sin historia previa completa de H días
    ev_idx = ev_idx[ev_idx >= horizon_days]
    n_ev_eval = int(ev_idx.size)
    if n_ev_eval < 2:
        return {
            "n_days": int(s_clean.size),
            "n_events": n_ev_eval,
            "ass": np.nan,
            "surr_p95": np.nan,
            "p_value": np.nan,
            "backend": "insufficient_events",
        }

    def _compute_ass_horizon(arr: np.ndarray) -> float:
        # Máximo del score en la ventana [e - H, e - 1] para cada evento
        pre_max = np.array(
            [float(np.max(arr[e - horizon_days : e])) for e in ev_idx],
            dtype=np.float64,
        )
        # Barrido de umbrales sobre cuantiles + valores clave
        thrs = np.unique(np.concatenate([np.quantile(arr, np.linspace(0.0, 1.0, 201)), pre_max]))
        thrs = np.concatenate([[np.inf], thrs[::-1], [-np.inf]])

        taus = np.empty(thrs.size, dtype=np.float64)
        nus = np.empty(thrs.size, dtype=np.float64)

        for k, thr in enumerate(thrs):
            alarm = arr >= thr
            # Fracción de tiempo en alarma: día t está cubierto si hubo alarma en [t - H, t - 1]
            csum = np.concatenate([[0], np.cumsum(alarm.astype(np.int32))])
            covered = (csum[horizon_days:] - csum[:-horizon_days]) > 0
            taus[k] = float(np.mean(covered))
            nus[k] = float(np.mean(pre_max < thr))

        order = np.argsort(taus)
        return 1.0 - float(np.trapezoid(nus[order], taus[order]))

    iaaft_fn = getattr(bt_molchan, "generate_iaaft_surrogate", None) or getattr(
        bt_molchan, "iaaft_surrogate", None
    )
    rng = np.random.default_rng(seed)
    obs_ass = _compute_ass_horizon(s_clean)

    surr_ass = np.empty(n_surrogates, dtype=np.float64)
    for m in range(n_surrogates):
        if callable(iaaft_fn):
            try:
                s_surr = iaaft_fn(s_clean, rng=rng)
            except TypeError:
                s_surr = _iaaft_surrogate_fallback(s_clean, rng=rng)
        else:
            s_surr = _iaaft_surrogate_fallback(s_clean, rng=rng)
        surr_ass[m] = _compute_ass_horizon(np.asarray(s_surr, dtype=np.float64))

    p_value = float((1 + np.sum(surr_ass >= obs_ass)) / (n_surrogates + 1))
    surr_p95 = float(np.percentile(surr_ass, 95))
    return {
        "n_days": int(s_clean.size),
        "n_events": n_ev_eval,
        "ass": round(obs_ass, 4),
        "surr_p95": round(surr_p95, 4),
        "p_value": round(p_value, 4),
        "backend": "molchan_horizon_iaaft",
    }


def run_audit(export_csv: Path | None = None) -> None:
    """Ejecuta auditoría descriptiva, diagnóstico Iquique 2014 y Molchan + IAAFT."""
    cfg = load_settings()
    gs_cfg = cfg.signals.geodesy_strain
    table_name = cfg.storage.tables.get("sig_geodesy_strain", "sig_geodesy_strain")

    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df_sig = con.sql(f"SELECT * FROM {table_name} ORDER BY obs_date").pl()
        df_eq = con.sql(
            f"""
            SELECT event_id, time_utc, latitude, longitude, depth_km, magnitude, place
            FROM {cfg.storage.tables['earthquakes']}
            ORDER BY time_utc
            """
        ).pl()

    print("\n=== AUDITORÍA DE COBERTURA Y DESCRIPTIVOS (sig_geodesy_strain) ===")
    print(
        f"Rango temporal: {df_sig['obs_date'].min()} -> {df_sig['obs_date'].max()} "
        f"({df_sig.height} días, {df_sig.width} columnas)"
    )
    df_stats = compute_descriptive_stats(df_sig)
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(10)
    print(df_stats)

    if export_csv is not None:
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        df_stats.write_csv(export_csv)
        print(f"\n[OK] Descriptivos exportados a: {export_csv}")

    html_path = plot_iquique_2014_diagnostics(df_sig, cfg, gs_cfg.reports_dir)
    print(f"[OK] Gráfico diagnóstico Iquique 2014 HTML: {html_path}")

    # Prueba de humo Molchan + IAAFT sobre eventos someros declustered
    print("\n=== PRUEBA DE HUMO INDIVIDUAL: MOLCHAN + IAAFT (RUIDO COLOREADO) ===")
    scores_map = _build_causal_composite_scores(
        df_sig,
        min_history=gs_cfg.baseline_zscore_min_history_days,
    )
    date_grid = df_sig.select("obs_date")
    bt_cfg_shallow = cfg.backtest.model_copy(
        update={
            "target_max_depth_km": gs_cfg.audit_max_depth_km,
            "decluster_enabled": True,
        }
    )

    smoke_rows: list[dict[str, object]] = []
    for min_mag in gs_cfg.audit_min_magnitudes:
        df_targets = extract_target_events(
            df_earthquakes=df_eq,
            bbox=cfg.geography.bounding_box,
            cfg=bt_cfg_shallow,
            min_magnitude=min_mag,
        )
        df_daily_tgt = build_daily_targets(
            date_grid=date_grid,
            df_targets=df_targets,
            horizon_days=gs_cfg.audit_horizon_days,
        )
        ev_days = df_daily_tgt["is_target_event_day"].to_numpy()

        print(
            f"\n--- Eventos someros declustered Mw >= {min_mag:.1f} "
            f"(depth <= {gs_cfg.audit_max_depth_km:.0f} km, H={gs_cfg.audit_horizon_days}d, "
            f"total catálogo={df_targets.height}) ---"
        )
        for sig_name, arr in scores_map.items():
            res = _run_molchan_iaaft(
                scores=arr,
                event_days=ev_days,
                horizon_days=gs_cfg.audit_horizon_days,
                n_surrogates=gs_cfg.audit_n_surrogates,
                seed=gs_cfg.audit_random_seed,
            )
            smoke_rows.append({"min_mag": min_mag, "signal": sig_name, **res})
            print(
                f"  {sig_name:26s} | N_ev={res['n_events']:2d} | "
                f"ASS={res['ass']:.4f} (IAAFT p95={res['surr_p95']:.4f}) | "
                f"p-value={res['p_value']:.4f} [{res['backend']}]"
            )

    df_smoke = pl.DataFrame(smoke_rows)
    smoke_csv = gs_cfg.reports_dir / "molchan_smoke_geodesy_strain.csv"
    smoke_csv.parent.mkdir(parents=True, exist_ok=True)
    df_smoke.write_csv(smoke_csv)
    print(f"\n[OK] Resultados Molchan + IAAFT exportados a: {smoke_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría Bloque A: sig_geodesy_strain.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/reports/signals/geodesy_strain/audit_geodesy_strain.csv"),
        help="Ruta para exportar CSV de estadísticos descriptivos.",
    )
    args = parser.parse_args()
    run_audit(export_csv=args.csv)