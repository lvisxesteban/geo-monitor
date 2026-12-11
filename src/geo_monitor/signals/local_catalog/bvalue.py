"""Estimación de magnitud de completitud (Mc) y b-value continuo 100% causal."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import LocalCatalogConfig, load_settings
from geo_monitor.signals.local_catalog.ingestion import load_local_catalog
from geo_monitor.signals.local_catalog.utils import (
    build_daily_date_grid,
    causal_expanding_zscore,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

LOG10_E = float(np.log10(np.e))


@dataclass(frozen=True)
class BValueResult:
    """Resultado de estimación de Mc y series diarias de b-value."""

    mc_used: float
    mc_maxc_raw: float
    n_events_complete: int
    daily_features: pl.DataFrame


def estimate_mc_maxc(
    magnitudes: np.ndarray,
    delta_m: float = 0.1,
    correction: float = 0.2,
) -> tuple[float, float]:
    """Estima Mc mediante Maximum Curvature (MAXC) + corrección conservadora (+0.2)."""
    mags_valid = magnitudes[np.isfinite(magnitudes)]
    if mags_valid.size == 0:
        raise ValueError("No hay magnitudes válidas para estimar Mc.")

    m_min = np.floor(mags_valid.min() / delta_m) * delta_m
    m_max = np.ceil(mags_valid.max() / delta_m) * delta_m
    edges = np.arange(m_min - delta_m / 2.0, m_max + delta_m, delta_m)
    counts, _ = np.histogram(mags_valid, bins=edges)

    idx_mode = int(np.argmax(counts))
    mc_raw = round(float(m_min + idx_mode * delta_m), 2)
    mc_corrected = round(mc_raw + correction, 2)
    return mc_raw, mc_corrected


def _aki_utsu_and_shi_bolt(
    sum_m: np.ndarray,
    sum_m2: np.ndarray,
    counts: np.ndarray,
    mc: float,
    delta_m: float,
    min_events: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula b-value (Aki-Utsu MLE) e incertidumbre (Shi & Bolt) vectorizadamente."""
    n = counts.astype(np.float64)
    b_val = np.full(n.shape, np.nan, dtype=np.float64)
    b_err = np.full(n.shape, np.nan, dtype=np.float64)

    valid = counts >= min_events
    if not np.any(valid):
        return b_val, b_err

    mean_m = sum_m[valid] / n[valid]
    denom = mean_m - (mc - delta_m / 2.0)

    # Evitar denominadores no positivos o degenerados
    ok = denom > 1e-6
    valid_idx = np.flatnonzero(valid)[ok]
    if valid_idx.size == 0:
        return b_val, b_err

    n_ok = n[valid_idx]
    mean_ok = mean_m[ok]
    b_ok = LOG10_E / denom[ok]

    # Shi & Bolt (1982): sigma_b = 2.30 * b^2 * sqrt(sum((Mi - M_bar)^2) / (N*(N-1)))
    ss = np.maximum(sum_m2[valid_idx] - n_ok * (mean_ok * mean_ok), 0.0)
    err_ok = 2.30 * (b_ok * b_ok) * np.sqrt(ss / (n_ok * (n_ok - 1.0)))

    b_val[valid_idx] = b_ok
    b_err[valid_idx] = err_ok
    return b_val, b_err


def compute_bvalue_features(
    df_catalog: pl.DataFrame,
    date_grid: pl.DataFrame,
    cfg: LocalCatalogConfig,
) -> BValueResult:
    """Calcula b-value continuo causal (ventanas de N eventos y ventanas temporales)."""
    mags_all = df_catalog["magnitude"].to_numpy()
    mc_raw, mc_auto = estimate_mc_maxc(
        mags_all,
        delta_m=cfg.delta_m,
        correction=cfg.mc_maxc_correction,
    )
    mc_used = float(cfg.mc_override) if cfg.mc_override is not None else mc_auto

    df_comp = (
        df_catalog.filter(pl.col("magnitude") >= mc_used)
        .with_columns(pl.col("time_utc").dt.date().alias("obs_date"))
        .sort("time_utc")
    )
    n_comp = df_comp.height
    if n_comp == 0:
        raise ValueError(f"Sin eventos con M >= {mc_used:.2f}.")

    logger.info(
        "Completitud local: MAXC=%.2f | Mc usado=%.2f | Eventos M >= Mc: %d (%.1f%%)",
        mc_raw,
        mc_used,
        n_comp,
        100.0 * n_comp / df_catalog.height,
    )

    # Días como enteros ordinales para búsquedas binarias exactas
    ev_days = df_comp["obs_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    grid_days = date_grid["obs_date"].to_numpy().astype("datetime64[D]").astype(np.int64)

    mags = df_comp["magnitude"].to_numpy().astype(np.float64)
    pref_m = np.concatenate(([0.0], np.cumsum(mags)))
    pref_m2 = np.concatenate(([0.0], np.cumsum(mags * mags)))

    # Índice exclusivo del último evento con fecha <= t
    end_idx = np.searchsorted(ev_days, grid_days, side="right")

    cols: dict[str, np.ndarray] = {}

    # 1. Ventanas fijas en número de eventos (N = 100, 200) -> varianza constante
    for n_win in cfg.bval_event_windows:
        start_idx = np.maximum(end_idx - n_win, 0)
        counts = end_idx - start_idx
        sum_m = pref_m[end_idx] - pref_m[start_idx]
        sum_m2 = pref_m2[end_idx] - pref_m2[start_idx]

        b_val, b_err = _aki_utsu_and_shi_bolt(
            sum_m=sum_m,
            sum_m2=sum_m2,
            counts=counts,
            mc=mc_used,
            delta_m=cfg.delta_m,
            min_events=n_win,
        )
        cols[f"bval_n{n_win}"] = b_val
        cols[f"bval_err_n{n_win}"] = b_err
        cols[f"bval_low_zscore_n{n_win}"] = causal_expanding_zscore(
            b_val,
            min_history=cfg.zscore_min_history_days,
            invert=True,
        )

    # 2. Ventanas móviles en tiempo (30d, 60d, exigiendo N >= 40)
    for w_days in cfg.bval_time_windows_days:
        start_days = grid_days - (w_days - 1)
        start_idx = np.searchsorted(ev_days, start_days, side="left")
        counts = end_idx - start_idx
        sum_m = pref_m[end_idx] - pref_m[start_idx]
        sum_m2 = pref_m2[end_idx] - pref_m2[start_idx]

        b_val, b_err = _aki_utsu_and_shi_bolt(
            sum_m=sum_m,
            sum_m2=sum_m2,
            counts=counts,
            mc=mc_used,
            delta_m=cfg.delta_m,
            min_events=cfg.bval_min_events_time_window,
        )
        cols[f"bval_{w_days}d"] = b_val
        cols[f"bval_err_{w_days}d"] = b_err
        if w_days == 60:
            cols[f"bval_low_zscore_{w_days}d"] = causal_expanding_zscore(
                b_val,
                min_history=cfg.zscore_min_history_days,
                invert=True,
            )

    df_out = date_grid.with_columns(
        [pl.Series(name=k, values=v) for k, v in cols.items()]
    )

    return BValueResult(
        mc_used=mc_used,
        mc_maxc_raw=mc_raw,
        n_events_complete=n_comp,
        daily_features=df_out,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paso 2 Bloque D: Completitud Mc y b-value continuo causal."
    )
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.local_catalog

    ing = load_local_catalog(settings=settings, cutoff_date=args.cutoff_date)
    date_grid = build_daily_date_grid(ing.catalog, cutoff_date=args.cutoff_date)
    res = compute_bvalue_features(ing.catalog, date_grid, cfg)
    df = res.daily_features

    print("\n=== RESUMEN B-VALUE CONTINUO (PASO 2) ===")
    print(f"Mc MAXC crudo : {res.mc_maxc_raw:.2f} | Mc usado: {res.mc_used:.2f}")
    print(f"Eventos M>=Mc : {res.n_events_complete:,} | Días totales: {df.height:,}")

    for col in ("bval_n100", "bval_n200", "bval_30d", "bval_60d"):
        if col in df.columns:
            arr = df[col].to_numpy()
            valid = arr[np.isfinite(arr)]
            null_pct = 100.0 * (1.0 - valid.size / arr.size)
            if valid.size > 0:
                p = np.percentile(valid, [5, 25, 50, 75, 95])
                print(
                    f"  {col:10s} | nulos={null_pct:5.1f}% | "
                    f"[p5,p25,p50,p75,p95]=[{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}, {p[3]:.2f}, {p[4]:.2f}]"
                )

    print("\nÚltimas 5 filas:")
    print(
        df.select(
            "obs_date",
            "bval_n100",
            "bval_err_n100",
            "bval_low_zscore_n100",
            "bval_n200",
            "bval_60d",
        ).tail(5)
    )


if __name__ == "__main__":
    main()