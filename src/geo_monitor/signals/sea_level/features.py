"""Entregable 3 (Bloque E): Métricas causales de deformación vertical relativa (mareógrafos)."""

from __future__ import annotations

import argparse
import logging
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.sea_level.cleaning import build_clean_sea_level

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DAYS_PER_YEAR = 365.25


def causal_expanding_zscore(values: np.ndarray, min_history: int = 365) -> np.ndarray:
    """Z-score estrictamente causal para el día t usando únicamente historia <= t - 1."""
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)

    running_sum = 0.0
    running_sq = 0.0
    count = 0

    for t in range(n):
        val = values[t]
        if count >= min_history and np.isfinite(val):
            mean = running_sum / count
            var = max((running_sq / count) - (mean * mean), 0.0)
            std = float(np.sqrt(var))
            if std > 1e-12:
                z[t] = (val - mean) / std

        if np.isfinite(val):
            running_sum += val
            running_sq += val * val
            count += 1

    return z


def _theil_sen_slope_per_year(y_win: np.ndarray, min_obs: int) -> float:
    """Pendiente robusta de Theil-Sen en mm/año sobre una ventana equiespaciada diaria."""
    valid_mask = np.isfinite(y_win)
    n_valid = int(np.sum(valid_mask))
    if n_valid < min_obs:
        return np.nan

    idx = np.flatnonzero(valid_mask).astype(np.float64)
    vals = y_win[valid_mask]
    i_idx, j_idx = np.triu_indices(n_valid, k=1)
    slopes_per_day = (vals[j_idx] - vals[i_idx]) / (idx[j_idx] - idx[i_idx])
    return float(np.median(slopes_per_day) * DAYS_PER_YEAR)


def _rolling_theil_sen(y: np.ndarray, window: int, min_coverage: float) -> np.ndarray:
    """Calcula pendiente Theil-Sen causal hacia atrás [t - window + 1, t] en mm/año."""
    n = y.size
    min_obs = max(5, int(np.ceil(window * min_coverage)))
    out = np.full(n, np.nan, dtype=np.float64)

    for t in range(window - 1, n):
        if not np.isfinite(y[t]):
            continue
        out[t] = _theil_sen_slope_per_year(y[t - window + 1 : t + 1], min_obs=min_obs)

    return out


def _causal_change(y: np.ndarray, lag_days: int) -> np.ndarray:
    """Cambio causal y[t] - y[t - lag_days] en mm."""
    n = y.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n > lag_days:
        out[lag_days:] = y[lag_days:] - y[:-lag_days]
    return out


def compute_sea_level_features(
    cfg: Settings,
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Calcula todas las métricas causales de deformación vertical relativa (rsl_*)."""
    sl_cfg = cfg.signals.sea_level
    df_clean, station_slugs = build_clean_sea_level(
        cfg=cfg,
        cutoff_date=cutoff_date,
        force_refresh=force_refresh,
    )

    cols: dict[str, pl.Series | np.ndarray] = {
        "obs_date": df_clean["obs_date"],
        "rsl_ib_corr_mm": df_clean["rsl_ib_corr_mm"].to_numpy().astype(np.float64),
        "rsl_enso_nino12": df_clean["enso_nino12"].to_numpy().astype(np.float64),
    }

    # Identificar series limpias individuales y diferenciales disponibles
    target_series: list[tuple[str, str]] = []
    for slug in station_slugs:
        col_name = f"rsl_{slug}_clean_mm"
        if col_name in df_clean.columns:
            target_series.append((slug, col_name))

    for col_name in df_clean.columns:
        if col_name.startswith("rsl_diff_") and col_name.endswith("_mm") and not col_name.endswith("_raw_mm"):
            tag = col_name.removeprefix("rsl_").removesuffix("_mm")  # ej. diff_ari_ant
            target_series.append((tag, col_name))

    min_hist = sl_cfg.zscore_min_history_days
    min_cov = sl_cfg.min_window_coverage

    for tag, src_col in target_series:
        y = df_clean[src_col].to_numpy().astype(np.float64)
        cols[src_col] = y

        # Nivel residual estandarizado causalmente (<= t-1)
        level_z = causal_expanding_zscore(y, min_history=min_hist)
        cols[f"rsl_{tag}_zscore"] = level_z

        # Pendientes robustas Theil-Sen (mm/año) y z-scores causales en ventanas 15, 30, 60d
        for win in sl_cfg.windows_days:
            rate = _rolling_theil_sen(y, window=win, min_coverage=min_cov)
            rate_z = causal_expanding_zscore(rate, min_history=min_hist)
            cols[f"rsl_{tag}_rate_{win}d_mm_yr"] = rate
            cols[f"rsl_{tag}_rate_{win}d_zscore"] = rate_z

        # Anomalías de cambio rápido en 15d y 30d
        chg_15 = _causal_change(y, lag_days=15)
        chg_30 = _causal_change(y, lag_days=30)
        chg_15_z = causal_expanding_zscore(chg_15, min_history=min_hist)
        chg_30_z = causal_expanding_zscore(chg_30, min_history=min_hist)

        cols[f"rsl_{tag}_change_15d"] = chg_15
        cols[f"rsl_{tag}_change_30d"] = chg_30
        cols[f"rsl_{tag}_change_15d_zscore"] = chg_15_z
        cols[f"rsl_{tag}_change_30d_zscore"] = chg_30_z
        # Magnitud absoluta (captura tanto alzamiento ΔRSL<0 como subsidencia ΔRSL>0)
        cols[f"rsl_{tag}_abs_zscore_30d"] = np.abs(chg_30_z)

    # Aliases agregados de red para lectura directa (priorizando diferencial si existe)
    diff_tags = [tag for tag, _ in target_series if tag.startswith("diff_")]
    primary_tag = diff_tags[0] if diff_tags else target_series[0][0]
    cols["rsl_change_15d"] = cols[f"rsl_{primary_tag}_change_15d"]
    cols["rsl_change_30d"] = cols[f"rsl_{primary_tag}_change_30d"]
    cols["rsl_abs_zscore_30d"] = cols[f"rsl_{primary_tag}_abs_zscore_30d"]

    df_out = pl.DataFrame(cols).sort("obs_date")
    # Convertir NaNs a null para persistencia limpia en DuckDB
    float_cols = [c for c, dt in df_out.schema.items() if dt.is_float()]
    df_out = df_out.with_columns([pl.col(c).fill_nan(None) for c in float_cols])
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Paso 3 Bloque E: Features de nivel del mar.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    cfg = load_settings()
    df_feat = compute_sea_level_features(
        cfg=cfg,
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )

    print(
        f"\n=== FEATURES DE DEFORMACIÓN VERTICAL RELATIVA (PASO 3) ===\n"
        f"Filas: {df_feat.height:,} | Columnas: {len(df_feat.columns)} "
        f"({df_feat['obs_date'].min()} -> {df_feat['obs_date'].max()})"
    )
    key_cols = [
        c
        for c in df_feat.columns
        if c.endswith(("_clean_mm", "_rate_30d_zscore", "_abs_zscore_30d")) or c.startswith("rsl_diff_") and c.endswith("_mm")
    ]
    for col in key_cols:
        arr = df_feat[col].to_numpy().astype(np.float64)
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / max(arr.size, 1))
        if valid.size == 0:
            continue
        p5, p50, p95 = np.percentile(valid, [5, 50, 95])
        print(
            f"  {col:34s} | null={null_pct:5.1f}% | "
            f"p5={p5:7.2f} p50={p50:7.2f} p95={p95:7.2f} max={valid.max():7.2f}"
        )


if __name__ == "__main__":
    main()