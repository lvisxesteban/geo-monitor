"""Filtro robusto de outliers (umbrales sigma + MAD móvil segmentado por steps)."""

from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import PreprocessingConfig

MAD_TO_SIGMA = 1.4826


def _rolling_mad_flags(
    values: np.ndarray,
    valid_mask: np.ndarray,
    window: int,
    threshold: float,
    min_scale: float,
    causal: bool = True,
) -> np.ndarray:
    """Marca outliers por MAD móvil sobre un segmento continuo sin saltos."""
    n = len(values)
    flags = np.zeros(n, dtype=bool)
    if n < 5:
        return flags

    half = window // 2
    for i in range(n):
        if not valid_mask[i] or np.isnan(values[i]):
            continue

        if causal:
            start = max(0, i - window + 1)
            end = i + 1
        else:
            start = max(0, i - half)
            end = min(n, i + half + 1)

        win_vals = values[start:end]
        win_valid = valid_mask[start:end] & ~np.isnan(win_vals)
        sample = win_vals[win_valid]

        # Se requieren al menos 5 puntos válidos para una estimación robusta de mediana/MAD
        if sample.size < 5:
            continue

        med = float(np.median(sample))
        mad = float(np.median(np.abs(sample - med))) * MAD_TO_SIGMA
        scale = max(mad, min_scale)

        if abs(values[i] - med) > threshold * scale:
            flags[i] = True

    return flags


def _flag_component_mad(
    obs_dates: np.ndarray,
    values: np.ndarray,
    sigma_ok: np.ndarray,
    step_dates: list[date],
    cfg: PreprocessingConfig,
    min_scale: float,
) -> np.ndarray:
    """Aplica MAD móvil por segmentos delimitados por step_dates."""
    n = len(values)
    mad_flags = np.zeros(n, dtype=bool)
    if n == 0:
        return mad_flags

    # Construye índices de corte donde ocurren steps documentados
    cut_indices = [0]
    for s_date in sorted(set(step_dates)):
        idx = int(np.searchsorted(obs_dates, np.datetime64(s_date), side="left"))
        if 0 < idx < n and idx != cut_indices[-1]:
            cut_indices.append(idx)
    cut_indices.append(n)

    for a, b in zip(cut_indices[:-1], cut_indices[1:], strict=False):
        mad_flags[a:b] = _rolling_mad_flags(
            values=values[a:b],
            valid_mask=sigma_ok[a:b],
            window=cfg.mad_window_days,
            threshold=cfg.mad_threshold,
            min_scale=min_scale,
            causal=cfg.mad_causal,
        )

    return mad_flags


def flag_station_outliers(
    df_station: pl.DataFrame,
    step_dates: list[date],
    cfg: PreprocessingConfig,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Convierte posiciones/sigmas a mm y agrega flags de outliers sin borrar filas.

    Si cutoff_date está definido, filtra previamente las observaciones y los steps
    para garantizar cero data leakage hacia el futuro.
    """
    df = df_station.sort("obs_date")
    if cutoff_date is not None:
        df = df.filter(pl.col("obs_date") <= cutoff_date)
        step_dates = [d for d in step_dates if d <= cutoff_date]

    if df.is_empty():
        return df

    # Conversión a milímetros (estándar geodésico)
    df = df.with_columns(
        (pl.col("east_m") * 1000.0).alias("east_mm"),
        (pl.col("north_m") * 1000.0).alias("north_mm"),
        (pl.col("up_m") * 1000.0).alias("up_mm"),
        (pl.col("sigma_e_m") * 1000.0).alias("sigma_e_mm"),
        (pl.col("sigma_n_m") * 1000.0).alias("sigma_n_mm"),
        (pl.col("sigma_u_m") * 1000.0).alias("sigma_u_mm"),
    )

    obs_dates = df["obs_date"].to_numpy()
    east = df["east_mm"].to_numpy()
    north = df["north_mm"].to_numpy()
    up = df["up_mm"].to_numpy()

    sig_e_bad = (df["sigma_e_mm"].to_numpy() > cfg.max_sigma_e_mm) | (df["sigma_e_mm"].to_numpy() <= 0)
    sig_n_bad = (df["sigma_n_mm"].to_numpy() > cfg.max_sigma_n_mm) | (df["sigma_n_mm"].to_numpy() <= 0)
    sig_u_bad = (df["sigma_u_mm"].to_numpy() > cfg.max_sigma_u_mm) | (df["sigma_u_mm"].to_numpy() <= 0)

    mad_e_bad = _flag_component_mad(obs_dates, east, ~sig_e_bad, step_dates, cfg, cfg.mad_min_scale_h_mm)
    mad_n_bad = _flag_component_mad(obs_dates, north, ~sig_n_bad, step_dates, cfg, cfg.mad_min_scale_h_mm)
    mad_u_bad = _flag_component_mad(obs_dates, up, ~sig_u_bad, step_dates, cfg, cfg.mad_min_scale_v_mm)

    out_e = sig_e_bad | mad_e_bad
    out_n = sig_n_bad | mad_n_bad
    out_u = sig_u_bad | mad_u_bad

    # Prioridad horizontal: is_outlier refleja calidad de East y North
    out_horiz = out_e | out_n
    sig_h = sig_e_bad | sig_n_bad
    mad_h = mad_e_bad | mad_n_bad

    reasons = np.where(
        sig_h & mad_h,
        "sigma+mad",
        np.where(sig_h, "sigma", np.where(mad_h, "mad", np.where(out_u, "up_only", "ok"))),
    )

    return df.with_columns(
        pl.Series("is_outlier_e", out_e),
        pl.Series("is_outlier_n", out_n),
        pl.Series("is_outlier_u", out_u),
        pl.Series("is_outlier", out_horiz),
        pl.Series("outlier_reason", reasons),
    )