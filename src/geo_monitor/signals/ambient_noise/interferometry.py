"""Interferometría causal de ruido sísmico ambiental: dv/v (stretching) y decorrelación de coda (1 - CC)."""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from geo_monitor.config import Settings, load_settings

logger = logging.getLogger(__name__)


def _list_cache_files(cache_root: Path, start_date: date | None, end_date: date | None) -> list[tuple[date, Path]]:
    if not cache_root.exists():
        return []
    found: list[tuple[date, Path]] = []
    for path in sorted(cache_root.rglob("*.npz")):
        try:
            d = date.fromisoformat(path.stem)
        except ValueError:
            continue
        if start_date is not None and d < start_date:
            continue
        if end_date is not None and d > end_date:
            continue
        found.append((d, path))
    return found


def _causal_expanding_zscore(values: np.ndarray, min_history: int) -> np.ndarray:
    """Calcula z-score estrictamente causal usando únicamente observaciones <= t-1."""
    n = values.size
    out = np.full(n, np.nan, dtype=np.float64)
    count = 0
    mean = 0.0
    m2 = 0.0

    for i in range(n):
        val = values[i]
        if count >= min_history and np.isfinite(val):
            var = m2 / max(count - 1, 1)
            std = math.sqrt(var) if var > 1e-12 else np.nan
            if np.isfinite(std) and std > 0.0:
                out[i] = (val - mean) / std
        if np.isfinite(val):
            count += 1
            delta = val - mean
            mean += delta / count
            m2 += delta * (val - mean)
    return out


def _causal_harmonic_detrend(
    dates: list[date],
    values: np.ndarray,
    min_history: int,
    ridge_alpha: float = 1e-3,
) -> np.ndarray:
    """Remueve estacionalidad anual/semianual con regresión expansiva estrictamente causal (<= t-1)."""
    n = values.size
    clean = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return clean

    t0 = dates[0]
    t_days = np.array([(d - t0).days for d in dates], dtype=np.float64)
    w1 = 2.0 * math.pi / 365.25
    w2 = 4.0 * math.pi / 365.25

    x_mat = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            np.cos(w1 * t_days),
            np.sin(w1 * t_days),
            np.cos(w2 * t_days),
            np.sin(w2 * t_days),
        ]
    )

    p = x_mat.shape[1]
    xtx = ridge_alpha * np.eye(p, dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    count = 0

    for i in range(n):
        xi = x_mat[i]
        yi = values[i]
        if count >= min_history and np.isfinite(yi):
            beta = np.linalg.solve(xtx, xty)
            clean[i] = yi - float(xi @ beta)
        if np.isfinite(yi):
            xtx += np.outer(xi, xi)
            xty += xi * yi
            count += 1
    return clean


def _stretching_dvv(
    cur_ccf: np.ndarray,
    ref_ccf: np.ndarray,
    lags_s: np.ndarray,
    coda_mask: np.ndarray,
    eps_grid: np.ndarray,
) -> tuple[float, float]:
    """Estima dv/v (%) y CC_max en la ventana de coda simétrica mediante stretching."""
    ref_win = ref_ccf[coda_mask]
    ref_norm = float(np.linalg.norm(ref_win))
    if ref_norm <= 1e-12:
        return np.nan, np.nan

    t_coda = lags_s[coda_mask]
    # Para cada epsilon, evaluamos cur_ccf(t * (1 + eps)) en la ventana de coda
    # Si el medio se acelera (dv/v > 0), los arribos llegan antes -> t_cur = t_ref * (1 - dv/v)
    # Por tanto, al evaluar cur_ccf en t * (1 + eps), el máximo ocurre en eps = -dv/v => dv/v = -eps_best
    best_cc = -1.0
    best_eps = 0.0

    for eps in eps_grid:
        stretched = np.interp(t_coda * (1.0 + eps), lags_s, cur_ccf, left=0.0, right=0.0)
        s_norm = float(np.linalg.norm(stretched))
        if s_norm <= 1e-12:
            continue
        cc = float(np.dot(ref_win, stretched) / (ref_norm * s_norm))
        if cc > best_cc:
            best_cc = cc
            best_eps = float(eps)

    if best_cc < -0.5:
        return np.nan, np.nan
    dvv_pct = -best_eps * 100.0
    return dvv_pct, best_cc


def compute_interferometry_series(
    settings: Settings | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pl.DataFrame:
    """Calcula la serie diaria causal de dv/v y decorrelación de coda desde los cachés .npz."""
    cfg = settings or load_settings()
    an_cfg = cfg.signals.ambient_noise
    cache_root = cfg.storage.raw_dir / "ambient_noise" / "daily_cache"

    files = _list_cache_files(cache_root, start_date, end_date)
    if not files:
        raise FileNotFoundError(f"No se encontraron cachés diarios .npz en {cache_root}")

    first_d = files[0][0]
    last_d = files[-1][0]
    n_days = (last_d - first_d).days + 1
    dates = [first_d + timedelta(days=i) for i in range(n_days)]
    date_to_idx = {d: i for i, d in enumerate(dates)}

    # Inspeccionar dimensiones desde el primer archivo
    with np.load(files[0][1]) as sample:
        [str(x) for x in sample["pair_names"].tolist()]
        n_pairs, n_lags = sample["ccfs"].shape
        ccf_sr = float(sample["ccf_sr"])

    logger.info(
        "Cargando %d cachés CCF en grilla continua de %d días (%s -> %s) | %d pares x %d lags @ %.1f Hz",
        len(files),
        n_days,
        first_d.isoformat(),
        last_d.isoformat(),
        n_pairs,
        n_lags,
        ccf_sr,
    )

    ccf_cube = np.zeros((n_days, n_pairs, n_lags), dtype=np.float32)
    valid_mask = np.zeros((n_days, n_pairs), dtype=np.int32)

    for d, path in files:
        idx = date_to_idx[d]
        with np.load(path) as npz:
            arr = npz["ccfs"]
            if arr.shape != (n_pairs, n_lags):
                continue
            finite_rows = np.all(np.isfinite(arr), axis=1) & (np.max(np.abs(arr), axis=1) > 0.0)
            ccf_cube[idx, finite_rows, :] = arr[finite_rows, :]
            valid_mask[idx, finite_rows] = 1

    # Sumas acumuladas para calcular moving stack [t-W+1, t] y referencia causal [t-R, t-1] en O(1)
    cum_ccf = np.zeros((n_days + 1, n_pairs, n_lags), dtype=np.float64)
    cum_cnt = np.zeros((n_days + 1, n_pairs), dtype=np.int32)
    np.cumsum(ccf_cube, axis=0, out=cum_ccf[1:])
    np.cumsum(valid_mask, axis=0, out=cum_cnt[1:])

    half_lags = n_lags // 2
    lags_s = np.arange(-half_lags, half_lags + 1, dtype=np.float64) / ccf_sr
    coda_mask = (np.abs(lags_s) >= an_cfg.dvv_coda_min_s) & (np.abs(lags_s) <= an_cfg.dvv_coda_max_s)

    max_eps = an_cfg.dvv_stretch_max_pct / 100.0
    eps_grid = np.linspace(-max_eps, max_eps, an_cfg.dvv_stretch_steps, dtype=np.float64)

    w_cur = an_cfg.dvv_moving_stack_days
    min_cur = max(3, w_cur // 3)
    w_ref = an_cfg.dvv_ref_window_days
    min_ref = an_cfg.dvv_ref_min_days
    min_cc = an_cfg.dvv_min_cc_valid

    dvv_med = np.full(n_days, np.nan, dtype=np.float64)
    dvv_iqr = np.full(n_days, np.nan, dtype=np.float64)
    decorr_med = np.full(n_days, np.nan, dtype=np.float64)
    cc_med = np.full(n_days, np.nan, dtype=np.float64)
    n_pairs_valid = np.zeros(n_days, dtype=np.int32)

    for t in range(n_days):
        # Referencia estrictamente causal: [t - w_ref, t - 1]
        ref_start = max(0, t - w_ref)
        ref_end = t  # exclusivo en indexación de cum_ccf => incluye hasta t-1
        cur_start = max(0, t - w_cur + 1)
        cur_end = t + 1  # incluye hasta t

        ref_counts = cum_cnt[ref_end] - cum_cnt[ref_start]
        cur_counts = cum_cnt[cur_end] - cum_cnt[cur_start]

        day_dvv: list[float] = []
        day_cc: list[float] = []

        for p_idx in range(n_pairs):
            if ref_counts[p_idx] < min_ref or cur_counts[p_idx] < min_cur:
                continue
            ref_stack = (cum_ccf[ref_end, p_idx] - cum_ccf[ref_start, p_idx]) / ref_counts[p_idx]
            cur_stack = (cum_ccf[cur_end, p_idx] - cum_ccf[cur_start, p_idx]) / cur_counts[p_idx]

            dvv_val, cc_val = _stretching_dvv(cur_stack, ref_stack, lags_s, coda_mask, eps_grid)
            if np.isfinite(dvv_val) and np.isfinite(cc_val) and cc_val >= min_cc:
                day_dvv.append(dvv_val)
                day_cc.append(cc_val)

        n_pairs_valid[t] = len(day_dvv)
        if len(day_dvv) >= 2:
            arr_dvv = np.array(day_dvv, dtype=np.float64)
            arr_cc = np.array(day_cc, dtype=np.float64)
            dvv_med[t] = float(np.median(arr_dvv))
            q75, q25 = np.percentile(arr_dvv, [75, 25])
            dvv_iqr[t] = float(q75 - q25)
            cc_med[t] = float(np.median(arr_cc))
            decorr_med[t] = float(1.0 - cc_med[t])

    # Remoción causal de estacionalidad oceánica (<= t-1)
    dvv_clean = _causal_harmonic_detrend(dates, dvv_med, min_history=an_cfg.seasonal_min_days)
    # Si el periodo piloto es corto (< seasonal_min_days + calentamiento), usamos dvv_med para el z-score si clean es todo nulo
    base_for_z = dvv_clean if int(np.sum(np.isfinite(dvv_clean))) >= an_cfg.zscore_min_days else dvv_med

    # Polaridad física: caída de velocidad (dv/v negativo) -> zscore positivo (daño / microfracturamiento)
    dvv_drop_z = -_causal_expanding_zscore(base_for_z, min_history=an_cfg.zscore_min_days)
    decorr_z = _causal_expanding_zscore(decorr_med, min_history=an_cfg.zscore_min_days)

    return pl.DataFrame(
        {
            "obs_date": dates,
            "noise_n_pairs_valid": n_pairs_valid,
            "noise_dvv_med_pct": dvv_med,
            "noise_dvv_iqr_pct": dvv_iqr,
            "noise_dvv_clean_pct": dvv_clean,
            "noise_dvv_drop_zscore": dvv_drop_z,
            "noise_coda_cc_med": cc_med,
            "noise_coda_decorr_med": decorr_med,
            "noise_coda_decorr_zscore": decorr_z,
        }
    )