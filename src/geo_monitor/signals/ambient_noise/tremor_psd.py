"""Métricas causales de Tremor No Volcánico (NVT) nocturno y coherencia multi-estación."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import numpy as np
import polars as pl

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.ambient_noise.interferometry import (
    _causal_expanding_zscore,
    _list_cache_files,
)

logger = logging.getLogger(__name__)


def compute_tremor_psd_series(
    settings: Settings | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pl.DataFrame:
    """Agrega métricas nocturnas de tremor (2-8 Hz) y coherencia multi-estación desde los cachés .npz."""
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

    with np.load(files[0][1]) as sample:
        n_sta = int(sample["nvt_rms_2_8"].size)

    log_rms_2_8 = np.full((n_days, n_sta), np.nan, dtype=np.float64)
    log_rms_01_05 = np.full((n_days, n_sta), np.nan, dtype=np.float64)
    log_ratio = np.full((n_days, n_sta), np.nan, dtype=np.float64)

    for d, path in files:
        idx = date_to_idx[d]
        with np.load(path) as npz:
            r28 = np.asarray(npz["nvt_rms_2_8"], dtype=np.float64)
            r01 = np.asarray(npz["nvt_rms_01_05"], dtype=np.float64)
            rat = np.asarray(npz["nvt_ratio"], dtype=np.float64)
            if r28.size != n_sta:
                continue
            log_rms_2_8[idx] = np.where(r28 > 0.0, np.log10(r28), np.nan)
            log_rms_01_05[idx] = np.where(r01 > 0.0, np.log10(r01), np.nan)
            log_ratio[idx] = np.where(rat > 0.0, np.log10(rat), np.nan)

    # Z-score estrictamente causal (<= t-1) por estación para medir exceso simultáneo multi-estación
    z_sta_2_8 = np.full((n_days, n_sta), np.nan, dtype=np.float64)
    z_sta_ratio = np.full((n_days, n_sta), np.nan, dtype=np.float64)
    for s in range(n_sta):
        z_sta_2_8[:, s] = _causal_expanding_zscore(log_rms_2_8[:, s], min_history=an_cfg.zscore_min_days)
        z_sta_ratio[:, s] = _causal_expanding_zscore(log_ratio[:, s], min_history=an_cfg.zscore_min_days)

    n_sta_active = np.sum(np.isfinite(log_rms_2_8), axis=1).astype(np.int32)
    net_log_rms_2_8 = np.full(n_days, np.nan, dtype=np.float64)
    net_log_ratio = np.full(n_days, np.nan, dtype=np.float64)
    net_z_2_8 = np.full(n_days, np.nan, dtype=np.float64)
    net_z_ratio = np.full(n_days, np.nan, dtype=np.float64)
    coherent_frac = np.full(n_days, np.nan, dtype=np.float64)

    z_thresh = an_cfg.nvt_coherent_z_thresh

    for t in range(n_days):
        v_r = log_rms_2_8[t]
        v_rat = log_ratio[t]
        if int(np.sum(np.isfinite(v_r))) >= 2:
            net_log_rms_2_8[t] = float(np.nanmedian(v_r))
        if int(np.sum(np.isfinite(v_rat))) >= 2:
            net_log_ratio[t] = float(np.nanmedian(v_rat))

        v_z = z_sta_2_8[t]
        fin_z = np.isfinite(v_z)
        n_fin = int(np.sum(fin_z))
        if n_fin >= 2:
            net_z_2_8[t] = float(np.nanmedian(v_z))
            coherent_frac[t] = float(np.sum(v_z[fin_z] >= z_thresh) / n_fin)

        v_zr = z_sta_ratio[t]
        if int(np.sum(np.isfinite(v_zr))) >= 2:
            net_z_ratio[t] = float(np.nanmedian(v_zr))

    return pl.DataFrame(
        {
            "obs_date": dates,
            "nvt_n_stations_active": n_sta_active,
            "nvt_log10_rms_2_8hz": net_log_rms_2_8,
            "nvt_log10_ratio": net_log_ratio,
            "nvt_rms_2_8hz_zscore": net_z_2_8,
            "nvt_ratio_zscore": net_z_ratio,
            "nvt_coherent_frac": coherent_frac,
        }
    )