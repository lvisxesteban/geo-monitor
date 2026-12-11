"""Detectores causales de cambios de tendencia (Hamed & Rao, Theil-Sen, PELT)."""

import numpy as np
import polars as pl
import ruptures as rpt
from scipy import stats

from geo_monitor.config import FeaturesConfig
from geo_monitor.features.spatial_pca import CausalPCAResult


def hamed_rao_mk_test(
    y: np.ndarray,
    alpha_acf: float = 0.05,
    max_lag: int = 10,
) -> tuple[float, float, float]:
    """Test de Mann-Kendall modificado (Hamed & Rao, 1998) con corrección de autocorrelación.

    Retorna:
      - z_hr: estadístico Z corregido por varianza efectiva.
      - sen_slope_mm_yr: pendiente de Theil-Sen en mm/año.
      - n_eff_ratio: factor de corrección n / n*.
    """
    valid_idx = np.flatnonzero(~np.isnan(y))
    n = valid_idx.size
    if n < 10:
        return np.nan, np.nan, np.nan

    t = valid_idx.astype(np.float64)
    x = y[valid_idx].astype(np.float64)

    # Pares (i < j) vectorizados para estadístico S y pendiente de Theil-Sen
    i_idx, j_idx = np.triu_indices(n, k=1)
    dx = x[j_idx] - x[i_idx]
    dt = t[j_idx] - t[i_idx]

    s_stat = float(np.sum(np.sign(dx)))
    sen_slope_day = float(np.median(dx / dt))
    sen_slope_yr = sen_slope_day * 365.25

    # Varianza estándar de S con corrección por empates
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    _, tie_counts = np.unique(x, return_counts=True)
    ties = tie_counts[tie_counts > 1]
    if ties.size > 0:
        var_s -= float(np.sum(ties * (ties - 1) * (2 * ties + 5)) / 18.0)

    if var_s <= 1e-12:
        return 0.0, sen_slope_yr, 1.0

    # Detrending con pendiente de Theil-Sen y autocorrelación de rangos (Hamed & Rao)
    detrended = x - sen_slope_day * (t - t[0])
    ranks = stats.rankdata(detrended)
    r_centered = ranks - np.mean(ranks)
    r_denom = float(np.dot(r_centered, r_centered))

    n_eff_ratio = 1.0
    if r_denom > 1e-12:
        z_crit = float(stats.norm.ppf(1.0 - alpha_acf / 2.0))
        limit_lag = min(max_lag, n - 3)
        acf_sum = 0.0

        for k in range(1, limit_lag + 1):
            rk = float(np.dot(r_centered[:-k], r_centered[k:]) / r_denom)
            # Solo incluir lags estadísticamente significativos
            if abs(rk) > z_crit / np.sqrt(n):
                acf_sum += (n - k) * (n - k - 1) * (n - k - 2) * rk

        correction = 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * acf_sum
        # Piso de seguridad para evitar varianza efectiva colapsada ante autocorrelación negativa
        n_eff_ratio = max(correction, 0.25)

    var_mod = var_s * n_eff_ratio
    if s_stat > 0:
        z_hr = (s_stat - 1.0) / np.sqrt(var_mod)
    elif s_stat < 0:
        z_hr = (s_stat + 1.0) / np.sqrt(var_mod)
    else:
        z_hr = 0.0

    return float(z_hr), float(sen_slope_yr), float(n_eff_ratio)


def _rolling_hamed_rao(
    series: np.ndarray,
    window: int,
    min_valid: int,
    alpha_acf: float,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aplica Hamed & Rao en ventana móvil estrictamente causal [t - W + 1, t]."""
    n_days = series.size
    z_arr = np.full(n_days, np.nan, dtype=np.float64)
    slope_arr = np.full(n_days, np.nan, dtype=np.float64)
    neff_arr = np.full(n_days, np.nan, dtype=np.float64)

    for t in range(window - 1, n_days):
        win = series[t - window + 1 : t + 1]
        if int(np.sum(~np.isnan(win))) < min_valid:
            continue
        z_hr, slope_yr, ratio = hamed_rao_mk_test(win, alpha_acf=alpha_acf, max_lag=max_lag)
        z_arr[t] = z_hr
        slope_arr[t] = slope_yr
        neff_arr[t] = ratio

    return z_arr, slope_arr, neff_arr


def _rolling_station_westward_vel_frac(
    clean_e: np.ndarray,
    window: int,
    min_days: int,
    vel_threshold_mm_yr: float,
    min_stations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula fracción de estaciones con velocidad OLS causal hacia el Oeste (< umbral)."""
    n_days, _n_sta = clean_e.shape
    frac_west = np.full(n_days, np.nan, dtype=np.float64)
    med_vel = np.full(n_days, np.nan, dtype=np.float64)
    t_grid = np.arange(window, dtype=np.float64)

    for t in range(window - 1, n_days):
        win = clean_e[t - window + 1 : t + 1]  # shape (window, n_sta)
        valid = ~np.isnan(win)
        counts = np.sum(valid, axis=0)
        ok_sta = counts >= min_days
        if int(np.sum(ok_sta)) < min_stations:
            continue

        # Pendiente OLS vectorizada sobre estaciones con suficientes días válidos
        w_ok = win[:, ok_sta]
        m_ok = valid[:, ok_sta].astype(np.float64)
        c_ok = counts[ok_sta].astype(np.float64)

        t_mat = t_grid[:, None] * m_ok
        y_mat = np.where(valid[:, ok_sta], w_ok, 0.0)

        t_mean = np.sum(t_mat, axis=0) / c_ok
        y_mean = np.sum(y_mat, axis=0) / c_ok

        dt = (t_grid[:, None] - t_mean[None, :]) * m_ok
        dy = (y_mat - y_mean[None, :]) * m_ok

        denom = np.sum(dt * dt, axis=0)
        slopes_yr = np.where(denom > 1e-9, (np.sum(dt * dy, axis=0) / denom) * 365.25, np.nan)
        slopes_yr = slopes_yr[~np.isnan(slopes_yr)]

        if slopes_yr.size >= min_stations:
            frac_west[t] = float(np.mean(slopes_yr <= vel_threshold_mm_yr))
            med_vel[t] = float(np.median(slopes_yr))

    return frac_west, med_vel


def _rolling_causal_pelt(
    series_e: np.ndarray,
    series_n: np.ndarray,
    cfg: FeaturesConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Detecta cambios de régimen recientes usando PELT estrictamente dentro de [t - W + 1, t]."""
    n_days = series_e.size
    days_since_cp = np.full(n_days, np.nan, dtype=np.float64)
    recent_cp_flag = np.zeros(n_days, dtype=np.int8)

    if not cfg.pelt_enabled:
        return days_since_cp, recent_cp_flag

    win_len = cfg.pelt_window_days
    min_obs = max(cfg.pelt_min_size * 3, int(win_len * 0.65))

    for t in range(win_len - 1, n_days):
        we = series_e[t - win_len + 1 : t + 1]
        wn = series_n[t - win_len + 1 : t + 1]
        valid = ~np.isnan(we) & ~np.isnan(wn)
        if int(np.sum(valid)) < min_obs:
            continue

        # Estandarización estrictamente local a la ventana pasada (usando MAD robusto)
        ve = we[valid]
        vn = wn[valid]
        se = max(float(np.median(np.abs(ve - np.median(ve)))) * 1.4826, 0.5)
        sn = max(float(np.median(np.abs(vn - np.median(vn)))) * 1.4826, 0.5)

        sig = np.column_stack([(ve - np.median(ve)) / se, (vn - np.median(vn)) / sn])
        algo = rpt.Pelt(model="l2", min_size=cfg.pelt_min_size, jump=cfg.pelt_jump)
        cps = algo.fit(sig).predict(pen=cfg.pelt_penalty)

        # ruptures incluye el índice final len(sig) como último elemento
        internal_cps = [cp for cp in cps if cp < sig.shape[0]]
        if internal_cps:
            valid_positions = np.flatnonzero(valid)
            last_cp_pos = int(valid_positions[internal_cps[-1]])
            age_days = (win_len - 1) - last_cp_pos
            days_since_cp[t] = float(age_days)
            if age_days <= cfg.pelt_recent_days:
                recent_cp_flag[t] = 1
        else:
            days_since_cp[t] = float(win_len)

    return days_since_cp, recent_cp_flag


def compute_geodetic_anomalies(
    pca_res: CausalPCAResult,
    cfg: FeaturesConfig,
) -> pl.DataFrame:
    """Calcula detectores causales de cambio de tendencia y el score geodésico diario."""
    df_coh = pca_res.daily_coherence
    net_e = df_coh["net_res_e_mm"].to_numpy()
    net_n = df_coh["net_res_n_mm"].to_numpy()
    coh_r = df_coh["spatial_coherence_r"].to_numpy()
    frac_west_pos = df_coh["frac_stations_west_e"].to_numpy()

    # 1. Mann-Kendall modificado (Hamed & Rao) en East y North limpios de CME
    mk_z_e, sen_vel_e, neff_e = _rolling_hamed_rao(
        net_e,
        window=cfg.mk_window_days,
        min_valid=cfg.mk_min_valid_days,
        alpha_acf=cfg.mk_alpha_acf,
        max_lag=cfg.mk_max_lag,
    )
    mk_z_n, sen_vel_n, _ = _rolling_hamed_rao(
        net_n,
        window=cfg.mk_window_days,
        min_valid=cfg.mk_min_valid_days,
        alpha_acf=cfg.mk_alpha_acf,
        max_lag=cfg.mk_max_lag,
    )

    # 2. Fracción de estaciones con tendencia negativa (retroceso al Oeste) en ventana móvil
    frac_vel_west_e, med_sta_vel_e = _rolling_station_westward_vel_frac(
        pca_res.clean_e,
        window=cfg.station_vel_window_days,
        min_days=cfg.station_vel_min_days,
        vel_threshold_mm_yr=cfg.westward_vel_threshold_mm_yr,
        min_stations=cfg.pca_min_stations,
    )

    # 3. PELT causal sobre ventana [t - W + 1, t]
    pelt_days_cp, pelt_recent_cp = _rolling_causal_pelt(net_e, net_n, cfg)

    # 4. Score continuo de anomalía geodésica (físico y sin data leakage):
    #    Prioriza retrocesos al Oeste en East (mk_z_e < 0) respaldados por coherencia espacial
    #    multi-estación (frac_vel_west_e, frac_west_pos, spatial_coherence_r) y PELT reciente.
    west_z_strength = np.maximum(0.0, -np.nan_to_num(mk_z_e, nan=0.0))
    north_z_strength = np.abs(np.nan_to_num(mk_z_n, nan=0.0))

    coherence_weight = (
        0.5 * np.nan_to_num(frac_vel_west_e, nan=0.0)
        + 0.3 * np.nan_to_num(frac_west_pos, nan=0.0)
        + 0.2 * np.nan_to_num(coh_r, nan=0.0)
    )
    pelt_boost = 1.0 + 0.25 * pelt_recent_cp.astype(np.float64)

    raw_score = (0.75 * west_z_strength + 0.25 * north_z_strength) * coherence_weight * pelt_boost
    valid_score = ~np.isnan(mk_z_e) & ~np.isnan(frac_vel_west_e)
    geo_score = np.where(valid_score, raw_score, np.nan)

    return df_coh.with_columns(
        pl.Series("mk_z_e", mk_z_e),
        pl.Series("mk_z_n", mk_z_n),
        pl.Series("mk_neff_ratio_e", neff_e),
        pl.Series("sen_vel_e_mm_yr", sen_vel_e),
        pl.Series("sen_vel_n_mm_yr", sen_vel_n),
        pl.Series("med_sta_vel_e_mm_yr", med_sta_vel_e),
        pl.Series("frac_vel_west_e", frac_vel_west_e),
        pl.Series("pelt_days_since_cp", pelt_days_cp),
        pl.Series("pelt_recent_cp", pelt_recent_cp),
        pl.Series("geodetic_anomaly_score", geo_score),
    )