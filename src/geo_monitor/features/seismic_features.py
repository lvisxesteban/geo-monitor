"""Features causales de micro-sismicidad (tasa, z-score, Benioff/M0, b-value Aki-Utsu)."""

from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import FeaturesConfig

LOG10_E = float(np.log10(np.e))


def _estimate_maxc_mc(mags: np.ndarray, bin_width: float, correction: float) -> float:
    """Estima magnitud de completitud Mc por Máxima Curvatura (MAXC) + corrección."""
    if mags.size < 30:
        return np.nan
    rounded = np.round(mags / bin_width) * bin_width
    vals, counts = np.unique(rounded, return_counts=True)
    mode_mag = float(vals[int(np.argmax(counts))])
    return mode_mag + correction


def _aki_utsu_bvalue(
    mags: np.ndarray,
    mc: float,
    bin_width: float,
    min_events: int,
) -> tuple[float, float]:
    """Calcula b-value (Aki-Utsu MLE) y su incertidumbre (Shi & Bolt, 1982)."""
    above = mags[mags >= mc]
    n = above.size
    if n < min_events or np.isnan(mc):
        return np.nan, np.nan

    m_mean = float(np.mean(above))
    denom = m_mean - (mc - bin_width / 2.0)
    if denom <= 1e-6:
        return np.nan, np.nan

    b_val = LOG10_E / denom
    # Incertidumbre de Shi & Bolt (1982)
    var_m = float(np.sum((above - m_mean) ** 2) / (n * (n - 1)))
    sigma_b = 2.30 * (b_val**2) * float(np.sqrt(var_m))
    return float(b_val), float(sigma_b)


def _causal_expanding_zscore(values: np.ndarray, min_history: int) -> np.ndarray:
    """Z-score estrictamente causal usando solo datos históricos <= t - 1."""
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)

    running_sum = 0.0
    running_sq = 0.0
    count = 0

    for t in range(n):
        val = values[t]
        if count >= min_history and not np.isnan(val):
            mean = running_sum / count
            var = max((running_sq / count) - (mean * mean), 0.0)
            std = float(np.sqrt(var))
            if std > 1e-9:
                z[t] = (val - mean) / std

        if not np.isnan(val):
            running_sum += val
            running_sq += val * val
            count += 1

    return z


def compute_seismic_features(
    df_earthquakes: pl.DataFrame,
    date_grid: pl.DataFrame,
    cfg: FeaturesConfig,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Calcula métricas sísmicas móviles hacia atrás (7, 15, 30d) alineadas a date_grid."""
    df_eq = df_earthquakes.with_columns(
        pl.col("time_utc").dt.date().alias("obs_date")
    ).sort("obs_date")

    if cutoff_date is not None:
        df_eq = df_eq.filter(pl.col("obs_date") <= cutoff_date)

    grid_dates = date_grid["obs_date"].to_numpy().astype("datetime64[D]")
    n_days = grid_dates.size

    eq_dates = df_eq["obs_date"].to_numpy().astype("datetime64[D]")
    eq_mags = df_eq["magnitude"].cast(pl.Float64).to_numpy()

    # Pre-cálculo de momento sísmico (N*m) y raíz de energía de Benioff (J^0.5) por evento
    eq_m0 = np.power(10.0, 1.5 * eq_mags + 9.1)
    eq_sqrt_e = np.power(10.0, 0.5 * (1.5 * eq_mags + 4.8))

    # Determinar Mc diario de forma causal
    mc_daily = np.full(n_days, cfg.mc_fixed, dtype=np.float64)
    if cfg.mc_mode == "causal_maxc":
        for t in range(n_days):
            d_end = grid_dates[t]
            d_start = d_end - np.timedelta64(cfg.mc_maxc_window_days - 1, "D")
            lo = int(np.searchsorted(eq_dates, d_start, side="left"))
            hi = int(np.searchsorted(eq_dates, d_end, side="right"))
            est = _estimate_maxc_mc(eq_mags[lo:hi], cfg.mc_bin_width, cfg.mc_maxc_correction)
            mc_daily[t] = est if not np.isnan(est) else cfg.mc_fixed

    cols: dict[str, np.ndarray | pl.Series] = {
        "obs_date": date_grid["obs_date"],
        "seismic_mc_used": mc_daily,
    }

    # Conteo diario bruto (>= Mc) para referencia
    daily_count = np.zeros(n_days, dtype=np.int32)
    daily_max_mag = np.full(n_days, np.nan, dtype=np.float64)
    for t in range(n_days):
        d = grid_dates[t]
        lo = int(np.searchsorted(eq_dates, d, side="left"))
        hi = int(np.searchsorted(eq_dates, d, side="right"))
        if hi > lo:
            sub_m = eq_mags[lo:hi]
            above = sub_m[sub_m >= mc_daily[t]]
            daily_count[t] = int(above.size)
            if above.size > 0:
                daily_max_mag[t] = float(np.max(above))

    cols["eq_count_1d"] = daily_count
    cols["eq_max_mag_1d"] = daily_max_mag

    # Métricas por ventana móvil hacia atrás [t - W + 1, t]
    for w in cfg.seismic_windows_days:
        cnt_w = np.zeros(n_days, dtype=np.int32)
        rate_w = np.zeros(n_days, dtype=np.float64)
        log_m0_w = np.zeros(n_days, dtype=np.float64)
        log_benioff_w = np.zeros(n_days, dtype=np.float64)
        bval_w = np.full(n_days, np.nan, dtype=np.float64)
        bsig_w = np.full(n_days, np.nan, dtype=np.float64)

        for t in range(n_days):
            d_end = grid_dates[t]
            d_start = d_end - np.timedelta64(w - 1, "D")
            lo = int(np.searchsorted(eq_dates, d_start, side="left"))
            hi = int(np.searchsorted(eq_dates, d_end, side="right"))
            if hi <= lo:
                continue

            sub_m = eq_mags[lo:hi]
            mask = sub_m >= mc_daily[t]
            n_ev = int(np.sum(mask))
            if n_ev == 0:
                continue

            cnt_w[t] = n_ev
            rate_w[t] = n_ev / float(w)
            log_m0_w[t] = float(np.log10(1.0 + np.sum(eq_m0[lo:hi][mask])))
            log_benioff_w[t] = float(np.log10(1.0 + np.sum(eq_sqrt_e[lo:hi][mask])))

            b_est, b_err = _aki_utsu_bvalue(
                sub_m[mask],
                mc=float(mc_daily[t]),
                bin_width=cfg.mc_bin_width,
                min_events=cfg.bval_min_events,
            )
            bval_w[t] = b_est
            bsig_w[t] = b_err

        z_rate_w = _causal_expanding_zscore(rate_w, cfg.seismic_baseline_min_days)

        cols[f"eq_count_{w}d"] = cnt_w
        cols[f"eq_rate_{w}d"] = rate_w
        cols[f"eq_rate_zscore_{w}d"] = z_rate_w
        cols[f"eq_log10_m0_{w}d"] = log_m0_w
        cols[f"eq_log10_benioff_{w}d"] = log_benioff_w
        cols[f"eq_bvalue_{w}d"] = bval_w
        cols[f"eq_bvalue_err_{w}d"] = bsig_w

    return pl.DataFrame(cols)