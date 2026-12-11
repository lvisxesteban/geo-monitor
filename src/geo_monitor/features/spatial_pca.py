"""Remoción causal de Common Mode Error (PCA) y métricas de coherencia espacial."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from geo_monitor.config import FeaturesConfig


@dataclass
class CausalPCAResult:
    """Matrices limpias de CME y resumen diario de coherencia espacial."""

    dates: np.ndarray               # shape (T,) datetime64[D]
    stations: list[str]             # shape (N,)
    clean_e: np.ndarray             # shape (T, N) en mm
    clean_n: np.ndarray             # shape (T, N) en mm
    clean_u: np.ndarray             # shape (T, N) en mm
    cme_e: np.ndarray               # shape (T,) modo común East
    cme_n: np.ndarray               # shape (T,) modo común North
    cme_u: np.ndarray               # shape (T,) modo común Up
    daily_coherence: pl.DataFrame   # Métricas diarias consolidadas de red


def build_synchronized_matrix(
    df_residuals: pl.DataFrame,
    stations: list[str],
    value_col: str,
    outlier_col: str,
    date_grid: pl.DataFrame,
) -> np.ndarray:
    """Construye matriz (T, N) sincronizada por fecha excluyendo outliers sin interpolar."""
    df_clean = (
        df_residuals.with_columns(
            pl.when(pl.col(outlier_col))
            .then(None)
            .otherwise(pl.col(value_col))
            .alias("_val")
        )
        .select(["obs_date", "station_id", "_val"])
    )

    pivoted = df_clean.pivot(on="station_id", index="obs_date", values="_val")
    aligned = date_grid.join(pivoted, on="obs_date", how="left").sort("obs_date")

    # Garantizar orden consistente de columnas para las 15 estaciones
    cols = []
    for sta in stations:
        if sta in aligned.columns:
            cols.append(aligned[sta].cast(pl.Float64).to_numpy())
        else:
            cols.append(np.full(aligned.height, np.nan, dtype=np.float64))

    return np.column_stack(cols)


def _pairwise_covariance(window_x: np.ndarray, min_pair_obs: int) -> np.ndarray:
    """Calcula covarianza por pares en ventana histórica (<= t) proyectada a matriz PSD."""
    window_x.shape[1]
    valid = ~np.isnan(window_x)
    counts = valid.T.astype(np.float64) @ valid.astype(np.float64)

    # Centrar cada estación con su media válida dentro de la ventana pasada
    with np.errstate(invalid="ignore"):
        means = np.nanmean(window_x, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    centered = np.where(valid, window_x - means[None, :], 0.0)

    denom = np.maximum(counts - 1.0, 1.0)
    cov = (centered.T @ centered) / denom
    cov = np.where(counts >= min_pair_obs, cov, 0.0)

    # Simetrizar y asegurar semidefinida positiva recortando autovalores negativos
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    return (eigvecs * eigvals) @ eigvecs.T


def _top_eigenvectors(cov: np.ndarray, n_components: int) -> tuple[np.ndarray, float]:
    """Retorna los K autovectores dominantes con signo estable y fracción de varianza."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    total_var = float(np.sum(np.maximum(eigvals, 0.0)))
    if total_var <= 1e-12:
        return np.zeros((cov.shape[0], n_components), dtype=np.float64), 0.0

    k = min(n_components, cov.shape[0])
    V = eigvecs[:, :k].copy()
    # Fijar signo para que el modo común apunte consistentemente en dirección positiva
    for j in range(k):
        if np.sum(V[:, j]) < 0.0:
            V[:, j] *= -1.0

    exp_var_ratio = float(np.sum(eigvals[:k]) / total_var)
    return V, exp_var_ratio


def remove_cme_causal(
    X: np.ndarray,
    cfg: FeaturesConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aplica PCA estrictamente causal en ventana móvil para sustraer el CME.

    Retorna:
      - clean_X: matriz (T, N) libre de CME (NaN donde faltan datos o < min_stations).
      - cme_mode1: amplitud diaria del primer modo común (T,).
      - exp_var: varianza explicada por los modos CME en cada día (T,).
    """
    n_days, _n_sta = X.shape
    clean_X = np.full_like(X, np.nan, dtype=np.float64)
    cme_mode1 = np.full(n_days, np.nan, dtype=np.float64)
    exp_var = np.full(n_days, np.nan, dtype=np.float64)

    V_curr: np.ndarray | None = None
    var_curr = np.nan
    last_fit_idx = -cfg.pca_refit_step_days

    for t in range(n_days):
        active = ~np.isnan(X[t])
        n_active = int(np.sum(active))
        if n_active < cfg.pca_min_stations:
            continue

        # Re-ajustar base PCA solo usando historia <= t
        if (t + 1) >= cfg.pca_min_history_days and (
            V_curr is None or (t - last_fit_idx) >= cfg.pca_refit_step_days
        ):
            start = max(0, t - cfg.pca_window_days + 1)
            hist_window = X[start : t + 1]
            cov = _pairwise_covariance(hist_window, cfg.pca_min_pair_obs)
            V_cand, var_cand = _top_eigenvectors(cov, cfg.pca_n_components_cme)
            if var_cand > 0.0:
                V_curr = V_cand
                var_curr = var_cand
                last_fit_idx = t

        if V_curr is None:
            continue

        V_act = V_curr[active, :]
        x_act = X[t, active]

        # Proyección por mínimos cuadrados sobre las estaciones activas del día t
        if np.linalg.norm(V_act) < 1e-8:
            continue

        coeffs, *_ = np.linalg.lstsq(V_act, x_act, rcond=None)
        cme_proj = V_act @ coeffs

        clean_X[t, active] = x_act - cme_proj
        cme_mode1[t] = float(coeffs[0]) * float(np.mean(V_act[:, 0]))
        exp_var[t] = var_curr

    return clean_X, cme_mode1, exp_var


def _causal_rolling_mean_2d(X: np.ndarray, window: int, min_obs: int = 3) -> np.ndarray:
    """Media móvil causal (<= t) por estación tolerante a NaNs."""
    n_days, _n_sta = X.shape
    out = np.full_like(X, np.nan, dtype=np.float64)
    for t in range(n_days):
        start = max(0, t - window + 1)
        win = X[start : t + 1]
        counts = np.sum(~np.isnan(win), axis=0)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(win, axis=0)
        out[t] = np.where(counts >= min_obs, m, np.nan)
    return out


def compute_spatial_pca_features(
    df_residuals: pl.DataFrame,
    stations: list[str],
    cfg: FeaturesConfig,
    cutoff_date: date | None = None,
) -> CausalPCAResult:
    """Ejecuta remoción causal de CME en E, N (primarias) y U (secundaria) + coherencia diaria."""
    df = df_residuals.sort("obs_date")
    if cutoff_date is not None:
        df = df.filter(pl.col("obs_date") <= cutoff_date)

    if df.is_empty():
        raise ValueError("gnss_residuals está vacío para el rango solicitado.")

    min_date = df["obs_date"].min()
    max_date = df["obs_date"].max()
    date_grid = pl.DataFrame(
        {"obs_date": pl.date_range(min_date, max_date, interval="1d", eager=True)}
    )

    # Prioridad horizontal: E y N usan is_outlier; Up usa is_outlier_u de forma independiente
    mat_e = build_synchronized_matrix(df, stations, "res_e", "is_outlier", date_grid)
    mat_n = build_synchronized_matrix(df, stations, "res_n", "is_outlier", date_grid)
    mat_u = build_synchronized_matrix(df, stations, "res_u", "is_outlier_u", date_grid)

    clean_e, cme_e, exp_var_e = remove_cme_causal(mat_e, cfg)
    clean_n, cme_n, exp_var_n = remove_cme_causal(mat_n, cfg)
    clean_u, cme_u, _ = remove_cme_causal(mat_u, cfg)

    # Suavizado causal corto (ej. 7d) para vector de anomalía espacial menos ruidoso
    smooth_e = _causal_rolling_mean_2d(clean_e, cfg.coherence_smooth_days, min_obs=3)
    smooth_n = _causal_rolling_mean_2d(clean_n, cfg.coherence_smooth_days, min_obs=3)

    n_days = date_grid.height
    n_active_h = np.zeros(n_days, dtype=np.int32)
    net_e_mean = np.full(n_days, np.nan, dtype=np.float64)
    net_n_mean = np.full(n_days, np.nan, dtype=np.float64)
    net_u_mean = np.full(n_days, np.nan, dtype=np.float64)
    vec_mag_mm = np.full(n_days, np.nan, dtype=np.float64)
    vec_azim_deg = np.full(n_days, np.nan, dtype=np.float64)
    coherence_r = np.full(n_days, np.nan, dtype=np.float64)
    frac_west_e = np.full(n_days, np.nan, dtype=np.float64)
    frac_same_sign_e = np.full(n_days, np.nan, dtype=np.float64)

    for t in range(n_days):
        valid_h = ~np.isnan(clean_e[t]) & ~np.isnan(clean_n[t])
        cnt = int(np.sum(valid_h))
        n_active_h[t] = cnt

        if cnt >= cfg.pca_min_stations:
            e_vals = clean_e[t, valid_h]
            n_vals = clean_n[t, valid_h]
            net_e_mean[t] = float(np.median(e_vals))
            net_n_mean[t] = float(np.median(n_vals))

            # Fracción de estaciones con signo dominante en East
            pos_frac = float(np.mean(e_vals > 0.0))
            neg_frac = float(np.mean(e_vals < 0.0))
            frac_same_sign_e[t] = max(pos_frac, neg_frac)

        valid_u = ~np.isnan(clean_u[t])
        if int(np.sum(valid_u)) >= cfg.pca_min_stations:
            net_u_mean[t] = float(np.median(clean_u[t, valid_u]))

        # Métricas vectoriales sobre anomalía suavizada causalmente
        valid_s = ~np.isnan(smooth_e[t]) & ~np.isnan(smooth_n[t])
        if int(np.sum(valid_s)) >= cfg.pca_min_stations:
            se = smooth_e[t, valid_s]
            sn = smooth_n[t, valid_s]

            mean_se = float(np.mean(se))
            mean_sn = float(np.mean(sn))
            vec_mag_mm[t] = float(np.hypot(mean_se, mean_sn))
            # Azimut geográfico: 0° = Norte, 90° = Este, 180° = Sur, 270° = Oeste
            vec_azim_deg[t] = float((np.degrees(np.arctan2(mean_se, mean_sn)) + 360.0) % 360.0)

            # Longitud del vector resultante normalizado R in [0, 1] (coherencia direccional)
            norms = np.hypot(se, sn)
            nonzero = norms > 1e-6
            if int(np.sum(nonzero)) >= cfg.pca_min_stations:
                ux = se[nonzero] / norms[nonzero]
                uy = sn[nonzero] / norms[nonzero]
                coherence_r[t] = float(np.hypot(np.mean(ux), np.mean(uy)))

            # Fracción de estaciones desviándose hacia el Oeste (retroceso tectónico)
            frac_west_e[t] = float(np.mean(se < -cfg.westward_threshold_mm))

    daily_coherence = pl.DataFrame(
        {
            "obs_date": date_grid["obs_date"],
            "n_active_stations": n_active_h,
            "cme_e_mm": cme_e,
            "cme_n_mm": cme_n,
            "cme_u_mm": cme_u,
            "pca_exp_var_e": exp_var_e,
            "pca_exp_var_n": exp_var_n,
            "net_res_e_mm": net_e_mean,
            "net_res_n_mm": net_n_mean,
            "net_res_u_mm": net_u_mean,
            "anomaly_vec_mag_mm": vec_mag_mm,
            "anomaly_vec_azim_deg": vec_azim_deg,
            "spatial_coherence_r": coherence_r,
            "frac_stations_west_e": frac_west_e,
            "frac_same_sign_e": frac_same_sign_e,
        }
    )

    return CausalPCAResult(
        dates=date_grid["obs_date"].to_numpy(),
        stations=stations,
        clean_e=clean_e,
        clean_n=clean_n,
        clean_u=clean_u,
        cme_e=cme_e,
        cme_n=cme_n,
        cme_u=cme_u,
        daily_coherence=daily_coherence,
    )