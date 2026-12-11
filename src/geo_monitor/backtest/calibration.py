"""Calibración probabilística estrictamente causal: percentil histórico y ganancia probabilística."""

import numpy as np
import polars as pl

from geo_monitor.config import BacktestConfig


def causal_historical_percentile(scores: np.ndarray, min_history: int) -> np.ndarray:
    """Calcula el percentil histórico [0, 100] del día t usando únicamente scores <= t - 1."""
    n = scores.size
    pct = np.full(n, np.nan, dtype=np.float64)
    hist: list[float] = []

    for t in range(n):
        v = scores[t]
        if len(hist) >= min_history and np.isfinite(v):
            arr = np.asarray(hist, dtype=np.float64)
            pct[t] = 100.0 * float(np.mean(arr <= v))
        if np.isfinite(v):
            hist.append(float(v))

    return pct


def causal_probability_gain(
    scores: np.ndarray,
    y_target: np.ndarray,
    horizon_days: int,
    min_history: int,
    min_exceed_samples: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula tasa base, probabilidad condicional y factor de ganancia usando solo <= t - 1 - H."""
    n = scores.size
    base_rate = np.full(n, np.nan, dtype=np.float64)
    cond_prob = np.full(n, np.nan, dtype=np.float64)
    prob_gain = np.full(n, np.nan, dtype=np.float64)

    for t in range(min_history + horizon_days + 1, n):
        v = scores[t]
        if not np.isfinite(v):
            continue

        # Solo pasado completamente resuelto: s <= t - 1 - H
        past_s = scores[: t - horizon_days]
        past_y = y_target[: t - horizon_days]
        valid = np.isfinite(past_s)

        if int(np.sum(valid)) < min_history:
            continue

        ps = past_s[valid]
        py = past_y[valid]
        p_base = float(np.mean(py))
        base_rate[t] = p_base

        if p_base <= 1e-9:
            continue

        # Tasa condicional cuando el score histórico superó el nivel actual (con mínimo muestral)
        exceed = ps >= v
        if int(np.sum(exceed)) < min_exceed_samples:
            # Si v es extremo, usa los top min_exceed_samples históricos para estabilidad
            top_idx = np.argsort(ps)[-min_exceed_samples:]
            p_cond = float(np.mean(py[top_idx]))
        else:
            p_cond = float(np.mean(py[exceed]))

        cond_prob[t] = p_cond
        prob_gain[t] = p_cond / p_base

    return base_rate, cond_prob, prob_gain


def calibrate_daily_scores(
    df_wf: pl.DataFrame,
    cfg: BacktestConfig,
) -> pl.DataFrame:
    """Agrega percentiles históricos y factores de ganancia causales a los scores walk-forward."""
    y_target = df_wf["target_in_horizon"].to_numpy().astype(np.int8)
    s_phys = df_wf["score_physical"].to_numpy().astype(np.float64)
    s_lr = df_wf["score_logreg"].to_numpy().astype(np.float64)

    pct_phys = causal_historical_percentile(s_phys, min_history=cfg.warmup_days)
    base_r, cond_p, gain_phys = causal_probability_gain(
        scores=s_phys,
        y_target=y_target,
        horizon_days=cfg.forecast_horizon_days,
        min_history=cfg.warmup_days,
    )

    pct_lr = causal_historical_percentile(s_lr, min_history=cfg.warmup_days)
    _, _, gain_lr = causal_probability_gain(
        scores=s_lr,
        y_target=y_target,
        horizon_days=cfg.forecast_horizon_days,
        min_history=cfg.warmup_days,
    )

    return df_wf.with_columns(
        pl.Series("pct_physical", pct_phys),
        pl.Series("base_rate_horizon", base_r),
        pl.Series("cond_prob_physical", cond_p),
        pl.Series("prob_gain_physical", gain_phys),
        pl.Series("pct_logreg", pct_lr),
        pl.Series("prob_gain_logreg", gain_lr),
    )