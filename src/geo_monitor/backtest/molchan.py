"""Diagrama de Molchan, Area Skill Score y prueba de significancia con ruido coloreado (IAAFT)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class MolchanResult:
    """Resultado completo del Diagrama de Molchan y validación contra ruido coloreado."""

    model_name: str
    tau: np.ndarray
    nu: np.ndarray
    thresholds: np.ndarray
    area_under_curve: float
    area_skill_score: float
    p_value_colored: float
    surrogate_ass_mean: float
    surrogate_ass_p95: float
    tau_grid: np.ndarray
    surrogate_nu_p05: np.ndarray
    surrogate_nu_p50: np.ndarray
    surrogate_nu_p95: np.ndarray
    n_eval_days: int
    n_target_events: int


def _rolling_past_max(scores: np.ndarray, horizon_days: int) -> np.ndarray:
    """Para cada día d, calcula max(scores[d - H : d]) (alerta activa que cubre el día d)."""
    n = scores.size
    alarm_level = np.full(n, np.nan, dtype=np.float64)
    for d in range(1, n):
        lo = max(0, d - horizon_days)
        window = scores[lo:d]
        valid = window[np.isfinite(window)]
        if valid.size > 0:
            alarm_level[d] = float(np.max(valid))
    return alarm_level


def compute_molchan_curve(
    scores: np.ndarray,
    event_day_mask: np.ndarray,
    horizon_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int]:
    """Calcula la curva de Molchan (tau, nu) barriendo todos los umbrales posibles."""
    alarm_level = _rolling_past_max(scores, horizon_days=horizon_days)
    valid_mask = np.isfinite(alarm_level)

    valid_levels = alarm_level[valid_mask]
    valid_events = event_day_mask[valid_mask].astype(bool)

    n_days = int(valid_levels.size)
    n_events = int(np.sum(valid_events))
    if n_days == 0 or n_events == 0:
        tau = np.array([0.0, 1.0])
        nu = np.array([1.0, 0.0])
        return tau, nu, np.array([np.inf, -np.inf]), 0.5, n_days, n_events

    # Orden descendente por nivel de alarma para barrer todos los umbrales en O(N log N)
    order = np.argsort(-valid_levels, kind="mergesort")
    sorted_levels = valid_levels[order]
    sorted_events = valid_events[order].astype(np.int64)

    # Puntos únicos de umbral (última aparición de cada valor empatado)
    change_idx = np.flatnonzero(np.diff(sorted_levels) != 0)
    end_idx = np.concatenate([change_idx, [n_days - 1]])

    cum_days = end_idx + 1
    cum_hits = np.cumsum(sorted_events)[end_idx]

    tau = np.concatenate([[0.0], cum_days / float(n_days)])
    nu = np.concatenate([[1.0], 1.0 - (cum_hits / float(n_events))])
    thresholds = np.concatenate([[np.inf], sorted_levels[end_idx]])

    # Área bajo la curva de Molchan (regla del trapecio)
    auc = float(np.trapezoid(nu, tau))
    return tau, nu, thresholds, auc, n_days, n_events


def generate_iaaft_surrogate(
    series: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Genera un surrogate IAAFT que preserva espectro de potencia y distribución de amplitudes.

    Prohíbe explícitamente el shuffle test de ruido blanco: mantiene la estructura de
    autocorrelación (ruido coloreado) de la serie original.
    """
    n = series.size
    sorted_orig = np.sort(series)
    target_amp = np.abs(np.fft.rfft(series))

    # Inicialización: permutación aleatoria (solo como semilla de fase antes de imponer espectro)
    surr = rng.permutation(series)
    prev_err = np.inf

    for _ in range(max_iter):
        # 1. Imponer espectro de potencia exacto manteniendo fases actuales
        fft_surr = np.fft.rfft(surr)
        phases = np.angle(fft_surr)
        fft_matched = target_amp * np.exp(1j * phases)
        spec_matched = np.fft.irfft(fft_matched, n=n)

        # 2. Imponer distribución exacta de amplitudes por rangos
        ranks = np.argsort(np.argsort(spec_matched))
        surr = sorted_orig[ranks]

        # Criterio de convergencia espectral
        cur_amp = np.abs(np.fft.rfft(surr))
        denom = float(np.linalg.norm(target_amp)) + 1e-12
        err = float(np.linalg.norm(cur_amp - target_amp) / denom)
        if abs(prev_err - err) < tol:
            break
        prev_err = err

    return surr


def evaluate_molchan_with_colored_noise(
    model_name: str,
    scores: np.ndarray,
    event_day_mask: np.ndarray,
    horizon_days: int,
    n_surrogates: int = 500,
    iaaft_max_iter: int = 100,
    tau_grid_size: int = 201,
    random_seed: int = 42,
) -> MolchanResult:
    """Evalúa el Diagrama de Molchan y calcula p-value contra surrogates de ruido coloreado."""
    tau, nu, thresholds, auc, n_days, n_events = compute_molchan_curve(
        scores=scores,
        event_day_mask=event_day_mask,
        horizon_days=horizon_days,
    )
    obs_ass = 1.0 - auc

    tau_grid = np.linspace(0.0, 1.0, tau_grid_size)
    finite_mask = np.isfinite(scores)
    valid_scores = scores[finite_mask]

    rng = np.random.default_rng(random_seed)
    surr_ass = np.empty(n_surrogates, dtype=np.float64)
    surr_nu_mat = np.empty((n_surrogates, tau_grid_size), dtype=np.float64)

    for i in range(n_surrogates):
        surr_valid = generate_iaaft_surrogate(valid_scores, rng=rng, max_iter=iaaft_max_iter)
        surr_full = np.full_like(scores, np.nan, dtype=np.float64)
        surr_full[finite_mask] = surr_valid

        s_tau, s_nu, _, s_auc, _, _ = compute_molchan_curve(
            scores=surr_full,
            event_day_mask=event_day_mask,
            horizon_days=horizon_days,
        )
        surr_ass[i] = 1.0 - s_auc
        surr_nu_mat[i] = np.interp(tau_grid, s_tau, s_nu)

    # p-value empírico unilateral (corrección de Phipson & Smyth: (k + 1) / (N + 1))
    n_exceed = int(np.sum(surr_ass >= obs_ass))
    p_value = (n_exceed + 1.0) / (n_surrogates + 1.0)

    return MolchanResult(
        model_name=model_name,
        tau=tau,
        nu=nu,
        thresholds=thresholds,
        area_under_curve=auc,
        area_skill_score=obs_ass,
        p_value_colored=p_value,
        surrogate_ass_mean=float(np.mean(surr_ass)),
        surrogate_ass_p95=float(np.quantile(surr_ass, 0.95)),
        tau_grid=tau_grid,
        surrogate_nu_p05=np.quantile(surr_nu_mat, 0.05, axis=0),
        surrogate_nu_p50=np.quantile(surr_nu_mat, 0.50, axis=0),
        surrogate_nu_p95=np.quantile(surr_nu_mat, 0.95, axis=0),
        n_eval_days=n_days,
        n_target_events=n_events,
    )