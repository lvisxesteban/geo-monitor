"""Tests unitarios offline para geo_monitor.composite.calibration."""

import numpy as np
import pytest

from geo_monitor.composite.calibration import (
    causal_historical_percentile,
    causal_probability_gain,
    compute_alert_metrics,
)


def test_causal_historical_percentile_no_leakage_and_values() -> None:
    """Verifica percentil exacto (<= t-1), calentamiento, NaNs y cero data leakage."""
    base = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 2.5], dtype=np.float64)
    perturbed = base.copy()
    perturbed[-1] = 1e6

    pct_base = causal_historical_percentile(base, min_history=4)
    pct_pert = causal_historical_percentile(perturbed, min_history=4)

    # Primeros min_history días deben ser NaN
    assert np.all(np.isnan(pct_base[:4]))
    # Valores exactos sobre historia estrictamente pasada
    assert pct_base[4] == pytest.approx(100.0)  # 5.0 > [1, 2, 3, 4]
    assert pct_base[5] == pytest.approx(0.0)    # 0.0 < [1, 2, 3, 4, 5]
    assert pct_base[6] == pytest.approx(50.0)   # 2.5 supera 3 de 6 valores previos

    # Un pico extremo en el último día no altera ningún día anterior
    assert np.allclose(pct_base[:-1], pct_pert[:-1], equal_nan=True)

    # NaNs intermedios no rompen el cálculo ni cuentan como historia
    with_nan = np.array([1.0, np.nan, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    pct_nan = causal_historical_percentile(with_nan, min_history=4)
    assert np.isnan(pct_nan[1])
    assert pct_nan[-1] == pytest.approx(100.0)


def test_causal_probability_gain_respects_horizon_lag_no_leakage() -> None:
    """Usa solo días resueltos (<= t-1-H) y detecta ganancia > 1 cuando el score discrimina."""
    scores = np.tile(np.array([0.1, 0.2, 0.3, 0.9, 1.0], dtype=np.float64), 8)  # n=40
    y_target = (scores >= 0.8).astype(np.int8)
    horizon = 3

    base_r, cond_p, gain_p = causal_probability_gain(
        scores=scores,
        y_target=y_target,
        horizon_days=horizon,
        min_history=10,
        min_exceed_samples=3,
    )

    # Los últimos H+1 elementos de y_target (índices n-4..n-1) nunca deben afectar ningún t < n
    y_perturbed = y_target.copy()
    y_perturbed[-(horizon + 1) :] = 1 - y_perturbed[-(horizon + 1) :]
    base_r2, cond_p2, gain_p2 = causal_probability_gain(
        scores=scores,
        y_target=y_perturbed,
        horizon_days=horizon,
        min_history=10,
        min_exceed_samples=3,
    )

    assert np.allclose(base_r, base_r2, equal_nan=True)
    assert np.allclose(cond_p, cond_p2, equal_nan=True)
    assert np.allclose(gain_p, gain_p2, equal_nan=True)

    # En un día con score alto (ej. último índice, score=1.0), la ganancia debe ser > 1
    assert np.isfinite(gain_p[-1])
    assert gain_p[-1] > 1.5


def test_compute_alert_metrics_resolved_window_capture_and_false_alarms() -> None:
    """Excluye los últimos H días no resueltos y calcula hit_rate, cond_prob y FA/año."""
    n = 20
    horizon = 5
    pct = np.full(n, 50.0, dtype=np.float64)
    pct[:3] = np.nan   # Warmup
    pct[4] = 92.0      # Falsa alarma (no hay evento en (4, 9])
    pct[8] = 95.0      # Alerta verdadera (evento en día 10)

    ev_mask = np.zeros(n, dtype=bool)
    ev_mask[10] = True

    y_in_h = np.zeros(n, dtype=np.int8)
    y_in_h[5:10] = 1   # Días 5..9 tienen el evento del día 10 dentro de (t, t+5]

    m = compute_alert_metrics(
        pct_values=pct,
        y_in_horizon=y_in_h,
        event_day_mask=ev_mask,
        horizon_days=horizon,
        threshold_pct=90.0,
    )

    # Días resueltos: índices 0..14 (15 días) menos 3 NaN de warmup = 12
    assert m["n_resolved_days"] == 12
    assert m["n_target_events"] == 1
    assert m["n_events_captured"] == 1
    assert m["hit_rate"] == pytest.approx(1.0)
    # 2 días en alerta (4 y 8): 1 acierto y 1 falsa alarma -> cond_prob = 0.5
    assert m["cond_prob"] == pytest.approx(0.5)
    assert m["false_alarms_per_yr"] > 0.0


def test_compute_alert_metrics_edge_cases() -> None:
    """Si la serie es más corta que H o todo es NaN, retorna 0 días resueltos sin fallar."""
    short = compute_alert_metrics(
        pct_values=np.array([95.0, 96.0]),
        y_in_horizon=np.array([1, 0], dtype=np.int8),
        event_day_mask=np.array([False, True]),
        horizon_days=5,
        threshold_pct=90.0,
    )
    assert short["n_resolved_days"] == 0
    assert np.isnan(short["prob_gain"])

    all_nan = compute_alert_metrics(
        pct_values=np.full(15, np.nan),
        y_in_horizon=np.zeros(15, dtype=np.int8),
        event_day_mask=np.zeros(15, dtype=bool),
        horizon_days=5,
        threshold_pct=90.0,
    )
    assert all_nan["n_resolved_days"] == 0
    assert np.isnan(all_nan["hit_rate"])