"""Calibración probabilística multi-horizonte 100% causal ('Hoy a X días')."""

from __future__ import annotations

import bisect
import logging

import numpy as np
import polars as pl

from geo_monitor.backtest.targets import build_daily_targets, extract_target_events
from geo_monitor.config import Settings

logger = logging.getLogger(__name__)

INDEX_SPECS: tuple[tuple[str, str, str], ...] = (
    ("strict", "score_strict", "pct_strict"),
    ("exploratory", "score_exploratory", "pct_exploratory"),
    ("mixed", "score_mixed", "pct_mixed"),
)


def causal_historical_percentile(scores: np.ndarray, min_history: int) -> np.ndarray:
    """Calcula el percentil histórico [0, 100] del día t usando únicamente scores <= t - 1."""
    n = scores.size
    pct = np.full(n, np.nan, dtype=np.float64)
    sorted_hist: list[float] = []

    for t in range(n):
        v = scores[t]
        if np.isfinite(v):
            vf = float(v)
            if len(sorted_hist) >= min_history:
                rank = bisect.bisect_right(sorted_hist, vf)
                pct[t] = 100.0 * (rank / len(sorted_hist))
            bisect.insort(sorted_hist, vf)

    return pct


def causal_probability_gain(
    scores: np.ndarray,
    y_target: np.ndarray,
    horizon_days: int,
    min_history: int,
    min_exceed_samples: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula tasa base, probabilidad condicional y ganancia usando solo días resueltos <= t-1-H."""
    n = scores.size
    base_rate = np.full(n, np.nan, dtype=np.float64)
    cond_prob = np.full(n, np.nan, dtype=np.float64)
    prob_gain = np.full(n, np.nan, dtype=np.float64)

    finite_mask = np.isfinite(scores)

    for t in range(min_history + horizon_days + 1, n):
        if not finite_mask[t]:
            continue
        v = scores[t]

        # Solo pasado cuya ventana futura (s, s + H] ya cerró completamente en t - 1
        end_idx = t - horizon_days
        valid = finite_mask[:end_idx]
        if int(np.sum(valid)) < min_history:
            continue

        ps = scores[:end_idx][valid]
        py = y_target[:end_idx][valid]
        p_base = float(np.mean(py))
        base_rate[t] = p_base

        if p_base <= 1e-9:
            continue

        exceed = ps >= v
        n_exc = int(np.sum(exceed))
        if n_exc < min_exceed_samples:
            top_idx = np.argpartition(ps, -min_exceed_samples)[-min_exceed_samples:]
            p_cond = float(np.mean(py[top_idx]))
        else:
            p_cond = float(np.mean(py[exceed]))

        cond_prob[t] = p_cond
        prob_gain[t] = p_cond / p_base

    return base_rate, cond_prob, prob_gain


def compute_alert_metrics(
    pct_values: np.ndarray,
    y_in_horizon: np.ndarray,
    event_day_mask: np.ndarray,
    horizon_days: int,
    threshold_pct: float,
) -> dict[str, float | int]:
    """Calcula métricas calibradas para un umbral de percentil y horizonte H dados.

    Evalúa estrictamente sobre los días con percentil causal válido y ventana futura resuelta
    (excluye los últimos H días donde target_in_horizon aún está abierto).
    """
    n = pct_values.size
    if n <= horizon_days:
        return {
            "n_resolved_days": 0,
            "n_target_events": 0,
            "n_events_captured": 0,
            "base_rate": float("nan"),
            "cond_prob": float("nan"),
            "prob_gain": float("nan"),
            "hit_rate": float("nan"),
            "alert_time_frac": float("nan"),
            "false_alarms_per_yr": float("nan"),
        }

    # Excluir últimos H días no resueltos para probabilidades y falsas alarmas
    resolved_end = n - horizon_days
    pct_res = pct_values[:resolved_end]
    y_res = y_in_horizon[:resolved_end]
    valid = np.isfinite(pct_res)

    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "n_resolved_days": 0,
            "n_target_events": 0,
            "n_events_captured": 0,
            "base_rate": float("nan"),
            "cond_prob": float("nan"),
            "prob_gain": float("nan"),
            "hit_rate": float("nan"),
            "alert_time_frac": float("nan"),
            "false_alarms_per_yr": float("nan"),
        }

    in_alert_res = pct_res[valid] >= threshold_pct
    y_true_res = y_res[valid] == 1

    base_rate = float(np.mean(y_true_res))
    alert_frac = float(np.mean(in_alert_res))

    if int(np.sum(in_alert_res)) > 0:
        cond_prob = float(np.mean(y_true_res[in_alert_res]))
    else:
        cond_prob = float("nan")

    prob_gain = (
        cond_prob / base_rate
        if (np.isfinite(cond_prob) and base_rate > 1e-9)
        else float("nan")
    )

    # Episodios independientes de falsa alarma por año (transición 0 -> 1 sin evento en H)
    fa_days = in_alert_res & (~y_true_res)
    transitions = np.diff(fa_days.astype(np.int8), prepend=0) == 1
    n_years = max(n_valid / 365.25, 1e-6)
    fa_per_yr = float(np.sum(transitions) / n_years)

    # Tasa de captura (hit rate) sobre eventos objetivo con historial causal activo
    in_alert_all = np.isfinite(pct_values) & (pct_values >= threshold_pct)
    ev_indices = np.flatnonzero(event_day_mask)
    n_eval_events = 0
    n_captured = 0
    for ev_i in ev_indices:
        lo = max(0, int(ev_i) - horizon_days)
        hi = int(ev_i)
        if hi <= lo or not np.any(np.isfinite(pct_values[lo:hi])):
            continue
        n_eval_events += 1
        if np.any(in_alert_all[lo:hi]):
            n_captured += 1

    hit_rate = (n_captured / n_eval_events) if n_eval_events > 0 else float("nan")

    return {
        "n_resolved_days": n_valid,
        "n_target_events": n_eval_events,
        "n_events_captured": n_captured,
        "base_rate": round(base_rate, 5),
        "cond_prob": round(cond_prob, 5) if np.isfinite(cond_prob) else float("nan"),
        "prob_gain": round(prob_gain, 4) if np.isfinite(prob_gain) else float("nan"),
        "hit_rate": round(hit_rate, 4) if np.isfinite(hit_rate) else float("nan"),
        "alert_time_frac": round(alert_frac, 4),
        "false_alarms_per_yr": round(fa_per_yr, 2),
    }


def extract_shallow_targets(
    df_earthquakes: pl.DataFrame,
    settings: Settings,
    min_magnitude: float,
) -> pl.DataFrame:
    """Extrae eventos objetivo someros (<= target_max_depth_km) declustered Gardner-Knopoff."""
    bt_cfg_shallow = settings.backtest.model_copy(
        update={
            "target_max_depth_km": settings.composite.target_max_depth_km,
            "decluster_enabled": True,
        }
    )
    return extract_target_events(
        df_earthquakes=df_earthquakes,
        bbox=settings.geography.bounding_box,
        cfg=bt_cfg_shallow,
        min_magnitude=min_magnitude,
    )


def calibrate_composite_scores(
    df_composite: pl.DataFrame,
    df_earthquakes: pl.DataFrame,
    settings: Settings,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[tuple[float, int], pl.DataFrame]]:
    """Agrega percentiles/ganancias causales a la serie diaria y construye `composite_horizon_cal`.

    Retorna:
        - df_daily: tabla diaria lista para persistir en `composite_daily_scores`.
        - df_horizon_cal: tabla multi-horizonte lista para `composite_horizon_cal`.
        - daily_targets_map: diccionario {(min_mag, horizon_days): df_targets_daily} reutilizable en Molchan.
    """
    cfg = settings.composite
    date_grid = df_composite.select("obs_date")

    # 1. Percentiles históricos 100% causales (<= t-1) para los 3 índices
    pct_cols: dict[str, np.ndarray] = {}
    score_cols: dict[str, np.ndarray] = {}
    for idx_name, score_col, _pct_col in INDEX_SPECS:
        s_arr = df_composite[score_col].to_numpy().astype(np.float64)
        score_cols[idx_name] = s_arr
        pct_cols[idx_name] = causal_historical_percentile(s_arr, min_history=cfg.warmup_days)

    extra_series: list[pl.Series] = [
        pl.Series("pct_strict", pct_cols["strict"]),
        pl.Series("pct_exploratory", pct_cols["exploratory"]),
        pl.Series("pct_mixed", pct_cols["mixed"]),
    ]

    # 2. Targets someros declustered por magnitud y horizonte
    horizons = sorted(set(cfg.calibration_horizons_days) | {cfg.default_horizon_days})
    daily_targets_map: dict[tuple[float, int], pl.DataFrame] = {}
    cal_rows: list[dict[str, object]] = []

    for min_mag in cfg.target_min_magnitudes:
        df_targets = extract_shallow_targets(df_earthquakes, settings, min_magnitude=min_mag)
        logger.info(
            "Targets someros declustered (<=%.0f km, Mw >= %.1f): %d eventos",
            cfg.target_max_depth_km,
            min_mag,
            df_targets.height,
        )

        mag_tag = f"m{round(min_mag * 10)}"

        for h in horizons:
            df_t_daily = build_daily_targets(
                date_grid=date_grid,
                df_targets=df_targets,
                horizon_days=h,
            )
            daily_targets_map[(float(min_mag), int(h))] = df_t_daily

            y_h = df_t_daily["target_in_horizon"].to_numpy().astype(np.int8)
            ev_mask = df_t_daily["is_target_event_day"].to_numpy().astype(bool)

            # Calibración multi-horizonte ("Hoy a X días") para todos los índices y umbrales
            if h in cfg.calibration_horizons_days:
                for idx_name, _score_col, _pct_col in INDEX_SPECS:
                    for thr in cfg.alert_pct_thresholds:
                        metrics = compute_alert_metrics(
                            pct_values=pct_cols[idx_name],
                            y_in_horizon=y_h,
                            event_day_mask=ev_mask,
                            horizon_days=h,
                            threshold_pct=float(thr),
                        )
                        cal_rows.append(
                            {
                                "index_name": idx_name,
                                "target_min_mag": float(min_mag),
                                "horizon_days": int(h),
                                "alert_pct_threshold": float(thr),
                                **metrics,
                            }
                        )

            # Ganancia probabilística causal diaria en el horizonte por defecto (30d)
            if h == cfg.default_horizon_days:
                for idx_name in ("strict", "exploratory", "mixed"):
                    base_r, cond_p, gain_p = causal_probability_gain(
                        scores=score_cols[idx_name],
                        y_target=y_h,
                        horizon_days=h,
                        min_history=cfg.min_resolved_days_for_gain,
                    )
                    if idx_name == "strict":
                        extra_series.append(pl.Series(f"base_rate_{h}d_{mag_tag}", base_r))
                        extra_series.append(pl.Series(f"cond_prob_strict_{h}d_{mag_tag}", cond_p))
                    extra_series.append(pl.Series(f"prob_gain_{idx_name}_{h}d_{mag_tag}", gain_p))

    df_daily = df_composite.with_columns(extra_series)
    float_cols = [c for c, dt in df_daily.schema.items() if dt.is_float()]
    df_daily = df_daily.with_columns([pl.col(c).fill_nan(None) for c in float_cols])

    df_horizon_cal = pl.DataFrame(cal_rows)
    cal_float_cols = [c for c, dt in df_horizon_cal.schema.items() if dt.is_float()]
    df_horizon_cal = df_horizon_cal.with_columns(
        [pl.col(c).fill_nan(None) for c in cal_float_cols]
    )

    return df_daily, df_horizon_cal, daily_targets_map