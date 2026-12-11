"""Motor de simulación Walk-Forward estrictamente causal (físico ponderado vs. LogReg L2)."""

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from geo_monitor.config import BacktestConfig

BASE_FEATURE_COLS = (
    "geodetic_anomaly_score",
    "frac_vel_west_e",
    "mk_z_e_neg",
    "eq_rate_zscore_15d",
    "eq_log10_benioff_15d",
)


def _causal_expanding_zscore(values: np.ndarray, min_history: int) -> np.ndarray:
    """Estandariza el día t usando únicamente media y desviación estándar de <= t - 1."""
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)
    s1 = 0.0
    s2 = 0.0
    cnt = 0

    for t in range(n):
        v = values[t]
        if cnt >= min_history and np.isfinite(v):
            mean = s1 / cnt
            var = max((s2 / cnt) - mean * mean, 0.0)
            std = float(np.sqrt(var))
            if std > 1e-9:
                z[t] = (v - mean) / std

        if np.isfinite(v):
            s1 += v
            s2 += v * v
            cnt += 1

    return z


def _prepare_feature_matrix(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Extrae features continuas sin hacer drop_nulls global (respeta nulos de eq_bvalue)."""
    mk_z_e = df["mk_z_e"].to_numpy().astype(np.float64)
    # Solo la tendencia negativa (retroceso al Oeste) aporta señal positiva
    mk_z_e_neg = np.where(np.isfinite(mk_z_e), np.maximum(0.0, -mk_z_e), np.nan)

    return {
        "geodetic_anomaly_score": df["geodetic_anomaly_score"].to_numpy().astype(np.float64),
        "frac_vel_west_e": df["frac_vel_west_e"].to_numpy().astype(np.float64),
        "mk_z_e_neg": mk_z_e_neg,
        "eq_rate_zscore_15d": df["eq_rate_zscore_15d"].to_numpy().astype(np.float64),
        "eq_log10_benioff_15d": df["eq_log10_benioff_15d"].to_numpy().astype(np.float64),
        "eq_bvalue_30d": df["eq_bvalue_30d"].to_numpy().astype(np.float64),
    }


def compute_physical_composite_score(
    feats: dict[str, np.ndarray],
    cfg: BacktestConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula índice compuesto físico causal (y sub-scores geodésico y sísmico)."""
    n = feats["geodetic_anomaly_score"].size
    z_map = {
        name: _causal_expanding_zscore(feats[name], min_history=cfg.warmup_days)
        for name in BASE_FEATURE_COLS
    }

    geo_score = np.full(n, np.nan, dtype=np.float64)
    seis_score = np.full(n, np.nan, dtype=np.float64)
    comp_score = np.full(n, np.nan, dtype=np.float64)

    w = cfg.physical_weights
    bval = feats["eq_bvalue_30d"]

    geo_keys = ("geodetic_anomaly_score", "frac_vel_west_e", "mk_z_e_neg")
    seis_keys = ("eq_rate_zscore_15d", "eq_log10_benioff_15d")

    for t in range(n):
        # Sub-score geodésico (requiere al menos geodetic_anomaly_score válido)
        g_num, g_den = 0.0, 0.0
        for k in geo_keys:
            val = z_map[k][t]
            if np.isfinite(val):
                g_num += w.get(k, 0.0) * val
                g_den += w.get(k, 0.0)
        if g_den > 0.0:
            geo_score[t] = g_num / g_den

        # Sub-score sísmico
        s_num, s_den = 0.0, 0.0
        for k in seis_keys:
            val = z_map[k][t]
            if np.isfinite(val):
                s_num += w.get(k, 0.0) * val
                s_den += w.get(k, 0.0)
        if s_den > 0.0:
            seis_score[t] = s_num / s_den

        # Índice compuesto: requiere ambos componentes activos para coherencia multi-fuente
        if g_den > 0.0 and s_den > 0.0:
            total_w = g_den + s_den
            base = (g_num + s_num) / total_w

            # Señal condicional opcional de b-value (solo en enjambres >= 50 eventos)
            if np.isfinite(bval[t]) and bval[t] < cfg.bvalue_low_threshold:
                bonus = cfg.bvalue_bonus_weight * (cfg.bvalue_low_threshold - bval[t])
                base += bonus

            comp_score[t] = base

    return comp_score, geo_score, seis_score


def compute_expanding_logreg_score(
    feats: dict[str, np.ndarray],
    y_target: np.ndarray,
    cfg: BacktestConfig,
) -> np.ndarray:
    """Regresión Logística L2 entrenada estrictamente en modo expansivo (<= t - 1 - H)."""
    n = y_target.size
    probs = np.full(n, np.nan, dtype=np.float64)
    if not cfg.lr_enabled:
        return probs

    X = np.column_stack([feats[k] for k in BASE_FEATURE_COLS])
    valid_row = np.all(np.isfinite(X), axis=1)
    h = cfg.forecast_horizon_days

    model: LogisticRegression | None = None
    scaler: StandardScaler | None = None
    last_fit_t = -cfg.lr_refit_step_days

    for t in range(cfg.warmup_days + h + 1, n):
        if not valid_row[t]:
            continue

        # Solo filas cuyo horizonte (s, s + H] ya cerró completamente antes del día t
        train_end = t - h
        if train_end <= cfg.warmup_days:
            continue

        if (t - last_fit_t) >= cfg.lr_refit_step_days or model is None:
            mask_tr = valid_row[:train_end]
            X_tr = X[:train_end][mask_tr]
            y_tr = y_target[:train_end][mask_tr]

            n_pos = int(np.sum(y_tr == 1))
            n_neg = int(np.sum(y_tr == 0))
            if n_pos >= cfg.lr_min_positive_events and n_neg >= 30:
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                model = LogisticRegression(
                    C=cfg.lr_c,
                    class_weight="balanced",
                    max_iter=500,
                    random_state=cfg.random_seed,
                )
                model.fit(X_tr_s, y_tr)
                last_fit_t = t

        if model is not None and scaler is not None:
            x_t = scaler.transform(X[t : t + 1])
            probs[t] = float(model.predict_proba(x_t)[0, 1])

    return probs


def run_walk_forward(
    df_features: pl.DataFrame,
    df_targets_daily: pl.DataFrame,
    cfg: BacktestConfig,
) -> pl.DataFrame:
    """Ejecuta simulación walk-forward día por día uniendo features y etiquetas."""
    df = (
        df_features.join(df_targets_daily, on="obs_date", how="inner")
        .sort("obs_date")
    )

    feats = _prepare_feature_matrix(df)
    y_target = df["target_in_horizon"].to_numpy().astype(np.int8)

    score_phys, score_geo, score_seis = compute_physical_composite_score(feats, cfg)
    score_lr = compute_expanding_logreg_score(feats, y_target, cfg)

    return df.select(
        "obs_date",
        "is_target_event_day",
        "target_in_horizon",
        "days_to_next_target",
        "geodetic_anomaly_score",
        "eq_rate_zscore_15d",
        "eq_log10_benioff_15d",
        "eq_bvalue_30d",
    ).with_columns(
        pl.Series("score_geodetic_causal", score_geo),
        pl.Series("score_seismic_causal", score_seis),
        pl.Series("score_physical", score_phys),
        pl.Series("score_logreg", score_lr),
    )