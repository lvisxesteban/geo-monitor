"""Constructor estrictamente causal de los 3 índices compuestos (Estricto v2, Exploratorio, Mixto)."""

from __future__ import annotations

import argparse
import logging
import math
from datetime import date

import duckdb
import numpy as np
import polars as pl

from geo_monitor.config import CompositeConfig, Settings, load_settings

logger = logging.getLogger(__name__)

# Especificación de señales por dominio: (tabla_key, columna_origen, nombre_interno, signo)
# signo = +1.0 (mayor = más anómalo), -1.0 (menor = más anómalo -> se invierte)
STRICT_DOMAINS: dict[str, list[tuple[str, str, str, float]]] = {
    "geodesy": [
        ("daily_features", "geodetic_anomaly_score", "geodetic_anomaly_score", 1.0),
        ("sig_geodesy_strain", "strain_shear_zscore", "strain_shear_zscore", 1.0),
        ("sig_geodesy_strain", "strain_i2_zscore", "strain_i2_zscore", 1.0),
    ],
    "local_seis": [
        ("sig_local_catalog", "loc_shallow_rate_zscore_30d", "loc_shallow_rate_zscore_30d", 1.0),
        (
            "sig_local_catalog",
            "loc_shallow_log10_benioff_30d",
            "loc_shallow_log10_benioff_30d",
            1.0,
        ),
    ],
    "nonlinear": [
        ("sig_seismic_stats", "nn_cluster_ratio_30d", "nn_cluster_ratio_30d", 1.0),
        ("sig_seismic_stats", "fractal_dc_zscore_90d", "neg_fractal_dc_zscore_90d", -1.0),
    ],
}

EXPLORATORY_SIGNALS: list[tuple[str, str, str, float]] = [
    ("sig_local_catalog", "bval_low_zscore_60d", "bval_low_zscore_60d", 1.0),
    ("sig_external_forcing", "tide_cfs_range_zscore", "tide_cfs_range_zscore", 1.0),
    ("sig_external_forcing", "eop_lod_diff_30d_zscore", "eop_lod_diff_30d_zscore", 1.0),
    ("sig_external_forcing", "atmo_drop_7d_zscore", "atmo_drop_7d_zscore", 1.0),
    (
        "sig_sea_level",
        "rsl_diff_ari_ant_abs_zscore_30d",
        "rsl_diff_ari_ant_abs_zscore_30d",
        1.0,
    ),
    ("sig_ambient_noise", "nvt_ratio_zscore", "nvt_ratio_zscore", 1.0),
]


def _list_existing_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    df_tables = con.sql("SHOW TABLES").pl()
    if df_tables.is_empty():
        return set()
    return set(df_tables["name"].to_list())


def _table_columns(con: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    df_desc = con.sql(f"DESCRIBE {table_name}").pl()
    return set(df_desc["column_name"].to_list())


def load_multiparametric_panel(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Une por obs_date (left join sobre daily_features) todas las señales disponibles sin drop_nulls."""
    existing_tables = _list_existing_tables(con)
    base_table = settings.storage.tables.get("daily_features", "daily_features")
    if base_table not in existing_tables:
        raise RuntimeError(f"Tabla base '{base_table}' no encontrada en DuckDB.")

    where_cutoff = f"WHERE obs_date <= DATE '{cutoff_date.isoformat()}'" if cutoff_date else ""
    df_panel = con.sql(
        f"""
        SELECT obs_date, geodetic_anomaly_score
        FROM {base_table}
        {where_cutoff}
        ORDER BY obs_date
        """
    ).pl()

    # Agrupar señales externas por tabla para hacer 1 lectura y 1 left join por tabla
    all_specs = [spec for specs in STRICT_DOMAINS.values() for spec in specs] + EXPLORATORY_SIGNALS
    by_table: dict[str, list[tuple[str, str, float]]] = {}
    for tbl_key, src_col, dst_col, sign in all_specs:
        if tbl_key == "daily_features":
            continue
        by_table.setdefault(tbl_key, []).append((src_col, dst_col, sign))

    for tbl_key, col_specs in by_table.items():
        tbl_name = settings.storage.tables.get(tbl_key, tbl_key)
        if tbl_name not in existing_tables:
            logger.warning("Tabla opcional '%s' no existe en DuckDB; se rellena con nulos.", tbl_name)
            df_panel = df_panel.with_columns(
                [pl.lit(None, dtype=pl.Float64).alias(dst_col) for _, dst_col, _ in col_specs]
            )
            continue

        avail_cols = _table_columns(con, tbl_name)
        select_exprs: list[str] = ["obs_date"]
        missing_dst: list[str] = []

        for src_col, dst_col, sign in col_specs:
            if src_col in avail_cols:
                expr = f"(-CAST({src_col} AS DOUBLE))" if sign < 0 else f"CAST({src_col} AS DOUBLE)"
                select_exprs.append(f"{expr} AS {dst_col}")
            else:
                logger.warning("Columna '%s' ausente en '%s'; se rellena con nulos.", src_col, tbl_name)
                missing_dst.append(dst_col)

        if len(select_exprs) > 1:
            df_sig = con.sql(
                f"SELECT {', '.join(select_exprs)} FROM {tbl_name} {where_cutoff} ORDER BY obs_date"
            ).pl()
            df_panel = df_panel.join(df_sig, on="obs_date", how="left")

        if missing_dst:
            df_panel = df_panel.with_columns(
                [pl.lit(None, dtype=pl.Float64).alias(c) for c in missing_dst]
            )

    return df_panel.sort("obs_date")


def causal_winsor_and_zscore(
    values: np.ndarray,
    winsor_lower: float,
    winsor_upper: float,
    min_history: int,
) -> np.ndarray:
    """Aplica winsorizing puntual y re-estandarización expansiva estrictamente causal (<= t-1).

    El recorte de colas [winsor_lower, winsor_upper] se aplica antes de acumular media/varianza
    (algoritmo de Welford) para que colas post-sísmicas extremas no contaminen el historial futuro.
    """
    n = values.size
    z = np.full(n, np.nan, dtype=np.float64)
    count = 0
    mean = 0.0
    m2 = 0.0

    for t in range(n):
        raw = values[t]
        if not np.isfinite(raw):
            continue

        clipped = float(np.clip(raw, winsor_lower, winsor_upper))
        if count >= min_history:
            var = m2 / max(count - 1, 1)
            std = math.sqrt(var) if var > 1e-12 else 0.0
            if std > 1e-9:
                z[t] = float(np.clip((clipped - mean) / std, winsor_lower, winsor_upper))

        # Actualizar estadísticas causales DESPUÉS de evaluar el día t
        count += 1
        delta = clipped - mean
        mean += delta / count
        m2 += delta * (clipped - mean)

    return z


def build_composite_indices(
    df_panel: pl.DataFrame,
    cfg: CompositeConfig,
) -> pl.DataFrame:
    """Construye los 3 índices compuestos causales y las contribuciones por dominio."""
    n = df_panel.height
    if n == 0:
        raise ValueError("El panel multiparamétrico está vacío.")

    # 1. Re-estandarización causal + winsorizing por señal individual
    all_signal_names = [
        dst for specs in STRICT_DOMAINS.values() for _, _, dst, _ in specs
    ] + [dst for _, _, dst, _ in EXPLORATORY_SIGNALS]

    z_signals: dict[str, np.ndarray] = {}
    for col in all_signal_names:
        arr = df_panel[col].to_numpy().astype(np.float64)
        z_signals[col] = causal_winsor_and_zscore(
            arr,
            winsor_lower=cfg.winsor_lower,
            winsor_upper=cfg.winsor_upper,
            min_history=cfg.warmup_days,
        )

    # 2. Agregación diaria por dominio (media de señales activas en cada dominio)
    dom_arrays: dict[str, np.ndarray] = {}
    dom_counts: dict[str, np.ndarray] = {}

    for dom_name, specs in STRICT_DOMAINS.items():
        mat = np.column_stack([z_signals[dst] for _, _, dst, _ in specs])
        valid = np.isfinite(mat)
        cnt = np.sum(valid, axis=1).astype(np.int32)
        dom_counts[dom_name] = cnt
        with np.errstate(invalid="ignore"):
            dom_mean = np.where(cnt > 0, np.nansum(mat, axis=1) / np.maximum(cnt, 1), np.nan)
        dom_arrays[dom_name] = dom_mean

    exp_mat = np.column_stack([z_signals[dst] for _, _, dst, _ in EXPLORATORY_SIGNALS])
    exp_valid = np.isfinite(exp_mat)
    exp_cnt = np.sum(exp_valid, axis=1).astype(np.int32)
    with np.errstate(invalid="ignore"):
        dom_exploratory = np.where(
            exp_cnt >= cfg.min_exploratory_signals,
            np.nansum(exp_mat, axis=1) / np.maximum(exp_cnt, 1),
            np.nan,
        )

    # 3. Índice Estricto v2, Coherencia Inter-Dominio e Índice Mixto
    w_geo = float(cfg.strict_domain_weights.get("geodesy", 0.40))
    w_loc = float(cfg.strict_domain_weights.get("local_seis", 0.35))
    w_nl = float(cfg.strict_domain_weights.get("nonlinear", 0.25))
    dom_weights = {"geodesy": w_geo, "local_seis": w_loc, "nonlinear": w_nl}

    score_strict = np.full(n, np.nan, dtype=np.float64)
    score_exploratory = dom_exploratory.copy()
    score_mixed = np.full(n, np.nan, dtype=np.float64)
    strict_n_signals = (
        dom_counts["geodesy"] + dom_counts["local_seis"] + dom_counts["nonlinear"]
    ).astype(np.int32)
    strict_n_domains = np.zeros(n, dtype=np.int32)
    domain_coherence = np.full(n, np.nan, dtype=np.float64)

    thresh = cfg.coherence_sigma_threshold
    w_m_strict = cfg.mixed_strict_weight
    w_m_exp = cfg.mixed_exploratory_weight

    for t in range(n):
        num = 0.0
        den = 0.0
        active_strict_doms = 0
        above_thresh = 0

        for dom_name, w in dom_weights.items():
            val = dom_arrays[dom_name][t]
            if np.isfinite(val):
                num += w * val
                den += w
                active_strict_doms += 1
                if val >= thresh:
                    above_thresh += 1

        strict_n_domains[t] = active_strict_doms

        # Coherencia inter-dominio sobre los dominios activos del día (incluyendo exploratorio)
        total_active_doms = active_strict_doms
        exp_val = score_exploratory[t]
        if np.isfinite(exp_val):
            total_active_doms += 1
            if exp_val >= thresh:
                above_thresh += 1

        if total_active_doms > 0:
            domain_coherence[t] = above_thresh / total_active_doms

        if (
            active_strict_doms >= cfg.min_strict_domains
            and strict_n_signals[t] >= cfg.min_strict_signals
            and den > 0.0
        ):
            s_val = num / den
            score_strict[t] = s_val

            if np.isfinite(exp_val) and np.isfinite(domain_coherence[t]):
                # Modulación por coherencia: un pico exploratorio aislado (coherencia baja) no dispara alerta
                w_exp_eff = w_m_exp * domain_coherence[t]
                score_mixed[t] = (w_m_strict * s_val + w_exp_eff * exp_val) / (
                    w_m_strict + w_exp_eff
                )
            else:
                score_mixed[t] = s_val

    return pl.DataFrame(
        {
            "obs_date": df_panel["obs_date"],
            "score_strict": score_strict,
            "score_exploratory": score_exploratory,
            "score_mixed": score_mixed,
            "dom_geodesy_z": dom_arrays["geodesy"],
            "dom_local_seis_z": dom_arrays["local_seis"],
            "dom_nonlinear_z": dom_arrays["nonlinear"],
            "dom_exploratory_z": dom_exploratory,
            "strict_n_signals": strict_n_signals,
            "strict_n_domains": strict_n_domains,
            "exploratory_n_signals": exp_cnt,
            "domain_coherence": domain_coherence,
        }
    )


def main() -> None:
    """Smoke test rápido del constructor de los 3 índices compuestos."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Smoke test: builder de índices compuestos v2.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    settings = load_settings()
    with duckdb.connect(str(settings.storage.duckdb_path), read_only=True) as con:
        df_panel = load_multiparametric_panel(con, settings, cutoff_date=args.cutoff_date)

    df_comp = build_composite_indices(df_panel, settings.composite)
    logger.info(
        "Panel construido: %d días (%s -> %s)",
        df_comp.height,
        df_comp["obs_date"].min(),
        df_comp["obs_date"].max(),
    )
    for col in ("score_strict", "score_exploratory", "score_mixed"):
        valid = df_comp[col].drop_nulls().drop_nans()
        logger.info(
            "  %-18s | válidos=%5d (%.1f%%) | mean=%+.3f | std=%.3f | p95=%+.3f | max=%+.3f",
            col,
            valid.len(),
            100.0 * valid.len() / max(df_comp.height, 1),
            float(valid.mean()) if valid.len() else float("nan"),
            float(valid.std()) if valid.len() else float("nan"),
            float(valid.quantile(0.95)) if valid.len() else float("nan"),
            float(valid.max()) if valid.len() else float("nan"),
        )


if __name__ == "__main__":
    main()