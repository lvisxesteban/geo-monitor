"""Entregable 2 (Bloque E): Limpieza oceanográfica y atmosférica 100% causal."""

from __future__ import annotations

import argparse
import logging
from datetime import date

import duckdb
import httpx
import numpy as np
import polars as pl
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from geo_monitor.config import Settings, load_settings
from geo_monitor.signals.sea_level.ingestion import ingest_sea_level_stations

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TROPICAL_YEAR_DAYS = 365.25


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
)
def _fetch_text(client: httpx.Client, url: str) -> str:
    resp = client.get(url)
    resp.raise_for_status()
    return resp.text


def load_enso_nino12_causal(
    cfg: Settings,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Descarga/cachea Niño 1+2 mensual (NOAA PSL) con disponibilidad causal (mes m -> 1 de m+1)."""
    sl_cfg = cfg.signals.sea_level
    raw_dir = cfg.storage.raw_dir / sl_cfg.raw_subdir
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_path = raw_dir / "nina1_anom.data"

    if force_refresh or not local_path.exists():
        logger.info("Descargando índice ENSO Niño 1+2 (%s)...", sl_cfg.enso_nino12_url)
        with httpx.Client(timeout=sl_cfg.timeout_seconds, follow_redirects=True) as client:
            text = _fetch_text(client, sl_cfg.enso_nino12_url)
        local_path.write_text(text, encoding="utf-8")
    else:
        logger.info("Usando índice ENSO Niño 1+2 en caché: %s", local_path)

    rows: list[dict[str, object]] = []
    for line in local_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        try:
            year = int(parts[0])
        except ValueError:
            continue
        if not (1950 <= year <= 2100):
            continue

        for month_idx in range(1, 13):
            try:
                val = float(parts[month_idx])
            except ValueError:
                continue
            if val <= -90.0 or val >= 90.0:
                continue
            # Causalidad estricta: el promedio mensual de (year, month_idx) solo se conoce
            # al cerrar el mes -> disponible desde el día 1 del mes siguiente.
            avail_year = year + 1 if month_idx == 12 else year
            avail_month = 1 if month_idx == 12 else month_idx + 1
            rows.append(
                {
                    "avail_date": date(avail_year, avail_month, 1),
                    "enso_nino12": val,
                }
            )

    if not rows:
        raise RuntimeError(f"No se pudieron parsear registros válidos de ENSO en {local_path}.")

    return pl.DataFrame(rows).unique(subset=["avail_date"], keep="last").sort("avail_date")


def load_atmospheric_pressure(
    cfg: Settings,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Lee presión barométrica diaria ERA5 desde sig_external_forcing en DuckDB."""
    ext_table = cfg.storage.tables.get("sig_external_forcing", "sig_external_forcing")
    query = f"""
        SELECT obs_date, atmo_press_mean_hpa
        FROM {ext_table}
        ORDER BY obs_date
    """
    with duckdb.connect(str(cfg.storage.duckdb_path), read_only=True) as con:
        df_atmo = con.sql(query).pl()

    if cutoff_date is not None:
        df_atmo = df_atmo.filter(pl.col("obs_date") <= cutoff_date)
    return df_atmo


def causal_expanding_harmonic_enso_residual(
    dates: np.ndarray,
    y: np.ndarray,
    enso: np.ndarray,
    min_history: int = 365,
    ridge_alpha: float = 1e-4,
) -> np.ndarray:
    """Remueve media, armónicos anual/semianual y ENSO usando solo historia <= t-1."""
    n = y.size
    residuals = np.full(n, np.nan, dtype=np.float64)

    # Días transcurridos desde 2000-01-01 para fase armónica estable
    t_days = np.array([(d - date(2000, 1, 1)).days for d in dates], dtype=np.float64)
    w1 = 2.0 * np.pi * t_days / TROPICAL_YEAR_DAYS
    w2 = 4.0 * np.pi * t_days / TROPICAL_YEAR_DAYS

    # Matriz de diseño: [1, cos(w1), sin(w1), cos(w2), sin(w2), enso]
    X = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            np.cos(w1),
            np.sin(w1),
            np.cos(w2),
            np.sin(w2),
            np.where(np.isfinite(enso), enso, 0.0),
        ]
    )
    p = X.shape[1]
    xtx = ridge_alpha * np.eye(p, dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    n_valid = 0

    for i in range(n):
        yi = y[i]
        xi = X[i]
        # 1. Predecir y calcular residuo en día t usando estrictamente beta_{t-1}
        if np.isfinite(yi) and n_valid >= min_history:
            beta = np.linalg.solve(xtx, xty)
            residuals[i] = yi - float(xi @ beta)

        # 2. Actualizar estadísticas suficientes con día t para uso a partir de t+1
        if np.isfinite(yi):
            xtx += np.outer(xi, xi)
            xty += xi * yi
            n_valid += 1

    return residuals


def build_clean_sea_level(
    cfg: Settings,
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> tuple[pl.DataFrame, list[str]]:
    """Construye la grilla diaria limpia (IB + estacionalidad/ENSO causal + diferencial)."""
    sl_cfg = cfg.signals.sea_level
    stations, df_raw, _ = ingest_sea_level_stations(
        cfg=cfg,
        cutoff_date=cutoff_date,
        force_refresh=force_refresh,
    )
    df_atmo = load_atmospheric_pressure(cfg=cfg, cutoff_date=cutoff_date)
    df_enso = load_enso_nino12_causal(cfg=cfg, force_refresh=force_refresh)

    d_min: date = df_raw["obs_date"].min()  # type: ignore[assignment]
    d_max: date = df_raw["obs_date"].max()  # type: ignore[assignment]
    if cutoff_date is not None and d_max > cutoff_date:
        d_max = cutoff_date

    # Grilla diaria continua sin saltos de calendario
    df_grid = pl.DataFrame(
        {"obs_date": pl.date_range(d_min, d_max, interval="1d", eager=True)}
    )
    df_grid = df_grid.join(df_atmo, on="obs_date", how="left")
    df_grid = df_grid.join_asof(
        df_enso,
        left_on="obs_date",
        right_on="avail_date",
        strategy="backward",
    ).drop("avail_date")

    # Corrección de barómetro invertido: delta_ib = ib_coeff * (P_t - P_ref)
    # eta_ib_corr = eta_obs - delta_ib
    ib_coeff = sl_cfg.ib_coeff_mm_per_hpa
    p_ref = sl_cfg.ib_ref_pressure_hpa
    df_grid = df_grid.with_columns(
        (ib_coeff * (pl.col("atmo_press_mean_hpa") - p_ref)).alias("rsl_ib_corr_mm")
    )

    dates_np = df_grid["obs_date"].to_numpy()
    enso_np = df_grid["enso_nino12"].to_numpy().astype(np.float64)

    station_slugs: list[str] = []
    for sta in stations:
        slug = sta.station_slug
        station_slugs.append(slug)
        df_sta = (
            df_raw.filter(pl.col("uhslc_id") == sta.uhslc_id)
            .select("obs_date", pl.col("rsl_mm").alias(f"rsl_{slug}_raw_mm"))
        )
        df_grid = df_grid.join(df_sta, on="obs_date", how="left")

        # Aplicar corrección IB (si falta presión en algún día, conservar NaN)
        df_grid = df_grid.with_columns(
            (pl.col(f"rsl_{slug}_raw_mm") - pl.col("rsl_ib_corr_mm")).alias(
                f"rsl_{slug}_ib_mm"
            )
        )

        # Remoción causal de estacionalidad + ENSO (<= t-1)
        y_ib = df_grid[f"rsl_{slug}_ib_mm"].to_numpy().astype(np.float64)
        clean_res = causal_expanding_harmonic_enso_residual(
            dates=dates_np,
            y=y_ib,
            enso=enso_np,
            min_history=sl_cfg.detrend_min_history_days,
        )
        df_grid = df_grid.with_columns(
            pl.Series(name=f"rsl_{slug}_clean_mm", values=clean_res).fill_nan(None)
        )

    # Nivel del mar diferencial entre pares de estaciones (Norte - Sur)
    # Al restar dos puertos del mismo margen costero se cancela el forzamiento oceánico regional.
    if len(station_slugs) >= 2:
        for i in range(len(station_slugs)):
            for j in range(i + 1, len(station_slugs)):
                s_north = station_slugs[i]
                s_south = station_slugs[j]
                pair_tag = f"{s_north[:3]}_{s_south[:3]}"

                df_grid = df_grid.with_columns(
                    (
                        pl.col(f"rsl_{s_north}_ib_mm") - pl.col(f"rsl_{s_south}_ib_mm")
                    ).alias(f"rsl_diff_{pair_tag}_raw_mm")
                )
                y_diff = df_grid[f"rsl_diff_{pair_tag}_raw_mm"].to_numpy().astype(np.float64)
                diff_clean = causal_expanding_harmonic_enso_residual(
                    dates=dates_np,
                    y=y_diff,
                    enso=enso_np,
                    min_history=sl_cfg.detrend_min_history_days,
                )
                df_grid = df_grid.with_columns(
                    pl.Series(name=f"rsl_diff_{pair_tag}_mm", values=diff_clean).fill_nan(None)
                )

    return df_grid, station_slugs


def main() -> None:
    parser = argparse.ArgumentParser(description="Paso 2 Bloque E: Limpieza causal.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    cfg = load_settings()
    df_clean, _slugs = build_clean_sea_level(
        cfg=cfg,
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )

    print(
        f"\n=== LIMPIEZA OCEANOGRÁFICA CAUSAL (PASO 2) ===\n"
        f"Grilla diaria: {df_clean.height:,} días "
        f"({df_clean['obs_date'].min()} -> {df_clean['obs_date'].max()})"
    )
    cols_to_report = [
        c
        for c in df_clean.columns
        if c.endswith(("_raw_mm", "_clean_mm")) or c.startswith("rsl_diff_")
    ]
    for col in cols_to_report:
        arr = df_clean[col].to_numpy().astype(np.float64)
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / max(arr.size, 1))
        if valid.size == 0:
            continue
        p5, p50, p95 = np.percentile(valid, [5, 50, 95])
        print(
            f"  {col:28s} | null={null_pct:5.1f}% | std={np.std(valid):6.1f} mm "
            f"| p5={p5:7.1f} p50={p50:7.1f} p95={p95:7.1f}"
        )


if __name__ == "__main__":
    main()