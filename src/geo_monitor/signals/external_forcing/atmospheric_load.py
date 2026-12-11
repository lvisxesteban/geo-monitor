"""Ingesta y métricas causales de Carga Atmosférica / Presión Barométrica (ERA5 vía Open-Meteo)."""

import argparse
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from geo_monitor.config import ExternalForcingConfig, load_settings
from geo_monitor.signals.external_forcing.forcing_utils import (
    causal_expanding_zscore,
    load_project_date_grid,
)

logger = logging.getLogger(__name__)


def _parse_open_meteo_daily(payload: dict) -> pl.DataFrame:
    """Convierte la respuesta JSON diaria de Open-Meteo a DataFrame Polars."""
    daily = payload["daily"]
    return pl.DataFrame(
        {
            "obs_date": [date.fromisoformat(d) for d in daily["time"]],
            "atmo_press_mean_hpa": [
                float(v) if v is not None else np.nan for v in daily["surface_pressure_mean"]
            ],
            "atmo_press_min_hpa": [
                float(v) if v is not None else np.nan for v in daily["surface_pressure_min"]
            ],
            "atmo_press_max_hpa": [
                float(v) if v is not None else np.nan for v in daily["surface_pressure_max"]
            ],
        }
    )


def _parse_open_meteo_hourly_to_daily(payload: dict) -> pl.DataFrame:
    """Fallback: agrega presión superficial horaria a estadísticas diarias."""
    hourly = payload["hourly"]
    df_h = pl.DataFrame(
        {
            "obs_date": [date.fromisoformat(ts[:10]) for ts in hourly["time"]],
            "p": [float(v) if v is not None else np.nan for v in hourly["surface_pressure"]],
        }
    )
    return (
        df_h.group_by("obs_date")
        .agg(
            pl.col("p").mean().alias("atmo_press_mean_hpa"),
            pl.col("p").min().alias("atmo_press_min_hpa"),
            pl.col("p").max().alias("atmo_press_max_hpa"),
        )
        .sort("obs_date")
    )


def _fetch_year_block(
    client: httpx.Client,
    cfg: ExternalForcingConfig,
    start_d: date,
    end_d: date,
    max_retries: int = 4,
) -> pl.DataFrame:
    """Descarga un bloque anual de presión superficial ERA5 desde Open-Meteo."""
    base_params = {
        "latitude": cfg.centroid_lat,
        "longitude": cfg.centroid_lon,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "timezone": "UTC",
    }

    for attempt in range(1, max_retries + 1):
        try:
            params_daily = {
                **base_params,
                "daily": "surface_pressure_mean,surface_pressure_min,surface_pressure_max",
            }
            resp = client.get(cfg.open_meteo_url, params=params_daily)

            if resp.status_code == 429:
                wait_s = 2.0 * attempt
                logger.warning("Rate limit (429) en %s..%s. Reintentando en %.1fs...", start_d, end_d, wait_s)
                time.sleep(wait_s)
                continue

            if resp.status_code == 400:
                # Fallback a resolución horaria si la API rechaza variables daily
                params_hourly = {**base_params, "hourly": "surface_pressure"}
                resp_h = client.get(cfg.open_meteo_url, params=params_hourly)
                resp_h.raise_for_status()
                return _parse_open_meteo_hourly_to_daily(resp_h.json())

            resp.raise_for_status()
            return _parse_open_meteo_daily(resp.json())

        except httpx.HTTPError as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Fallo descargando bloque ERA5 {start_d}..{end_d}: {exc}"
                ) from exc
            wait_s = 1.5 * attempt
            logger.warning("Error HTTP (%s) en intento %d/%d. Esperando %.1fs...", exc, attempt, max_retries, wait_s)
            time.sleep(wait_s)

    raise RuntimeError(f"No se pudo descargar bloque ERA5 {start_d}..{end_d}.")


def download_era5_pressure_series(
    cfg: ExternalForcingConfig,
    start_date: date,
    end_date: date,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Descarga y cachea por bloques anuales la presión superficial ERA5 (hPa)."""
    cache_dir = Path(cfg.raw_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Open-Meteo ERA5 tiene ~2-5 días de lag; evitamos pedir fechas futuras
    safe_end = min(end_date, date.today() - timedelta(days=1))
    frames: list[pl.DataFrame] = []

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for year in range(start_date.year, safe_end.year + 1):
            y_start = max(start_date, date(year, 1, 1))
            y_end = min(safe_end, date(year, 12, 31))
            if y_end < y_start:
                continue

            cache_path = cache_dir / f"era5_pressure_{year}.parquet"
            use_cache = False

            if cache_path.exists() and not force_refresh:
                df_cached = pl.read_parquet(cache_path)
                # Para el año en curso, refresca solo si el caché quedó corto respecto a y_end
                if df_cached.height > 0 and df_cached["obs_date"].max() >= y_end - timedelta(days=5):
                    use_cache = True
                    frames.append(df_cached)

            if not use_cache:
                logger.info("Descargando presión ERA5 %d (%s -> %s)...", year, y_start, y_end)
                df_year = _fetch_year_block(client, cfg, y_start, y_end)
                df_year.write_parquet(cache_path)
                frames.append(df_year)
                time.sleep(0.25)

    if not frames:
        raise ValueError("No se obtuvieron datos de presión atmosférica ERA5.")

    return (
        pl.concat(frames, how="vertical")
        .unique(subset=["obs_date"], keep="last")
        .sort("obs_date")
    )


def compute_atmospheric_load_features(
    date_grid: pl.DataFrame,
    cfg: ExternalForcingConfig,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Calcula anomalías barométricas estrictamente causales alineadas a date_grid."""
    d_min: date = date_grid["obs_date"].min()
    d_max: date = date_grid["obs_date"].max()

    df_raw = download_era5_pressure_series(
        cfg=cfg,
        start_date=d_min,
        end_date=d_max,
        force_refresh=force_refresh,
    )
    df_aligned = date_grid.join(df_raw, on="obs_date", how="left").sort("obs_date")

    p_mean = df_aligned["atmo_press_mean_hpa"].to_numpy().astype(np.float64)
    p_min = df_aligned["atmo_press_min_hpa"].to_numpy().astype(np.float64)
    p_max = df_aligned["atmo_press_max_hpa"].to_numpy().astype(np.float64)
    p_range = p_max - p_min

    cols: dict[str, pl.Series | np.ndarray] = {
        "obs_date": df_aligned["obs_date"],
        "atmo_press_mean_hpa": p_mean,
        "atmo_press_min_hpa": p_min,
        "atmo_press_max_hpa": p_max,
        "atmo_press_range_hpa": p_range,
        "atmo_press_range_zscore": causal_expanding_zscore(
            p_range, min_history=cfg.zscore_min_history_days
        ),
    }

    for win in cfg.atmo_diff_windows_days:
        dp = np.full_like(p_mean, np.nan)
        if p_mean.size > win:
            dp[win:] = p_mean[win:] - p_mean[:-win]

        # Caída de presión (-dp): valores positivos = descarga de esfuerzo normal cortical
        drop_z = causal_expanding_zscore(
            -dp, min_history=cfg.zscore_min_history_days
        )
        cols[f"atmo_dp_{win}d"] = dp
        cols[f"atmo_drop_{win}d_zscore"] = drop_z

    return pl.DataFrame(cols)


def _cli_smoke_test() -> None:
    """Prueba rápida en consola para verificar descarga ERA5, caché y anomalías barométricas."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Smoke test Entregable 3: Carga Atmosférica.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.external_forcing
    date_grid = load_project_date_grid(
        settings.storage.duckdb_path, cutoff_date=args.cutoff_date
    )
    df_atmo = compute_atmospheric_load_features(
        date_grid, cfg, force_refresh=args.force_refresh
    )

    print(
        f"Grilla diaria: {df_atmo.height} días "
        f"({df_atmo['obs_date'].min()} -> {df_atmo['obs_date'].max()})"
    )
    for col in [c for c in df_atmo.columns if c != "obs_date"]:
        arr = df_atmo[col].to_numpy()
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / arr.size)
        if valid.size == 0:
            print(f"{col:28s} | null=100.0% | SIN DATOS")
            continue
        p5, p50, p95 = np.percentile(valid, [5, 50, 95])
        print(
            f"{col:28s} | null={null_pct:4.1f}% | "
            f"p5={p5:8.3f} p50={p50:8.3f} p95={p95:8.3f} max={valid.max():8.3f}"
        )

    print("\nMuestra diaria (últimas 5 filas):")
    print(df_atmo.tail(5))


if __name__ == "__main__":
    _cli_smoke_test()