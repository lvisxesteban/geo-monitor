"""Ingesta y métricas causales de Parámetros de Rotación Terrestre (IERS EOP: LOD y Marea Polar)."""

import argparse
import logging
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

MJD_EPOCH = date(1858, 11, 17)
CACHE_FILENAME = "finals2000A.all"


def _parse_float(slice_str: str) -> float:
    """Convierte un campo de ancho fijo a float, retornando NaN si está vacío o inválido."""
    txt = slice_str.strip()
    if not txt:
        return np.nan
    try:
        return float(txt)
    except ValueError:
        return np.nan


def download_iers_finals(
    cfg: ExternalForcingConfig,
    force_refresh: bool = False,
    timeout_seconds: float = 60.0,
) -> Path:
    """Descarga finals2000A.all desde IERS/USNO con caché local en data/raw/external_forcing/."""
    cache_dir = Path(cfg.raw_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / CACHE_FILENAME

    if cache_path.exists() and cache_path.stat().st_size > 100_000 and not force_refresh:
        logger.info("Usando caché local IERS EOP: %s", cache_path)
        return cache_path

    urls = [cfg.iers_url, cfg.iers_fallback_url]
    last_exc: Exception | None = None

    for url in urls:
        try:
            logger.info("Descargando IERS EOP desde %s ...", url)
            with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                content = resp.text

            if len(content) < 100_000:
                raise ValueError(f"Respuesta inesperadamente corta ({len(content)} bytes).")

            cache_path.write_text(content, encoding="utf-8")
            logger.info("Archivo IERS guardado en caché: %s", cache_path)
            return cache_path
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fallo descargando desde %s: %s", url, exc)
            last_exc = exc

    raise RuntimeError(f"No se pudo descargar finals2000A.all desde IERS/USNO: {last_exc}")


def parse_iers_finals(file_path: Path) -> pl.DataFrame:
    """Parsea el archivo de ancho fijo finals2000A.all hacia un DataFrame diario."""
    dates: list[date] = []
    xp_vals: list[float] = []
    yp_vals: list[float] = []
    lod_vals: list[float] = []

    with file_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if len(line) < 46:
                continue
            mjd = _parse_float(line[7:15])
            if not np.isfinite(mjd):
                continue

            obs_d = MJD_EPOCH + timedelta(days=round(mjd))
            xp = _parse_float(line[18:27])
            yp = _parse_float(line[37:46])
            lod = _parse_float(line[79:86]) if len(line) >= 86 else np.nan

            # Ignora filas de predicción lejana sin datos útiles
            if not (np.isfinite(xp) or np.isfinite(yp) or np.isfinite(lod)):
                continue

            dates.append(obs_d)
            xp_vals.append(xp)
            yp_vals.append(yp)
            lod_vals.append(lod)

    return (
        pl.DataFrame(
            {
                "obs_date": dates,
                "eop_xp_arcsec": xp_vals,
                "eop_yp_arcsec": yp_vals,
                "eop_lod_ms": lod_vals,
            }
        )
        .unique(subset=["obs_date"], keep="last")
        .sort("obs_date")
    )


def compute_earth_rotation_features(
    date_grid: pl.DataFrame,
    cfg: ExternalForcingConfig,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Calcula series diarias causales de LOD y desplazamiento polar alineadas a date_grid."""
    cache_path = download_iers_finals(cfg, force_refresh=force_refresh)
    df_raw = parse_iers_finals(cache_path)

    df_aligned = date_grid.join(df_raw, on="obs_date", how="left").sort("obs_date")

    xp = df_aligned["eop_xp_arcsec"].to_numpy().astype(np.float64)
    yp = df_aligned["eop_yp_arcsec"].to_numpy().astype(np.float64)
    lod = df_aligned["eop_lod_ms"].to_numpy().astype(np.float64)

    pole_mag = np.sqrt((xp**2) + (yp**2))

    cols: dict[str, pl.Series | np.ndarray] = {
        "obs_date": df_aligned["obs_date"],
        "eop_lod_ms": lod,
        "eop_xp_arcsec": xp,
        "eop_yp_arcsec": yp,
        "eop_pole_mag": pole_mag,
    }

    for win in cfg.eop_diff_windows_days:
        diff_arr = np.full_like(lod, np.nan)
        if lod.size > win:
            diff_arr[win:] = lod[win:] - lod[:-win]

        z_arr = causal_expanding_zscore(
            diff_arr, min_history=cfg.zscore_min_history_days
        )
        cols[f"eop_lod_diff_{win}d"] = diff_arr
        cols[f"eop_lod_diff_{win}d_zscore"] = z_arr

    return pl.DataFrame(cols)


def _cli_smoke_test() -> None:
    """Prueba rápida en consola para verificar descarga, caché y estadísticas de EOP."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Smoke test Entregable 2: IERS EOP.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    cfg = settings.signals.external_forcing
    date_grid = load_project_date_grid(
        settings.storage.duckdb_path, cutoff_date=args.cutoff_date
    )
    df_eop = compute_earth_rotation_features(
        date_grid, cfg, force_refresh=args.force_refresh
    )

    print(
        f"Grilla diaria: {df_eop.height} días "
        f"({df_eop['obs_date'].min()} -> {df_eop['obs_date'].max()})"
    )
    for col in [c for c in df_eop.columns if c != "obs_date"]:
        arr = df_eop[col].to_numpy()
        valid = arr[np.isfinite(arr)]
        null_pct = 100.0 * (1.0 - valid.size / arr.size)
        if valid.size == 0:
            print(f"{col:28s} | null=100.0% | SIN DATOS")
            continue
        p5, p50, p95 = np.percentile(valid, [5, 50, 95])
        print(
            f"{col:28s} | null={null_pct:4.1f}% | "
            f"p5={p5:7.3f} p50={p50:7.3f} p95={p95:7.3f} max={valid.max():7.3f}"
        )

    print("\nMuestra diaria (últimas 5 filas):")
    print(df_eop.tail(5))


if __name__ == "__main__":
    _cli_smoke_test()