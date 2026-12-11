"""Entregable 1 (Bloque E): Descubrimiento e ingesta abierta de mareógrafos UHSLC."""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import polars as pl
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from geo_monitor.config import Settings, load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TideGaugeMeta:
    uhslc_id: int
    station_slug: str
    name: str
    country: str
    latitude: float
    longitude: float


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
)
def _fetch_text(client: httpx.Client, url: str) -> str:
    resp = client.get(url)
    resp.raise_for_status()
    return resp.text


def _slugify(name: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return clean or "unknown"


def _normalize_lon(lon: float) -> float:
    return lon - 360.0 if lon > 180.0 else lon


def discover_uhslc_stations(
    cfg: Settings,
    force_refresh: bool = False,
) -> list[TideGaugeMeta]:
    """Consulta meta.geojson de UHSLC y filtra mareógrafos dentro del bounding_box."""
    sl_cfg = cfg.signals.sea_level
    raw_dir = cfg.storage.raw_dir / sl_cfg.raw_subdir
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "meta.geojson"

    if force_refresh or not meta_path.exists():
        logger.info("Descargando catálogo abierto UHSLC (%s)...", sl_cfg.uhslc_meta_url)
        with httpx.Client(timeout=sl_cfg.timeout_seconds, follow_redirects=True) as client:
            text = _fetch_text(client, sl_cfg.uhslc_meta_url)
        meta_path.write_text(text, encoding="utf-8")
    else:
        logger.info("Usando catálogo UHSLC en caché: %s", meta_path)

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    bbox = cfg.geography.bounding_box

    stations: list[TideGaugeMeta] = []
    for feat in features:
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue

        lon = _normalize_lon(float(coords[0]))
        lat = float(coords[1])

        if not (
            bbox.min_latitude <= lat <= bbox.max_latitude
            and bbox.min_longitude <= lon <= bbox.max_longitude
        ):
            continue

        props = feat.get("properties") or {}
        raw_id = props.get("uhslc_id")
        if raw_id is None:
            continue

        name = str(props.get("name") or f"uhslc_{raw_id}").strip()
        country = str(props.get("country") or "").strip()
        stations.append(
            TideGaugeMeta(
                uhslc_id=int(raw_id),
                station_slug=_slugify(name),
                name=name,
                country=country,
                latitude=lat,
                longitude=lon,
            )
        )

    stations.sort(key=lambda s: s.latitude, reverse=True)  # Norte a Sur
    logger.info(
        "Mareógrafos UHSLC encontrados en bounding_box: %d (%s)",
        len(stations),
        ", ".join(f"{s.name} [ID={s.uhslc_id}]" for s in stations),
    )
    return stations


def parse_uhslc_daily_csv(
    csv_path: Path,
    station: TideGaugeMeta,
    start_date_floor: date,
    cutoff_date: date | None = None,
) -> pl.DataFrame:
    """Parsea serie diaria UHSLC (year,month,day,mm) normalizando faltantes a null."""
    df = pl.read_csv(
        csv_path,
        has_header=False,
        new_columns=["year", "month", "day", "rsl_raw_mm"],
        schema={
            "year": pl.Int32,
            "month": pl.Int32,
            "day": pl.Int32,
            "rsl_raw_mm": pl.Float64,
        },
        truncate_ragged_lines=True,
    )

    df = (
        df.with_columns(
            pl.date(pl.col("year"), pl.col("month"), pl.col("day")).alias("obs_date"),
            pl.when(
                (pl.col("rsl_raw_mm") <= -9999.0)
                | (pl.col("rsl_raw_mm") >= 9999.0)
                | pl.col("rsl_raw_mm").is_nan()
            )
            .then(None)
            .otherwise(pl.col("rsl_raw_mm"))
            .alias("rsl_mm"),
        )
        .filter(pl.col("obs_date") >= start_date_floor)
    )

    if cutoff_date is not None:
        df = df.filter(pl.col("obs_date") <= cutoff_date)

    return (
        df.select(
            pl.lit(station.uhslc_id).cast(pl.Int32).alias("uhslc_id"),
            pl.lit(station.station_slug).alias("station_slug"),
            pl.lit(station.name).alias("station_name"),
            pl.col("obs_date"),
            pl.col("rsl_mm"),
        )
        .unique(subset=["uhslc_id", "obs_date"], keep="last")
        .sort("obs_date")
    )


def ingest_sea_level_stations(
    cfg: Settings,
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> tuple[list[TideGaugeMeta], pl.DataFrame, pl.DataFrame]:
    """Descubre, descarga/cachea y consolida series diarias UHSLC del Norte Grande."""
    sl_cfg = cfg.signals.sea_level
    raw_dir = cfg.storage.raw_dir / sl_cfg.raw_subdir
    raw_dir.mkdir(parents=True, exist_ok=True)
    start_floor = date.fromisoformat(sl_cfg.start_date_floor)
    base_url = sl_cfg.uhslc_fast_daily_base_url.rstrip("/")

    stations = discover_uhslc_stations(cfg, force_refresh=force_refresh)
    if not stations:
        raise RuntimeError("No se encontraron mareógrafos UHSLC dentro del bounding_box.")

    frames: list[pl.DataFrame] = []
    summary_rows: list[dict] = []
    valid_stations: list[TideGaugeMeta] = []

    with httpx.Client(timeout=sl_cfg.timeout_seconds, follow_redirects=True) as client:
        for sta in stations:
            filename = f"d{sta.uhslc_id:03d}.csv"
            local_path = raw_dir / f"d{sta.uhslc_id:03d}_{sta.station_slug}.csv"
            url = f"{base_url}/{filename}"

            if force_refresh or not local_path.exists():
                try:
                    text = _fetch_text(client, url)
                    local_path.write_text(text, encoding="utf-8")
                    logger.info("[OK] Descargado %s (%s)", sta.name, url)
                except httpx.HTTPStatusError as exc:
                    logger.warning(
                        "[HTTP %d] Sin serie Fast Delivery diaria para %s (ID=%d): %s",
                        exc.response.status_code,
                        sta.name,
                        sta.uhslc_id,
                        url,
                    )
                    continue
                except (httpx.HTTPError, OSError) as exc:
                    logger.warning("[ERROR] Fallo descargando %s: %s", sta.name, exc)
                    continue

            df_sta = parse_uhslc_daily_csv(
                local_path,
                station=sta,
                start_date_floor=start_floor,
                cutoff_date=cutoff_date,
            )
            df_valid = df_sta.filter(pl.col("rsl_mm").is_not_null())
            n_obs = df_valid.height

            if n_obs < sl_cfg.min_obs_days:
                logger.warning(
                    "Descartando %s (ID=%d): solo %d días válidos (< %d).",
                    sta.name,
                    sta.uhslc_id,
                    n_obs,
                    sl_cfg.min_obs_days,
                )
                continue

            d_min: date = df_valid["obs_date"].min()  # type: ignore[assignment]
            d_max: date = df_valid["obs_date"].max()  # type: ignore[assignment]
            span_days = (d_max - d_min).days + 1
            gap_pct = round(100.0 * (1.0 - n_obs / max(span_days, 1)), 2)

            # Verificar cobertura alrededor de Iquique 2014 (180d previos + evento)
            n_pre_2014 = df_valid.filter(
                (pl.col("obs_date") >= date(2013, 10, 1))
                & (pl.col("obs_date") <= date(2014, 4, 15))
            ).height
            covers_2014 = n_pre_2014 >= 120

            valid_stations.append(sta)
            frames.append(df_sta)
            summary_rows.append(
                {
                    "uhslc_id": sta.uhslc_id,
                    "station_slug": sta.station_slug,
                    "name": sta.name,
                    "lat": round(sta.latitude, 3),
                    "lon": round(sta.longitude, 3),
                    "start_date": d_min,
                    "end_date": d_max,
                    "obs_days": n_obs,
                    "gap_pct": gap_pct,
                    "covers_iq2014": covers_2014,
                }
            )

    if not frames:
        raise RuntimeError("Ningún mareógrafo UHSLC superó el mínimo de observaciones válidas.")

    df_all = pl.concat(frames, how="vertical").sort(["uhslc_id", "obs_date"])
    df_summary = pl.DataFrame(summary_rows)
    return valid_stations, df_all, df_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Paso 1 Bloque E: Ingesta UHSLC.")
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    cfg = load_settings()
    _, df_all, df_summary = ingest_sea_level_stations(
        cfg=cfg,
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )
    print("\n=== COBERTURA MAREÓGRAFOS UHSLC (NORTE GRANDE) ===")
    print(df_summary)
    print(f"\nTotal registros diarios cargados: {df_all.height:,}")


if __name__ == "__main__":
    main()