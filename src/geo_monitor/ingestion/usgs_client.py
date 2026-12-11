"""Pipeline idempotente de ingesta sísmica desde USGS FDSN Event API."""

import logging
from datetime import UTC, datetime, timedelta

import duckdb
import httpx
import polars as pl
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from geo_monitor.config import Settings, load_settings
from geo_monitor.ingestion.db import init_database

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
)
def _query_usgs_chunk(client: httpx.Client, url: str, params: dict) -> dict:
    resp = client.get(url, params=params)
    resp.raise_for_status()
    return resp.json()


def _parse_geojson_features(features: list[dict]) -> pl.DataFrame:
    rows = []
    for feat in features:
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [None, None, None])
        ts_ms = props.get("time")
        mag = props.get("mag")
        if ts_ms is None or mag is None:
            continue

        rows.append(
            {
                "event_id": str(feat["id"]),
                "time_utc": datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).replace(tzinfo=None),
                "longitude": float(coords[0]),
                "latitude": float(coords[1]),
                "depth_km": float(coords[2]) if coords[2] is not None else None,
                "magnitude": float(mag),
                "mag_type": props.get("magType"),
                "place": props.get("place"),
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def run_usgs_pipeline() -> None:
    cfg: Settings = load_settings()
    init_database(cfg.storage.duckdb_path)

    bbox = cfg.geography.bounding_box
    start_dt = datetime.strptime(cfg.sources.usgs.start_date, "%Y-%m-%d").replace(tzinfo=UTC)
    end_dt = datetime.now(UTC)
    step = timedelta(days=cfg.sources.usgs.chunk_days)

    total_loaded = 0
    with (
        httpx.Client(timeout=cfg.sources.usgs.timeout_seconds) as client,
        duckdb.connect(str(cfg.storage.duckdb_path)) as con,
    ):
        cursor = start_dt
        while cursor < end_dt:
            chunk_end = min(cursor + step, end_dt)
            params = {
                "format": "geojson",
                "starttime": cursor.strftime("%Y-%m-%dT%H:%M:%S"),
                "endtime": chunk_end.strftime("%Y-%m-%dT%H:%M:%S"),
                "minlatitude": bbox.min_latitude,
                "maxlatitude": bbox.max_latitude,
                "minlongitude": bbox.min_longitude,
                "maxlongitude": bbox.max_longitude,
                "minmagnitude": cfg.sources.usgs.min_magnitude_micro,
                "orderby": "time-asc",
            }
            payload = _query_usgs_chunk(client, cfg.sources.usgs.fdsn_event_url, params)
            features = payload.get("features", [])

            if features:
                df_eq = _parse_geojson_features(features)
                if df_eq.height > 0:
                    con.register("df_eq", df_eq)
                    con.execute("""
                        INSERT OR REPLACE INTO earthquakes
                            (event_id, time_utc, latitude, longitude, depth_km, magnitude, mag_type, place)
                        SELECT
                            event_id, time_utc, latitude, longitude, depth_km, magnitude, mag_type, place
                        FROM df_eq
                    """)
                    total_loaded += df_eq.height

            logger.info(
                "Bloque %s -> %s: %d eventos procesados.",
                cursor.strftime("%Y-%m-%d"),
                chunk_end.strftime("%Y-%m-%d"),
                len(features),
            )
            cursor = chunk_end

    logger.info("[OK] Ingesta USGS finalizada. Total eventos cargados/actualizados: %d", total_loaded)


if __name__ == "__main__":
    run_usgs_pipeline()