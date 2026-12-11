"""Ingesta de catálogo sísmico local (ISC FDSN + complemento USGS) y filtro de tronaduras."""

from __future__ import annotations

import argparse
import io
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import httpx
import numpy as np
import polars as pl
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from geo_monitor.config import LocalCatalogConfig, Settings, load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0

CATALOG_SCHEMA: dict[str, pl.DataType] = {
    "event_id": pl.String,
    "time_utc": pl.Datetime("us"),
    "latitude": pl.Float64,
    "longitude": pl.Float64,
    "depth_km": pl.Float64,
    "magnitude": pl.Float64,
    "mag_type": pl.String,
    "author": pl.String,
    "source": pl.String,
    "is_quarry_blast": pl.Boolean,
}


@dataclass(frozen=True)
class IngestionResult:
    """Resultado auditable de la ingesta local."""

    catalog: pl.DataFrame
    isc_count: int
    usgs_added_count: int
    usgs_dedup_dropped: int
    blast_flagged_count: int
    blast_excluded: bool
    isc_last_date: date | None


def _empty_catalog() -> pl.DataFrame:
    return pl.DataFrame(schema=CATALOG_SCHEMA)


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(
        (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError)
    ),
    reraise=True,
)
def _fetch_isc_chunk_text(
    client: httpx.Client,
    url: str,
    params: dict[str, str | float],
) -> str:
    """Consulta un bloque temporal a la API FDSN de ISC en formato texto."""
    resp = client.get(url, params=params)
    # 204 (No Content) o 404 en FDSN significan bloque sin eventos
    if resp.status_code in (204, 404):
        return ""
    if resp.status_code >= 500 or resp.status_code == 429:
        resp.raise_for_status()
    resp.raise_for_status()
    return resp.text


def _parse_isc_text(raw_text: str) -> pl.DataFrame:
    """Parsea respuesta pipe-delimited (`format=text`) de ISC FDSN hacia esquema estándar."""
    if not raw_text or not raw_text.strip():
        return _empty_catalog().drop("is_quarry_blast")

    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return _empty_catalog().drop("is_quarry_blast")

    # Limpia '#' inicial de la cabecera FDSN (#EventID|Time|...)
    if lines[0].startswith("#"):
        lines[0] = lines[0].lstrip("#")

    cleaned = "\n".join(lines)
    df_raw = pl.read_csv(
        io.StringIO(cleaned),
        separator="|",
        infer_schema_length=1000,
        ignore_errors=True,
        null_values=["", "None", "null", "NA"],
    )

    if df_raw.is_empty():
        return _empty_catalog().drop("is_quarry_blast")

    # Normaliza nombres de columnas (Depth/km puede variar según versión FDSN)
    col_map = {c.strip(): c for c in df_raw.columns}
    depth_col = col_map.get("Depth/km") or col_map.get("Depth")
    author_col = col_map.get("Author") or col_map.get("Contributor")
    magtype_col = col_map.get("MagType")

    df = df_raw.select(
        pl.col(col_map["EventID"]).cast(pl.String).alias("event_id"),
        pl.col(col_map["Time"])
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(r"Z$", "")
        .str.to_datetime(strict=False)
        .cast(pl.Datetime("us"))
        .alias("time_utc"),
        pl.col(col_map["Latitude"]).cast(pl.Float64, strict=False).alias("latitude"),
        pl.col(col_map["Longitude"]).cast(pl.Float64, strict=False).alias("longitude"),
        (
            pl.col(depth_col).cast(pl.Float64, strict=False)
            if depth_col is not None
            else pl.lit(None, dtype=pl.Float64)
        ).alias("depth_km"),
        pl.col(col_map["Magnitude"]).cast(pl.Float64, strict=False).alias("magnitude"),
        (
            pl.col(magtype_col).cast(pl.String)
            if magtype_col is not None
            else pl.lit(None, dtype=pl.String)
        ).alias("mag_type"),
        (
            pl.col(author_col).cast(pl.String)
            if author_col is not None
            else pl.lit("ISC", dtype=pl.String)
        ).alias("author"),
        pl.lit("ISC").alias("source"),
    ).filter(
        pl.col("time_utc").is_not_null()
        & pl.col("latitude").is_not_null()
        & pl.col("longitude").is_not_null()
        & pl.col("magnitude").is_not_null()
    )

    return df


def _download_isc_catalog(
    settings: Settings,
    cfg: LocalCatalogConfig,
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Descarga y cachea en Parquet por bloques el catálogo local desde ISC FDSN."""
    cache_dir = Path(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    bbox = settings.geography.bounding_box
    start_dt = datetime.strptime(cfg.start_date, "%Y-%m-%d").replace(tzinfo=UTC)
    end_dt = (
        datetime.combine(cutoff_date, datetime.max.time()).replace(tzinfo=UTC)
        if cutoff_date is not None
        else datetime.now(UTC)
    )
    step = timedelta(days=cfg.chunk_days)

    chunks: list[pl.DataFrame] = []
    with httpx.Client(timeout=cfg.timeout_seconds, follow_redirects=True) as client:
        cursor = start_dt
        while cursor < end_dt:
            chunk_end = min(cursor + step, end_dt)
            s_tag = cursor.strftime("%Y%m%d")
            e_tag = chunk_end.strftime("%Y%m%d")
            parquet_path = cache_dir / f"isc_{s_tag}_{e_tag}.parquet"

            if parquet_path.exists() and not force_refresh:
                df_chunk = pl.read_parquet(parquet_path)
            else:
                params = {
                    "format": "text",
                    "starttime": cursor.strftime("%Y-%m-%dT%H:%M:%S"),
                    "endtime": chunk_end.strftime("%Y-%m-%dT%H:%M:%S"),
                    "minlatitude": bbox.min_latitude,
                    "maxlatitude": bbox.max_latitude,
                    "minlongitude": bbox.min_longitude,
                    "maxlongitude": bbox.max_longitude,
                    "minmagnitude": cfg.min_magnitude_download,
                    "orderby": "time-asc",
                }
                logger.info("Descargando ISC FDSN: %s -> %s ...", s_tag, e_tag)
                raw_text = _fetch_isc_chunk_text(client, cfg.isc_fdsn_url, params)
                df_chunk = _parse_isc_text(raw_text)
                df_chunk.write_parquet(parquet_path)

            if df_chunk.height > 0:
                chunks.append(df_chunk)
            cursor = chunk_end

    if not chunks:
        return _empty_catalog().drop("is_quarry_blast")

    return (
        pl.concat(chunks, how="vertical")
        .unique(subset=["event_id"], keep="first")
        .sort("time_utc")
    )


def _haversine_km(
    lat1: float,
    lon1: float,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Distancia ortodrómica (km) entre un punto y un vector de coordenadas."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def _complement_with_usgs(
    df_isc: pl.DataFrame,
    settings: Settings,
    cfg: LocalCatalogConfig,
    cutoff_date: date | None = None,
) -> tuple[pl.DataFrame, int, int, date | None]:
    """Complementa el rezago reciente de ISC con `earthquakes` (USGS) deduplicando."""
    with duckdb.connect(str(settings.storage.duckdb_path), read_only=True) as con:
        df_usgs_raw = con.sql("""
            SELECT
                CAST(event_id AS VARCHAR) AS event_id,
                CAST(time_utc AS TIMESTAMP) AS time_utc,
                CAST(latitude AS DOUBLE) AS latitude,
                CAST(longitude AS DOUBLE) AS longitude,
                CAST(depth_km AS DOUBLE) AS depth_km,
                CAST(magnitude AS DOUBLE) AS magnitude,
                CAST(mag_type AS VARCHAR) AS mag_type
            FROM earthquakes
            WHERE time_utc IS NOT NULL
              AND latitude IS NOT NULL
              AND longitude IS NOT NULL
              AND magnitude IS NOT NULL
        """).pl()

    df_usgs = df_usgs_raw.with_columns(
        pl.col("time_utc").cast(pl.Datetime("us")),
        pl.lit("USGS").alias("author"),
        pl.lit("USGS").alias("source"),
    )

    if cutoff_date is not None:
        cutoff_dt = datetime.combine(cutoff_date, datetime.max.time())
        df_usgs = df_usgs.filter(pl.col("time_utc") <= cutoff_dt)

    if df_isc.is_empty():
        return df_usgs.sort("time_utc"), df_usgs.height, 0, None

    isc_max_ts: datetime = df_isc["time_utc"].max()
    isc_last_date = isc_max_ts.date()

    # Solo tomamos eventos USGS en la cola posterior (con 1 día de traslape para deduplicar)
    overlap_start = isc_max_ts - timedelta(days=1)
    df_usgs_tail = df_usgs.filter(pl.col("time_utc") >= overlap_start).sort("time_utc")

    if df_usgs_tail.is_empty():
        return df_isc, 0, 0, isc_last_date

    # Ventana de referencia ISC para deduplicación espacio-temporal
    df_isc_ref = df_isc.filter(
        pl.col("time_utc") >= (overlap_start - timedelta(seconds=cfg.dedup_max_dt_seconds))
    )

    isc_times_s = (
        df_isc_ref["time_utc"].dt.epoch("us").to_numpy().astype(np.float64) / 1e6
    )
    isc_lats = df_isc_ref["latitude"].to_numpy()
    isc_lons = df_isc_ref["longitude"].to_numpy()

    usgs_times_s = (
        df_usgs_tail["time_utc"].dt.epoch("us").to_numpy().astype(np.float64) / 1e6
    )
    usgs_lats = df_usgs_tail["latitude"].to_numpy()
    usgs_lons = df_usgs_tail["longitude"].to_numpy()

    keep_mask = np.ones(df_usgs_tail.height, dtype=bool)
    max_dt = cfg.dedup_max_dt_seconds
    max_dr = cfg.dedup_max_dist_km

    for i in range(df_usgs_tail.height):
        # Si es estrictamente anterior al fin de ISC y no está en la cola, verificar duplicado
        dt_mask = np.abs(isc_times_s - usgs_times_s[i]) <= max_dt
        if np.any(dt_mask):
            dists = _haversine_km(
                usgs_lats[i], usgs_lons[i], isc_lats[dt_mask], isc_lons[dt_mask]
            )
            if np.any(dists <= max_dr):
                keep_mask[i] = False

    n_dropped = int(np.sum(~keep_mask))
    df_usgs_new = df_usgs_tail.filter(pl.Series(keep_mask))

    # Evitar duplicar eventos USGS anteriores al corte de ISC que no tuvieron match exacto
    df_usgs_new = df_usgs_new.filter(pl.col("time_utc") > isc_max_ts)

    df_merged = pl.concat([df_isc, df_usgs_new], how="vertical").sort("time_utc")
    return df_merged, df_usgs_new.height, n_dropped, isc_last_date


def flag_and_filter_quarry_blasts(
    df_catalog: pl.DataFrame,
    cfg: LocalCatalogConfig,
) -> tuple[pl.DataFrame, int]:
    """Marca (y opcionalmente excluye) posibles tronaduras mineras diurnas superficiales."""
    if df_catalog.is_empty():
        return _empty_catalog(), 0

    hour_expr = pl.col("time_utc").dt.hour()
    if cfg.blast_utc_hour_start <= cfg.blast_utc_hour_end:
        in_work_hours = (hour_expr >= cfg.blast_utc_hour_start) & (
            hour_expr <= cfg.blast_utc_hour_end
        )
    else:
        in_work_hours = (hour_expr >= cfg.blast_utc_hour_start) | (
            hour_expr <= cfg.blast_utc_hour_end
        )

    is_blast_expr = (
        pl.col("depth_km").is_not_null()
        & (pl.col("depth_km") <= cfg.blast_max_depth_km)
        & (pl.col("magnitude") <= cfg.blast_max_magnitude)
        & in_work_hours
    )

    df_flagged = df_catalog.with_columns(is_blast_expr.alias("is_quarry_blast"))
    n_blasts = int(df_flagged["is_quarry_blast"].sum())

    if cfg.filter_quarry_blasts:
        df_out = df_flagged.filter(~pl.col("is_quarry_blast"))
    else:
        df_out = df_flagged

    return df_out, n_blasts


def load_local_catalog(
    settings: Settings | None = None,
    cutoff_date: date | None = None,
    force_refresh: bool = False,
) -> IngestionResult:
    """Orquesta descarga ISC (con caché), complemento USGS y filtro de tronaduras."""
    cfg_all = settings or load_settings()
    cfg = cfg_all.signals.local_catalog

    df_isc = _download_isc_catalog(
        cfg_all,
        cfg,
        cutoff_date=cutoff_date,
        force_refresh=force_refresh,
    )
    isc_count = df_isc.height

    df_merged, usgs_added, usgs_dropped, isc_last_date = _complement_with_usgs(
        df_isc,
        cfg_all,
        cfg,
        cutoff_date=cutoff_date,
    )

    df_final, blast_count = flag_and_filter_quarry_blasts(df_merged, cfg)

    logger.info(
        "Catálogo local listo: ISC=%d (hasta %s) | USGS agregados=%d (dedup=%d) | "
        "Tronaduras detectadas=%d (excluidas=%s) | Total final=%d",
        isc_count,
        isc_last_date,
        usgs_added,
        usgs_dropped,
        blast_count,
        cfg.filter_quarry_blasts,
        df_final.height,
    )

    return IngestionResult(
        catalog=df_final,
        isc_count=isc_count,
        usgs_added_count=usgs_added,
        usgs_dedup_dropped=usgs_dropped,
        blast_flagged_count=blast_count,
        blast_excluded=cfg.filter_quarry_blasts,
        isc_last_date=isc_last_date,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paso 1 Bloque D: Ingesta ISC FDSN + complemento USGS + filtro tronaduras."
    )
    parser.add_argument("--cutoff-date", type=date.fromisoformat, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    res = load_local_catalog(
        cutoff_date=args.cutoff_date,
        force_refresh=args.force_refresh,
    )
    df = res.catalog
    print("\n=== RESUMEN INGESTA CATÁLOGO LOCAL (PASO 1) ===")
    print(f"Eventos ISC descargados : {res.isc_count:,} (última fecha ISC: {res.isc_last_date})")
    print(f"Eventos USGS agregados  : {res.usgs_added_count:,} (duplicados descartados: {res.usgs_dedup_dropped:,})")
    print(f"Tronaduras detectadas   : {res.blast_flagged_count:,} (excluidas={res.blast_excluded})")
    print(f"Total catálogo final    : {df.height:,}")
    if df.height > 0:
        print(f"Rango temporal          : {df['time_utc'].min()} -> {df['time_utc'].max()}")
        mags = df["magnitude"].to_numpy()
        p = np.percentile(mags, [5, 25, 50, 75, 95])
        print(f"Magnitud [p5,p25,p50,p75,p95]: {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}, {p[3]:.2f}, {p[4]:.2f}")
        print("\nConteo por fuente:")
        print(df.group_by("source").len().sort("len", descending=True))


if __name__ == "__main__":
    main()